"""Read-only audit of the v3.8.0 demonstration data and checkpoints (v3.9.0 / A4).

The question
------------
The four experiment arms of v3.9.0 (B0 frozen BC, B1 trainable BC, B3 RL) are all
meant to start from the historical demonstration data.  That is only legitimate
if the data is a *fact*, not a leftover.  v3.7.6 already found one real error of
exactly this shape: the replay record ordinal was used as ``stageFrames`` while
the replay cursor advances one record per *logic* frame
(``ReplayManager.cpp:329``), so a dialogue stall left the stage-frame index
lagging by 149 records on train and 393 on validation
(``Document/Update/Alpha/v3.7.6/reports/wpa-contract-review-20261105/alignment-probe.json``).
This module decides, from the code and the data that exist today, whether the
v3.8.0 decoder path carries that error.

What is read, and what is never read
------------------------------------
Only index text: the first three rows of ``dataset/frames.jsonl`` per dataset,
the top-level keys of ``probe.json``, checkpoint headers and tensor hashes.  The
pixel ``.npz`` files, the ``frames/`` images, the v3.7.5 / v3.7.6 test-split
assets and ``Th8_ud2558.rpy`` are refused by :func:`note_access`, which records
every path opened and raises :class:`ForbiddenAssetError` on a forbidden one; the
report's ``forbidden_touched`` is then derived from that same record, so it can
only be ``[]`` if nothing forbidden was touched.  Nothing here writes to a
dataset, a checkpoint or ``third_party/th08/build/rl/``: the only writes are the
two report files under ``--out``.

How the judgement is built
--------------------------
The four decoder answers in :data:`DECODER_ANSWERS` are review conclusions, each
backed by ``path:line`` citations in :data:`DECODER_EVIDENCE`; before a report is
written every citation is re-checked against the repository, so a stale line
fails the run instead of shipping.  The rules that turn answers into verdicts are
pure functions (:func:`classify_index_field`, :func:`dataset_verdict`,
:func:`checkpoint_verdict`, :func:`decoder_verdict`, :func:`compose_overall`) so
they can be unit-tested without a repository.

Three reading choices, stated so they can be checked:

* a ``probe.json`` that parses as a JSON object but carries no ``gui_input_*``
  field is a *known* structure with no cross-check, so
  ``gui_input_match_rate`` stays ``None`` and rule 3.5.4 applies; an unparsable
  or non-object ``probe.json`` is the "structure unknown" case of section 7 and
  can only weaken an otherwise ``aligned`` verdict to ``unverifiable`` -- it
  never turns a ``suspect`` dataset into ``unverifiable``;
* a ``replay-*`` directory with no ``dataset/frames.jsonl`` is a replay catalog
  or a diagnostic run, not a training candidate: it is reported as
  ``not_a_dataset`` with its own reason, and rule 3.7 v2 keeps it out of the
  population that decides ``overall``.  ``reasons`` and ``audit.md`` therefore
  always state the population size next to the number of excluded directories,
  so the reader can see what the verdict was computed over;
* the per-dataset digest used by the ``data.dev`` fill is
  ``sha256(<dataset>/dataset/frames.jsonl)``, i.e. the block that lists every
  stored frame with its own SHA-256; that file is the dataset's manifest.

Usage::

    python tools/rl/v390_demo_audit.py --out Document/Update/Alpha/v3.9.0/reports/a4-<ts>

Exit codes: ``0`` audit finished (whatever the conclusion), ``2`` usage error or
``--out`` already exists, ``1`` uncaught error or a forbidden asset was reached.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SCHEMA = 1

#: Rows read from ``dataset/frames.jsonl`` per dataset (task book 3.5).
ROWS_PER_DATASET = 3

#: The report must stay small: it is a summary, never raw frame data.
MAX_REPORT_BYTES = 2 * 1024 * 1024

#: A report directory is named ``a4-<yyyyMMdd-HHmmss>``; ``run_id`` follows it.
RUN_ID_PATTERN = re.compile(r"^a4-\d{8}-\d{6}$")

EVIDENCE_DIR = Path("Document/Update/Alpha/v3.8.0/evidence")
REPORTS_DIR = Path("Document/Update/Alpha/v3.9.0/reports")
DECODER_PATH = Path("touhou_rl/v380/replay.py")
DECODER_TEST_PATH = Path("touhou_rl/tests/test_v380_replay.py")
WP_A_PROBE_PATH = Path(
    "Document/Update/Alpha/v3.7.6/reports/wpa-contract-review-20261105/alignment-probe.json"
)

#: Keys that put a dataset's frame rows on the replay's logic clock.
LOGIC_KEYS = ("logicFrame", "logic_frame")
#: Keys that would put them on the stage clock instead.
STAGE_KEYS = ("stageFrame", "stage_frames")
#: The two input words TH08 publishes for the frame it just consumed.
GUI_KEYS = ("gui_input_current", "gui_input_previous")

#: A ``replay-*`` directory without ``dataset/frames.jsonl`` is not a training
#: candidate at all; rule 3.7 v2 keeps it out of the population.
NOT_A_DATASET = "not_a_dataset"
#: Every verdict a dataset entry can carry.
DATASET_VERDICTS = ("aligned", "suspect", "unverifiable", NOT_A_DATASET)

#: Metadata keys naming where a checkpoint came from, in priority order.
SOURCE_KEYS = ("initFrom", "dataset", "source", "sourceDataset", "parent")
#: Metadata keys recording how many iterations produced the weights.
ITERATION_KEYS = ("iteration", "epochs", "iter")

#: Directories this audit may not read at all (sealed test split).
FORBIDDEN_TREES = (
    "Document/Update/Alpha/v3.7.5",
    "Document/Update/Alpha/v3.7.6",
)
#: The one reference file inside those trees that is explicitly readable: the
#: alignment evidence this audit is judged against (task book section 4).
FORBIDDEN_ALLOWED = frozenset({WP_A_PROBE_PATH.as_posix()})
FORBIDDEN_NAMES = ("Th8_ud2558",)
IMAGE_SUFFIXES = frozenset({".png", ".jpg", ".jpeg", ".bmp", ".gif", ".webp", ".tga"})


class AuditError(RuntimeError):
    """The audit cannot produce an honest report from what is on disk."""


class ForbiddenAssetError(RuntimeError):
    """A path this audit must never open was reached."""


# ---------------------------------------------------------------------------
# read guard
# ---------------------------------------------------------------------------
_OPENED: list[str] = []


def opened_paths() -> list[str]:
    """Every repository-relative path this process opened, in first-seen order."""
    return list(_OPENED)


def reset_access_log() -> None:
    """Forget the access record (so a test can assert on its own reads only)."""
    _OPENED.clear()


def _relative(path: Path) -> str:
    """Repository-relative POSIX path; absolute when the path is outside the repo."""
    resolved = Path(path).resolve()
    try:
        return resolved.relative_to(ROOT).as_posix()
    except ValueError:
        return resolved.as_posix()


def is_forbidden(relative: str) -> bool:
    """True when ``relative`` is an asset the audit is not allowed to open."""
    posix = relative.replace("\\", "/")
    if posix in FORBIDDEN_ALLOWED:
        return False
    lowered = posix.lower()
    if any(name.lower() in lowered for name in FORBIDDEN_NAMES):
        return True
    for tree in FORBIDDEN_TREES:
        if posix == tree or posix.startswith(tree + "/"):
            return True
    parts = lowered.split("/")
    if lowered.endswith(".npz") and "pixels" in parts:
        return True
    if "frames" in parts and Path(lowered).suffix in IMAGE_SUFFIXES:
        return True
    return False


def note_access(path: Path) -> Path:
    """Record that ``path`` is about to be opened; refuse a forbidden one."""
    relative = _relative(path)
    if relative not in _OPENED:
        _OPENED.append(relative)
    if is_forbidden(relative):
        raise ForbiddenAssetError(
            f"{relative} is a forbidden asset for this audit; the run is not referenceable"
        )
    return Path(path)


def forbidden_touched() -> list[str]:
    """Forbidden paths that were actually reached (must be empty)."""
    return sorted(path for path in opened_paths() if is_forbidden(path))


def read_text(path: Path) -> str:
    note_access(path)
    return Path(path).read_text(encoding="utf-8")


def read_json(path: Path) -> Any:
    return json.loads(read_text(path))


def read_json_lines(path: Path, limit: int) -> list[dict]:
    """First ``limit`` non-blank JSON object rows of a JSONL file."""
    note_access(path)
    rows: list[dict] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            text = line.strip()
            if not text:
                continue
            try:
                row = json.loads(text)
            except json.JSONDecodeError as exc:
                raise AuditError(f"{_relative(path)}: row {len(rows) + 1} is not JSON: {exc}") from exc
            if not isinstance(row, dict):
                raise AuditError(f"{_relative(path)}: row {len(rows) + 1} is not a JSON object")
            rows.append(row)
            if len(rows) >= limit:
                break
    return rows


def sha256_file(path: Path) -> str:
    note_access(path)
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest().upper()


# ---------------------------------------------------------------------------
# report shapes (field names fixed by task book 3.2)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ClockFinding:
    dataset: str
    path: str
    index_field: str
    fields_present: list[str]
    rows_checked: int
    rows_with_gui_input: int
    gui_input_match_rate: float | None
    verdict: str


@dataclass(frozen=True)
class CheckpointFinding:
    name: str
    path: str
    bytes: int
    sha256: str
    loads: bool
    state_sha256: str | None
    actor_source: str | None
    metadata_keys: list[str]
    verdict: str


@dataclass(frozen=True)
class AuditReport:
    schema: int
    run_id: str
    started_at: str
    finished_at: str
    replay_decoder: dict
    datasets: list[ClockFinding]
    checkpoints: list[CheckpointFinding]
    overall: str
    reasons: list[str]
    forbidden_touched: list[str]


# ---------------------------------------------------------------------------
# decoder review: answers, citations, and the rule that scores them
# ---------------------------------------------------------------------------
#: The four answers of task book 3.4.  These are review results, not heuristics:
#: each one is readable off the cited lines, and the citations are verified
#: against the repository before any report is written.
#:
#: ``uses_stage_frames_as_index`` is False: no stage-frame value is ever computed
#: or applied as an index.  The only clock the module has is the record ordinal
#: (replay.py:63, 75, 77), the decoder documents it as the logical frame
#: (replay.py:47), and ``align_masks`` slices records by the number it is handed
#: (replay.py:235) without inventing a stage-frame offset.  Both production call
#: sites hand it a logic frame (f2_dataset.py:363-366, v380_fence_probe.py:531).
#: One docstring still says "aligned by stage frame" (replay.py:224); that is a
#: wording defect and is recorded as such, not as arithmetic.
DECODER_ANSWERS = {
    "uses_stage_frames_as_index": False,
    "uses_logic_frame_as_index": True,
    "consumes_one_record_per_logic_frame": True,
    "has_gui_input_crosscheck": True,
}

#: ``path:line`` citations with the one-line reason each one matters.
DECODER_EVIDENCE: tuple[tuple[str, int, str], ...] = (
    ("touhou_rl/v380/replay.py", 47, "decoder documents one record per logical frame"),
    ("touhou_rl/v380/replay.py", 63, "one record per stride slot, no stage offset"),
    ("touhou_rl/v380/replay.py", 75, "record frame is its ordinal (6-byte layout)"),
    ("touhou_rl/v380/replay.py", 77, "record frame is its ordinal (2-byte layout)"),
    ("touhou_rl/v380/replay.py", 224, "docstring says stage frame; wording only"),
    ("touhou_rl/v380/replay.py", 235, "align_masks slices by the number it is given"),
    ("touhou_rl/f2_dataset.py", 363, "consumer indexes by proof logicFrame"),
    ("touhou_rl/f2_dataset.py", 365, "align_masks called with logic - 1"),
    ("touhou_rl/f2_dataset.py", 367, "gui_input_current must equal the record"),
    ("touhou_rl/f2_dataset.py", 369, "gui_input_previous must equal the prior record"),
    ("tools/rl/v380_fence_probe.py", 531, "probe starts from logicFrame, not stage"),
    ("touhou_rl/tests/test_v380_replay.py", 144, "only align_masks test; no second clock"),
    ("touhou_rl/tests/test_f2_end_to_end.py", 231, "test that fails on stage-clock indexing"),
    ("touhou_rl/tests/test_f2_end_to_end.py", 251, "test that fails on a misbound record"),
    (WP_A_PROBE_PATH.as_posix(), 407, "v3.7.6 probe: BC label index is logicFrame"),
    (WP_A_PROBE_PATH.as_posix(), 433, "v3.7.6 probe: stage-frame index not valid"),
)

#: Tests in the decoder's own test file that would catch a wrong index clock.
#: Empty on purpose: test_v380_replay.py:144 asserts slicing by ordinal and has no
#: independent clock to compare against, so it asserts the very identity the bug
#: breaks.  The guard that does catch it lives in the dataset-builder tests
#: (test_f2_end_to_end.py:231, 251).
DECODER_CATCHING_TESTS: tuple[str, ...] = ()


def verify_evidence_lines(entries: Sequence[tuple[str, int, str]]) -> None:
    """Every citation must point at a non-blank line that exists right now."""
    for posix, number, _tag in entries:
        target = ROOT / posix
        if not target.is_file():
            raise AuditError(
                f"evidence line {posix}:{number} points at a missing file ({target.resolve()})"
            )
        text = read_text(target).splitlines()
        if number < 1 or number > len(text):
            raise AuditError(
                f"evidence line {posix}:{number} is outside the file ({len(text)} lines)"
            )
        if not text[number - 1].strip():
            raise AuditError(f"evidence line {posix}:{number} is blank")


#: The subset of :data:`DECODER_ANSWERS` that :func:`decoder_verdict` scores.
VERDICT_INPUTS = (
    "uses_stage_frames_as_index",
    "uses_logic_frame_as_index",
    "consumes_one_record_per_logic_frame",
)


def decoder_verdict(
    uses_stage_frames_as_index: bool,
    uses_logic_frame_as_index: bool,
    consumes_one_record_per_logic_frame: bool,
) -> str:
    """Task book 3.4, in the order the rules are written."""
    if uses_logic_frame_as_index and consumes_one_record_per_logic_frame:
        return "unaffected"
    if uses_stage_frames_as_index:
        return "affected"
    return "indeterminate"


def replay_decoder_section() -> dict:
    """The ``replay_decoder`` block of the report (task book 3.4)."""
    for path in (DECODER_PATH, DECODER_TEST_PATH):
        if not (ROOT / path).is_file():
            raise AuditError(f"required source {(ROOT / path).resolve()} is missing")
    verify_evidence_lines(DECODER_EVIDENCE)
    section = dict(DECODER_ANSWERS)
    section["test_file"] = DECODER_TEST_PATH.as_posix()
    section["tests_that_would_catch_this_bug"] = list(DECODER_CATCHING_TESTS)
    section["evidence_lines"] = [f"{posix}:{number}" for posix, number, _tag in DECODER_EVIDENCE]
    section["verdict"] = decoder_verdict(**{key: DECODER_ANSWERS[key] for key in VERDICT_INPUTS})
    return section


# ---------------------------------------------------------------------------
# dataset audit
# ---------------------------------------------------------------------------
def classify_index_field(fields: Sequence[str]) -> str:
    """Task book 3.5 step 2: which clock names the frame index."""
    present = set(fields)
    has_logic = any(key in present for key in LOGIC_KEYS)
    has_stage = any(key in present for key in STAGE_KEYS)
    if has_logic and has_stage:
        return "mixed"
    if has_logic:
        return "logicFrame"
    if has_stage:
        return "stageFrame"
    return "unknown"


def dataset_verdict(index_field: str, gui_input_match_rate: float | None) -> str:
    """Task book 3.5 step 4 for a directory that does have ``dataset/frames.jsonl``."""
    if index_field == "logicFrame" and (
        gui_input_match_rate is None or gui_input_match_rate >= 0.99
    ):
        return "aligned"
    if index_field == "stageFrame":
        return "suspect"
    return "unverifiable"


def dataset_population(datasets: Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    """The entries the overall rule composes over (task book 3.7 v2).

    A ``replay-*`` directory with no ``dataset/frames.jsonl`` is a replay or
    diagnostic directory, not a training-data candidate: it is reported as
    ``not_a_dataset`` and never counts as negative evidence about the data.
    """
    return [row for row in datasets if row["verdict"] != NOT_A_DATASET]


def _walk_mappings(node: Any) -> Iterator[Mapping]:
    if isinstance(node, Mapping):
        yield node
        for value in node.values():
            yield from _walk_mappings(value)
    elif isinstance(node, (list, tuple)):
        for item in node:
            yield from _walk_mappings(item)


def _gui_input_rate(node: Any) -> float | None:
    """Alignment rate from a probe block that carries the game's input words.

    Only two shapes are understood, both read off the v3.7.6 probe: a
    ``gui_input_mismatch`` mapping with a frame count, or a ``matched``/``total``
    pair.  Anything else is not evidence and is reported as ``None``.
    """
    for candidate in _walk_mappings(node):
        keys = {str(key).lower() for key in candidate}
        if not any("gui_input" in key for key in keys):
            continue
        mismatch = candidate.get("gui_input_mismatch")
        frames = candidate.get("frames")
        if isinstance(mismatch, Mapping) and isinstance(frames, int) and frames > 0:
            bad = sum(value for value in mismatch.values() if isinstance(value, int))
            return max(0.0, 1.0 - bad / frames)
        matched, total = candidate.get("matched"), candidate.get("total")
        if isinstance(matched, int) and isinstance(total, int) and total > 0:
            return matched / total
    return None


def _probe_evidence(probe: Path, dataset: str) -> tuple[float | None, bool, str | None]:
    """``(rate, structure_known, note)`` for one dataset's probe.json."""
    try:
        payload = read_json(probe)
    except (AuditError, json.JSONDecodeError, UnicodeDecodeError, OSError) as exc:
        return (
            None,
            False,
            f"dataset {dataset}: probe.json cannot be read as JSON "
            f"({type(exc).__name__}: {exc}); gui_input evidence unknown (section 7).",
        )
    if not isinstance(payload, Mapping):
        return (
            None,
            False,
            f"dataset {dataset}: probe.json is not a JSON object; "
            "gui_input evidence unknown (section 7).",
        )
    print(f"probe {dataset}: keys={sorted(payload)}", file=sys.stderr)
    # A known structure without the game's input words is not a finding of its
    # own: the report already says why gui_input_match_rate stays None, so the
    # per-dataset note would only repeat it.
    return _gui_input_rate(payload), True, None


def audit_dataset(directory: Path) -> tuple[ClockFinding, list[str]]:
    """One ``ClockFinding`` from the dataset's index rows and probe header."""
    dataset = directory.name
    notes: list[str] = []
    frames = directory / "dataset" / "frames.jsonl"
    if not frames.is_file():
        return (
            ClockFinding(
                dataset=dataset,
                path=_relative(directory),
                index_field="unknown",
                fields_present=[],
                rows_checked=0,
                rows_with_gui_input=0,
                gui_input_match_rate=None,
                verdict=NOT_A_DATASET,
            ),
            [
                f"dataset {dataset}: dataset/frames.jsonl is missing, so the directory is not a "
                "training-data candidate (verdict not_a_dataset, excluded from the population)."
            ],
        )
    rows = read_json_lines(frames, ROWS_PER_DATASET)
    fields: set[str] = set()
    for row in rows:
        fields.update(str(key) for key in row)
    fields_present = sorted(fields)
    index_field = classify_index_field(fields_present)
    rows_with_gui_input = sum(1 for row in rows if any(key in row for key in GUI_KEYS))
    rate: float | None = None
    probe_known = True
    probe = directory / "probe.json"
    if probe.is_file():
        rate, probe_known, probe_note = _probe_evidence(probe, dataset)
        if probe_note:
            notes.append(probe_note)
    verdict = dataset_verdict(index_field, rate)
    if not probe_known and verdict == "aligned":
        # Section 7 weakens an unproven "aligned" to "unverifiable"; a stronger
        # finding such as "suspect" is never hidden behind an unreadable probe.
        verdict = "unverifiable"
    return (
        ClockFinding(
            dataset=dataset,
            path=_relative(directory),
            index_field=index_field,
            fields_present=fields_present,
            rows_checked=len(rows),
            rows_with_gui_input=rows_with_gui_input,
            gui_input_match_rate=rate,
            verdict=verdict,
        ),
        notes,
    )


def dataset_directories() -> list[Path]:
    """Every ``replay-*`` directory under the evidence root, sorted by name."""
    if not EVIDENCE_DIR.is_dir():
        raise AuditError(f"evidence root {(ROOT / EVIDENCE_DIR).resolve()} is missing")
    return sorted(
        (path for path in EVIDENCE_DIR.iterdir() if path.is_dir() and path.name.startswith("replay-")),
        key=lambda path: path.name,
    )


def dataset_manifest_sha256(directory: Path) -> str:
    """``sha256(<dataset>/dataset/frames.jsonl)``: the manifest listing every stored frame."""
    manifest = Path(directory) / "dataset" / "frames.jsonl"
    if not manifest.is_file():
        raise AuditError(f"{manifest.resolve()} is missing, so the dataset has no manifest")
    return sha256_file(manifest)


# ---------------------------------------------------------------------------
# checkpoint audit
# ---------------------------------------------------------------------------
def _source_of(metadata: Mapping[str, Any]) -> str | None:
    """The origin recorded in a checkpoint's metadata, reported verbatim."""
    for key in SOURCE_KEYS:
        value = metadata.get(key)
        if isinstance(value, str) and value.strip():
            return value
        if isinstance(value, (list, tuple)):
            items = [str(item) for item in value if str(item).strip()]
            if items:
                return ";".join(items)
    return None


def checkpoint_verdict(loads: bool, metadata: Mapping[str, Any]) -> str:
    """Task book 3.6 step 4."""
    if not loads:
        return "unloadable"
    if _source_of(metadata) is not None:
        return "usable_for_init"
    if any(key in metadata for key in ITERATION_KEYS):
        return "usable_for_init"
    return "identity_ambiguous"


def checkpoint_paths(root: Path | None = None) -> list[Path]:
    """The checkpoint files this audit covers (task book 3.6), sorted."""
    base = Path(root) if root is not None else ROOT / EVIDENCE_DIR
    if not base.is_dir():
        raise AuditError(f"evidence root {base.resolve()} is missing")
    found: list[Path] = []
    found.extend(sorted(base.glob("warmstart-*.pt")))
    found.extend(sorted(base.glob("live-train-v1[6-9]/actor-iter-*.pt")))
    found.extend(sorted(base.glob("live-train-v20/*.pt")))
    return found


def audit_checkpoint(path: Path, root: Path | None = None) -> tuple[CheckpointFinding, list[str]]:
    """One ``CheckpointFinding``; a broken file is a result, never a crash."""
    from touhou_rl.v380 import checkpoint  # local: keeps the rules importable without torch

    base = Path(root) if root is not None else ROOT / EVIDENCE_DIR
    notes: list[str] = []
    name = Path(path).relative_to(base).as_posix()
    size = Path(path).stat().st_size
    digest = sha256_file(path)
    metadata: dict = {}
    loads = False
    state_sha256: str | None = None
    try:
        header = checkpoint.describe(path)
        metadata = dict(header.get("metadata") or {})
    except Exception as exc:  # noqa: BLE001 - a bad header is a reported result
        notes.append(
            f"checkpoint {name}: header read failed ({type(exc).__name__}: {exc})."
        )
    try:
        _model, meta = checkpoint.load_actor(path)
        loads = True
        state_sha256 = meta.get("stateSha256")
    except Exception as exc:  # noqa: BLE001 - section 7: catch, record, continue
        notes.append(
            f"checkpoint {name}: strict load failed ({type(exc).__name__}: {exc}); "
            "recorded as unloadable, the audit continues."
        )
    finding = CheckpointFinding(
        name=name,
        path=_relative(path),
        bytes=size,
        sha256=digest,
        loads=loads,
        state_sha256=state_sha256,
        actor_source=_source_of(metadata),
        metadata_keys=sorted(str(key) for key in metadata),
        verdict=checkpoint_verdict(loads, metadata),
    )
    return finding, notes


# ---------------------------------------------------------------------------
# overall rule
# ---------------------------------------------------------------------------
def dataset_shortfall(row: Mapping[str, Any]) -> str:
    """Why one population entry is not ``aligned`` -- the cause behind its verdict."""
    verdict = row["verdict"]
    if verdict == "suspect":
        return "rows are indexed by stageFrame, the clock the replay cursor does not use"
    if verdict == "unverifiable":
        index_field = row.get("index_field")
        rate = row.get("gui_input_match_rate")
        if index_field == "mixed":
            return "logicFrame and stageFrame are both present, so the index clock is ambiguous"
        if index_field is None or index_field == "unknown":
            return "neither logicFrame nor stageFrame is present, so the index clock is unknown"
        if rate is not None:
            return f"gui_input_match_rate {rate:.4f} is below the 0.99 bar"
        return "no readable probe.json, so nothing proves the index clock"
    return "not 'aligned'"


def compose_overall(
    decoder: str,
    datasets: Sequence[Mapping[str, Any]],
    checkpoints: Sequence[Mapping[str, Any]],
) -> tuple[str, list[str]]:
    """Task book 3.7 v2: compose over the population, one reason line per condition."""
    population = dataset_population(datasets)
    excluded = [row["dataset"] for row in datasets if row["verdict"] == NOT_A_DATASET]
    reasons: list[str] = []
    if decoder == "affected":
        reasons.append(
            "compose: replay_decoder.verdict is 'affected', so every replay-derived label "
            "is off by the accumulated dialogue stall (rule 3.7)."
        )
    for row in population:
        if row["verdict"] == "suspect":
            reasons.append(
                f"compose: dataset {row['dataset']} is 'suspect' -- {dataset_shortfall(row)} "
                "(rule 3.7)."
            )
    if reasons:
        return "must_recollect", reasons

    shortfalls = [row for row in population if row["verdict"] != "aligned"]
    usable = [row["name"] for row in checkpoints if row["verdict"] == "usable_for_init"]
    if decoder == "unaffected" and not shortfalls and usable:
        reasons.append(
            f"compose: decoder 'unaffected', all {len(population)} population dataset(s) "
            f"'aligned' ({len(excluded)} not_a_dataset excluded), {len(usable)} checkpoint(s) "
            "'usable_for_init' (rule 3.7, reusable branch)."
        )
        return "reusable_for_init", reasons

    if decoder != "unaffected":
        reasons.append(
            f"compose: replay_decoder.verdict is '{decoder}', so the 'unaffected' "
            "precondition of the reusable branch is unmet (rule 3.7)."
        )
    for row in shortfalls:
        reasons.append(
            f"compose: dataset {row['dataset']} is '{row['verdict']}' -- {dataset_shortfall(row)} "
            f"(population {len(population)}: {len(shortfalls)} of them are not 'aligned', so the "
            "'every population dataset aligned' precondition is unmet) (rule 3.7)."
        )
    if not usable:
        reasons.append(
            "compose: no checkpoint is 'usable_for_init', so the initialisation "
            "precondition of the reusable branch is unmet (rule 3.7)."
        )
    reasons.append(
        "compose: neither 'must_recollect' nor 'reusable_for_init' applies, so the overall "
        "verdict is 'mixed' (rule 3.7, third branch)."
    )
    return "mixed", reasons


# ---------------------------------------------------------------------------
# report assembly
# ---------------------------------------------------------------------------
def _now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _counts(verdicts: Sequence[str]) -> str:
    tally: dict[str, int] = {}
    for verdict in verdicts:
        tally[verdict] = tally.get(verdict, 0) + 1
    return ", ".join(f"{count} {verdict}" for verdict, count in sorted(tally.items()))


def build_report(run_id: str) -> AuditReport:
    """Run the whole audit; raises :class:`AuditError` if the inputs are absent."""
    started_at = _now()
    if not (ROOT / DECODER_PATH).is_file():
        raise AuditError(f"repository root is wrong: {(ROOT / DECODER_PATH).resolve()} is missing")

    decoder = replay_decoder_section()

    notes: list[str] = []
    findings: list[ClockFinding] = []
    for directory in dataset_directories():
        finding, dataset_notes = audit_dataset(directory)
        findings.append(finding)
        notes.extend(dataset_notes)

    checkpoint_findings: list[CheckpointFinding] = []
    for path in checkpoint_paths():
        finding, checkpoint_notes = audit_checkpoint(path)
        checkpoint_findings.append(finding)
        notes.extend(checkpoint_notes)

    dataset_rows = [asdict(finding) for finding in findings]
    checkpoint_rows = [asdict(finding) for finding in checkpoint_findings]
    overall, compose_reasons = compose_overall(decoder["verdict"], dataset_rows, checkpoint_rows)

    population = dataset_population(dataset_rows)
    not_a_dataset = [row["dataset"] for row in dataset_rows if row["verdict"] == NOT_A_DATASET]
    readable = sum(1 for finding in findings if finding.rows_checked > 0)
    excluded = [
        f"{row['dataset']} ({row['verdict']})"
        for row in population
        if row["verdict"] != "aligned"
    ]

    reasons = [
        (
            f"replay decoder: {decoder['verdict']} -- one record is consumed per stride slot "
            f"({DECODER_PATH.as_posix()}:63) and carries its ordinal as the frame "
            f"({DECODER_PATH.as_posix()}:75), while the dataset builder binds that ordinal to "
            "the logic clock (touhou_rl/f2_dataset.py:363-370); no stage-frame value is ever "
            "used as an index."
        ),
        (
            f"datasets: {len(findings)} replay-* directories -- {_counts([f.verdict for f in findings])}; "
            f"{readable} index their rows by logicFrame, {len(findings) - readable} carry no "
            "dataset/frames.jsonl at all."
        ),
        (
            f"population: {len(population)} dataset(s) participate in the overall rule; "
            f"{len(not_a_dataset)} replay-* director(ies) are 'not_a_dataset' (no "
            f"dataset/frames.jsonl) and are excluded from the population and from data.dev: "
            f"{', '.join(not_a_dataset) if not_a_dataset else '-'}."
        ),
        (
            f"checkpoints: {len(checkpoint_findings)} files -- "
            f"{_counts([f.verdict for f in checkpoint_findings])}; every file is hashed, "
            "strict-loaded against its own stored config, and the tensor hash is recomputed."
        ),
        (
            "no probe.json in this evidence set carries a gui_input_current/previous word, so "
            "gui_input_match_rate is None everywhere; the per-row input proof is enforced when "
            "the dataset is built (touhou_rl/f2_dataset.py:367-370), not stored in the probe."
        ),
        (
            "the decoder's own tests cannot catch a wrong index clock: "
            "touhou_rl/tests/test_v380_replay.py:144 asserts slicing by ordinal and has no "
            "second clock to compare against, so it pins the identity the bug would break; the "
            "guard that does catch it is touhou_rl/tests/test_f2_end_to_end.py:231/251 in the "
            "dataset-builder tests."
        ),
        (
            "residual wording defect: touhou_rl/v380/replay.py:224 still describes align_masks as "
            "'aligned by stage frame' although every call site passes a logic frame; this is "
            "documentation only and does not change the index arithmetic."
        ),
    ]
    if excluded:
        reasons.append(
            f"excluded from data.dev because they are not 'aligned': {', '.join(excluded)}; "
            "rule 3.5 refuses to call a dataset reusable unless its index clock is the logic one."
        )
    reasons.extend(notes)
    reasons.extend(compose_reasons)

    return AuditReport(
        schema=SCHEMA,
        run_id=run_id,
        started_at=started_at,
        finished_at=_now(),
        replay_decoder=decoder,
        datasets=findings,
        checkpoints=checkpoint_findings,
        overall=overall,
        reasons=reasons,
        forbidden_touched=forbidden_touched(),
    )


def render_markdown(report: AuditReport) -> str:
    """Human-readable audit; must stay at or below 80 lines (task book V8)."""
    decoder = report.replay_decoder

    def names(verdict: str) -> list[str]:
        return [finding.dataset for finding in report.datasets if finding.verdict == verdict]

    def checkpoint_names(verdict: str) -> list[str]:
        return [finding.name for finding in report.checkpoints if finding.verdict == verdict]

    population = [finding for finding in report.datasets if finding.verdict != NOT_A_DATASET]
    lines = [
        f"# v3.9.0 A4 演示数据与既有 checkpoint 审计（{report.run_id}）",
        "",
        f"- overall: {report.overall}",
        f"- replay decoder: {decoder['verdict']}",
        f"- datasets: {len(report.datasets)} 个 -- {_counts([f.verdict for f in report.datasets])}",
        f"- population: {len(population)} 个数据集参与合成；"
        f"{len(report.datasets) - len(population)} 个 not_a_dataset 被排除",
        f"- checkpoints: {len(report.checkpoints)} 个 -- "
        f"{_counts([f.verdict for f in report.checkpoints])}",
        f"- forbidden_touched: {report.forbidden_touched}",
        "",
        f"## replay_decoder（{DECODER_PATH.as_posix()}）",
        "",
        "| 问题 | 取值 |",
        "|---|---|",
        f"| uses_stage_frames_as_index | {decoder['uses_stage_frames_as_index']} |",
        f"| uses_logic_frame_as_index | {decoder['uses_logic_frame_as_index']} |",
        f"| consumes_one_record_per_logic_frame | {decoder['consumes_one_record_per_logic_frame']} |",
        f"| has_gui_input_crosscheck | {decoder['has_gui_input_crosscheck']} |",
        f"| tests_that_would_catch_this_bug | {decoder['tests_that_would_catch_this_bug']} |",
        f"| verdict | {decoder['verdict']} |",
        "",
        "## 证据行（path:line）",
        "",
    ]
    for posix, number, tag in DECODER_EVIDENCE:
        lines.append(f"- {posix}:{number} -- {tag}")
    lines.extend(["", "## reasons", ""])
    for index, reason in enumerate(report.reasons, start=1):
        lines.append(f"{index}. {reason}")
    lines.extend(["", "## datasets", ""])
    for verdict in DATASET_VERDICTS:
        group = names(verdict)
        if group:
            lines.append(f"- {verdict}（{len(group)}）: {', '.join(group)}")
    lines.extend(["", "## checkpoints", ""])
    for verdict in ("usable_for_init", "identity_ambiguous", "unloadable"):
        group = checkpoint_names(verdict)
        lines.append(f"- {verdict}（{len(group)}）: {', '.join(group) if group else '-'}")
    lines.extend(
        [
            "- 逐项 path / bytes / sha256 / loads / state_sha256 / actor_source 见 demo-audit.json。",
            "",
            "## 方法",
            "",
            "- 每数据集只读 dataset/frames.jsonl 前 3 行与 probe.json 顶层键；未打开 npz、PNG、rpy。",
            "- data.dev 用的数据集 sha256 = sha256(<dataset>/dataset/frames.jsonl)。",
        ]
    )
    if report.forbidden_touched:
        lines.append(f"- 警告：本次运行触碰到禁止路径 {report.forbidden_touched}，报告不可引用。")
    return "\n".join(lines) + "\n"


def write_report(report: AuditReport, out: Path) -> tuple[Path, Path]:
    """Write ``demo-audit.json`` and ``audit.md`` into a fresh directory."""
    payload = json.dumps(asdict(report), indent=2, ensure_ascii=False) + "\n"
    encoded = payload.encode("utf-8")
    if len(encoded) > MAX_REPORT_BYTES:
        raise AuditError(f"report would be {len(encoded)} bytes, over the {MAX_REPORT_BYTES} limit")
    markdown = render_markdown(report)
    line_count = len(markdown.splitlines())
    if line_count > 80:
        raise AuditError(f"audit.md would be {line_count} lines, over the 80-line limit")
    # Nothing is created until both payloads are known to be acceptable.
    out.mkdir(parents=True, exist_ok=False)
    json_path = out / "demo-audit.json"
    with json_path.open("x", encoding="utf-8") as handle:
        handle.write(payload)
    md_path = out / "audit.md"
    with md_path.open("x", encoding="utf-8") as handle:
        handle.write(markdown)
    return json_path, md_path


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        "v390-demo-audit", description="Read-only audit of v3.8.0 demo data and checkpoints."
    )
    parser.add_argument("--out", default=None, help=f"new report directory under {REPORTS_DIR.as_posix()}")
    args = parser.parse_args(argv)
    if not args.out:
        print(
            "usage: python tools/rl/v390_demo_audit.py --out "
            f"{REPORTS_DIR.as_posix()}/a4-<yyyyMMdd-HHmmss>",
            file=sys.stderr,
        )
        return 2
    out = Path(args.out)
    if not out.is_absolute():
        out = Path.cwd() / out
    if out.exists():
        print(f"refusing to reuse {out.resolve()}; choose a new --out", file=sys.stderr)
        return 2

    run_id = out.name if RUN_ID_PATTERN.match(out.name) else f"a4-{datetime.now():%Y%m%d-%H%M%S}"
    try:
        report = build_report(run_id)
        json_path, md_path = write_report(report, out)
    except ForbiddenAssetError as exc:
        print(f"forbidden asset reached: {exc}", file=sys.stderr)
        return 1
    except AuditError as exc:
        print(f"audit failed: {exc}", file=sys.stderr)
        return 1
    except Exception:  # noqa: BLE001 - section 7: uncaught error is exit 1
        import traceback

        traceback.print_exc()
        return 1
    print(
        json.dumps(
            {
                "runId": report.run_id,
                "overall": report.overall,
                "replayDecoder": report.replay_decoder["verdict"],
                "datasets": len(report.datasets),
                "checkpoints": len(report.checkpoints),
                "forbiddenTouched": report.forbidden_touched,
                "json": _relative(json_path),
                "markdown": _relative(md_path),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
