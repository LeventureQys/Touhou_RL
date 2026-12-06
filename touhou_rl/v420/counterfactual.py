"""WP420-02 / T03: counterfactual first-action validation on a real engine.

One **branch** = one state, one candidate first action, a fixed teacher
continuation, and the engine's own verdict::

    RESET -> replay the recorded prefix (HASH checked) -> apply the candidate for
    DECISION_FRAMES frames -> {teacher decide() -> commit its plan} * ((H-2)/2)
    -> first death / local stage clear / H reached  => a valid completion

The module is split the same way the rest of ``touhou_rl.v420`` is:

* the **top half** is pure — corpus/trace readers, the stratified state
  selection, the pre-registration checks, the cost model, ``summarise`` and
  ``merge_reports``.  It imports nothing but the stdlib and
  :mod:`touhou_rl.v420.contracts`, so it runs (and is tested) on any host, with
  or without an engine;
* the **bottom half** starts real engines (``role="shadow"``, no GL, no
  ``xvfb``) and asks the real teacher, and is therefore imported lazily inside
  the functions that need it.

Why the branch runs are shadow only, and why the teacher runs *in the main
process*: ``PARK`` is legal only on a shadow main process, and ``CHILD``
forwards read-only commands plus ``STEP`` only — there is no ``PARK`` and no
``SPAWN`` on a child (``fork.cpp::ChildReadOnlyCommand``).  A two-frame teacher
continuation therefore cannot reuse the fork strategy of
``evidence/T03/PILOT_COST.md``: every branch has to walk the main process back
to "the state after the candidate's two frames" by itself, which is why a
branch pays one ``RESET`` and one prefix replay.

Fail-closed rules this module implements (and the tests pin down):

* a prefix whose replayed HASH differs from the recorded one aborts the run — results from a different trajectory are never written;
* ``unknown`` is never turned into ``engine_death``: the five-way classifier is
  :func:`touhou_rl.v420.contracts.classify_branch_outcome` and the safe set is
  :func:`touhou_rl.v420.contracts.safe_action_set`, both of which refuse that;
* a geometric score tie never enters a safe set: only a verified engine outcome
  does (see :func:`summarise`'s ``tie_policy``);
* the pilot's numbers are **not** G420-1: :func:`g420_1_verdict` always reports
  the concrete gap between 20 pilot states and the 200-state gate.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import shutil
import time
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from touhou_rl.v420 import contracts as C

# ---------------------------------------------------------------------------
# identity
# ---------------------------------------------------------------------------
SCHEMA = "v420-counterfactual/2"
PLAN_SCHEMA = "v420-counterfactual-plan/1"
TRACE_SCHEMA = "v420-counterfactual-trace/1"
SUMMARY_SCHEMA = "v420-counterfactual-summary/1"
#: Owner of the real implementation; reported so a refusal is never a mystery.
IMPLEMENTED_BY = "T03"

#: The version plan's pre-registered sizes (WP420-02).
PILOT_STATES = 20
MAIN_STATES = 200
STUDENT_CONTRAST_STATES = 50
HORIZON_FRAMES = 120
SHORT_HORIZON_FRAMES = 32
#: Every candidate is validated per state; a subset is not a smaller experiment,
#: it is a different one.
CANDIDATES = C.N_MOVE_FOCUS
#: G420-1 needs this many states whose safe set is non-empty *and* not all 18.
MIN_INFORMATIVE_STATES = 100

FRAMES_PER_SECOND = 60
DECISION_FRAMES = C.DECISION_FRAMES
#: Frames one legacy ``labels.jsonl`` row covers (the corpus is four-frame).
CORPUS_FRAMES_PER_DECISION = C.LEGACY_BLOCK_FRAMES

#: The teacher profile the corpus was recorded with, pinned at a one-decision
#: replan: ``evidence/T03/TEACHER_2F_COST.md`` measured 66.58 ms/query on it.
TEACHER_PROFILE = "fast"
TEACHER_REPLAN_DECISIONS = 1
#: ``shoot_pulse_period`` counts **decisions**, so the 96-frame corpus pulse
#: becomes 48 decisions on the two-frame beat (TEACHER_2F_COST §9.3).
SHOOT_PULSE_PERIOD_2F = 48
#: ``fast``: ``horizon=32``, ``verify_k=1`` -> ``32 * (1 + 1)`` engine frames per
#: query (measured, exact: ``evidence/T03/TEACHER_2F_COST.md`` §5).
TEACHER_INTERNAL_FRAMES_PER_QUERY = 64
TEACHER_INTERNAL_FRAMES_FORMULA = "horizon * (1 + verify_k)"

#: Selection shape.
DEDUP_MIN_GAP_FRAMES = 20
#: 0.5 s .. 5 s before the old model's first death, at 60 fps.
DEATH_WINDOW_FRAMES = (30, 300)
#: The three offsets sampled inside :data:`DEATH_WINDOW_FRAMES` (closest first).
DEATH_OFFSETS = (30, 165, 300)
#: The decision frames the "ordinary state" stratum samples from.  A fixed grid,
#: not a random draw, so the stratum cannot drift between runs; capped by
#: :data:`MAX_PREFIX_FRAMES` so the pilot's prefix replay stays cheap.
NORMAL_DECISION_GRID = (120, 400, 700, 980)
#: A teacher-corpus state may not sit deeper than this, because every branch of
#: every state pays its own prefix replay (one ``RESET`` per branch).
MAX_PREFIX_FRAMES = 4000
#: The three strata this module implements, in report order.
STRATUM_DEATH = "student_death_proximate"
STRATUM_NORMAL = "teacher_normal"
STRATUM_TIE = "teacher_tie"
STRATA = (STRATUM_DEATH, STRATUM_NORMAL, STRATUM_TIE)
DEFAULT_QUOTAS = {STRATUM_DEATH: 9, STRATUM_NORMAL: 8, STRATUM_TIE: 3}
#: How many frames one teacher ``decide()`` commits (``replan_decisions``).
COMMIT_FRAMES = DECISION_FRAMES * TEACHER_REPLAN_DECISIONS

#: Prefix kinds.
KIND_TEACHER = "teacher_corpus"
KIND_STUDENT = "student_trace"

#: Measured unit costs used **only** for the pre-run estimate; the report always
#: carries the measured wall clock next to the extrapolation.
COST_MODEL = {
    "source": ("evidence/T03/TEACHER_2F_COST.md §4/§7, "
               "evidence/T03/PILOT_COST.md §5/§6"),
    "reset_s": 0.704,
    "engine_start_s": 1.381,
    "prefix_us_per_frame": 170.6,
    "teacher_query_s": 0.06658,
    #: STEP + STATE round trip, measured at ~0.1-0.15 ms each.
    "frame_protocol_us": 260.0,
}

#: Every per-branch field the report carries; kept next to the code that fills it
#: so a reader can diff a real report against the contract.
BRANCH_FIELDS = (
    "cand", "mask", "outcome", "verified", "executed_frames",
    "requested_frames", "engine_dead", "valid_terminal", "error",
    "frames_recorded", "final_frame", "final_hash", "deaths_start", "deaths_end",
    "lives_start", "lives_end", "bombs_start", "bombs_end", "score_end",
    "stage_end", "first_death_frame", "queries", "internal_frames",
    "trace_sha256", "wall_s",
)

NOTES = (
    "shadow role only: PARK is legal on a shadow main process and a CHILD can "
    "only forward read-only commands plus STEP, so the teacher continuation has "
    "to run in the main process (evidence/T03/TEACHER_2F_COST.md §9)",
    "every branch pays one RESET plus one prefix replay; nothing is forked and no "
    "snapshot ABI is added - a branch is reconstructable from the saved prefix "
    "masks (run-length encoded) plus the verified state HASH",
    "the candidate first action is applied for exactly DECISION_FRAMES=2 frames "
    "before the fixed teacher takes over, so 'the value of this first action' "
    "means 'under this continuation', never an unconditional Q value",
    "unknown never becomes engine_death and never joins a safe set; a geometric "
    "tie never joins a safe set either",
)


# ---------------------------------------------------------------------------
# identity: the student-continuation contrast (WP420-02 §5, second leg)
# ---------------------------------------------------------------------------
#: Who controls the frames *after* the candidate's two committed frames.
ROLLOUT_TEACHER = "teacher"
ROLLOUT_STUDENT = "student"
ROLLOUT_POLICIES = (ROLLOUT_TEACHER, ROLLOUT_STUDENT)
#: The contrast pass is a different experiment from the 18-candidate one, so it
#: carries its own schemas and its own summary.
CONTRAST_SCHEMA = "v420-counterfactual-student/1"
CONTRAST_PLAN_SCHEMA = "v420-counterfactual-student-plan/1"
CONTRAST_SUMMARY_SCHEMA = "v420-counterfactual-student-summary/1"
#: Arm names, in report order.
ARM_TEACHER = "teacher"
ARM_STUDENT = "student"
ARM_VERIFIED = "verified_alternative"
ARM_ENGINE = "t03_engine_verified"
#: The filler arm.  It exists only because WP420-02 §5 also asks for a fourth arm
#: when the first three collapse onto fewer than three distinct actions, and it is
#: *never* presented as a verified action: it is the corpus' second-ranked
#: candidate, i.e. a geometry-derived *choice of what to test*, and the arm's
#: verdict is still engine truth.
ARM_RANKED = "teacher_ranked"
ARM_ORDER = (ARM_TEACHER, ARM_STUDENT, ARM_VERIFIED, ARM_ENGINE, ARM_RANKED)
#: Sources whose candidates are engine verified (never a geometric score).
VERIFIED_SOURCES = ("verified_mask", "t03_engine_alive")
ARM_STATUS_RUN = "run"
ARM_STATUS_NA = "n/a"
ARM_STATUS_DUPLICATE = "duplicate"
#: WP420-02 §5 asks for three first actions; a duplicate fills a fourth.
CONTRAST_ARMS_REQUIRED = 3
CONTRAST_ARMS_MAX = 4
#: The 50 failure states WP420-02 §5 asks for; this pass deliberately stops at
#: :data:`CONTRAST_TARGET_STATES` and says so everywhere.
CONTRAST_TARGET_STATES = 20
#: The offset grid inside :data:`DEATH_WINDOW_FRAMES`.  The pilot froze three of
#: these (30/165/300); the other five apply the *same* rule at a finer spacing,
#: and every pair is at least :data:`DEDUP_MIN_GAP_FRAMES` apart.
CONTRAST_DEATH_OFFSETS = (30, 60, 90, 120, 165, 210, 255, 300)
#: The frozen student never actuates bomb: the same actuation rule the frozen
#: v4.1.0 evaluator uses (``ProbePolicy`` records the bomb logit, never presses it).
STUDENT_BOMB = 0
STUDENT_DEVICE = "cpu"
#: The 18-candidate *teacher-continuation* verdicts already on disk.  Reading them
#: is reading an existing label; this pass issues zero teacher queries.
TEACHER_REFERENCE_PATH = ("Document/Update/Alpha/v4.2.0/evidence/T03/"
                          "counterfactual_pilot.json")
#: Measured unit costs for the pre-run estimate of an env-role arm; the report
#: always carries the measured wall clock next to the extrapolation.
CONTRAST_COST_MODEL = {
    "source": ("evidence/T03/PILOT_COST.md §3/§8 (env 73.18-77.55 fps, RESET "
               "1.63-1.70 s, engine start 5.89 s, student p50 1.035-1.500 ms) "
               "and the re-measurement in evidence/T03/STUDENT_CONTINUATION.md"),
    "engine_start_s": 5.89,
    "reset_s": 1.65,
    "env_us_per_frame": 13280.0,
    "student_us_per_forward": 1100.0,
}

CONTRAST_NOTES = (
    "the student continuation runs in role=\"env\" because obs-v3 needs pixels "
    "and a forked child cannot produce them (evidence/T03/PILOT_COST.md §9.3); "
    "so every arm pays its own RESET plus its own prefix replay - nothing is "
    "forked and no snapshot ABI is added",
    "one arm = RESET -> replay the recorded prefix (per-frame HASH checked) -> "
    "the candidate's two frames -> {student forward -> two frames} until the "
    "horizon, the first death or a local stage clear",
    "the frozen student's decision rule is the frozen v4.1.0 evaluator's: argmax "
    "over the 18 move logits, bomb pinned to 0 (never actuated)",
    "unknown never becomes engine_death and never joins a safe set: the verdicts "
    "come from contracts.classify_branch_outcome and the sets from "
    "contracts.safe_action_set",
    "this round tests 2-4 first actions per state, not the 18 candidates, so its "
    "'proper' count is 'among the tested arms both a death and a survival "
    "occurred', which is the quantity the teacher-continuation round scored as 0",
)


class CounterfactualError(RuntimeError):
    """The plan, the configuration or a real branch run refused to proceed."""


# ---------------------------------------------------------------------------
# 1. recorded prefixes
# ---------------------------------------------------------------------------
@dataclasses.dataclass(frozen=True)
class Prefix:
    """One recorded trajectory that can be replayed frame by frame.

    ``masks[i]`` is the button mask applied to reach frame ``i + 1``, so a
    prefix of length ``n`` describes frames ``1..n`` and always starts from the
    ``RESET`` state at frame 0.  ``hashes`` maps a frame number to the engine
    HASH recorded *at* that frame; a four-frame corpus only has every fourth
    frame, a two-frame student trace has all of them.
    """

    label: str
    kind: str
    seed: int
    masks: tuple[int, ...]
    hashes: Mapping[int, str]
    reset_hash: str
    frames_per_decision: int = CORPUS_FRAMES_PER_DECISION
    source: str = ""

    @property
    def frames(self) -> int:
        return len(self.masks)

    def hash_at(self, frame: int) -> str | None:
        return self.hashes.get(int(frame))

    def masks_to(self, frame: int) -> tuple[int, ...]:
        if frame < 0 or frame > self.frames:
            raise CounterfactualError(
                f"frame {frame} outside the recorded prefix {self.label} "
                f"(0..{self.frames})")
        return self.masks[:frame]

    def runs_to(self, frame: int) -> list[list[int]]:
        return run_length(self.masks_to(frame))

    def identity(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "kind": self.kind,
            "seed": self.seed,
            "frames": self.frames,
            "frames_per_decision": self.frames_per_decision,
            "reset_hash": self.reset_hash,
            "masks_sha256": masks_sha256(self.masks),
            "hash_chain_sha256": hash_chain_sha256(self.hashes),
            "hashed_frames": len(self.hashes),
            "source": self.source,
        }


def run_length(masks: Sequence[int]) -> list[list[int]]:
    """``[m, m, m, n]`` -> ``[[m, 3], [n, 1]]``: the prefix is stored, not snapshotted."""

    runs: list[list[int]] = []
    for mask in masks:
        value = int(mask)
        if runs and runs[-1][0] == value:
            runs[-1][1] += 1
        else:
            runs.append([value, 1])
    return runs


def unrun_length(runs: Iterable[Sequence[int]]) -> tuple[int, ...]:
    """Inverse of :func:`run_length`; a malformed run list is refused."""

    masks: list[int] = []
    for index, run in enumerate(runs):
        if not isinstance(run, Sequence) or len(run) != 2:
            raise CounterfactualError(f"prefix run {index} is not [mask, count]: {run!r}")
        mask, count = int(run[0]), int(run[1])
        if not 0 <= mask <= 0xFFFF:
            raise CounterfactualError(f"prefix run {index} mask {mask} out of range")
        if count <= 0:
            raise CounterfactualError(f"prefix run {index} count {count} is not positive")
        masks.extend([mask] * count)
    return tuple(masks)


def masks_sha256(masks: Sequence[int]) -> str:
    digest = hashlib.sha256()
    for mask in masks:
        digest.update(int(mask).to_bytes(2, "little"))
    return digest.hexdigest()


def hash_chain_sha256(hashes: Mapping[int, str]) -> str:
    digest = hashlib.sha256()
    for frame in sorted(int(key) for key in hashes):
        digest.update(f"{frame}:{hashes[frame]}\n".encode("ascii"))
    return digest.hexdigest()


def _is_hash(value: Any) -> bool:
    return (isinstance(value, str) and len(value) == 16
            and all(char in "0123456789abcdef" for char in value))


def read_shard(shard_dir: str | Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Read one legacy corpus shard: ``shard.json`` plus every ``labels.jsonl`` row."""

    root = Path(shard_dir)
    meta_path = root / "shard.json"
    labels_path = root / "labels.jsonl"
    if not meta_path.is_file():
        raise CounterfactualError(f"shard.json does not exist: {meta_path}")
    if not labels_path.is_file():
        raise CounterfactualError(f"labels.jsonl does not exist: {labels_path}")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if not isinstance(meta, dict):
        raise CounterfactualError(f"{meta_path} must hold a JSON object")
    rows: list[dict[str, Any]] = []
    with labels_path.open("r", encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            text = line.strip()
            if not text:
                continue
            try:
                payload = json.loads(text)
            except json.JSONDecodeError as exc:
                raise CounterfactualError(
                    f"{labels_path}:{number} is not valid JSON: {exc}") from exc
            if not isinstance(payload, dict):
                raise CounterfactualError(f"{labels_path}:{number} is not an object")
            rows.append(payload)
    if not rows:
        raise CounterfactualError(f"{labels_path} has no rows")
    if int(meta.get("frames_per_decision") or 0) != CORPUS_FRAMES_PER_DECISION:
        raise CounterfactualError(
            f"{root}: frames_per_decision {meta.get('frames_per_decision')!r} is not "
            f"{CORPUS_FRAMES_PER_DECISION}")
    return meta, rows


def corpus_prefix(meta: Mapping[str, Any], rows: Sequence[Mapping[str, Any]],
                  *, seed: int) -> Prefix:
    """Turn a corpus shard into a replayable prefix plus its HASH checkpoints."""

    masks: list[int] = []
    hashes: dict[int, str] = {}
    for index, row in enumerate(rows):
        step = row.get("step_frames")
        if not isinstance(step, list) or len(step) != CORPUS_FRAMES_PER_DECISION:
            raise CounterfactualError(
                f"row {index}: step_frames must be {CORPUS_FRAMES_PER_DECISION} masks, "
                f"got {step!r}")
        hash_pre = str(row.get("hash_pre", "")).strip().lower()
        hash_post = str(row.get("hash_post", "")).strip().lower()
        for name, value in (("hash_pre", hash_pre), ("hash_post", hash_post)):
            if not _is_hash(value):
                raise CounterfactualError(
                    f"row {index}: {name} is not a 16-hex state hash: {value!r}")
        frame = index * CORPUS_FRAMES_PER_DECISION
        if frame in hashes and hashes[frame] != hash_pre:
            raise CounterfactualError(
                f"row {index}: hash_pre {hash_pre} contradicts the previous row's "
                f"hash_post {hashes[frame]}")
        hashes[frame] = hash_pre
        hashes[frame + CORPUS_FRAMES_PER_DECISION] = hash_post
        for value in step:
            mask = int(value)
            if not 0 <= mask <= 0xFFFF:
                raise CounterfactualError(f"row {index}: mask {mask} out of range")
            masks.append(mask)
        if index and str(rows[index - 1].get("hash_post")) != hash_pre:
            raise CounterfactualError(
                f"the corpus hash chain breaks at row {index}: "
                f"{rows[index - 1].get('hash_post')} != {hash_pre}")
    label = str(meta.get("shard") or f"seed{seed}")
    return Prefix(
        label=f"corpus:{label}",
        kind=KIND_TEACHER,
        seed=int(seed),
        masks=tuple(masks),
        hashes=hashes,
        reset_hash=hashes[0],
        frames_per_decision=CORPUS_FRAMES_PER_DECISION,
        source="labels.jsonl.step_frames (recorded masks, 4-frame rows)",
    )


def trace_prefix(trace: Mapping[str, Any]) -> Prefix:
    """Turn a recorded student (``role="env"``) trace into a replayable prefix."""

    seed = int(trace.get("seed"))
    rows = trace.get("frames")
    if not isinstance(rows, list) or not rows:
        raise CounterfactualError(f"student trace for seed {seed} has no frames")
    masks: list[int] = []
    hashes: dict[int, str] = {}
    reset_hash = str(trace.get("reset_hash", "")).strip().lower()
    if not _is_hash(reset_hash):
        raise CounterfactualError(
            f"student trace for seed {seed} has no 16-hex reset_hash: {reset_hash!r}")
    hashes[0] = reset_hash
    for index, row in enumerate(rows):
        frame = int(row.get("frame", index + 1))
        if frame != index + 1:
            raise CounterfactualError(
                f"student trace seed {seed}: frame {frame} at index {index} is not "
                f"contiguous")
        mask = int(row["mask"])
        if not 0 <= mask <= 0xFFFF:
            raise CounterfactualError(
                f"student trace seed {seed} frame {frame}: mask {mask} out of range")
        value = str(row.get("hash", "")).strip().lower()
        if not _is_hash(value):
            raise CounterfactualError(
                f"student trace seed {seed} frame {frame}: hash {value!r} is not "
                f"16-hex")
        masks.append(mask)
        hashes[frame] = value
    return Prefix(
        label=f"student:seed{seed}",
        kind=KIND_STUDENT,
        seed=seed,
        masks=tuple(masks),
        hashes=hashes,
        reset_hash=reset_hash,
        frames_per_decision=DECISION_FRAMES,
        source="student trace, one STEP per frame (env role, argmax policy)",
    )


def load_student_traces(directory: str | Path) -> dict[int, dict[str, Any]]:
    """Read every ``seed<N>.json`` trace under ``directory`` (missing -> ``{}``)."""

    root = Path(directory)
    traces: dict[int, dict[str, Any]] = {}
    if not root.is_dir():
        return traces
    for path in sorted(root.glob("seed*.json")):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise CounterfactualError(f"{path} is not valid JSON: {exc}") from exc
        if payload.get("schema") != TRACE_SCHEMA:
            raise CounterfactualError(
                f"{path}: schema {payload.get('schema')!r} is not {TRACE_SCHEMA!r}")
        seed = int(payload["seed"])
        if path.name != f"seed{seed}.json":
            raise CounterfactualError(
                f"{path} holds seed {seed}; the file name must be seed{seed}.json")
        traces[seed] = payload
    return traces


# ---------------------------------------------------------------------------
# 2. state selection
# ---------------------------------------------------------------------------
@dataclasses.dataclass(frozen=True)
class StateRef:
    """One frozen state: where it came from, why it was chosen, what it must hash."""

    index: int
    seed: int
    ancestor: str
    kind: str
    decision_frame: int
    stratum: str
    reason: str
    is_pre_death: bool
    expected_hash: str
    prefix_frames: int
    catalog_frames: int
    shard_key: str = ""
    death_frame: int | None = None
    offset_to_death: int | None = None
    tie_count: int = 0

    @property
    def key(self) -> tuple[int, str, int]:
        return self.seed, self.ancestor, self.decision_frame

    @property
    def position(self) -> float:
        if not self.catalog_frames:
            return 0.0
        return round(self.decision_frame / self.catalog_frames, 6)

    def as_json(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "seed": self.seed,
            "ancestor": self.ancestor,
            "kind": self.kind,
            "decision_frame": self.decision_frame,
            "stratum": self.stratum,
            "reason": self.reason,
            "is_pre_death": self.is_pre_death,
            "expected_hash": self.expected_hash,
            "prefix_frames": self.prefix_frames,
            "catalog_frames": self.catalog_frames,
            "position": self.position,
            "shard_key": self.shard_key,
            "death_frame": self.death_frame,
            "offset_to_death": self.offset_to_death,
            "tie_count": self.tie_count,
        }

    @classmethod
    def from_json(cls, payload: Mapping[str, Any]) -> "StateRef":
        return cls(
            index=int(payload["index"]),
            seed=int(payload["seed"]),
            ancestor=str(payload["ancestor"]),
            kind=str(payload["kind"]),
            decision_frame=int(payload["decision_frame"]),
            stratum=str(payload["stratum"]),
            reason=str(payload["reason"]),
            is_pre_death=bool(payload["is_pre_death"]),
            expected_hash=str(payload["expected_hash"]),
            prefix_frames=int(payload["prefix_frames"]),
            catalog_frames=int(payload["catalog_frames"]),
            shard_key=str(payload.get("shard_key") or ""),
            death_frame=(None if payload.get("death_frame") is None
                         else int(payload["death_frame"])),
            offset_to_death=(None if payload.get("offset_to_death") is None
                             else int(payload["offset_to_death"])),
            tie_count=int(payload.get("tie_count") or 0),
        )


def _floor_to_block(frame: int, step: int = CORPUS_FRAMES_PER_DECISION) -> int:
    return (int(frame) // step) * step


def tie_count_of(scores: Any) -> int:
    """How many candidates share the teacher's best geometric score (exact tie)."""

    if not isinstance(scores, Sequence) or isinstance(scores, (str, bytes)):
        return 0
    values = [float(value) for value in scores]
    if len(values) != CANDIDATES:
        return 0
    best = max(values)
    return sum(1 for value in values if value == best)


def score_plateau(scores: Any) -> tuple[int, int, float] | None:
    """The exact score tie *closest to the top*: ``(size, rank from the top, value)``.

    The corpora this module reads never tie at the argmax (0/3,300 rows in seeds
    10/11/12: the best score is always unique), so an "exact tie at the top"
    detector would find nothing and the tie stratum would silently disappear.  A
    row is still *tied* whenever two candidates carry the same objective value:
    that is the geometric plateau WP420-02 says must not be promoted into a safe
    set.  Rank 0 would be an argmax tie; the corpora start at rank 1.
    """

    if not isinstance(scores, Sequence) or isinstance(scores, (str, bytes)):
        return None
    values = sorted((float(value) for value in scores), reverse=True)
    if len(values) != CANDIDATES:
        return None
    counts: dict[float, int] = {}
    for value in values:
        counts[value] = counts.get(value, 0) + 1
    for rank, value in enumerate(values):
        if counts[value] >= 2:
            return counts[value], rank, value
    return None


def margin_of(scores: Any) -> float | None:
    """``best - second best`` (``None`` when the row has no 18 scores)."""

    if not isinstance(scores, Sequence) or isinstance(scores, (str, bytes)):
        return None
    values = sorted((float(value) for value in scores), reverse=True)
    if len(values) != CANDIDATES:
        return None
    return values[0] - values[1]


@dataclasses.dataclass
class _Candidate:
    state: StateRef
    priority: tuple[Any, ...]


def _corpus_states(prefix: Prefix, rows: Sequence[Mapping[str, Any]],
                   shard_key: str, quota_normal: int, quota_tie: int,
                   seeds_index: int) -> dict[str, list[_Candidate]]:
    """The two teacher-corpus strata of one ancestor trajectory."""

    normal: list[_Candidate] = []
    for slot, decisions in enumerate(NORMAL_DECISION_GRID):
        frame = _floor_to_block(int(decisions) * CORPUS_FRAMES_PER_DECISION)
        if frame <= 0 or frame > MAX_PREFIX_FRAMES or frame > prefix.frames:
            continue
        expected = prefix.hash_at(frame)
        if expected is None:  # pragma: no cover - every block boundary is hashed
            continue
        normal.append(_Candidate(
            state=StateRef(
                index=-1,
                seed=prefix.seed,
                ancestor=prefix.label,
                kind=KIND_TEACHER,
                decision_frame=frame,
                stratum=STRATUM_NORMAL,
                reason=(f"ordinary teacher state at corpus decision {decisions} "
                        f"(fixed grid slot {slot}); the prefix is the recorded "
                        f"four-frame mask stream"),
                is_pre_death=False,
                expected_hash=expected,
                prefix_frames=frame,
                catalog_frames=prefix.frames,
                shard_key=shard_key,
            ),
            priority=(slot, seeds_index)))

    # The tie stratum: a row whose 18-way objective has an exact score plateau.
    # That is exactly the "geometric tie" the plan says must not be turned into a
    # safe set, so it is measured rather than assumed.  Ranked by how close the
    # plateau sits to the top, then by how wide it is.
    best_plateau: tuple[int, int, int, int] | None = None
    best_margin: tuple[float, int, int] | None = None
    limit = min(len(rows), max(1, MAX_PREFIX_FRAMES // CORPUS_FRAMES_PER_DECISION))
    for index in range(1, limit):
        scores = rows[index].get("scores")
        plateau = score_plateau(scores)
        if plateau is not None:
            size, rank, _value = plateau
            key = (rank, -size, index, _floor_to_block(
                index * CORPUS_FRAMES_PER_DECISION))
            if best_plateau is None or key < best_plateau:
                best_plateau = key
        margin = margin_of(scores)
        if margin is not None and (best_margin is None
                                   or (margin, index) < (best_margin[0], best_margin[1])):
            best_margin = (margin, index,
                           _floor_to_block(index * CORPUS_FRAMES_PER_DECISION))

    tie: list[_Candidate] = []
    if quota_tie > 0 and best_plateau is not None:
        rank, neg_size, index, frame = best_plateau
        size = -neg_size
        if frame > 0 and frame <= MAX_PREFIX_FRAMES and prefix.hash_at(frame) is not None:
            tie.append(_Candidate(
                state=StateRef(
                    index=-1,
                    seed=prefix.seed,
                    ancestor=prefix.label,
                    kind=KIND_TEACHER,
                    decision_frame=frame,
                    stratum=STRATUM_TIE,
                    reason=(f"score plateau: {size} of {CANDIDATES} candidates share "
                            f"the same objective value at descending rank {rank} "
                            f"(corpus decision {index}; the top value itself is "
                            f"unique, so no argmax tie exists in this corpus); the "
                            f"tie is recorded, never resolved into a safe set"),
                    is_pre_death=False,
                    expected_hash=prefix.hash_at(frame) or "",
                    prefix_frames=frame,
                    catalog_frames=prefix.frames,
                    shard_key=shard_key,
                    tie_count=size,
                ),
                priority=(0, seeds_index)))
    elif quota_tie > 0 and best_margin is not None:
        margin, index, frame = best_margin
        if frame > 0 and frame <= MAX_PREFIX_FRAMES and prefix.hash_at(frame) is not None:
            tie.append(_Candidate(
                state=StateRef(
                    index=-1,
                    seed=prefix.seed,
                    ancestor=prefix.label,
                    kind=KIND_TEACHER,
                    decision_frame=frame,
                    stratum=STRATUM_TIE,
                    reason=(f"no exact top-score tie in the first {limit} corpus "
                            f"decisions; used the smallest top-2 margin "
                            f"({margin:.6g}) at decision {index} instead"),
                    is_pre_death=False,
                    expected_hash=prefix.hash_at(frame) or "",
                    prefix_frames=frame,
                    catalog_frames=prefix.frames,
                    shard_key=shard_key,
                ),
                priority=(0, seeds_index)))
    return {STRATUM_NORMAL: normal, STRATUM_TIE: tie}


def _student_states(trace: Mapping[str, Any], prefix: Prefix,
                    seeds_index: int) -> list[_Candidate]:
    """The pre-death stratum of one recorded student trajectory."""

    death = trace.get("first_death_frame")
    if death is None:
        raise CounterfactualError(
            f"student trace seed {prefix.seed} recorded no first death; the "
            f"pre-death stratum cannot be built from it (a trace that never died "
            f"says nothing about failure states)")
    length = prefix.frames
    out: list[_Candidate] = []
    for rank, offset in enumerate(DEATH_OFFSETS):
        frame = _floor_to_block(int(death) - int(offset))
        if frame <= 0 or frame > length:
            continue
        expected = prefix.hash_at(frame)
        if expected is None:  # pragma: no cover - every frame of a trace is hashed
            continue
        out.append(_Candidate(
            state=StateRef(
                index=-1,
                seed=prefix.seed,
                ancestor=prefix.label,
                kind=KIND_STUDENT,
                decision_frame=frame,
                stratum=STRATUM_DEATH,
                reason=(f"{offset} frames ({offset / FRAMES_PER_SECOND:.2f} s) before "
                        f"the frozen student's first death at frame {death} on this "
                        f"trajectory; the prefix is the student's own recorded masks"),
                is_pre_death=True,
                expected_hash=expected,
                prefix_frames=frame,
                catalog_frames=length,
                death_frame=int(death),
                offset_to_death=int(offset),
            ),
            priority=(rank, seeds_index)))
    return out


def _too_close(candidate: StateRef, chosen: Sequence[StateRef],
               min_gap: int) -> bool:
    for other in chosen:
        if other.seed != candidate.seed or other.ancestor != candidate.ancestor:
            continue
        if abs(other.decision_frame - candidate.decision_frame) < min_gap:
            return True
    return False


def dedup_states(candidates: Sequence[StateRef], *, min_gap: int = DEDUP_MIN_GAP_FRAMES
                 ) -> tuple[list[StateRef], dict[str, Any]]:
    """Keep one state per ``min_gap`` frames **within one ancestor**.

    A run of near-duplicate frames in front of a death must not fill the set, so
    distance is measured per ``(seed, ancestor)``: two different trajectories of
    the same seed are different states even at the same frame number.
    """

    kept: list[StateRef] = []
    dropped: list[dict[str, Any]] = []
    for candidate in candidates:
        if _too_close(candidate, kept, int(min_gap)):
            dropped.append({
                "seed": candidate.seed,
                "ancestor": candidate.ancestor,
                "decision_frame": candidate.decision_frame,
                "stratum": candidate.stratum,
                "reason": f"within {min_gap} frames of a kept state of the same ancestor",
            })
            continue
        kept.append(candidate)
    return kept, {
        "min_gap_frames": int(min_gap),
        "considered": len(candidates),
        "kept": len(kept),
        "dropped": len(dropped),
        "dropped_detail": dropped[:50],
    }


def select_states(config: Mapping[str, Any], *,
                  corpus_root: str | Path | None = None,
                  trace_root: str | Path | None = None,
                  seeds: Sequence[int] | None = None,
                  quotas: Mapping[str, int] | None = None,
                  require_failure_stratum: bool = True
                  ) -> tuple[list[StateRef], dict[str, Any]]:
    """Stratified, deduplicated state list for one counterfactual pass.

    Strata, in order: the frozen student's pre-death frames
    (:data:`STRATUM_DEATH`, 0.5-5 s before its first death on this trajectory),
    ordinary teacher states (:data:`STRATUM_NORMAL`, fixed decision grid), and
    geometric ties (:data:`STRATUM_TIE`).  Quotas are spread round-robin over the
    seed ancestors, so one trajectory cannot fill a stratum on its own.

    Returns ``(states, selection)``; ``selection`` records the quota, what was
    dropped and why, so the sample's limits are auditable instead of implied.
    """

    if not isinstance(config, Mapping):
        raise CounterfactualError(f"config must be a mapping, got {type(config).__name__}")
    seeds = tuple(int(seed) for seed in (seeds or config.get("seeds") or (10, 11, 12)))
    try:
        C.assert_seeds_allowed(seeds, "train")
    except C.ContractError as exc:
        raise CounterfactualError(f"seed partition: {exc}") from exc
    quotas = dict(quotas or config.get("quotas") or DEFAULT_QUOTAS)
    for stratum in STRATA:
        value = quotas.get(stratum, 0)
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise CounterfactualError(
                f"quota for {stratum} must be a non-negative int, got {value!r}")
    unknown = sorted(set(quotas) - set(STRATA))
    if unknown:
        raise CounterfactualError(f"unknown strata in quotas: {unknown}")

    if corpus_root is None:
        corpus_root = config.get("shard_root")
    if trace_root is None:
        trace_root = config.get("student_trace_dir")
    if not corpus_root:
        raise CounterfactualError("config.shard_root is required to read the corpus")
    if not trace_root:
        raise CounterfactualError(
            "config.student_trace_dir is required: the pre-death stratum is built "
            "from recorded student trajectories")
    trace_root = Path(trace_root)
    traces = load_student_traces(trace_root)
    min_gap = int(config.get("dedup_min_gap_frames", DEDUP_MIN_GAP_FRAMES))

    per_stratum: dict[str, list[StateRef]] = {name: [] for name in STRATA}
    ancestors: list[dict[str, Any]] = []
    missing: list[dict[str, Any]] = []

    pool: dict[str, list[_Candidate]] = {name: [] for name in STRATA}
    for seeds_index, seed in enumerate(seeds):
        shard_dir = Path(corpus_root) / f"d1-s0d1-n3300-seed{seed}-shard"
        meta, rows = read_shard(shard_dir)
        if int(meta.get("seed", seed)) != int(seed):
            raise CounterfactualError(
                f"{shard_dir}: shard.json records seed {meta.get('seed')!r}, the "
                f"directory name says {seed}")
        prefix = corpus_prefix(meta, rows, seed=seed)
        shard_key = str(meta.get("shard") or shard_dir.name)
        ancestors.append({**prefix.identity(), "rows": len(rows),
                          "shard_key": shard_key})
        corpus_pool = _corpus_states(
            prefix, rows, shard_key,
            quota_normal=quotas.get(STRATUM_NORMAL, 0),
            quota_tie=quotas.get(STRATUM_TIE, 0),
            seeds_index=seeds_index)
        for stratum, items in corpus_pool.items():
            pool[stratum].extend(items)

        trace = traces.get(seed)
        if trace is None:
            missing.append({
                "seed": seed,
                "stratum": STRATUM_DEATH,
                "reason": (f"no student trace for seed {seed} under {trace_root}; run "
                           f"the probe (--probe-student) under xvfb-run first"),
            })
            continue
        student_prefix = trace_prefix(trace)
        if student_prefix.reset_hash != prefix.reset_hash:
            raise CounterfactualError(
                f"seed {seed}: the student trace starts at {student_prefix.reset_hash} "
                f"but the corpus starts at {prefix.reset_hash}; the two trajectories "
                f"do not share a RESET state")
        ancestors.append({**student_prefix.identity(),
                          "rows": len(trace.get("frames") or []),
                          "first_death_frame": trace.get("first_death_frame"),
                          "checkpoint_sha256": trace.get("checkpoint_sha256")})
        pool[STRATUM_DEATH].extend(_student_states(trace, student_prefix, seeds_index))

    close_skipped: list[dict[str, Any]] = []
    for stratum in STRATA:
        quota = int(quotas.get(stratum, 0))
        candidates = sorted(pool[stratum], key=lambda item: item.priority)
        chosen: list[StateRef] = []
        for candidate in candidates:
            if len(chosen) >= quota:
                break
            if _too_close(candidate.state, chosen, min_gap) or _too_close(
                    candidate.state,
                    per_stratum[STRATUM_DEATH] + per_stratum[STRATUM_NORMAL]
                    + per_stratum[STRATUM_TIE], min_gap):
                close_skipped.append({
                    "seed": candidate.state.seed,
                    "ancestor": candidate.state.ancestor,
                    "decision_frame": candidate.state.decision_frame,
                    "stratum": stratum,
                    "reason": f"within {min_gap} frames of an already chosen state "
                              f"of the same ancestor",
                })
                continue
            chosen.append(candidate.state)
        per_stratum[stratum] = chosen
        if len(chosen) < quota:
            missing.append({
                "stratum": stratum,
                "quota": quota,
                "selected": len(chosen),
                "reason": "the pool is smaller than the quota after deduplication",
            })

    selected = [state for stratum in STRATA for state in per_stratum[stratum]]
    selected.sort(key=lambda state: (state.seed, state.ancestor, state.decision_frame))
    numbered = [dataclasses.replace(state, index=index)
                for index, state in enumerate(selected)]
    kept, dedup = dedup_states(numbered, min_gap=min_gap)
    dedup = dict(dedup)
    dedup["dropped_in_selection"] = len(close_skipped)
    dedup["dropped_in_selection_detail"] = close_skipped[:50]
    dedup["total_dropped"] = (int(dedup.get("dropped") or 0) + len(close_skipped))

    if require_failure_stratum and not per_stratum[STRATUM_DEATH]:
        raise CounterfactualError(
            f"the pre-death stratum is empty; missing traces: "
            f"{[item for item in missing if item.get('stratum') == STRATUM_DEATH]}; "
            f"WP420-02 requires states 0.5-5 s before the old model's first death, "
            f"and a pilot without them is not the required sample")

    by_seed: dict[int, int] = {}
    for state in kept:
        by_seed[state.seed] = by_seed.get(state.seed, 0) + 1
    selection = {
        "seeds": list(seeds),
        "quotas": {name: int(quotas.get(name, 0)) for name in STRATA},
        "strata_counts": {name: len(per_stratum[name]) for name in STRATA},
        "selected": len(kept),
        "per_seed": {str(seed): by_seed.get(seed, 0) for seed in seeds},
        "per_ancestor": _ancestor_counts(kept),
        "distinct_seed_ancestors": len({state.seed for state in kept}),
        "distinct_trajectories": len({state.ancestor for state in kept}),
        "ancestors": ancestors,
        "dedup": dedup,
        "missing": missing,
        "death_window_frames": list(config.get("death_window_frames",
                                              DEATH_WINDOW_FRAMES)),
        "dedup_rule": (f"within one ancestor, two states closer than {min_gap} "
                       f"frames keep only the higher-priority one"),
        "normal_decision_grid": list(NORMAL_DECISION_GRID),
        "max_prefix_frames": int(config.get("max_prefix_frames", MAX_PREFIX_FRAMES)),
        "limitation": (
            "the pilot samples 3 seed ancestors (10/11/12) and 2 trajectory kinds "
            "(teacher corpus + student rollout); WP420-02 asks for >= 10 distinct "
            "training ancestors, which this slice does not have"),
    }
    return kept, selection


def _ancestor_counts(states: Sequence[StateRef]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for state in states:
        counts[state.ancestor] = counts.get(state.ancestor, 0) + 1
    return counts


# ---------------------------------------------------------------------------
# 3. pre-registration and cost model
# ---------------------------------------------------------------------------
def plan_constants() -> dict[str, Any]:
    return {
        "schema": SCHEMA,
        "pilot_states": PILOT_STATES,
        "main_states": MAIN_STATES,
        "student_contrast_states": STUDENT_CONTRAST_STATES,
        "horizon_frames": HORIZON_FRAMES,
        "short_horizon_frames": SHORT_HORIZON_FRAMES,
        "candidates": CANDIDATES,
        "min_informative_states": MIN_INFORMATIVE_STATES,
        "branch_outcomes": list(C.BRANCH_OUTCOMES),
        "teacher_profile": TEACHER_PROFILE,
        "teacher_replan_decisions": TEACHER_REPLAN_DECISIONS,
        "teacher_internal_frames_per_query": TEACHER_INTERNAL_FRAMES_PER_QUERY,
        "teacher_internal_frames_formula": TEACHER_INTERNAL_FRAMES_FORMULA,
        "shoot_pulse_period_2f": SHOOT_PULSE_PERIOD_2F,
        "dedup_min_gap_frames": DEDUP_MIN_GAP_FRAMES,
        "death_offsets": list(DEATH_OFFSETS),
        "default_quotas": dict(DEFAULT_QUOTAS),
        "implemented_by": IMPLEMENTED_BY,
        "implemented": True,
    }


def validate_plan(config: Mapping[str, Any], *, horizon: int | None = None
                  ) -> dict[str, Any]:
    """Check a configuration against the pre-registered plan shape."""

    if not isinstance(config, Mapping):
        raise CounterfactualError(
            f"config must be a mapping, got {type(config).__name__}")
    states = config.get("states", PILOT_STATES)
    if isinstance(states, bool) or not isinstance(states, int):
        raise CounterfactualError(f"config.states must be an int, got {states!r}")
    if states not in (PILOT_STATES, MAIN_STATES):
        raise CounterfactualError(
            f"config.states {states} is not the pre-registered {PILOT_STATES} "
            f"(cost pilot) or {MAIN_STATES} (main pass)")
    resolved_horizon = int(horizon if horizon is not None
                           else config.get("horizon_frames", HORIZON_FRAMES))
    if resolved_horizon not in (SHORT_HORIZON_FRAMES, HORIZON_FRAMES):
        raise CounterfactualError(
            f"horizon {resolved_horizon} is not the pre-registered "
            f"{HORIZON_FRAMES} (or the {SHORT_HORIZON_FRAMES}-frame reference)")
    candidates = config.get("candidates")
    if isinstance(candidates, Sequence) and not isinstance(candidates, (str, bytes)):
        if [int(value) for value in candidates] != list(range(CANDIDATES)):
            raise CounterfactualError(
                f"config.candidates must list all {CANDIDATES} candidates; a subset "
                f"is a different experiment")
    quotas = dict(config.get("quotas") or DEFAULT_QUOTAS)
    total = sum(int(value) for value in quotas.values())
    if states == PILOT_STATES and total != PILOT_STATES:
        raise CounterfactualError(
            f"the quotas {quotas} add up to {total}, not the pilot's {PILOT_STATES} "
            f"states")
    seeds = tuple(int(seed) for seed in (config.get("seeds") or (10, 11, 12)))
    try:
        C.assert_seeds_allowed(seeds, "train")
    except C.ContractError as exc:
        raise CounterfactualError(f"seed partition: {exc}") from exc
    return {
        "schema": PLAN_SCHEMA,
        "states": states,
        "horizon_frames": resolved_horizon,
        "candidates": CANDIDATES,
        "seeds": list(seeds),
        "quotas": {name: int(quotas.get(name, 0)) for name in STRATA},
        "commit_frames": COMMIT_FRAMES,
        "teacher": {
            "profile": TEACHER_PROFILE,
            "replan_decisions": TEACHER_REPLAN_DECISIONS,
            "shoot_pulse_period": SHOOT_PULSE_PERIOD_2F,
            "internal_frames_per_query": TEACHER_INTERNAL_FRAMES_PER_QUERY,
        },
        "implemented_by": IMPLEMENTED_BY,
        "implemented": True,
    }


def estimate_cost(states: Sequence[StateRef], *, horizon: int,
                  candidates: int = CANDIDATES,
                  cost_model: Mapping[str, float] | None = None) -> dict[str, Any]:
    """Pre-run cost estimate for one pass, in the units the budget is kept in.

    Per branch: ``RESET`` + prefix replay + the candidate's own two frames + the
    teacher continuation ``((horizon - 2) / 2)`` queries.  The estimate is an
    extrapolation from the two T03 cost pilots, and the report always carries the
    measured numbers next to it.
    """

    model = dict(cost_model or COST_MODEL)
    reset_s = float(model["reset_s"])
    prefix_us = float(model["prefix_us_per_frame"])
    query_s = float(model["teacher_query_s"])
    protocol_us = float(model["frame_protocol_us"])
    queries_per_branch = max(0, (int(horizon) - COMMIT_FRAMES)) // COMMIT_FRAMES
    branch: list[dict[str, Any]] = []
    total = 0.0
    engine_frames = 0
    queries = 0
    for state in states:
        prefix_s = state.prefix_frames * prefix_us / 1e6
        protocol_s = (int(horizon) * protocol_us) / 1e6
        teacher_s = queries_per_branch * query_s
        per_branch = reset_s + prefix_s + teacher_s + protocol_s
        branch.append({
            "index": state.index,
            "seed": state.seed,
            "decision_frame": state.decision_frame,
            "prefix_frames": state.prefix_frames,
            "branches": candidates,
            "reset_s": round(reset_s * candidates, 3),
            "prefix_s": round(prefix_s * candidates, 3),
            "teacher_s": round(teacher_s * candidates, 3),
            "protocol_s": round(protocol_s * candidates, 3),
            "state_s": round(per_branch * candidates, 3),
        })
        total += per_branch * candidates
        queries += queries_per_branch * candidates
        engine_frames += int(horizon) * candidates
    branches = len(states) * candidates
    return {
        "model": model,
        "horizon_frames": int(horizon),
        "candidates": int(candidates),
        "states": len(states),
        "branches": branches,
        "queries_per_branch": queries_per_branch,
        "teacher_queries": queries,
        "teacher_internal_frames": queries * TEACHER_INTERNAL_FRAMES_PER_QUERY,
        "outer_branch_frames": engine_frames,
        "estimated_wall_s": round(total, 1),
        "estimated_wall_min": round(total / 60.0, 2),
        "per_state": branch,
        "shard_advice": (
            "run at most 4 states (72 branches) per command; the 10-minute command "
            "cap is ~600 s and the estimate above is per branch"),
    }


# ---------------------------------------------------------------------------
# 4. summary, merge and the G420-1 verdict
# ---------------------------------------------------------------------------
def _branch_outcomes(state_payload: Mapping[str, Any]) -> dict[int, str]:
    outcomes: dict[int, str] = {}
    for branch in state_payload.get("branches") or []:
        outcomes[int(branch["cand"])] = str(branch["outcome"])
    return outcomes


def _size_histogram(sizes: Iterable[int], n: int = CANDIDATES) -> dict[str, int]:
    histogram = {str(size): 0 for size in range(n + 1)}
    for size in sizes:
        key = str(int(size))
        histogram[key] = histogram.get(key, 0) + 1
    return histogram


def summarise(report: Mapping[str, Any]) -> dict[str, Any]:
    """Reduce a (possibly merged) report to the numbers the gate and the plan ask for."""

    states = list(report.get("states") or [])
    counts = {name: 0 for name in C.BRANCH_OUTCOMES}
    sizes: list[int] = []
    per_state: list[dict[str, Any]] = []
    informative = 0
    empty = 0
    all_safe = 0
    proper = 0
    branches_total = 0
    unknown_reasons: dict[str, int] = {}
    for state in states:
        outcomes = _branch_outcomes(state)
        branch_rows = list(state.get("branches") or [])
        branches_total += len(branch_rows)
        for outcome in outcomes.values():
            if outcome in counts:
                counts[outcome] += 1
        safe = sorted(C.safe_action_set(outcomes))
        size = len(safe)
        sizes.append(size)
        if size == 0:
            empty += 1
        elif size == CANDIDATES:
            all_safe += 1
        else:
            proper += 1
            informative += 1
        for branch in branch_rows:
            if branch.get("outcome") != "unknown":
                continue
            reason = str(branch.get("error") or "unrecorded")
            key = reason.split(":")[0][:80]
            unknown_reasons[key] = unknown_reasons.get(key, 0) + 1
        per_state.append({
            "index": state.get("index"),
            "seed": state.get("seed"),
            "ancestor": state.get("ancestor"),
            "kind": state.get("kind"),
            "stratum": state.get("stratum"),
            "decision_frame": state.get("decision_frame"),
            "position": state.get("position"),
            "is_pre_death": bool(state.get("is_pre_death")),
            "offset_to_death": state.get("offset_to_death"),
            "complete": bool(state.get("complete")),
            "safe_set": safe,
            "safe_size": size,
            "proper": 0 < size < CANDIDATES,
            "all_safe": size == CANDIDATES,
            "empty": size == 0,
            "engine_death": sum(1 for value in outcomes.values()
                                if value == "engine_death"),
            "engine_alive": sum(1 for value in outcomes.values()
                                if value == "engine_alive"),
            "unknown": sum(1 for value in outcomes.values() if value == "unknown"),
            "prefix_hash_checks": state.get("prefix_hash_checks"),
            "prefix_hash_mismatches": state.get("prefix_hash_mismatches"),
            "queries": state.get("queries"),
            "wall_s": state.get("wall_s"),
        })
    summary = {
        "schema": SUMMARY_SCHEMA,
        "horizon_frames": report.get("horizon_frames"),
        "candidates": CANDIDATES,
        "states": len(states),
        "branches": branches_total,
        "outcomes": counts,
        "safe_set_size_histogram": _size_histogram(sizes),
        "safe_set_sizes": sizes,
        "empty_safe_sets": empty,
        "all_candidates_safe": all_safe,
        "proper_safe_sets": proper,
        "informative_states": informative,
        "teacher_continuation_deaths": counts["engine_death"],
        "teacher_continuation_alive": counts["engine_alive"],
        "unknown": counts["unknown"],
        "unknown_reasons": unknown_reasons,
        "per_state": per_state,
        "distinct_seed_ancestors": len({state.get("seed") for state in states}),
        "distinct_trajectories": len({state.get("ancestor") for state in states}),
        "strata": _stratum_counts(states),
        "tie_policy": (
            "a geometric score tie is recorded but never converted into a safe "
            "set: only a verified engine outcome enters one, and the tie states "
            "are reported separately so a reader can see what the tie did"),
        "all_safe_policy": (
            "a state whose 18 candidates all survived is usable as ordinary BC "
            "data but carries no 'which action is dangerous' information; it is "
            "counted in all_candidates_safe and excluded from proper_safe_sets"),
        "incomplete_policy": (
            "a state with an empty safe set, an incomplete branch list or a failed "
            "continuation is never padded into a positive example; its reason is "
            "recorded in the per-state rows and in unknown_reasons"),
    }
    summary["g420_1"] = g420_1_verdict(summary)
    return summary


def _stratum_counts(states: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for state in states:
        name = str(state.get("stratum") or "unknown")
        counts[name] = counts.get(name, 0) + 1
    return counts


def g420_1_verdict(summary: Mapping[str, Any]) -> dict[str, Any]:
    """G420-1's status, computed from the data instead of asserted.

    The gate is 200 fully validated states, at least 100 of them informative, all
    of them with a traceable continuation and reproducible branches.  This
    function reports the concrete shortfall; it never rounds a pilot up to a gate.
    """

    states = int(summary.get("states") or 0)
    proper = int(summary.get("proper_safe_sets") or 0)
    unknown = int(summary.get("unknown") or 0)
    branches = int(summary.get("branches") or 0)
    expected_branches = states * CANDIDATES
    repeats = summary.get("repeat_agreement")
    missing: list[dict[str, Any]] = []
    if states < MAIN_STATES:
        missing.append({
            "requirement": f"{MAIN_STATES} states with every candidate validated",
            "have": states,
            "need": MAIN_STATES - states,
        })
    if proper < MIN_INFORMATIVE_STATES:
        missing.append({
            "requirement": (f"{MIN_INFORMATIVE_STATES} informative states "
                            f"(0 < |safe set| < {CANDIDATES})"),
            "have": proper,
            "need": MIN_INFORMATIVE_STATES - proper,
        })
    if branches != expected_branches:
        missing.append({
            "requirement": "every state validated on all 18 candidates",
            "have": branches,
            "need": expected_branches - branches,
        })
    if not repeats:
        missing.append({
            "requirement": ("repeat-branch agreement (the same branch run twice "
                            "must land on the same verdict)"),
            "have": 0,
            "need": states,
        })
    if int(summary.get("distinct_seed_ancestors") or 0) < 10:
        missing.append({
            "requirement": "at least 10 distinct training ancestors",
            "have": int(summary.get("distinct_seed_ancestors") or 0),
            "need": 10 - int(summary.get("distinct_seed_ancestors") or 0),
        })
    if summary.get("student_contrast_states"):
        have = int(summary["student_contrast_states"])
        if have < STUDENT_CONTRAST_STATES:
            missing.append({
                "requirement": (f"{STUDENT_CONTRAST_STATES} failure states with a "
                                f"frozen-student continuation contrast"),
                "have": have,
                "need": STUDENT_CONTRAST_STATES - have,
            })
    else:
        missing.append({
            "requirement": (f"{STUDENT_CONTRAST_STATES} failure states with a "
                            f"frozen-student continuation contrast"),
            "have": 0,
            "need": STUDENT_CONTRAST_STATES,
        })
    return {
        "gate": "G420-1",
        "passed": False,
        "pilot": True,
        "reason": ("this run validates a pilot slice; G420-1 requires the "
                   "pre-registered 200-state full-candidate pass with repeat "
                   "agreement"),
        "states": states,
        "informative_states": proper,
        "unknown_branches": unknown,
        "missing": missing,
    }


def merge_reports(reports: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Merge shard reports of one pass into a single report.

    Refuses to merge different horizons, different candidate counts, different
    teacher profiles or two shards that claim the same state index: a merged
    report that mixes experiments would be worse than no report.
    """

    if not reports:
        raise CounterfactualError("no reports to merge")
    first = reports[0]
    horizon = int(first.get("horizon_frames") or 0)
    states: list[dict[str, Any]] = []
    seen: dict[int, int] = {}
    for shard_index, report in enumerate(reports):
        if int(report.get("horizon_frames") or 0) != horizon:
            raise CounterfactualError(
                f"shard {shard_index} has horizon {report.get('horizon_frames')}, "
                f"shard 0 has {horizon}")
        teacher = (report.get("teacher") or {}).get("profile")
        if teacher != (first.get("teacher") or {}).get("profile"):
            raise CounterfactualError(
                f"shard {shard_index} used teacher profile {teacher!r}, shard 0 used "
                f"{(first.get('teacher') or {}).get('profile')!r}")
        for state in report.get("states") or []:
            index = int(state.get("index"))
            if index in seen:
                raise CounterfactualError(
                    f"state index {index} appears in shard {seen[index]} and in "
                    f"shard {shard_index}; the shards overlap")
            seen[index] = shard_index
            states.append(dict(state))
    states.sort(key=lambda state: int(state.get("index")))
    indices = [int(state["index"]) for state in states]
    if indices != list(range(len(indices))):
        raise CounterfactualError(
            f"the merged state indices are not contiguous 0..{len(indices) - 1}: "
            f"{indices[:5]}..; a shard is missing")

    # Every shard of one pass must have frozen the same state list; a shard that
    # quietly used different states would make the merge a different experiment.
    frozen = first.get("frozen_states") or []
    if frozen:
        signature = json.dumps(frozen, sort_keys=True)
        for shard_index, report in enumerate(reports[1:], 1):
            other = report.get("frozen_states") or []
            if other and json.dumps(other, sort_keys=True) != signature:
                raise CounterfactualError(
                    f"shard {shard_index} froze a different state list than shard 0; "
                    f"the two horizons would not be measuring the same states")

    def _sum(path: Sequence[str]) -> Any:
        total = 0
        for report in reports:
            node: Any = report
            for key in path:
                node = (node or {}).get(key) if isinstance(node, Mapping) else None
            if isinstance(node, (int, float)) and not isinstance(node, bool):
                total += node
        return total

    # Sum every numeric cost field the shards carry, so a new counter cannot be
    # silently dropped by the merge (which is what happened before this loop).
    cost_keys: set[str] = set()
    for report in reports:
        for key, value in (report.get("cost") or {}).items():
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                cost_keys.add(key)
    cost = {key: _sum(("cost", key)) for key in sorted(cost_keys)}

    merged = {
        "schema": SCHEMA,
        "status": "pass" if all(report.get("status") == "pass" for report in reports)
        else "failed",
        "exit_code": max(int(report.get("exit_code") or 0) for report in reports),
        "mode": "execute",
        "horizon_frames": horizon,
        "candidates": int(first.get("candidates") or CANDIDATES),
        "states": states,
        "state_source": first.get("state_source") or {},
        "selection": first.get("selection") or {},
        "teacher": first.get("teacher") or {},
        "engine": first.get("engine") or {},
        "provenance": first.get("provenance") or {},
        "shards": [
            {"argv": report.get("argv"), "state_range": report.get("state_range"),
             "status": report.get("status"), "exit_code": report.get("exit_code"),
             "wall_s": (report.get("cost") or {}).get("wall_s"),
             "shard_tag": report.get("shard_tag"),
             "module_sha256": (report.get("provenance") or {}).get("module_sha256"),
             "teacher_queries": (report.get("cost") or {}).get("teacher_queries"),
             "engine_frames": (report.get("cost") or {}).get("engine_frames"),
             "reset_retries": sum(int(branch.get("reset_retries") or 0)
                                  for state in report.get("states") or []
                                  for branch in state.get("branches") or []),
             "prefix_retries": sum(int(branch.get("prefix_retries") or 0)
                                   for state in report.get("states") or []
                                   for branch in state.get("branches") or [])}
            for report in reports
        ],
        "cost": cost,
        "merged_from": [str(report.get("shard_tag")) for report in reports],
        "frozen_states": frozen,
        "notes": list(NOTES),
    }
    queries = merged["cost"].get("teacher_queries") or 0
    teacher_s = merged["cost"].get("teacher_s") or 0.0
    branches = merged["cost"].get("branches") or 0
    merged["cost"]["ms_per_query"] = (
        round(1000.0 * teacher_s / queries, 3) if queries and teacher_s else None)
    merged["cost"]["ms_per_branch"] = (
        round(1000.0 * merged["cost"].get("wall_s", 0.0) / branches, 2)
        if branches and merged["cost"].get("wall_s") else None)
    prefix_frames = merged["cost"].get("prefix_frames") or 0
    merged["cost"]["prefix_fps"] = (
        round(prefix_frames / merged["cost"]["prefix_s"], 1)
        if merged["cost"].get("prefix_s") and prefix_frames else None)
    branch_frames = merged["cost"].get("branch_frames") or 0
    merged["cost"]["branch_fps"] = (
        round(branch_frames / merged["cost"]["wall_s"], 1)
        if merged["cost"].get("wall_s") and branch_frames else None)
    merged["cost"]["internal_frames_matches_queries_x64"] = (
        merged["cost"].get("teacher_internal_frames")
        == queries * TEACHER_INTERNAL_FRAMES_PER_QUERY)
    # The pre-run estimate, recomputed from the merged state list, so the report
    # carries prediction and measurement in the same place.
    predicted = estimate_cost([StateRef.from_json(state) for state in states],
                              horizon=horizon)
    merged["cost"]["predicted"] = predicted
    merged["cost"]["vs_prediction"] = {
        "predicted_wall_s": predicted["estimated_wall_s"],
        "measured_wall_s": merged["cost"].get("wall_s"),
        "ratio": (round(merged["cost"]["wall_s"] / predicted["estimated_wall_s"], 3)
                  if predicted["estimated_wall_s"] and merged["cost"].get("wall_s")
                  else None),
        "predicted_queries": predicted["teacher_queries"],
        "measured_queries": queries,
        "predicted_internal_frames": predicted["teacher_internal_frames"],
        "measured_internal_frames": merged["cost"].get("teacher_internal_frames"),
        "predicted_outer_branch_frames": predicted["outer_branch_frames"],
        "measured_branch_frames": merged["cost"].get("branch_frames"),
    }
    merged["summary"] = summarise(merged)
    return merged


# ---------------------------------------------------------------------------
# 4b. the student-continuation contrast: states, arms and verdicts (pure)
# ---------------------------------------------------------------------------
def _contrast_state(*, seed: int, ancestor: str, frame: int, expected_hash: str,
                    prefix_frames: int, catalog_frames: int, death_frame: int,
                    offset: int, from_frozen: bool, shard_key: str) -> StateRef:
    reason = (f"{offset} frames ({offset / FRAMES_PER_SECOND:.2f} s) before the "
              f"frozen student's first death at frame {death_frame} on this "
              f"trajectory; the prefix is the student's own recorded masks")
    if from_frozen:
        reason += "; this frame is one of the 20 states the T03 pilot froze"
    return StateRef(
        index=-1, seed=int(seed), ancestor=str(ancestor), kind=KIND_STUDENT,
        decision_frame=int(frame), stratum=STRATUM_DEATH, reason=reason,
        is_pre_death=True, expected_hash=str(expected_hash),
        prefix_frames=int(prefix_frames), catalog_frames=int(catalog_frames),
        shard_key=str(shard_key), death_frame=int(death_frame),
        offset_to_death=int(offset))


def contrast_states(config: Mapping[str, Any], *, frozen_states: Sequence[StateRef] = (),
                    frozen_file: str | Path | None = None,
                    trace_root: str | Path | None = None,
                    corpus_root: str | Path | None = None,
                    seeds: Sequence[int] | None = None,
                    offsets: Sequence[int] | None = None,
                    min_gap: int | None = None
                    ) -> tuple[list[StateRef], dict[str, Any]]:
    """The failure-related state list for the student-continuation contrast.

    The rule is the pilot's own, applied on a **fixed offset grid** instead of at
    three offsets: for every frozen-student trajectory, place one state ``offset``
    frames before the recorded first death, floored to the recorded four-frame
    block, and keep one state per ``min_gap`` frames inside one ancestor.  Any
    state of the T03 pilot's frozen list that the grid does not reproduce is added
    unchanged, so the nine pilot states are always part of the pass.

    Only trajectories the frozen student itself recorded are used: the prefix has
    to be a per-frame (2-frame decision) trace, because the continuation's action
    history is rebuilt from those masks.
    """

    if not isinstance(config, Mapping):
        raise CounterfactualError(
            f"config must be a mapping, got {type(config).__name__}")
    seed_values = tuple(int(seed) for seed in
                        (seeds or config.get("seeds") or (10, 11, 12)))
    try:
        C.assert_seeds_allowed(seed_values, "train")
    except C.ContractError as exc:
        raise CounterfactualError(f"seed partition: {exc}") from exc
    offset_values = tuple(int(value) for value in
                          (offsets or config.get("contrast_death_offsets")
                           or CONTRAST_DEATH_OFFSETS))
    if not offset_values:
        raise CounterfactualError("the contrast offset grid is empty")
    if list(offset_values) != sorted(set(offset_values)):
        raise CounterfactualError(
            f"the offset grid must be strictly increasing, got {offset_values}")
    low, high = (int(value) for value in
                 (config.get("death_window_frames") or DEATH_WINDOW_FRAMES))
    for offset in offset_values:
        if not low <= offset <= high:
            raise CounterfactualError(
                f"offset {offset} is outside the recorded death window {low}..{high}: "
                f"WP420-02 only defines states 0.5-5 s before the first death")
    gap = int(DEDUP_MIN_GAP_FRAMES if min_gap is None
              else min_gap)
    if gap <= 0:
        raise CounterfactualError(f"dedup_min_gap_frames must be positive, got {gap}")
    if trace_root is None:
        trace_root = config.get("student_trace_dir")
    if not trace_root or not str(trace_root).strip():
        raise CounterfactualError(
            "config.student_trace_dir is required: the contrast states are the "
            "frozen student's own pre-death frames")
    traces = load_student_traces(trace_root)
    frozen = list(frozen_states or ())
    if not frozen and frozen_file is not None:
        frozen = load_states_file(frozen_file)
    frozen_keys = {(state.seed, state.decision_frame): state for state in frozen}

    candidates: list[StateRef] = []
    ancestors: list[dict[str, Any]] = []
    missing: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    produced: set[tuple[int, int]] = set()
    for seed in seed_values:
        trace = traces.get(seed)
        if trace is None:
            missing.append({
                "seed": seed,
                "reason": (f"no student trace for seed {seed} under {trace_root}; run "
                           f"`--probe-student` under xvfb-run first"),
            })
            continue
        prefix = trace_prefix(trace)
        death = trace.get("first_death_frame")
        if death is None:
            raise CounterfactualError(
                f"student trace seed {seed} recorded no first death; there is no "
                f"'before the first death' for it")
        shard_key = f"d1-s0d1-n3300-seed{seed}-shard"
        ancestors.append({**prefix.identity(),
                          "first_death_frame": int(death),
                          "checkpoint_sha256": trace.get("checkpoint_sha256")})
        if corpus_root is not None:
            shard_dir = Path(str(corpus_root)) / shard_key
            if (shard_dir / "labels.jsonl").is_file():
                meta, _rows = read_shard(shard_dir)
                corpus_hash = str(meta.get("hash_pre") or "").strip().lower()
                if corpus_hash and corpus_hash != prefix.reset_hash:
                    raise CounterfactualError(
                        f"seed {seed}: the student trace starts at "
                        f"{prefix.reset_hash} but the corpus starts at {corpus_hash}; "
                        f"the two trajectories do not share a RESET state")
        for offset in offset_values:
            frame = _floor_to_block(int(death) - int(offset))
            if frame <= 0 or frame > prefix.frames:
                skipped.append({
                    "seed": seed, "offset": int(offset), "frame": frame,
                    "reason": "the floored frame is outside the recorded trace",
                })
                continue
            expected = prefix.hash_at(frame)
            if expected is None:  # pragma: no cover - every trace frame is hashed
                skipped.append({"seed": seed, "offset": int(offset), "frame": frame,
                                "reason": "the trace records no HASH at that frame"})
                continue
            produced.add((seed, frame))
            candidates.append(_contrast_state(
                seed=seed, ancestor=prefix.label, frame=frame,
                expected_hash=expected, prefix_frames=frame,
                catalog_frames=prefix.frames, death_frame=int(death),
                offset=int(offset), from_frozen=(seed, frame) in frozen_keys,
                shard_key=shard_key))
    for state in frozen:
        if (state.seed, state.decision_frame) in produced:
            continue
        if state.kind != KIND_STUDENT:
            skipped.append({
                "seed": state.seed, "frame": state.decision_frame,
                "reason": ("the contrast pass only replays recorded student traces; "
                           "this frozen state sits on the teacher corpus, whose "
                           "four-frame masks cannot rebuild a two-frame action "
                           "history"),
            })
            continue
        if state.seed not in seed_values:
            skipped.append({"seed": state.seed, "frame": state.decision_frame,
                            "reason": "seed outside this pass's grid"})
            continue
        trace = traces.get(state.seed)
        if trace is None:
            continue
        prefix = trace_prefix(trace)
        expected = prefix.hash_at(state.decision_frame)
        if expected is None or expected != state.expected_hash:
            raise CounterfactualError(
                f"the frozen state seed {state.seed} frame {state.decision_frame} "
                f"does not match the recorded trace; the two disagree about the "
                f"state HASH")
        produced.add((state.seed, state.decision_frame))
        candidates.append(dataclasses.replace(
            state, index=-1,
            reason=state.reason + "; kept verbatim from the pilot's frozen list"))

    candidates.sort(key=lambda state: (state.seed, state.decision_frame))
    numbered = [dataclasses.replace(state, index=index)
                for index, state in enumerate(candidates)]
    kept, dedup = dedup_states(numbered, min_gap=gap)
    renumbered = [dataclasses.replace(state, index=index)
                  for index, state in enumerate(kept)]
    by_seed: dict[str, int] = {}
    for state in renumbered:
        by_seed[str(state.seed)] = by_seed.get(str(state.seed), 0) + 1
    selection = {
        "rule": ("one state per offset of the fixed grid before each frozen "
                 "student's recorded first death, floored to the four-frame block, "
                 "deduplicated per ancestor"),
        "seeds": list(seed_values),
        "offsets": list(offset_values),
        "death_window_frames": [low, high],
        "dedup_min_gap_frames": gap,
        "dedup": dedup,
        "selected": len(renumbered),
        "per_seed": by_seed,
        "per_ancestor": _ancestor_counts(renumbered),
        "distinct_seed_ancestors": len({state.seed for state in renumbered}),
        "distinct_trajectories": len({state.ancestor for state in renumbered}),
        "from_frozen_list": sum(1 for state in renumbered
                                if (state.seed, state.decision_frame) in frozen_keys),
        "frozen_list_size": len(frozen),
        "frozen_states_file": str(frozen_file) if frozen_file else None,
        "ancestors": ancestors,
        "skipped": skipped[:100],
        "missing": missing,
        "target_states": CONTRAST_TARGET_STATES,
        "plan_target_states": STUDENT_CONTRAST_STATES,
        "limitation": (
            f"{len(renumbered)} of WP420-02 §5's {STUDENT_CONTRAST_STATES} "
            f"failure-related states carry a frozen-student continuation contrast "
            f"this round; the 200-state gate and the 100 informative states are "
            f"not addressed by this pass"),
    }
    return renumbered, selection


def corpus_teacher_action(rows: Sequence[Mapping[str, Any]], frame: int, *,
                          block_frames: int = CORPUS_FRAMES_PER_DECISION
                          ) -> dict[str, Any]:
    """The teacher's recorded chosen first action for the block covering ``frame``.

    The teacher corpus is a different trajectory from the same ``RESET``, so for a
    state on the student's own trajectory this is *the teacher's action at that
    episode time*, not a teacher query at that exact state.  This pass issues zero
    teacher queries, so that is the closest recorded teacher label there is - and
    the report labels it as such instead of implying more.
    """

    block = int(frame) // int(block_frames)
    if not 0 <= block < len(rows):
        raise CounterfactualError(
            f"frame {frame} falls in corpus block {block}, outside the "
            f"{len(rows)} recorded blocks")
    row = rows[block]
    if int(row.get("frame", block * block_frames)) != block * block_frames:
        raise CounterfactualError(
            f"corpus row {block} records frame {row.get('frame')}, not "
            f"{block * block_frames}")
    plan = row.get("chosen_plan") or {}
    chosen = plan.get("first_action")
    if chosen is None:
        raise CounterfactualError(
            f"corpus row {block} records no chosen_plan.first_action")
    mask = row.get("verified_mask") or []
    scores = row.get("scores")
    ranked: list[int] = []
    scores_available = False
    if isinstance(scores, Sequence) and not isinstance(scores, (str, bytes)) \
            and len(scores) == CANDIDATES:
        scores_available = True
        order = sorted(range(CANDIDATES),
                       key=lambda index: (-float(scores[index]), index))
        ranked = [int(index) for index in order if int(index) != int(chosen)]
    return {
        "cand": int(chosen),
        "block": int(block),
        "decision": row.get("decision"),
        "decision_frame": row.get("decision_frame"),
        "verified_mask": [int(bool(value)) for value in mask],
        "verified_candidates": verified_alternatives(mask),
        "ranked_alternatives": ranked,
        "rank2_cand": (ranked[0] if ranked else None),
        "rank2_score": (float(scores[ranked[0]]) if ranked and scores_available
                        else None),
        "chosen_score": (float(scores[int(chosen)]) if scores_available else None),
        "scores_sha256": hashlib.sha256(
            json.dumps(row.get("scores"), sort_keys=True).encode("utf-8")).hexdigest(),
        "source": ("labels.jsonl chosen_plan.first_action of the same decision "
                   "block; the teacher corpus is a different trajectory from the "
                   "same RESET, so this is the teacher's action at that episode "
                   "time, not a query at this state"),
    }


def verified_alternatives(verified_mask: Any, *,
                          exclude: Iterable[int] = ()) -> list[int]:
    """Candidates a ``verified_mask`` marks verified, minus the excluded ones."""

    if verified_mask is None:
        return []
    flags = list(verified_mask)
    skip = {int(value) for value in exclude}
    out: list[int] = []
    for index, flag in enumerate(flags):
        if not flag:
            continue
        if not 0 <= index < CANDIDATES:
            raise CounterfactualError(
                f"verified_mask index {index} outside 0..{CANDIDATES - 1}")
        if index in skip:
            continue
        out.append(int(index))
    return out


def plan_arms(*, teacher_cand: int | None, student_cand: int | None,
              verified_candidates: Sequence[int] = (),
              engine_verified: Sequence[int] = (),
              ranked_alternatives: Sequence[int] = (),
              verified_note: str = "", engine_note: str = "") -> dict[str, Any]:
    """Which first actions one state is tested on, in fixed order.

    Slot 1 is the teacher's recorded action, slot 2 the frozen student's own
    argmax, slot 3 the **verified** alternative and, when the first three collapse
    onto fewer than three distinct candidates, slot 4 is a second verified action.
    A duplicate is recorded and *not* run twice (under one continuation two equal
    first actions are the same rollout, so a second run would be a fake repeat),
    and a missing source is recorded as ``n/a`` - never filled in with an
    unverified action.

    If the verified sources still leave fewer than three distinct first actions,
    the corpus' second-ranked candidate is run as an explicitly **unverified**
    filler arm (:data:`ARM_RANKED`): the fourth arm WP420-02 §5 asks for, whose
    candidate selection is geometry-derived but whose verdict is engine truth.
    Every plan row carries ``source_verified`` so a reader can tell them apart.
    """

    arms: list[dict[str, Any]] = []
    duplicates: list[dict[str, Any]] = []
    used: list[int] = []

    def _run(name: str, cand: int, source: str, reason: str) -> dict[str, Any]:
        row = {"arm": name, "cand": int(cand), "status": ARM_STATUS_RUN,
               "source": source, "reason": reason, "slot": len(arms) + 1,
               "source_verified": source in VERIFIED_SOURCES}
        arms.append(row)
        used.append(int(cand))
        return row

    def _na(name: str, reason: str, *, source: str | None = None) -> dict[str, Any]:
        row = {"arm": name, "cand": None, "status": ARM_STATUS_NA,
               "source": source, "reason": reason, "slot": len(arms) + 1,
               "source_verified": False}
        arms.append(row)
        return row

    def _take(pool: Sequence[int], name: str, source: str, reason: str) -> bool:
        for cand in sorted({int(value) for value in pool}):
            if cand in used:
                continue
            if not 0 <= cand < CANDIDATES:
                raise CounterfactualError(
                    f"a {source} candidate {cand} is outside 0..{CANDIDATES - 1}")
            _run(name, cand, source, reason)
            return True
        return False

    if teacher_cand is None:
        _na(ARM_TEACHER, "the corpus records no chosen first action for this block",
            source="corpus")
    else:
        _run(ARM_TEACHER, int(teacher_cand), "corpus",
             "the teacher's recorded chosen first action for this decision slot")
    if student_cand is None:
        _na(ARM_STUDENT, "the frozen student returned no decision at this state",
            source="student")
    elif int(student_cand) in used:
        arms.append({
            "arm": ARM_STUDENT, "cand": int(student_cand),
            "status": ARM_STATUS_DUPLICATE, "source": "student",
            "slot": len(arms) + 1,
            "reason": (f"the frozen student's argmax is candidate {int(student_cand)}, "
                       f"the same first action the teacher arm already applies; under "
                       f"one continuation that is one rollout, so it is not run twice"),
        })
        duplicates.append({"arm": ARM_STUDENT, "cand": int(student_cand),
                           "reason": "duplicate of the teacher arm's candidate"})
    else:
        _run(ARM_STUDENT, int(student_cand), "student",
             ("the frozen student's argmax at this state, from one forward over the "
              "reconstructed obs-v3 stack and action history"))

    verified_pool = [int(value) for value in verified_candidates]
    engine_pool = [int(value) for value in engine_verified]
    taken_verified = _take(
        verified_pool, ARM_VERIFIED, "verified_mask",
        ("a candidate the corpus' verified_mask marks verified and that is neither "
         "the teacher's nor the student's action"))
    if not taken_verified:
        row = _na(ARM_VERIFIED, (verified_note or
                                 "the corpus verified_mask holds no third verified "
                                 "candidate"),
                  source="verified_mask")
        if engine_pool:
            row["substituted_by"] = ARM_ENGINE
        _take(engine_pool, ARM_ENGINE, "t03_engine_alive",
              ("a candidate the T03 teacher-continuation pass ran from this exact "
               "state and the engine reported alive at the same horizon"))

    runnable = [row for row in arms if row["status"] == ARM_STATUS_RUN]
    if len(runnable) < CONTRAST_ARMS_REQUIRED:
        for pool, name, source, reason in (
            (verified_pool, ARM_VERIFIED, "verified_mask",
             "fourth arm: a second candidate the corpus verified_mask marks verified"),
            (engine_pool, ARM_ENGINE, "t03_engine_alive",
             "fourth arm: a second candidate the T03 pass verified alive"),
        ):
            if _take(pool, name, source, reason):
                break
    runnable = [row for row in arms if row["status"] == ARM_STATUS_RUN]
    filler_rank = 2
    for cand in ranked_alternatives or ():
        if len(runnable) >= CONTRAST_ARMS_REQUIRED or len(runnable) >= CONTRAST_ARMS_MAX:
            break
        if int(cand) in used:
            filler_rank += 1
            continue
        row = _run(ARM_RANKED, int(cand), "corpus_ranked",
                   ("filler arm (rank {}): the corpus' next-ranked candidate for this "
                    "decision slot. NOT a verified action - it is a geometry-derived "
                    "choice of what to test; the verdict below is engine truth")
                   .format(filler_rank))
        row["rank"] = filler_rank
        filler_rank += 1
        runnable = [item for item in arms if item["status"] == ARM_STATUS_RUN]
    runnable = [row for row in arms if row["status"] == ARM_STATUS_RUN]
    if len(runnable) < CONTRAST_ARMS_REQUIRED and not any(
            row["arm"] in (ARM_VERIFIED, ARM_ENGINE)
            and row["status"] == ARM_STATUS_NA for row in arms):
        _na(ARM_ENGINE, (engine_note or
                         "no engine-verified alternative exists for this state"),
            source="fourth_arm")
    runnable = [row for row in arms if row["status"] == ARM_STATUS_RUN]
    missing: list[dict[str, Any]] = []
    if len(runnable) < CONTRAST_ARMS_REQUIRED:
        missing.append({
            "requirement": f"{CONTRAST_ARMS_REQUIRED} distinct first actions",
            "have": len(runnable),
            "reason": ("no verified alternative exists for this state and the "
                       "unverified ranked filler is either absent or already used; "
                       "WP420-02 §5's third arm is recorded as n/a rather than filled "
                       "with an invented action"),
        })
    if not any(row.get("source_verified") for row in runnable):
        missing.append({
            "requirement": "one arm whose first action came from a verified source",
            "have": 0,
            "reason": ("the corpus verified_mask verifies only the teacher's chosen "
                       "action and the T03 reference did not cover this state, so "
                       "every arm here is a recorded or geometry-ranked action"),
        })
    if len(runnable) < CONTRAST_ARMS_MAX:
        missing.append({
            "requirement": f"{CONTRAST_ARMS_MAX} arms (a duplicate fills the fourth)",
            "have": len(runnable),
            "reason": "no fourth candidate of verified provenance for this state",
        })
    return {
        "arms": arms,
        "runnable": runnable,
        "n_runnable": len(runnable),
        "duplicates": duplicates,
        "pools": {
            "verified_mask": sorted({int(value) for value in verified_pool}),
            "t03_engine_alive": sorted({int(value) for value in engine_pool}),
            "corpus_ranked": [int(value) for value in (ranked_alternatives or ())],
        },
        "required_arms": CONTRAST_ARMS_REQUIRED,
        "max_arms": CONTRAST_ARMS_MAX,
        "missing": missing,
    }


def contrast_arm_outcomes(state_payload: Mapping[str, Any]) -> dict[int, str]:
    """``{cand: outcome}`` for the arms of one state that actually ran."""

    outcomes: dict[int, str] = {}
    for arm in state_payload.get("arms") or []:
        if arm.get("status") != ARM_STATUS_RUN:
            continue
        cand = arm.get("cand")
        outcome = arm.get("outcome")
        if cand is None or outcome is None:
            continue
        outcomes[int(cand)] = str(outcome)
    return outcomes


def validate_contrast_plan(config: Mapping[str, Any], *, horizon: int | None = None
                           ) -> dict[str, Any]:
    """Check the contrast configuration against the pre-registered shape."""

    if not isinstance(config, Mapping):
        raise CounterfactualError(
            f"config must be a mapping, got {type(config).__name__}")
    resolved = int(horizon if horizon is not None
                   else config.get("horizon_frames", HORIZON_FRAMES))
    if resolved != HORIZON_FRAMES:
        raise CounterfactualError(
            f"the student-continuation contrast is pre-registered at "
            f"H={HORIZON_FRAMES} frames; {resolved} would be a different experiment "
            f"(the {SHORT_HORIZON_FRAMES}-frame tier belongs to the "
            f"teacher-continuation pilot)")
    seeds = tuple(int(seed) for seed in (config.get("seeds") or (10, 11, 12)))
    try:
        C.assert_seeds_allowed(seeds, "train")
    except C.ContractError as exc:
        raise CounterfactualError(f"seed partition: {exc}") from exc
    offsets = tuple(int(value) for value in
                    (config.get("contrast_death_offsets") or CONTRAST_DEATH_OFFSETS))
    low, high = (int(value) for value in
                 (config.get("death_window_frames") or DEATH_WINDOW_FRAMES))
    for offset in offsets:
        if not low <= offset <= high:
            raise CounterfactualError(
                f"offset {offset} is outside the recorded death window {low}..{high}")
    target = int(config.get("contrast_states") or CONTRAST_TARGET_STATES)
    if target < CONTRAST_TARGET_STATES:
        raise CounterfactualError(
            f"config.contrast_states {target} is below this round's floor of "
            f"{CONTRAST_TARGET_STATES} failure-related states")
    return {
        "schema": CONTRAST_PLAN_SCHEMA,
        "rollout_policy": ROLLOUT_STUDENT,
        "horizon_frames": resolved,
        "commit_frames": COMMIT_FRAMES,
        "student_decisions_per_arm": max(0, resolved // COMMIT_FRAMES - 1),
        "arms_per_state": [CONTRAST_ARMS_REQUIRED, CONTRAST_ARMS_MAX],
        "seeds": list(seeds),
        "death_window_frames": [low, high],
        "offsets": list(offsets),
        "target_states": target,
        "plan_target_states": STUDENT_CONTRAST_STATES,
        "candidates": CANDIDATES,
        "student": {
            "policy": "frozen v4.1.0 20k student",
            "actuation": "argmax over the 18 move logits; bomb pinned to 0",
            "device": STUDENT_DEVICE,
            "bomb": STUDENT_BOMB,
        },
        "implemented_by": IMPLEMENTED_BY,
        "implemented": True,
    }


def estimate_contrast_cost(states: Sequence[StateRef], *, arms_per_state: int,
                           horizon: int,
                           cost_model: Mapping[str, float] | None = None
                           ) -> dict[str, Any]:
    """Pre-run estimate for an env-role contrast pass (the report carries the real one)."""

    model = dict(cost_model or CONTRAST_COST_MODEL)
    start_s = float(model["engine_start_s"])
    reset_s = float(model["reset_s"])
    frame_s = float(model["env_us_per_frame"]) / 1e6
    forward_s = float(model["student_us_per_forward"]) / 1e6
    per_state: list[dict[str, Any]] = []
    total = 0.0
    frames = 0
    forwards = 0
    for state in states:
        per_arm = (start_s + reset_s
                   + (state.prefix_frames + int(horizon)) * frame_s
                   + max(0, int(horizon) // COMMIT_FRAMES) * forward_s)
        per_state.append({
            "index": state.index,
            "seed": state.seed,
            "decision_frame": state.decision_frame,
            "prefix_frames": state.prefix_frames,
            "arms": int(arms_per_state),
            "arm_s": round(per_arm, 3),
            "state_s": round(per_arm * int(arms_per_state), 3),
        })
        total += per_arm * int(arms_per_state)
        frames += (state.prefix_frames + int(horizon)) * int(arms_per_state)
        forwards += max(0, int(horizon) // COMMIT_FRAMES) * int(arms_per_state)
    return {
        "model": model,
        "horizon_frames": int(horizon),
        "arms_per_state": int(arms_per_state),
        "states": len(states),
        "arms": len(states) * int(arms_per_state),
        "student_forwards": forwards,
        "engine_frames": frames,
        "teacher_queries": 0,
        "estimated_wall_s": round(total, 1),
        "estimated_wall_min": round(total / 60.0, 2),
        "per_state": per_state,
        "shard_advice": (
            "keep a command under the 10-minute cap: with these numbers one state "
            "costs its three arms, so 2-3 states per command"),
    }


def load_teacher_reference(path: str | Path, *, root: str | Path | None = None
                           ) -> dict[str, Any]:
    """Read the T03 teacher-continuation verdicts already on disk.

    Two things the contrast pass needs come from here and nowhere else: the
    same-state reference for the 2x2 table (the teacher continuation survived all
    18 candidates on these states) and the engine-verified alternative arm for
    states the pilot already ran.  It is a *read*; no teacher is queried.
    """

    resolved = Path(str(path))
    if not resolved.is_absolute() and root:
        resolved = Path(str(root)) / resolved
    if not resolved.is_file():
        raise CounterfactualError(
            f"the teacher reference {resolved} does not exist; the 2x2 contrast "
            f"needs the teacher-continuation verdicts already on disk")
    try:
        payload = json.loads(resolved.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise CounterfactualError(f"{resolved} is not valid JSON: {exc}") from exc
    tiers = payload.get("tiers")
    if not isinstance(tiers, Mapping) or not tiers:
        raise CounterfactualError(
            f"{resolved} carries no tiers; it is not the T03 pilot report")
    by_tier: dict[str, dict[str, Any]] = {}
    for name, tier in tiers.items():
        report = (tier or {}).get("report") or {}
        rows = report.get("states")
        if not isinstance(rows, list) or not rows:
            raise CounterfactualError(
                f"{resolved}: tier {name!r} carries no per-state verdicts")
        table: dict[str, Any] = {}
        for row in rows:
            per_cand = {int(branch["cand"]): str(branch.get("outcome"))
                        for branch in row.get("branches") or []}
            table[f"{int(row['seed'])}:{int(row['decision_frame'])}"] = {
                "tier": name,
                "horizon_frames": int(report.get("horizon_frames") or 0),
                "index": row.get("index"),
                "outcomes": per_cand,
                "safe_set": sorted(int(value) for value in row.get("safe_set") or []),
                "safe_size": int(row.get("safe_size") or 0),
                "engine_death": sum(1 for value in per_cand.values()
                                    if value == "engine_death"),
                "engine_alive": sum(1 for value in per_cand.values()
                                    if value == "engine_alive"),
                "unknown": sum(1 for value in per_cand.values()
                               if value == "unknown"),
                "engine_live_candidates": sorted(
                    cand for cand, value in per_cand.items()
                    if value in ("engine_alive", "executed")),
            }
        by_tier[name] = table
    return {
        "path": str(resolved),
        "sha256": _sha256_file(resolved),
        "schema": payload.get("schema"),
        "tiers": by_tier,
        "horizons": {name: int((tiers[name] or {}).get("report", {}).get(
            "horizon_frames") or 0) for name in tiers},
        "source_note": ("read-only reuse of the T03 teacher-continuation verdicts; "
                        "this pass issues zero teacher queries"),
    }


def teacher_reference_for(reference: Mapping[str, Any], *, seed: int, frame: int,
                          horizon: int = HORIZON_FRAMES) -> dict[str, Any] | None:
    """The same-state teacher-continuation reference at one horizon (or ``None``)."""

    key = f"{int(seed)}:{int(frame)}"
    for name, table in (reference.get("tiers") or {}).items():
        row = (table or {}).get(key)
        if row is None:
            continue
        if int(row.get("horizon_frames") or 0) == int(horizon):
            return dict(row)
    return None


def engine_verified_candidates(reference: Mapping[str, Any] | None, *,
                               seed: int, frame: int,
                               horizon: int = HORIZON_FRAMES) -> list[int]:
    """Candidates the engine reported alive from this state under the teacher."""

    if not reference:
        return []
    row = teacher_reference_for(reference, seed=seed, frame=frame, horizon=horizon)
    if row is None:
        return []
    return list(row.get("engine_live_candidates") or [])


def summarise_contrast(report: Mapping[str, Any]) -> dict[str, Any]:
    """Reduce a contrast report to the numbers this round is judged on.

    The round tests 2-4 first actions per state, not the 18 candidates, so
    ``proper`` is redefined - explicitly, here - as *among the tested arms at
    least one died and at least one survived*.  That is the quantity the
    teacher-continuation pilot scored as ``0``; the 18-candidate definition is
    reported separately and is never mixed with it.
    """

    states = list(report.get("states") or [])
    counts = {name: 0 for name in C.BRANCH_OUTCOMES}
    sizes: list[int] = []
    per_state: list[dict[str, Any]] = []
    empty = 0
    all_alive = 0
    both = 0
    both_verified_only = 0
    all_dead = 0
    all_unknown = 0
    arms_run = 0
    arms_na = 0
    arms_verified_source = 0
    three_arm_states = 0
    three_arm_both = 0
    unknown_reasons: dict[str, int] = {}
    arm_type_outcomes: dict[str, dict[str, int]] = {name: {} for name in ARM_ORDER}
    contrast = {
        "teacher_all_alive": {"student_death": 0, "student_all_alive": 0},
        "teacher_has_death": {"student_death": 0, "student_all_alive": 0},
        "states_with_reference": 0,
        "states_without_reference": 0,
        "states_without_reference_detail": [],
    }
    for state in states:
        outcomes = contrast_arm_outcomes(state)
        names_by_cand: dict[int, list[str]] = {}
        verified_by_cand: dict[int, bool] = {}
        for arm in state.get("arms") or []:
            if arm.get("cand") is None or arm.get("outcome") is None:
                continue
            cand = int(arm["cand"])
            names = [str(name) for name in
                     (arm.get("armed_as") or [arm.get("arm")])]
            names_by_cand[cand] = names
            verified_by_cand[cand] = any(name in (ARM_VERIFIED, ARM_ENGINE)
                                         for name in names)
            for name in names:
                bucket = arm_type_outcomes.setdefault(name, {})
                bucket[str(arm["outcome"])] = bucket.get(str(arm["outcome"]), 0) + 1
        for outcome in outcomes.values():
            if outcome in counts:
                counts[outcome] += 1
        arms_run += len(outcomes)
        arms_verified_source += sum(1 for flag in verified_by_cand.values() if flag)
        for arm in state.get("arms") or []:
            if arm.get("outcome") == "unknown":
                key = str(arm.get("error") or "unrecorded").split(":")[0][:80]
                unknown_reasons[key] = unknown_reasons.get(key, 0) + 1
        arms_na += sum(1 for row in (state.get("arm_plan") or {}).get("arms") or []
                       if row.get("status") == ARM_STATUS_NA)
        verified_only = {cand: value for cand, value in outcomes.items()
                         if not all(name == ARM_RANKED
                                    for name in names_by_cand.get(cand, []))}
        safe = sorted(C.safe_action_set(outcomes))
        size = len(safe)
        n_tested = len(outcomes)
        deaths = sorted(cand for cand, value in outcomes.items()
                        if value == "engine_death")
        alive = sorted(cand for cand, value in outcomes.items()
                       if value in ("engine_alive", "executed"))
        unknown = sorted(cand for cand, value in outcomes.items()
                         if value == "unknown")
        state_both = bool(deaths) and bool(alive)
        state_both_verified = (any(verified_only.get(cand) == "engine_death"
                                   for cand in verified_only)
                               and any(verified_only.get(cand) in ("engine_alive",
                                                                  "executed")
                                       for cand in verified_only))
        state_empty = n_tested > 0 and size == 0
        state_all_alive = n_tested > 0 and size == n_tested
        state_all_dead = (n_tested > 0 and size == 0 and len(deaths) == n_tested)
        state_all_unknown = n_tested > 0 and len(unknown) == n_tested
        if state_empty:
            empty += 1
        if state_all_alive:
            all_alive += 1
        if state_both:
            both += 1
        if state_both_verified:
            both_verified_only += 1
        if state_all_dead:
            all_dead += 1
        if state_all_unknown:
            all_unknown += 1
        if n_tested >= CONTRAST_ARMS_REQUIRED:
            three_arm_states += 1
            if state_both:
                three_arm_both += 1
        sizes.append(size)
        reference = state.get("teacher_round")
        if reference is None:
            contrast["states_without_reference"] += 1
            if len(contrast["states_without_reference_detail"]) < 50:
                contrast["states_without_reference_detail"].append(
                    {"index": state.get("index"), "seed": state.get("seed"),
                     "decision_frame": state.get("decision_frame"),
                     "reason": state.get("teacher_round_missing_reason")})
        else:
            contrast["states_with_reference"] += 1
            teacher_all_alive = (int(reference.get("engine_death") or 0) == 0
                                 and int(reference.get("safe_size") or 0) > 0)
            row = "teacher_all_alive" if teacher_all_alive else "teacher_has_death"
            column = "student_death" if deaths else "student_all_alive"
            contrast[row][column] += 1
        per_state.append({
            "index": state.get("index"),
            "seed": state.get("seed"),
            "ancestor": state.get("ancestor"),
            "decision_frame": state.get("decision_frame"),
            "offset_to_death": state.get("offset_to_death"),
            "death_frame": state.get("death_frame"),
            "arms_run": n_tested,
            "arms_na": sum(1 for row in (state.get("arm_plan") or {}).get("arms") or []
                           if row.get("status") == ARM_STATUS_NA),
            "outcomes": {str(cand): value for cand, value in sorted(outcomes.items())},
            "death_candidates": deaths,
            "alive_candidates": alive,
            "unknown_candidates": unknown,
            "first_death_frames": {str(arm.get("cand")): arm.get("first_death_frame")
                                   for arm in state.get("arms") or []
                                   if arm.get("first_death_frame") is not None},
            "lives_end": {str(arm.get("cand")): arm.get("lives_end")
                          for arm in state.get("arms") or []
                          if arm.get("status") == ARM_STATUS_RUN},
            "safe_set": safe,
            "safe_size": size,
            "both_death_and_survival": state_both,
            "both_death_and_survival_without_unverified_filler": state_both_verified,
            # The gate's definition only means anything when every candidate was
            # tested; a 3-arm state is never counted as an 18-candidate proper set.
            "proper_18": (n_tested == CANDIDATES and 0 < size < CANDIDATES),
            "empty": state_empty,
            "all_alive": state_all_alive,
            "all_dead": state_all_dead,
            "all_unknown": state_all_unknown,
            "complete": bool(state.get("complete")),
            "teacher_round": reference,
            "arm_plan": state.get("arm_plan"),
            "student_cand": state.get("student_cand"),
            "teacher_cand": state.get("teacher_cand"),
            "wall_s": state.get("wall_s"),
        })
    contrast["definition"] = (
        "rows = whether the teacher continuation survived all 18 candidates at the "
        "same state and horizon (T03 evidence), columns = whether this round's "
        "student continuation produced a death")
    summary = {
        "schema": CONTRAST_SUMMARY_SCHEMA,
        "rollout_policy": report.get("rollout_policy", ROLLOUT_STUDENT),
        "horizon_frames": report.get("horizon_frames"),
        "states": len(states),
        "arms": arms_run,
        "arms_run": arms_run,
        "arms_na": arms_na,
        "arms_from_a_verified_source": arms_verified_source,
        "outcomes": counts,
        "outcomes_by_arm_type": arm_type_outcomes,
        "engine_death_arms": counts["engine_death"],
        "engine_alive_arms": counts["engine_alive"],
        "unknown_arms": counts["unknown"],
        "safe_set_size_histogram": _size_histogram(sizes, n=CONTRAST_ARMS_MAX),
        "safe_set_sizes": sizes,
        "empty_safe_sets": empty,
        "all_arms_alive": all_alive,
        "all_arms_dead": all_dead,
        "all_arms_unknown": all_unknown,
        "both_death_and_survival": both,
        "proper_this_round": both,
        "proper_this_round_definition": (
            "0 < |safe set| < arms tested, i.e. among this round's 2-4 first actions "
            "at least one died and at least one survived; this is the quantity the "
            "teacher-continuation round measured as 0 of 20"),
        "proper_without_unverified_filler": both_verified_only,
        "proper_without_unverified_filler_definition": (
            "the same count after dropping every arm whose only name is the "
            "unverified teacher-rank2 filler, so a reader can see whether the "
            "discrimination depends on it"),
        "proper_18_candidate": sum(1 for state in per_state
                                   if state.get("proper_18")),
        "proper_18_candidate_definition": (
            "only a state whose every 18 candidates were validated can satisfy the "
            "gate's 0 < |S| < 18 definition; this pass tests 3 first actions, so this "
            "counter is 0 by construction and is never added to the gate's number"),
        "states_with_three_arms": three_arm_states,
        "proper_states_with_three_arms": three_arm_both,
        "unknown_reasons": unknown_reasons,
        "per_state": per_state,
        "teacher_round_contrast": contrast,
        "distinct_seed_ancestors": len({state.get("seed") for state in states}),
        "distinct_trajectories": len({state.get("ancestor") for state in states}),
        "repeat_agreement": report.get("repeat_agreement") or {},
        "arm_coverage": _arm_coverage(per_state),
        "policies": {
            "rollout": "frozen student (20k) in role=env",
            "teacher_queries": 0,
            "note": ("the teacher's recorded action is read from the corpus label, "
                     "never queried, so the teacher arm is a label and the "
                     "continuation is the student's"),
        },
        "boundaries": [
            (f"this round tests {CONTRAST_ARMS_REQUIRED}-{CONTRAST_ARMS_MAX} first "
             f"actions per state, not the 18 candidates: |S| is over the tested arms"),
            ("the third arm's pre-registered source (the corpus verified_mask) has "
             "no alternative candidate: every recorded row verifies exactly the "
             "teacher's chosen action, so that arm is n/a unless an engine-verified "
             "alternative from the T03 pass exists"),
            ("unknown is never a death and never a survival; it is left out of the "
             "safe set and counted in unknown_arms with its reason"),
        ],
    }
    summary["g420_1"] = g420_1_contrast_verdict(summary)
    return summary


def _arm_coverage(per_state: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    counts = {name: 0 for name in ARM_ORDER}
    counts.update({"slots_4_and_up": 0, "n/a": 0, "duplicate": 0,
                   "verified_source": 0})
    for state in per_state:
        plan = state.get("arm_plan") or {}
        for row in plan.get("arms") or []:
            status = row.get("status")
            name = row.get("arm")
            if status == ARM_STATUS_RUN:
                counts[name] = counts.get(name, 0) + 1
                if row.get("source_verified"):
                    counts["verified_source"] += 1
                if int(row.get("slot") or 0) >= CONTRAST_ARMS_MAX:
                    counts["slots_4_and_up"] += 1
            elif status == ARM_STATUS_NA:
                counts["n/a"] += 1
            elif status == ARM_STATUS_DUPLICATE:
                counts["duplicate"] += 1
    return counts


def g420_1_contrast_verdict(summary: Mapping[str, Any]) -> dict[str, Any]:
    """G420-1's status for *this* leg, computed from the data, never asserted."""

    states = int(summary.get("states") or 0)
    proper = int(summary.get("proper_this_round") or 0)
    ancestors = int(summary.get("distinct_seed_ancestors") or 0)
    repeats = summary.get("repeat_agreement") or {}
    missing: list[dict[str, Any]] = []
    if states < STUDENT_CONTRAST_STATES:
        missing.append({
            "requirement": (f"{STUDENT_CONTRAST_STATES} failure-related states with a "
                            f"frozen-student continuation contrast"),
            "have": states,
            "need": STUDENT_CONTRAST_STATES - states,
        })
    if states < MAIN_STATES:
        missing.append({
            "requirement": f"{MAIN_STATES} states with every candidate validated",
            "have": states,
            "need": MAIN_STATES - states,
        })
    if proper < MIN_INFORMATIVE_STATES:
        missing.append({
            "requirement": (f"{MIN_INFORMATIVE_STATES} informative states; this "
                            f"round's informative definition is 'a death and a "
                            f"survival among the tested arms'"),
            "have": proper,
            "need": MIN_INFORMATIVE_STATES - proper,
        })
    if ancestors < 10:
        missing.append({
            "requirement": "at least 10 distinct training ancestors",
            "have": ancestors,
            "need": 10 - ancestors,
        })
    pairs = int(repeats.get("pairs") or 0)
    if pairs <= 0:
        missing.append({
            "requirement": "repeat-branch agreement on a repeatable slice",
            "have": 0,
            "need": 1,
        })
    return {
        "gate": "G420-1",
        "passed": False,
        "pilot": True,
        "reason": (
            "this is the frozen-student continuation contrast (WP420-02 §5's second "
            "leg) on a 20+ state slice, not the 200-state full-candidate pass; the "
            "gate is unchanged by it"),
        "states": states,
        "states_target": MAIN_STATES,
        "student_contrast_states": states,
        "student_contrast_target": STUDENT_CONTRAST_STATES,
        "informative_states": proper,
        "informative_definition": summary.get("proper_this_round_definition"),
        "informative_target": MIN_INFORMATIVE_STATES,
        "distinct_seed_ancestors": ancestors,
        "repeat_pairs": pairs,
        "arm_coverage": summary.get("arm_coverage") or {},
        "missing": missing,
    }


def merge_contrast_reports(reports: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Merge shard reports of one contrast pass (same horizon, disjoint states)."""

    if not reports:
        raise CounterfactualError("no reports to merge")
    first = reports[0]
    horizon = int(first.get("horizon_frames") or 0)
    states: list[dict[str, Any]] = []
    seen: dict[int, int] = {}
    for shard_index, report in enumerate(reports):
        if report.get("schema") != CONTRAST_SCHEMA:
            raise CounterfactualError(
                f"shard {shard_index}: schema {report.get('schema')!r} is not "
                f"{CONTRAST_SCHEMA!r}")
        if int(report.get("horizon_frames") or 0) != horizon:
            raise CounterfactualError(
                f"shard {shard_index} has horizon {report.get('horizon_frames')}, "
                f"shard 0 has {horizon}")
        for state in report.get("states") or []:
            index = int(state.get("index"))
            if index in seen:
                raise CounterfactualError(
                    f"state index {index} appears in shard {seen[index]} and in "
                    f"shard {shard_index}; the shards overlap")
            seen[index] = shard_index
            states.append(dict(state))
    states.sort(key=lambda state: int(state.get("index")))
    indices = [int(state["index"]) for state in states]
    if indices != list(range(len(indices))):
        raise CounterfactualError(
            f"the merged state indices are not contiguous 0..{len(indices) - 1}: a "
            f"shard is missing")
    cost_keys: set[str] = set()
    for report in reports:
        for key, value in (report.get("cost") or {}).items():
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                cost_keys.add(key)
    cost: dict[str, Any] = {}
    for key in sorted(cost_keys):
        cost[key] = round(sum(float((report.get("cost") or {}).get(key) or 0.0)
                              for report in reports), 3)
    # Derived rates are not additive: recompute them from the summed counters, so a
    # merged report never prints e.g. four per-shard fps added together.
    cost["arms"] = sum(int(state.get("arms_run") or 0) for state in states)
    cost["states"] = len(states)
    cost["repeat_arms"] = sum(int((report.get("cost") or {}).get("repeat_arms") or 0)
                              for report in reports)
    cost["ms_per_arm"] = (round(1000.0 * cost["wall_s"] / cost["arms"], 2)
                          if cost["arms"] and cost.get("wall_s") else None)
    cost["env_fps"] = (round(cost["engine_frames"] / cost["wall_s"], 2)
                       if cost.get("wall_s") and cost.get("engine_frames") else None)
    cost["ms_per_frame"] = (round(1000.0 * cost["wall_s"] / cost["engine_frames"], 3)
                            if cost.get("engine_frames") and cost.get("wall_s")
                            else None)
    cost["ms_per_student_forward"] = (
        round(1000.0 * cost["student_s"] / cost["student_forwards"], 3)
        if cost.get("student_forwards") and cost.get("student_s") else None)
    cost["teacher_queries"] = 0
    repeat_rows: list[dict[str, Any]] = []
    for report in reports:
        repeat_rows.extend((report.get("repeat_agreement") or {}).get("rows") or [])
    repeats = {
        "pairs": sum(1 for row in repeat_rows if row.get("agree") is not None),
        "agreed": sum(1 for row in repeat_rows if row.get("agree")),
        "rows": repeat_rows,
        "note": ("the same (state, arm) run twice in the same process; the per-frame "
                 "HASH trace digest and the verdict must match"),
    }
    merged = {
        "schema": CONTRAST_SCHEMA,
        "status": "pass" if all(report.get("status") == "pass" for report in reports)
        else "failed",
        "exit_code": max(int(report.get("exit_code") or 0) for report in reports),
        "mode": "execute",
        "rollout_policy": ROLLOUT_STUDENT,
        "horizon_frames": horizon,
        "states": states,
        "selection": first.get("selection") or {},
        "plan": first.get("plan") or {},
        "engine": first.get("engine") or {},
        "student": first.get("student") or {},
        "teacher_reference": first.get("teacher_reference") or {},
        "verified_mask_census": first.get("verified_mask_census") or {},
        "provenance": first.get("provenance") or {},
        "cost": cost,
        "shards": [
            {"argv": report.get("argv"), "state_range": report.get("state_range"),
             "status": report.get("status"), "exit_code": report.get("exit_code"),
             "states": len(report.get("states") or []),
             "wall_s": (report.get("cost") or {}).get("wall_s"),
             "shard_tag": report.get("shard_tag"),
             "module_sha256": (report.get("provenance") or {}).get("module_sha256")}
            for report in reports
        ],
        "merged_from": [str(report.get("shard_tag")) for report in reports],
        "notes": list(CONTRAST_NOTES),
        "student_rollout": True,
    }
    if repeats.get("pairs"):
        merged["repeat_agreement"] = repeats
    merged["summary"] = summarise_contrast(merged)
    return merged


# ---------------------------------------------------------------------------
# 5. real engine: reply parsing
# ---------------------------------------------------------------------------
def _field(reply: str, name: str) -> str | None:
    """Fast ``name=value`` lookup in one engine reply line."""

    needle = name + "="
    at = reply.find(needle)
    if at < 0:
        return None
    start = at + len(needle)
    end = reply.find(" ", start)
    return reply[start:] if end < 0 else reply[start:end]


def _int_field(reply: str, name: str, default: int | None = None) -> int:
    raw = _field(reply, name)
    if raw is None:
        if default is None:
            raise CounterfactualError(f"engine reply has no {name}=: {reply[:160]!r}")
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise CounterfactualError(
            f"engine reply field {name}={raw!r} is not an int: {reply[:160]!r}") from exc


def _hash_field(reply: str) -> str:
    raw = (_field(reply, "hash") or "").strip().lower()
    if not _is_hash(raw):
        raise CounterfactualError(f"engine reply has no 16-hex hash=: {reply[:160]!r}")
    return raw


# ---------------------------------------------------------------------------
# 6. real engine: the student trace probe (env role, pixels)
# ---------------------------------------------------------------------------
def _load_evaluator():
    """Import ``tools/rl/v410_student_eval.py`` read-only (no edits, no copies)."""

    import importlib.util

    path = Path(__file__).resolve().parents[2] / "tools" / "rl" / "v410_student_eval.py"
    if not path.is_file():
        raise CounterfactualError(f"missing evaluator module: {path}")
    spec = importlib.util.spec_from_file_location("v420_t03_v410_student_eval", path)
    if spec is None or spec.loader is None:  # pragma: no cover - defensive
        raise CounterfactualError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def probe_student_traces(config: Mapping[str, Any], *, seeds: Sequence[int],
                         out_dir: str | Path, log: Any = print
                         ) -> dict[str, Any]:
    """Record the frozen student's first death on each corpus seed (env role).

    The pre-death stratum needs the *student's own* trajectory: the teacher
    corpus is a different trajectory from the same ``RESET``, so "0.5-5 s before
    the student's first death" cannot be read off the teacher's rows.  This
    probe therefore runs the frozen 20k checkpoint closed-loop in ``role="env"``
    (pixels are required to build ``obs-v3``), records one ``STEP`` per frame
    with its mask and the engine's own HASH, and stops at the first death.

    Two things make the result reusable:

    * the per-frame mask/HASH record is a replayable prefix, so the shadow branch
      run can rebuild exactly this state and check it;
    * the checkpoint is loaded through the frozen v4.1.0 loader (digest-checked),
      so this is the real 20k model and not a re-implementation.

    It is **not** an evaluation: seeds 10/11/12 are D410-S1 corpus seeds and the
    checkpoint trained on that corpus family, so the number recorded here is a
    diagnostic localisation, never a generalisation score.
    """

    if not os.environ.get("DISPLAY"):
        raise CounterfactualError(
            "the student probe runs the engine in role=\"env\" and needs a display: "
            "run it under `xvfb-run -a -s \"-screen 0 1024x768x24\"`")
    seed_values = tuple(int(seed) for seed in seeds)
    try:
        C.assert_seeds_allowed(seed_values, "train")
    except C.ContractError as exc:
        raise CounterfactualError(f"seed partition: {exc}") from exc

    evaluator = _load_evaluator()
    obs_spec_v3 = evaluator.obs_spec_v3
    checkpoint_path = Path(str(config.get("student_checkpoint") or ""))
    if not checkpoint_path.is_absolute():
        root = config.get("root420") or "."
        checkpoint_path = Path(str(root)) / checkpoint_path
    expected_sha = str(config.get("student_checkpoint_sha256") or "").strip().lower()
    if not checkpoint_path.is_file():
        raise CounterfactualError(f"student checkpoint does not exist: {checkpoint_path}")
    info, model = evaluator.load_v410_checkpoint(checkpoint_path, device="cpu")
    if expected_sha and info.sha256 != expected_sha:
        raise CounterfactualError(
            f"student checkpoint sha256 {info.sha256} != the configured {expected_sha}")
    policy = evaluator.ProbePolicy(model, device="cpu")
    engine_path = str(config.get("engine420") or "")
    if not engine_path:
        raise CounterfactualError("config.engine420 is required")
    from touhou_rl.v400.teacher.engine import check_engine_binary

    gate = check_engine_binary(engine_path,
                              expected=config.get("engine_sha256") or None)
    source_env_root = Path(str(config.get("source_env_root") or ""))
    if not source_env_root.is_dir():
        raise CounterfactualError(
            f"config.source_env_root does not exist: {source_env_root}")
    data_root = Path(str(out_dir)).parent / "data"
    max_frames = int((config.get("student_probe") or {}).get("max_frames") or 6000)
    stage = int(config.get("stage", 0))
    difficulty = int(config.get("difficulty", 1))

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    results: dict[str, Any] = {}
    for seed in seed_values:
        shard_key = f"d1-s0d1-n3300-seed{seed}-shard"
        source_env = source_env_root / shard_key / "env"
        if not source_env.is_dir():
            raise CounterfactualError(f"missing engine data directory: {source_env}")
        data_dir = data_root / f"student-s{seed}-{os.getpid()}"
        if data_dir.exists():
            shutil.rmtree(data_dir)
        data_dir.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(source_env, data_dir, symlinks=True)
        log(f"[probe] seed {seed}: data copy {source_env} -> {data_dir}")
        record = _run_student_episode(
            evaluator=evaluator, obs_spec_v3=obs_spec_v3, policy=policy,
            engine_path=engine_path, data_dir=data_dir, seed=seed,
            stage=stage, difficulty=difficulty, max_frames=max_frames,
            config=config, checkpoint=info, gate=gate)
        target = out_dir / f"seed{seed}.json"
        target.write_text(json.dumps(record, ensure_ascii=False, indent=1) + "\n",
                          encoding="utf-8")
        log(f"[probe] seed {seed}: first_death_frame={record['first_death_frame']} "
            f"frames={record['frames_recorded']} wall={record['wall_s']}s -> {target}")
        results[str(seed)] = {
            "first_death_frame": record["first_death_frame"],
            "frames_recorded": record["frames_recorded"],
            "stop_reason": record["stop_reason"],
            "wall_s": record["wall_s"],
            "trace": str(target),
        }
    return {
        "schema": SCHEMA + "/probe",
        "checkpoint": info.as_json(),
        "engine": dict(gate),
        "seeds": list(seed_values),
        "stage": stage,
        "difficulty": difficulty,
        "max_frames": max_frames,
        "results": results,
        "not_an_evaluation": True,
        "note": (
            "the 20k student trained on the D410-S1 corpus family these seeds "
            "belong to, so this localises its failure; it is not a score"),
    }


def _run_student_episode(*, evaluator: Any, obs_spec_v3: Any, policy: Any,
                         engine_path: str, data_dir: Path, seed: int, stage: int,
                         difficulty: int, max_frames: int,
                         config: Mapping[str, Any], checkpoint: Any,
                         gate: Mapping[str, Any]) -> dict[str, Any]:
    """One closed-loop ``role="env"`` episode of the frozen student."""

    started = time.perf_counter()
    frames: list[dict[str, Any]] = []
    shm_name = f"v420t03probe{seed}{os.getpid()}"
    client = None
    shm = None
    stop_reason = "error"
    error: str | None = None
    reset_hash: str | None = None
    reset_reply: dict[str, Any] = {}
    end_state: dict[str, Any] | None = None
    try:
        client = evaluator.EnvHarnessClient(engine_path, str(data_dir),
                                           shm_name=shm_name, timeout=240.0)
        client.start()
        client.attach_shm()
        client.readback(True)
        shm = evaluator.SharedBlock(shm_name)
        reply = client.reset(stage=stage, difficulty=difficulty, team=0, seed=seed)
        if reply.get("ready") != "1":
            raise CounterfactualError(f"RESET did not reach a playable state: {reply}")
        reset_reply = dict(reply)
        reset_hash = str(reply.get("hash", "")).strip().lower()
        if not _is_hash(reset_hash):
            raise CounterfactualError(f"RESET reply carries no 16-hex hash: {reply}")
        if not (shm.header()["flags"] & evaluator.FLAG_PIXELS_VALID):
            warm = client.step(0, 1)
            advanced = int(warm.get("advanced", 0))
            frames.append({"frame": len(frames) + advanced, "mask": 0,
                           "hash": str(warm.get("hash", "")).strip().lower(),
                           "warmup": True, "action": 0,
                           "deaths": None, "lives": None, "bombs": None,
                           "score": None, "stage": stage})
        buffer = obs_spec_v3.ObservationBufferV3()
        history = evaluator.ActionHistoryBuffer()
        play, hud = obs_spec_v3.encode_planes_v3(shm.pixels())
        buffer.push(play, hud)
        state = evaluator.state_from_reply(client.request("STATE"))
        previous = evaluator._readings(state)
        total = len(frames)
        first_death: int | None = None
        while total < max_frames:
            cand, _bomb = policy.act_with_bomb(
                obs_spec_v3.normalize_play(buffer.stack()),
                obs_spec_v3.normalize_hud(buffer.hud()),
                obs_spec_v3.normalize_action_history(history.rows()).reshape(
                    obs_spec_v3.ACTION_HISTORY_SHAPE))
            mask = int(evaluator.gym_actions.cand_to_mask(int(cand), 0))
            terminal = False
            for _unit in range(obs_spec_v3.DECISION_FRAMES):
                step = client.step(mask, 1)
                advanced = int(step.get("advanced", 0))
                if advanced != 1:
                    raise CounterfactualError(
                        f"seed {seed}: STEP advanced {advanced} frames, not 1: {step}")
                total += advanced
                state = evaluator.state_from_reply(client.request("STATE"))
                readings = evaluator._readings(state)
                frames.append({
                    "frame": len(frames) + advanced,
                    "mask": mask,
                    "hash": str(step.get("hash", "")).strip().lower(),
                    "deaths": readings["deaths"],
                    "lives": readings["lives"],
                    "bombs": readings["bombs"],
                    "score": readings["score"],
                    "stage": int(state["stage"]),
                    "gameplay_frame": int(state.get("gameplay_frame") or 0),
                    "action": int(cand),
                })
                if step.get("exit") == "1":
                    stop_reason = ("game_over" if step.get("game_over") == "1"
                                   else "engine_exit")
                    terminal = True
                    break
                if int(state["stage"]) > stage:
                    stop_reason = "stage_clear"
                    terminal = True
                    break
                if readings["deaths"] > previous["deaths"]:
                    first_death = len(frames)
                    stop_reason = "first_death"
                    terminal = True
                    break
                previous = readings
                play, hud = obs_spec_v3.encode_planes_v3(shm.pixels())
                buffer.push(play, hud)
            history.push(int(cand))
            if terminal:
                break
        else:
            stop_reason = "frame_cap"
        try:
            end_state = evaluator.state_from_reply(client.request("STATE"))
        except BaseException:  # noqa: BLE001 - the last real reading is enough
            end_state = state
    except BaseException as exc:  # noqa: BLE001 - a failed probe is a recorded probe
        error = f"{type(exc).__name__}: {exc}"
        stop_reason = "error" if frames else "reset_failed"
    finally:
        if shm is not None:
            try:
                shm.close()
            except BaseException:  # noqa: BLE001
                pass
        if client is not None:
            try:
                client.close()
            except BaseException:  # noqa: BLE001
                pass
        for leftover in Path("/dev/shm").glob(f"{shm_name}*"):
            try:
                leftover.unlink()
            except OSError:
                pass
    for row in frames:
        if not _is_hash(str(row.get("hash"))):
            raise CounterfactualError(
                f"seed {seed} frame {row['frame']}: the STEP reply carried no 16-hex "
                f"hash ({row.get('hash')!r}); the trace would not be replayable")
    record = {
        "schema": TRACE_SCHEMA,
        "kind": KIND_STUDENT,
        "seed": int(seed),
        "role": "env",
        "display": os.environ.get("DISPLAY"),
        "engine": str(engine_path),
        "engine_sha256": str(gate.get("sha256") or ""),
        "checkpoint": checkpoint.path,
        "checkpoint_sha256": checkpoint.sha256,
        "parameters": int(checkpoint.parameters),
        "arm": checkpoint.arm,
        "stage": int(stage),
        "difficulty": int(difficulty),
        "team": 0,
        "decision_frames": int(obs_spec_v3.DECISION_FRAMES),
        "obs_window": "consecutive",
        "action_rule": ("argmax over the 18 move logits, bomb never actuated; one "
                        "STEP per frame so every frame keeps its own HASH"),
        "policy_input": ("play 4x112x96 + hud 1x56x160 + act_hist 8x18 of the "
                         "policy's own previous decisions"),
        "data_dir": str(data_dir),
        "reset_reply": {key: reset_reply.get(key) for key in
                        ("reset", "ready", "stage", "difficulty", "team", "seed",
                         "setup_frames", "hash")},
        "reset_hash": reset_hash,
        "first_death_frame": first_death,
        "frames_recorded": len(frames),
        "stop_reason": stop_reason,
        "error": error,
        "wall_s": round(time.perf_counter() - started, 3),
        "end_state": ({key: end_state.get(key) for key in
                       ("frame", "stage", "gameplay_frame", "score", "deaths",
                        "lives_remaining", "bombs_remaining")}
                      if end_state else None),
        "frames": frames,
        "not_an_evaluation": True,
        "seed_role": "train",
        "why": ("localises the frozen 20k student's first death on a D410-S1 corpus "
                "seed so WP420-02's pre-death stratum has real states; the "
                "checkpoint trained on this corpus family, so this is a diagnostic, "
                "not a generalisation measurement"),
    }
    if error is not None:
        raise CounterfactualError(f"seed {seed} student probe failed: {error}")
    return record


# ---------------------------------------------------------------------------
# 7. real engine: the branch session (shadow role)
# ---------------------------------------------------------------------------
class _Session:
    """One shadow engine process, reused across the branches of one seed."""

    def __init__(self, *, engine_path: str, data_dir: Path, source_env_dir: Path,
                 stage: int, difficulty: int, teacher_config: Any, log: Any) -> None:
        self.engine_path = engine_path
        self.data_dir = data_dir
        self.source_env_dir = source_env_dir
        self.stage = int(stage)
        self.difficulty = int(difficulty)
        self.teacher_config = teacher_config
        self.log = log
        self.engine: Any = None
        self.consistency: Any = None
        self.probes: dict[str, Any] = {}
        self.stats = {
            "resets": 0, "engine_frames": 0, "queries": 0, "prefix_frames": 0,
            "reset_s": 0.0, "prefix_s": 0.0, "teacher_s": 0.0, "candidate_s": 0.0,
            "branches": 0,
        }

    def snapshot(self) -> dict[str, Any]:
        return dict(self.stats)

    # -- lifecycle ---------------------------------------------------------
    def start(self) -> None:
        from touhou_rl.v400.teacher.engine import TeacherEngine
        from touhou_rl.v400.teacher.verify import Consistency

        self.data_dir.parent.mkdir(parents=True, exist_ok=True)
        if self.data_dir.exists():
            shutil.rmtree(self.data_dir)
        if not self.source_env_dir.is_dir():
            raise CounterfactualError(
                f"missing engine data directory: {self.source_env_dir}")
        shutil.copytree(self.source_env_dir, self.data_dir, symlinks=True)
        engine = TeacherEngine(self.engine_path, str(self.data_dir), role="shadow",
                               timeout=240.0)
        engine.start()
        engine.hello()
        self.engine = engine
        self.consistency = Consistency()
        self.probes = {}

    def close(self) -> None:
        if self.engine is not None:
            try:
                self.engine.close()
            except BaseException:  # noqa: BLE001 - a dead pipe is not a result
                pass
            self.engine = None

    def restart(self) -> None:
        self.close()
        self.start()

    # -- primitives --------------------------------------------------------
    def reset(self, seed: int) -> tuple[int, str]:
        started = time.perf_counter()
        info = self.engine.reset(stage=self.stage, difficulty=self.difficulty,
                                 team=0, seed=int(seed))
        self.stats["reset_s"] += time.perf_counter() - started
        self.stats["resets"] += 1
        if str(info.get("ready")) != "1":
            raise CounterfactualError(f"RESET did not reach a playable state: {info}")
        frame = int(self.engine.frame())
        if frame != 0:
            raise CounterfactualError(
                f"the engine sits on frame {frame} after RESET, not 0")
        return frame, self.engine.hash()

    def probe_once(self) -> None:
        """Capability + child-hazard probe, once per process, right after RESET.

        ``record_child_tape`` calls ``probe_child_hazards`` itself, and that probe
        ``PARK``s the shadow, releasing the template ``decide`` just took — the
        recorded failure is ``ERR spawn-template expected=2``.  Probing here, once,
        is what makes the first ``decide()`` work (TEACHER_2F_COST §3.2).
        """

        if self.probes:
            return
        capabilities = self.engine.probe_capabilities()
        child_hazards = self.engine.probe_child_hazards()
        if not child_hazards.get("available"):
            raise CounterfactualError(
                f"the engine cannot serve CHILD <h> HAZARDS "
                f"({child_hazards.get('reason')!r})")
        self.probes = {"capabilities": capabilities, "child_hazards": child_hazards}

    def replay(self, prefix: Prefix, stop_frame: int) -> dict[str, Any]:
        """Replay ``stop_frame`` recorded frames and verify every recorded HASH."""

        masks = prefix.masks_to(stop_frame)
        started = time.perf_counter()
        checked = 0
        mismatches = 0
        first_mismatch: int | None = None
        chunk = 500
        for offset in range(0, len(masks), chunk):
            block = masks[offset:offset + chunk]
            replies = self.engine.ask_many([f"STEP {int(mask)} 1" for mask in block])
            for index, reply in enumerate(replies):
                frame = offset + index + 1
                advanced = _int_field(reply, "advanced", default=1)
                if advanced != 1:
                    raise CounterfactualError(
                        f"prefix replay frame {frame}: STEP advanced {advanced} "
                        f"frames of 1")
                expected = prefix.hash_at(frame)
                if expected is None:
                    continue
                checked += 1
                if _hash_field(reply) != expected:
                    mismatches += 1
                    if first_mismatch is None:
                        first_mismatch = frame
        seconds = time.perf_counter() - started
        self.stats["prefix_s"] += seconds
        self.stats["prefix_frames"] += len(masks)
        self.stats["engine_frames"] += len(masks)
        frame_now = int(self.engine.frame())
        if frame_now != len(masks):
            raise CounterfactualError(
                f"prefix replay landed on frame {frame_now}, expected {len(masks)}")
        return {
            "frames": len(masks),
            "hash_checks": checked,
            "hash_mismatches": mismatches,
            "first_mismatch_frame": first_mismatch,
            "seconds": round(seconds, 4),
            "fps": round(len(masks) / seconds, 1) if seconds > 0 else None,
            "final_frame": frame_now,
            "final_hash": self.engine.hash(),
        }

    def step_frame(self, mask: int
                   ) -> tuple[str, dict[str, Any], bool, bool]:
        """One engine frame plus its STATE reading and the reply's exit flags."""

        from touhou_rl.v400.labels.state import state_from_reply

        step, state_reply = self.engine.ask_many([f"STEP {int(mask)} 1", "STATE"])
        advanced = _int_field(step, "advanced", default=1)
        if advanced != 1:
            raise CounterfactualError(
                f"a single STEP advanced {advanced} frames: {step[:160]!r}")
        self.stats["engine_frames"] += 1
        exited = (_field(step, "exit") or "0") == "1"
        game_over = (_field(step, "game_over") or "0") == "1"
        return (_hash_field(step), _require_state(state_reply, state_from_reply),
                exited, game_over)

    def read_state(self) -> dict[str, Any]:
        """The state the branch starts from (after the prefix replay)."""

        from touhou_rl.v400.labels.state import state_from_reply

        return _require_state(self.engine.ask("STATE"), state_from_reply)

    def decide(self, *, frame: int, committed: Sequence[int],
               query_index: int) -> dict[str, Any]:
        """One fixed-profile teacher query at the current state."""

        from touhou_rl.v400.teacher.decide import decide as teacher_decide
        from touhou_rl.v400.teacher.shoot import release_due

        release = release_due(int(query_index), int(self.teacher_config.shoot_pulse_period))
        started = time.perf_counter()
        decision = teacher_decide(
            self.engine,
            self.teacher_config,
            committed=list(committed),
            frame=int(frame),
            stage=self.stage,
            difficulty=self.difficulty,
            consistency=self.consistency,
            record_source="child",
            shoot_release=release,
        )
        seconds = time.perf_counter() - started
        self.stats["teacher_s"] += seconds
        self.stats["queries"] += 1
        chosen = getattr(decision, "chosen", None)
        if chosen is None:
            raise CounterfactualError(f"the teacher returned no plan at frame {frame}")
        slots = [int(value) for value in (chosen.slots or [])]
        bomb = int(getattr(getattr(decision, "label", None), "bomb", 0) or 0)
        return {
            "actions": slots[:TEACHER_REPLAN_DECISIONS],
            "bomb": bomb,
            "release": bool(release),
            "seconds": seconds,
            "child_frames": int(getattr(getattr(decision, "child_record", None),
                                        "frames", 0) or 0),
            "verify_frames": sum(int(getattr(item, "frames_advanced", 0) or 0)
                                 for item in (getattr(decision, "verified", None) or [])),
        }


def _frame_row(frame: int, hash_hex: str, state: Mapping[str, Any]) -> list[Any]:
    return [
        int(frame),
        hash_hex,
        float(state.get("deaths") or 0.0),
        float(state.get("lives_remaining") or 0.0),
        float(state.get("bombs_remaining") or 0.0),
        int(state.get("score") or 0),
        int(state.get("stage") or 0),
        float(state.get("gameplay_frame") or 0),
    ]


def _run_one_branch(session: _Session, *, state: StateRef, prefix: Prefix,
                    cand: int, horizon: int) -> dict[str, Any]:
    """One (state, candidate) branch, from ``RESET`` to a classified verdict."""

    from touhou_rl.v400.teacher.shoot import commit_block

    started = time.perf_counter()
    mask = C.cand_to_mask(int(cand), 0)
    branch: dict[str, Any] = {
        "cand": int(cand),
        "mask": int(mask),
        "queries": 0,
        "internal_frames": 0,
        "frames_recorded": 0,
        "first_death_frame": None,
        "error": None,
        "engine_dead": None,
        "valid_terminal": False,
        "executed_frames": 0,
        "requested_frames": int(horizon),
        "trace": [],
        "trace_sha256": None,
        "wall_s": None,
        "terminal": None,
        "reset_retries": 0,
        "prefix_retries": 0,
    }
    digest = hashlib.sha256()
    frame_now = 0
    deaths_start = lives_start = bombs_start = 0.0
    stage0 = int(session.stage)

    def _record(hash_hex: str, reading: Mapping[str, Any], *, exited: bool = False,
                game_over: bool = False) -> dict[str, Any] | None:
        nonlocal frame_now
        row = _frame_row(frame_now, hash_hex, reading)
        branch["trace"].append(row)
        digest.update(json.dumps(row).encode("utf-8"))
        branch["executed_frames"] += 1
        return _terminal_of(reading, deaths_start=deaths_start, stage0=stage0,
                            hash_hex=hash_hex, frame=frame_now,
                            exited=exited, game_over=game_over)

    try:
        # A RESET that does not land on the recorded frame-0 HASH never reached the
        # recorded trajectory.  Nothing has been committed at this point, so one
        # clean retry is legitimate (and a second failure is reported, not hidden).
        reset_hash = ""
        replay: dict[str, Any] | None = None
        for attempt in (1, 2):
            session.reset(state.seed)
            session.probe_once()
            reset_hash = session.engine.hash()
            if prefix.hash_at(0) is not None and reset_hash != prefix.hash_at(0):
                branch["reset_retries"] = attempt
                continue
            replay = session.replay(prefix, state.decision_frame)
            if (replay["hash_mismatches"] and replay["first_mismatch_frame"] == 1
                    and attempt == 1):
                # The state was not advanced as recorded even though RESET landed
                # on the right HASH: still nothing committed, so retry from a
                # clean process state once.
                branch["prefix_retries"] = 1
                replay = None
                continue
            break
        if replay is None:
            raise CounterfactualError(
                f"the prefix did not replay even after a retry (reset hash "
                f"{reset_hash}, recorded {prefix.hash_at(0)})")
        branch["prefix"] = replay
        if replay["hash_mismatches"]:
            raise CounterfactualError(
                f"prefix replay diverged at frame {replay['first_mismatch_frame']} "
                f"({replay['hash_mismatches']} mismatches); no result is written for "
                f"a different trajectory")
        if replay["final_hash"] != state.expected_hash:
            raise CounterfactualError(
                f"the state's HASH is {replay['final_hash']}, the frozen state says "
                f"{state.expected_hash}")
        branch["reset_hash"] = reset_hash
        branch["state_hash"] = replay["final_hash"]
        frame_now = int(replay["final_frame"])

        # The branch starts *here*: the baseline is the state after the prefix, so
        # a death on the candidate's very first frame is still a new death.
        baseline = session.read_state()
        deaths_start = float(baseline.get("deaths") or 0.0)
        lives_start = float(baseline.get("lives_remaining") or 0.0)
        bombs_start = float(baseline.get("bombs_remaining") or 0.0)
        stage0 = int(baseline.get("stage") or session.stage)
        branch["deaths_start"] = deaths_start
        branch["lives_start"] = lives_start
        branch["bombs_start"] = bombs_start
        branch["score_start"] = int(baseline.get("score") or 0)

        # ---- the candidate's own two frames -----------------------------
        candidate_s = 0.0
        for _offset in range(COMMIT_FRAMES):
            step_started = time.perf_counter()
            hash_hex, reading, exited, game_over = session.step_frame(mask)
            candidate_s += time.perf_counter() - step_started
            frame_now += 1
            terminal = _record(hash_hex, reading, exited=exited, game_over=game_over)
            if terminal is not None:
                branch.update(terminal)
                break
        session.stats["candidate_s"] += candidate_s

        # ---- fixed teacher continuation --------------------------------
        committed = [int(cand)]
        while (branch["executed_frames"] < horizon and branch["error"] is None
               and not branch["valid_terminal"]):
            query_index = frame_now // COMMIT_FRAMES
            answer = session.decide(frame=frame_now, committed=committed,
                                    query_index=query_index)
            branch["queries"] += 1
            branch["internal_frames"] += (int(answer["child_frames"])
                                          + int(answer["verify_frames"]))
            actions = list(answer["actions"])
            if not actions:
                raise CounterfactualError(
                    f"the teacher committed no action at frame {frame_now}")
            committed = actions + committed[len(actions):]
            block = commit_block(actions, bomb=int(answer["bomb"]),
                                 decision_frames=DECISION_FRAMES,
                                 release_shoot=bool(answer["release"]))
            for block_mask, count in block:
                for _ in range(int(count)):
                    if branch["executed_frames"] >= horizon:
                        break
                    hash_hex, reading, exited, game_over = session.step_frame(
                        int(block_mask))
                    frame_now += 1
                    terminal = _record(hash_hex, reading, exited=exited,
                                       game_over=game_over)
                    if terminal is not None:
                        branch.update(terminal)
                        break
                if branch["valid_terminal"]:
                    break
        if (branch["executed_frames"] >= horizon and branch["error"] is None
                and not branch["valid_terminal"]):
            branch["valid_terminal"] = True
            branch["engine_dead"] = False
            branch["terminal"] = "horizon"
    except BaseException as exc:  # noqa: BLE001 - a broken branch is an unknown branch
        branch["error"] = f"{type(exc).__name__}: {exc}"
        branch["engine_dead"] = None
        branch["valid_terminal"] = False
        session.restart()
    branch["frames_recorded"] = len(branch["trace"])
    branch["final_frame"] = frame_now
    branch["trace_sha256"] = digest.hexdigest()
    branch["wall_s"] = round(time.perf_counter() - started, 4)
    branch["outcome"] = C.classify_branch_outcome(
        queried=branch["queries"] > 0 or branch["executed_frames"] > 0,
        executed_frames=int(branch["executed_frames"]),
        requested_frames=int(horizon),
        engine_dead=branch["engine_dead"],
        valid_terminal=bool(branch["valid_terminal"]),
        error=branch["error"],
    )
    branch["verified"] = branch["outcome"] in ("engine_alive", "executed",
                                               "engine_death")
    if branch["trace"]:
        last = branch["trace"][-1]
        branch["final_hash"] = last[1]
        branch["deaths_end"] = last[2]
        branch["lives_end"] = last[3]
        branch["bombs_end"] = last[4]
        branch["score_end"] = last[5]
        branch["stage_end"] = last[6]
    session.stats["branches"] += 1
    return branch


def _terminal_of(reading: Mapping[str, Any], *, deaths_start: float, stage0: int,
                 hash_hex: str, frame: int, exited: bool = False,
                 game_over: bool = False) -> dict[str, Any] | None:
    """First death / game over / local stage clear, as WP420-02 pre-defines them."""

    deaths = float(reading.get("deaths") or 0.0)
    stage = int(reading.get("stage") or 0)
    if game_over:
        return {
            "valid_terminal": True,
            "engine_dead": True,
            "terminal": "game_over",
            "first_death_frame": int(frame),
            "death_hash": hash_hex,
        }
    if deaths > deaths_start:
        return {
            "valid_terminal": True,
            "engine_dead": True,
            "terminal": "first_death",
            "first_death_frame": int(frame),
            "death_hash": hash_hex,
        }
    if stage > int(stage0):
        return {
            "valid_terminal": True,
            "engine_dead": False,
            "terminal": "stage_clear",
            "first_stage_clear_frame": int(frame),
        }
    if exited:
        raise CounterfactualError(
            f"frame {frame}: the engine left the stage (exit=1) without a game-over "
            f"flag and without advancing the stage; the branch cannot be attributed "
            f"to a death or to a clear")
    return None


def _require_state(reply: str, decoder: Any) -> dict[str, Any]:
    """Decode a ``STATE`` reply, refusing one that lost the fields a branch needs."""

    try:
        state = decoder(reply)
    except ValueError as exc:
        raise CounterfactualError(f"cannot decode the STATE reply: {exc}") from exc
    for key in ("deaths", "lives_remaining", "bombs_remaining", "score", "stage"):
        if key not in state:
            raise CounterfactualError(
                f"the STATE reply has no {key!r} field: {reply[:160]!r}")
    return state


# ---------------------------------------------------------------------------
# 8. real engine: one pass
# ---------------------------------------------------------------------------
def _state_source(config: Mapping[str, Any], states: Sequence[StateRef],
                  traces: Mapping[int, Mapping[str, Any]]) -> dict[str, Any]:
    roots: dict[str, dict[str, Any]] = {}
    for state in states:
        if state.kind == KIND_TEACHER:
            shard = Path(str(config.get("shard_root"))) / f"d1-s0d1-n3300-seed{state.seed}-shard"
            key = str(shard)
            if key not in roots:
                labels = shard / "labels.jsonl"
                roots[key] = {
                    "kind": KIND_TEACHER,
                    "shard_dir": key,
                    "labels_sha256": _sha256_file(labels) if labels.is_file() else None,
                    "labels_bytes": labels.stat().st_size if labels.is_file() else None,
                }
        else:
            trace = traces.get(state.seed) or {}
            key = str((config.get("student_trace_dir") or "")) + f"/seed{state.seed}.json"
            roots[key] = {
                "kind": KIND_STUDENT,
                "trace": key,
                "checkpoint_sha256": trace.get("checkpoint_sha256"),
                "first_death_frame": trace.get("first_death_frame"),
                "frames_recorded": trace.get("frames_recorded"),
            }
    return {"by_state": roots}


def _sha256_file(path: Path) -> str | None:
    try:
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1 << 20), b""):
                digest.update(chunk)
        return digest.hexdigest()
    except OSError:
        return None


def _prefix_for(state: StateRef, *, corpus: dict[str, Prefix],
                traces: Mapping[int, Mapping[str, Any]],
                trace_prefixes: dict[int, Prefix]) -> Prefix:
    if state.kind == KIND_TEACHER:
        prefix = corpus.get(state.seed)
        if prefix is None:
            raise CounterfactualError(f"corpus prefix for seed {state.seed} is missing")
        return prefix
    prefix = trace_prefixes.get(state.seed)
    if prefix is None:
        trace = traces.get(state.seed)
        if trace is None:
            raise CounterfactualError(
                f"student trace for seed {state.seed} is missing")
        prefix = trace_prefix(trace)
        trace_prefixes[state.seed] = prefix
    return prefix


def run_pilot(config: Mapping[str, Any], *, horizon: int,
              states: Sequence[StateRef], out: str | Path | None = None,
              argv: Sequence[str] | None = None,
              state_range: tuple[int, int] | None = None,
              log: Any = print) -> dict[str, Any]:
    """Run every branch of the assigned state slice against real engines.

    The engine is shadow (no pixels, no ``xvfb``); one process per seed, reused
    across that seed's states because every branch ``RESET``s anyway.
    """

    from touhou_rl.v400.teacher.config import get_config
    from touhou_rl.v400.teacher.engine import check_engine_binary

    plan = validate_plan(config, horizon=horizon)
    horizon = int(plan["horizon_frames"])
    if not states:
        raise CounterfactualError("no states to run")
    selected = list(states)
    if state_range is not None:
        start, stop = int(state_range[0]), int(state_range[1])
        if not 0 <= start < stop <= len(selected):
            raise CounterfactualError(
                f"state range {start}:{stop} outside 0:{len(selected)}")
        selected = selected[start:stop]
    engine_path = str(config.get("engine420") or "")
    if not engine_path:
        raise CounterfactualError("config.engine420 is required")
    gate = check_engine_binary(engine_path, expected=config.get("engine_sha256") or None)
    shard_root = Path(str(config.get("shard_root") or ""))
    if not shard_root.is_dir():
        raise CounterfactualError(f"config.shard_root does not exist: {shard_root}")
    source_env_root = Path(str(config.get("source_env_root") or ""))
    if not source_env_root.is_dir():
        raise CounterfactualError(
            f"config.source_env_root does not exist: {source_env_root}")
    v420_data = Path(str(config.get("v420_data") or ""))
    if not str(v420_data).strip() or str(v420_data) == ".":
        raise CounterfactualError("config.v420_data is required")
    run_tag = (f"h{horizon}-s{selected[0].index}-{selected[-1].index}"
               if selected else f"h{horizon}")
    work_root = v420_data / "T03" / "run" / run_tag

    # Teacher profile: ``fast`` at a one-decision replan (no CLI switch exists).
    base = get_config(TEACHER_PROFILE)
    teacher_config = dataclasses.replace(
        base, replan_decisions=TEACHER_REPLAN_DECISIONS,
        shoot_pulse_period=SHOOT_PULSE_PERIOD_2F)
    if int(teacher_config.decision_frames) != DECISION_FRAMES:
        raise CounterfactualError(
            f"the teacher profile commits {teacher_config.decision_frames} frames "
            f"per decision, the contract is {DECISION_FRAMES}")
    teacher_profile = {
        "mode": teacher_config.mode,
        "profile": TEACHER_PROFILE,
        "horizon": int(teacher_config.horizon),
        "decision_frames": int(teacher_config.decision_frames),
        "replan_decisions": int(teacher_config.replan_decisions),
        "shoot_pulse_period": int(teacher_config.shoot_pulse_period),
        "shoot_pulse_frames": int(teacher_config.shoot_pulse_period)
        * int(teacher_config.decision_frames),
        "beam": int(teacher_config.beam),
        "verify_k": int(teacher_config.verify_k),
        "internal_frames_per_query": (int(teacher_config.horizon)
                                      * (1 + int(teacher_config.verify_k))),
        "commit_frames": COMMIT_FRAMES,
        "replan_note": ("assembled at library level with dataclasses.replace; no CLI "
                        "switch exposes replan_decisions (TEACHER_2F_COST §3.3)"),
    }
    if teacher_profile["internal_frames_per_query"] != TEACHER_INTERNAL_FRAMES_PER_QUERY:
        raise CounterfactualError(
            f"the teacher profile's internal frames per query is "
            f"{teacher_profile['internal_frames_per_query']}, the pinned value is "
            f"{TEACHER_INTERNAL_FRAMES_PER_QUERY}")

    traces = load_student_traces(config.get("student_trace_dir") or "")
    corpus: dict[int, Prefix] = {}
    trace_prefixes: dict[int, Prefix] = {}
    for state in selected:
        if state.kind == KIND_TEACHER and state.seed not in corpus:
            meta, rows = read_shard(
                shard_root / f"d1-s0d1-n3300-seed{state.seed}-shard")
            corpus[state.seed] = corpus_prefix(meta, rows, seed=state.seed)
        elif state.kind == KIND_STUDENT and state.seed not in trace_prefixes:
            trace = traces.get(state.seed)
            if trace is None:
                raise CounterfactualError(
                    f"the run needs the student trace for seed {state.seed} under "
                    f"{config.get('student_trace_dir')!r}")
            trace_prefixes[state.seed] = trace_prefix(trace)

    state_source = _state_source(config, selected, traces)
    started_all = time.perf_counter()
    state_payloads: list[dict[str, Any]] = []
    cost = {"teacher_queries": 0, "teacher_internal_frames": 0, "engine_frames": 0,
            "reset_s": 0.0, "prefix_s": 0.0, "teacher_s": 0.0, "candidate_s": 0.0,
            "branches": 0, "engine_starts": 0, "prefix_frames": 0,
            "branch_frames": 0, "resets": 0}
    failures: list[dict[str, Any]] = []
    by_seed: dict[int, list[StateRef]] = {}
    for state in selected:
        by_seed.setdefault(state.seed, []).append(state)

    for seed in sorted(by_seed):
        group = by_seed[seed]
        data_dir = work_root / f"data-s{seed}-{os.getpid()}"
        source_env_dir = (source_env_root
                          / f"d1-s0d1-n3300-seed{seed}-shard" / "env")
        session = _Session(
            engine_path=engine_path,
            data_dir=data_dir,
            source_env_dir=source_env_dir,
            stage=int(config.get("stage", 0)),
            difficulty=int(config.get("difficulty", 1)),
            teacher_config=teacher_config, log=log)
        log(f"[run] seed {seed}: {len(group)} states, data {data_dir}")
        try:
            session.start()
            cost["engine_starts"] += 1
        except BaseException as exc:  # noqa: BLE001
            raise CounterfactualError(
                f"cannot start the shadow engine for seed {seed}: "
                f"{type(exc).__name__}: {exc}") from exc
        try:
            for state in group:
                prefix = _prefix_for(state, corpus=corpus, traces=traces,
                                     trace_prefixes=trace_prefixes)
                log(f"[run] state {state.index} seed {state.seed} "
                    f"frame {state.decision_frame} ({state.stratum})")
                payload = _run_state(session, state=state, prefix=prefix,
                                     horizon=horizon, cost=cost,
                                     failures=failures)
                state_payloads.append(payload)
                log(f"[run] state {state.index}: "
                    f"{ {key: value for key, value in payload['outcomes'].items() if value} }")
        finally:
            session.close()
            shutil.rmtree(data_dir, ignore_errors=True)

    wall = time.perf_counter() - started_all
    state_payloads.sort(key=lambda item: int(item["index"]))
    cost["wall_s"] = round(wall, 3)
    cost["ms_per_query"] = (round(1000.0 * cost["teacher_s"] / cost["teacher_queries"], 3)
                            if cost["teacher_queries"] else None)
    cost["ms_per_branch"] = (round(1000.0 * wall / cost["branches"], 2)
                             if cost["branches"] else None)
    cost["prefix_fps"] = (round(cost["prefix_frames"] / cost["prefix_s"], 1)
                          if cost["prefix_s"] else None)
    cost["branch_fps"] = (round(cost["branch_frames"] / cost["wall_s"], 1)
                          if cost["wall_s"] else None)
    cost["internal_frames_matches_queries_x64"] = (
        cost["teacher_internal_frames"] == cost["teacher_queries"]
        * TEACHER_INTERNAL_FRAMES_PER_QUERY)
    cost["predicted"] = estimate_cost(selected, horizon=horizon)
    cost["vs_prediction"] = {
        "predicted_wall_s": cost["predicted"]["estimated_wall_s"],
        "measured_wall_s": cost["wall_s"],
        "ratio": (round(cost["wall_s"] / cost["predicted"]["estimated_wall_s"], 3)
                  if cost["predicted"]["estimated_wall_s"] else None),
        "predicted_queries": cost["predicted"]["teacher_queries"],
        "measured_queries": cost["teacher_queries"],
    }
    status = "pass" if not failures else "failed"
    report = {
        "schema": SCHEMA,
        "status": status,
        "exit_code": 0 if status == "pass" else 5,
        "mode": "execute",
        "argv": list(argv or []),
        "shard_tag": run_tag,
        "state_range": list(state_range) if state_range else [0, len(selected)],
        "horizon_frames": horizon,
        "candidates": CANDIDATES,
        "contract": C.CONTRACT_VERSION,
        "selection": dict(config.get("_selection") or {}),
        "state_source": state_source,
        "teacher": teacher_profile,
        "engine": {key: gate.get(key) for key in ("path", "sha256", "expected",
                                                  "match", "role")},
        "provenance": {
            "python": __import__("sys").version.split()[0],
            "cwd": os.getcwd(),
            "host": os.uname().nodename if hasattr(os, "uname") else None,
            "module": "touhou_rl/v420/counterfactual.py",
            "module_sha256": _sha256_file(Path(__file__).resolve()),
            "contracts_sha256": _sha256_file(
                Path(__file__).resolve().with_name("contracts.py")),
            "reslot_reuse": (
                "this module does not import touhou_rl.v420.reslot; it reads the "
                "corpus and runs the engine itself, so a change there cannot move "
                "these numbers silently"),
            "readonly_inputs": {
                "shard_root": str(shard_root),
                "source_env_root": str(source_env_root),
                "student_trace_dir": str(config.get("student_trace_dir") or ""),
            },
        },
        "states": state_payloads,
        "failures": failures,
        "cost": cost,
        "notes": list(NOTES),
        "engine_started": True,
    }
    report["summary"] = summarise(report)
    if out is not None:
        _write_json(out, report)
        report["wrote"] = str(out)
    return report


def _run_state(session: _Session, *, state: StateRef, prefix: Prefix,
               horizon: int, cost: dict[str, Any],
               failures: list[dict[str, Any]]) -> dict[str, Any]:
    started = time.perf_counter()
    before = session.snapshot()
    branches: list[dict[str, Any]] = []
    prefix_checks = 0
    prefix_mismatches = 0
    first_mismatch: int | None = None
    queries = 0
    internal = 0
    for cand in range(CANDIDATES):
        branch = _run_one_branch(session, state=state, prefix=prefix, cand=cand,
                                 horizon=horizon)
        branches.append(branch)
        queries += int(branch.get("queries") or 0)
        internal += int(branch.get("internal_frames") or 0)
        replay = branch.get("prefix") or {}
        prefix_checks += int(replay.get("hash_checks") or 0)
        if replay.get("hash_mismatches"):
            prefix_mismatches += int(replay["hash_mismatches"])
            first_mismatch = first_mismatch or replay.get("first_mismatch_frame")
    outcomes: dict[str, int] = {name: 0 for name in C.BRANCH_OUTCOMES}
    for branch in branches:
        outcomes[str(branch["outcome"])] += 1
    outcome_map = {int(branch["cand"]): str(branch["outcome"]) for branch in branches}
    safe = sorted(C.safe_action_set(outcome_map))
    wall = time.perf_counter() - started
    complete = (len(branches) == CANDIDATES
                and all(branch.get("trace") is not None for branch in branches)
                and prefix_mismatches == 0)
    if not complete:
        failures.append({
            "state": state.index, "seed": state.seed,
            "decision_frame": state.decision_frame,
            "prefix_hash_mismatches": prefix_mismatches,
            "branches": len(branches),
        })
    after = session.snapshot()
    delta = {key: after[key] - before[key] for key in before
             if isinstance(after[key], (int, float))}
    cost["teacher_queries"] += queries
    cost["teacher_internal_frames"] += internal
    cost["engine_frames"] += (sum(int(branch.get("frames_recorded") or 0)
                                 for branch in branches)
                              + state.decision_frame * len(branches))
    cost["branch_frames"] += sum(int(branch.get("frames_recorded") or 0)
                                 for branch in branches)
    cost["prefix_frames"] += state.decision_frame * len(branches)
    cost["resets"] += int(delta.get("resets") or 0)
    cost["reset_s"] += float(delta.get("reset_s") or 0.0)
    cost["prefix_s"] += float(delta.get("prefix_s") or 0.0)
    cost["teacher_s"] += float(delta.get("teacher_s") or 0.0)
    cost["candidate_s"] += float(delta.get("candidate_s") or 0.0)
    cost["branches"] += len(branches)
    payload = {
        "index": state.index,
        "seed": state.seed,
        "ancestor": state.ancestor,
        "kind": state.kind,
        "shard_key": state.shard_key,
        "decision_frame": state.decision_frame,
        "position": state.position,
        "catalog_frames": state.catalog_frames,
        "stratum": state.stratum,
        "reason": state.reason,
        "is_pre_death": state.is_pre_death,
        "death_frame": state.death_frame,
        "offset_to_death": state.offset_to_death,
        "tie_count": state.tie_count,
        "expected_hash": state.expected_hash,
        "prefix_frames": state.prefix_frames,
        "prefix_runs": prefix.runs_to(state.decision_frame),
        "prefix_masks_sha256": masks_sha256(prefix.masks_to(state.decision_frame)),
        "prefix_hash_checks": prefix_checks,
        "prefix_hash_mismatches": prefix_mismatches,
        "prefix_first_mismatch_frame": first_mismatch,
        "prefix_hashed_frames": len([frame for frame in prefix.hashes
                                     if frame <= state.decision_frame]),
        "branches": branches,
        "outcomes": outcomes,
        "safe_set": safe,
        "safe_size": len(safe),
        "proper": 0 < len(safe) < CANDIDATES,
        "all_safe": len(safe) == CANDIDATES,
        "empty": len(safe) == 0,
        "complete": complete,
        "queries": queries,
        "internal_frames": internal,
        "wall_s": round(wall, 3),
    }
    return payload


# ---------------------------------------------------------------------------
# 10. real engine: the frozen student's continuation (env role, pixels)
# ---------------------------------------------------------------------------
def load_student_policy(config: Mapping[str, Any]) -> dict[str, Any]:
    """Load the frozen 20k student through the frozen v4.1.0 loader.

    The checkpoint is digest-checked, the arm/model come from the checkpoint
    itself and the policy wrapper is the frozen evaluator's ``ProbePolicy``: this
    pass never re-implements the student's decision rule.
    """

    evaluator = _load_evaluator()
    checkpoint_path = Path(str(config.get("student_checkpoint") or ""))
    if not checkpoint_path.is_absolute():
        root = config.get("root420") or "."
        checkpoint_path = Path(str(root)) / checkpoint_path
    if not checkpoint_path.is_file():
        raise CounterfactualError(f"student checkpoint does not exist: {checkpoint_path}")
    expected_sha = str(config.get("student_checkpoint_sha256") or "").strip().lower()
    info, model = evaluator.load_v410_checkpoint(checkpoint_path, device=STUDENT_DEVICE)
    if expected_sha and info.sha256 != expected_sha:
        raise CounterfactualError(
            f"student checkpoint sha256 {info.sha256} != the configured {expected_sha}")
    policy = evaluator.ProbePolicy(model, device=STUDENT_DEVICE)
    return {
        "evaluator": evaluator,
        "obs_spec": evaluator.obs_spec_v3,
        "policy": policy,
        "checkpoint": info,
        "path": str(checkpoint_path),
    }


def recorded_decision_cand(prefix: Prefix, frame: int) -> int | None:
    """The candidate the recorded trajectory committed *at* ``frame`` (or ``None``).

    A decision that starts at ``frame`` is applied to the two frames that follow
    it, so it is ``masks[frame]`` and ``masks[frame + 1]`` (0-based: ``masks[i]``
    reaches frame ``i + 1``).  This is the decision the student arm re-derives with
    its own forward, which is why it is the right thing to compare against - the
    action that *reached* ``frame`` belongs to the previous decision.

    ``None`` is the honest answer for an unreadable decision (two different masks
    inside one two-frame decision, a mask that is not a candidate mask, a bomb
    press, or a decision the trace does not cover): the caller then simply does not
    claim that the student's argmax reproduced it.
    """

    start = int(frame)
    if start < 0 or start + DECISION_FRAMES > prefix.frames:
        return None
    first = int(prefix.masks[start])
    for offset in range(1, DECISION_FRAMES):
        if int(prefix.masks[start + offset]) != first:
            return None
    try:
        cand, bomb = C.mask_to_cand(first)
    except C.ContractError:
        return None
    if int(bomb) != STUDENT_BOMB:
        return None
    return int(cand)


class _StudentSession:
    """One ``role="env"`` engine process plus the frozen student's buffers.

    The role is not a choice: ``obs-v3`` is built from pixels, a forked child of a
    shadow process cannot produce them, and ``PARK``/``BRANCH`` are shadow-only -
    so the student continuation can only run here, one replay at a time
    (``evidence/T03/PILOT_COST.md`` §9).  One process is reused across arms when
    the engine still accepts a ``RESET``; a refused ``RESET`` restarts it, and the
    per-frame prefix HASH check is what proves the reuse did not drift.
    """

    def __init__(self, *, engine_path: str, data_dir: Path, source_env_dir: Path,
                 stage: int, difficulty: int, bundle: Mapping[str, Any],
                 gate: Mapping[str, Any], log: Any) -> None:
        self.engine_path = str(engine_path)
        self.data_dir = Path(data_dir)
        self.source_env_dir = Path(source_env_dir)
        self.stage = int(stage)
        self.difficulty = int(difficulty)
        self.bundle = bundle
        self.evaluator = bundle["evaluator"]
        self.obs_spec = bundle["obs_spec"]
        self.policy = bundle["policy"]
        self.gate = dict(gate)
        self.log = log
        self.client: Any = None
        self.shm: Any = None
        self.shm_name = ""
        self.buffer: Any = None
        self.history: Any = None
        self.stats = {
            "process_starts": 0, "resets": 0, "reset_refusals": 0,
            "engine_frames": 0, "prefix_frames": 0, "branch_frames": 0,
            "reset_s": 0.0, "prefix_s": 0.0, "branch_s": 0.0,
            "student_forwards": 0, "student_s": 0.0, "encode_s": 0.0,
            "arms": 0, "state_reads": 0, "warmups": 0,
        }

    def snapshot(self) -> dict[str, Any]:
        return dict(self.stats)

    # -- lifecycle ---------------------------------------------------------
    def start(self) -> None:
        self.data_dir.parent.mkdir(parents=True, exist_ok=True)
        if self.data_dir.exists():
            shutil.rmtree(self.data_dir)
        if not self.source_env_dir.is_dir():
            raise CounterfactualError(
                f"missing engine data directory: {self.source_env_dir}")
        shutil.copytree(self.source_env_dir, self.data_dir, symlinks=True)
        self.shm_name = (f"v420t03s{os.getpid() % 100000}"
                         f"x{self.stats['process_starts']}")
        client = self.evaluator.EnvHarnessClient(
            self.engine_path, str(self.data_dir), shm_name=self.shm_name,
            timeout=240.0)
        client.start()
        try:
            client.attach_shm()
            client.readback(True)
            shm = self.evaluator.SharedBlock(self.shm_name)
        except BaseException:
            try:
                client.close()
            except BaseException:  # noqa: BLE001 - a dead pipe is not a result
                pass
            raise
        self.client = client
        self.shm = shm
        self.buffer = self.obs_spec.ObservationBufferV3()
        self.history = self.evaluator.ActionHistoryBuffer()
        self.stats["process_starts"] += 1

    def close(self) -> None:
        shm, self.shm = self.shm, None
        if shm is not None:
            try:
                shm.close()
            except BaseException:  # noqa: BLE001
                pass
        client, self.client = self.client, None
        if client is not None:
            try:
                client.close()
            except BaseException:  # noqa: BLE001 - a dead pipe is not a result
                pass
        if self.shm_name:
            for leftover in Path("/dev/shm").glob(f"{self.shm_name}*"):
                try:
                    leftover.unlink()
                except OSError:
                    pass

    def restart(self) -> None:
        self.close()
        self.start()

    # -- primitives --------------------------------------------------------
    def reset(self, seed: int) -> tuple[int, str]:
        started = time.perf_counter()
        reply = self.client.reset(stage=self.stage, difficulty=self.difficulty,
                                  team=0, seed=int(seed))
        self.stats["reset_s"] += time.perf_counter() - started
        self.stats["resets"] += 1
        if str(reply.get("ready")) != "1":
            raise CounterfactualError(
                f"RESET did not reach a playable state: {dict(reply)}")
        frame = int(self.client.frame())
        if frame != 0:
            raise CounterfactualError(
                f"the engine sits on frame {frame} after RESET, not 0")
        reset_hash = str(reply.get("hash", "")).strip().lower()
        if not _is_hash(reset_hash):
            raise CounterfactualError(
                f"the RESET reply carries no 16-hex hash: {dict(reply)}")
        self._require_pixels()
        self.buffer = self.obs_spec.ObservationBufferV3()
        self.history = self.evaluator.ActionHistoryBuffer()
        return frame, reset_hash

    def reset_with_retry(self, seed: int) -> tuple[int, str]:
        """A refused ``RESET`` restarts the process once; a second refusal propagates."""

        last: BaseException | None = None
        for _attempt in (1, 2):
            try:
                return self.reset(seed)
            except BaseException as exc:  # noqa: BLE001 - retried once, then reported
                last = exc
                self.stats["reset_refusals"] += 1
                self.restart()
        raise CounterfactualError(
            f"RESET for seed {seed} did not reach a playable state twice: "
            f"{type(last).__name__}: {last}")

    def _require_pixels(self) -> None:
        flags = int(self.shm.header()["flags"])
        if not flags & int(self.evaluator.FLAG_PIXELS_VALID):
            raise CounterfactualError(
                "the readback did not report valid pixels after RESET; the obs-v3 "
                "stack would be misaligned, so the arm is refused instead of "
                "guessing a warm-up frame")

    def _pair_cand(self, mask: int, previous_mask: int, frame: int) -> int:
        if int(mask) != int(previous_mask):
            raise CounterfactualError(
                f"frame {frame}: the recorded two-frame decision carries two "
                f"different masks (0x{int(previous_mask):04x} then "
                f"0x{int(mask):04x}); the action history cannot be rebuilt")
        try:
            cand, bomb = C.mask_to_cand(int(mask))
        except C.ContractError as exc:
            raise CounterfactualError(
                f"frame {frame}: the recorded mask 0x{int(mask):04x} is not a "
                f"candidate mask: {exc}") from exc
        if int(bomb) != STUDENT_BOMB:
            raise CounterfactualError(
                f"frame {frame}: the recorded mask presses bomb; the frozen student "
                f"never does")
        return int(cand)

    def replay(self, prefix: Prefix, stop_frame: int) -> dict[str, Any]:
        """Replay ``stop_frame`` recorded frames: HASH checked, obs/history rebuilt."""

        masks = prefix.masks_to(stop_frame)
        stack = int(self.obs_spec.FRAME_STACK)
        if stop_frame < stack:
            raise CounterfactualError(
                f"stop frame {stop_frame} is shallower than the {stack}-frame obs "
                f"stack")
        started = time.perf_counter()
        checked = 0
        mismatches = 0
        first_mismatch: int | None = None
        encode_from = stop_frame - stack + 1
        pushes = 0
        encode_s = 0.0
        last_hash = ""
        previous_mask = -1
        for index, mask in enumerate(masks):
            frame = index + 1
            step = self.client.step(int(mask), 1)
            advanced = int(step.get("advanced", 0))
            if advanced != 1:
                raise CounterfactualError(
                    f"prefix replay frame {frame}: STEP advanced {advanced} frames "
                    f"of 1")
            self.stats["engine_frames"] += 1
            value = str(step.get("hash", "")).strip().lower()
            if not _is_hash(value):
                raise CounterfactualError(
                    f"prefix replay frame {frame}: the STEP reply carried no 16-hex "
                    f"hash ({value!r})")
            last_hash = value
            expected = prefix.hash_at(frame)
            if expected is not None:
                checked += 1
                if value != expected:
                    mismatches += 1
                    if first_mismatch is None:
                        first_mismatch = frame
            if frame >= encode_from:
                encode_started = time.perf_counter()
                play, hud = self.obs_spec.encode_planes_v3(self.shm.pixels())
                self.buffer.push(play, hud)
                encode_s += time.perf_counter() - encode_started
                pushes += 1
            if frame % DECISION_FRAMES == 0 and previous_mask >= 0:
                self.history.push(self._pair_cand(int(mask), int(previous_mask), frame))
            previous_mask = int(mask)
        seconds = time.perf_counter() - started
        self.stats["prefix_s"] += seconds
        self.stats["prefix_frames"] += len(masks)
        self.stats["encode_s"] += encode_s
        frame_now = int(self.client.frame())
        if frame_now != len(masks):
            raise CounterfactualError(
                f"prefix replay landed on frame {frame_now}, expected {len(masks)}")
        return {
            "frames": len(masks),
            "hash_checks": checked,
            "hash_mismatches": mismatches,
            "first_mismatch_frame": first_mismatch,
            "obs_frames": pushes,
            "decisions": len(masks) // DECISION_FRAMES,
            "seconds": round(seconds, 4),
            "fps": round(len(masks) / seconds, 1) if seconds > 0 else None,
            "final_frame": frame_now,
            "final_hash": last_hash,
        }

    def read_state(self) -> dict[str, Any]:
        reply = self.client.request("STATE")
        self.stats["state_reads"] += 1
        return _require_state(reply, self.evaluator.state_from_reply)

    def student_forward(self) -> int:
        """One frozen-student decision: argmax over the 18 move logits, bomb never."""

        started = time.perf_counter()
        obs = self.obs_spec
        play = obs.normalize_play(self.buffer.stack())
        hud = obs.normalize_hud(self.buffer.hud())
        hist = obs.normalize_action_history(self.history.rows()).reshape(
            obs.ACTION_HISTORY_SHAPE)
        cand, _bomb = self.policy.act_with_bomb(play, hud, hist)
        seconds = time.perf_counter() - started
        self.stats["student_forwards"] += 1
        self.stats["student_s"] += seconds
        if not 0 <= int(cand) < CANDIDATES:
            raise CounterfactualError(
                f"the student returned candidate {cand} outside 0..{CANDIDATES - 1}")
        return int(cand)

    def step_frame(self, mask: int) -> tuple[str, dict[str, Any], bool, bool]:
        """One frame plus its STATE reading, its HASH and the new obs render."""

        step = self.client.step(int(mask), 1)
        advanced = int(step.get("advanced", 0))
        if advanced != 1:
            raise CounterfactualError(
                f"a single STEP advanced {advanced} frames: {dict(step)}")
        self.stats["engine_frames"] += 1
        self.stats["branch_frames"] += 1
        value = str(step.get("hash", "")).strip().lower()
        if not _is_hash(value):
            raise CounterfactualError(
                f"the STEP reply carried no 16-hex hash ({value!r}); the trace would "
                f"not be replayable")
        state = self.read_state()
        encode_started = time.perf_counter()
        play, hud = self.obs_spec.encode_planes_v3(self.shm.pixels())
        self.buffer.push(play, hud)
        self.stats["encode_s"] += time.perf_counter() - encode_started
        exited = str(step.get("exit", "0")) == "1"
        game_over = str(step.get("game_over", "0")) == "1"
        return value, state, exited, game_over


def _run_student_arm(session: _StudentSession, *, state: StateRef, prefix: Prefix,
                     cand: int | None, horizon: int, arm: str,
                     recorded_action: int | None = None) -> dict[str, Any]:
    """One (state, first action) arm under the frozen student's continuation.

    ``cand is None`` means "the student's own first action at this state": the arm
    asks the frozen student once at the reconstructed state and applies what it
    says.  Everything after the candidate's :data:`COMMIT_FRAMES` frames is the
    student's own closed loop, two frames per decision, bomb pinned to 0.
    """

    started = time.perf_counter()
    payload: dict[str, Any] = {
        "arm": str(arm),
        "status": ARM_STATUS_RUN,
        "cand": None if cand is None else int(cand),
        "mask": None,
        "outcome": None,
        "verified": None,
        "queries": 0,
        "internal_frames": 0,
        "executed_frames": 0,
        "requested_frames": int(horizon),
        "frames_recorded": 0,
        "first_death_frame": None,
        "death_hash": None,
        "engine_dead": None,
        "valid_terminal": False,
        "terminal": None,
        "error": None,
        "trace": [],
        "trace_sha256": None,
        "wall_s": None,
        "reset_retries": 0,
        "prefix_retries": 0,
        "student_decisions": 0,
        "student_cand_at_state": None,
        "student_argmax_matches_recorded": None,
        "deaths_start": None, "lives_start": None, "bombs_start": None,
        "score_start": None,
        "deaths_end": None, "lives_end": None, "bombs_end": None,
        "score_end": None, "stage_end": None,
        "final_frame": None, "final_hash": None,
    }
    digest = hashlib.sha256()
    frame_now = 0
    deaths_start = lives_start = bombs_start = 0.0
    stage0 = int(session.stage)
    first_cand = None if cand is None else int(cand)

    def _record(hash_hex: str, reading: Mapping[str, Any], *, exited: bool = False,
                game_over: bool = False) -> dict[str, Any] | None:
        nonlocal frame_now
        row = _frame_row(frame_now, hash_hex, reading)
        payload["trace"].append(row)
        digest.update(json.dumps(row).encode("utf-8"))
        payload["executed_frames"] += 1
        return _terminal_of(reading, deaths_start=deaths_start, stage0=stage0,
                            hash_hex=hash_hex, frame=frame_now, exited=exited,
                            game_over=game_over)

    try:
        reset_hash = ""
        replay: dict[str, Any] | None = None
        for attempt in (1, 2):
            _frame, reset_hash = session.reset_with_retry(state.seed)
            if prefix.hash_at(0) is not None and reset_hash != prefix.hash_at(0):
                payload["reset_retries"] = attempt
                session.restart()
                continue
            replay = session.replay(prefix, state.decision_frame)
            if (replay["hash_mismatches"] and replay["first_mismatch_frame"] == 1
                    and attempt == 1):
                payload["prefix_retries"] = 1
                replay = None
                session.restart()
                continue
            break
        if replay is None:
            raise CounterfactualError(
                f"the prefix did not replay even after a retry (reset hash "
                f"{reset_hash}, recorded {prefix.hash_at(0)})")
        payload["prefix"] = replay
        if replay["hash_mismatches"]:
            raise CounterfactualError(
                f"prefix replay diverged at frame {replay['first_mismatch_frame']} "
                f"({replay['hash_mismatches']} mismatches); no result is written for "
                f"a different trajectory")
        if replay["final_hash"] != state.expected_hash:
            raise CounterfactualError(
                f"the state's HASH is {replay['final_hash']}, the frozen state says "
                f"{state.expected_hash}")
        payload["reset_hash"] = reset_hash
        payload["state_hash"] = replay["final_hash"]
        frame_now = int(replay["final_frame"])

        baseline = session.read_state()
        deaths_start = float(baseline.get("deaths") or 0.0)
        lives_start = float(baseline.get("lives_remaining") or 0.0)
        bombs_start = float(baseline.get("bombs_remaining") or 0.0)
        stage0 = int(baseline.get("stage") or session.stage)
        payload["deaths_start"] = deaths_start
        payload["lives_start"] = lives_start
        payload["bombs_start"] = bombs_start
        payload["score_start"] = int(baseline.get("score") or 0)

        # The student's own decision at the reconstructed state.  It defines the
        # student arm, and comparing it with the recorded action is the end-to-end
        # check that the obs stack and the action history were rebuilt exactly.
        student_cand = session.student_forward()
        payload["student_cand_at_state"] = int(student_cand)
        if recorded_action is not None:
            payload["student_argmax_matches_recorded"] = (
                int(recorded_action) == int(student_cand))
        if first_cand is None:
            first_cand = int(student_cand)
        payload["cand"] = int(first_cand)
        payload["mask"] = int(C.cand_to_mask(int(first_cand), STUDENT_BOMB))

        # ---- the candidate's own two frames -----------------------------
        for _offset in range(COMMIT_FRAMES):
            hash_hex, reading, exited, game_over = session.step_frame(
                int(payload["mask"]))
            frame_now += 1
            terminal = _record(hash_hex, reading, exited=exited, game_over=game_over)
            if terminal is not None:
                payload.update(terminal)
                break
        session.history.push(int(first_cand))

        # ---- the frozen student's continuation --------------------------
        while (payload["executed_frames"] < horizon and payload["error"] is None
               and not payload["valid_terminal"]):
            next_cand = session.student_forward()
            payload["student_decisions"] += 1
            block_mask = int(C.cand_to_mask(int(next_cand), STUDENT_BOMB))
            for _offset in range(COMMIT_FRAMES):
                if payload["executed_frames"] >= horizon:
                    break
                hash_hex, reading, exited, game_over = session.step_frame(block_mask)
                frame_now += 1
                terminal = _record(hash_hex, reading, exited=exited,
                                   game_over=game_over)
                if terminal is not None:
                    payload.update(terminal)
                    break
            session.history.push(int(next_cand))
        if (payload["executed_frames"] >= horizon and payload["error"] is None
                and not payload["valid_terminal"]):
            payload["valid_terminal"] = True
            payload["engine_dead"] = False
            payload["terminal"] = "horizon"
    except BaseException as exc:  # noqa: BLE001 - a broken arm is an unknown arm
        payload["error"] = f"{type(exc).__name__}: {exc}"
        payload["engine_dead"] = None
        payload["valid_terminal"] = False
        session.restart()
    payload["frames_recorded"] = len(payload["trace"])
    payload["final_frame"] = frame_now
    payload["trace_sha256"] = digest.hexdigest()
    payload["wall_s"] = round(time.perf_counter() - started, 4)
    payload["outcome"] = C.classify_branch_outcome(
        queried=payload["executed_frames"] > 0,
        executed_frames=int(payload["executed_frames"]),
        requested_frames=int(horizon),
        engine_dead=payload["engine_dead"],
        valid_terminal=bool(payload["valid_terminal"]),
        error=payload["error"],
    )
    payload["verified"] = payload["outcome"] in ("engine_alive", "executed",
                                                 "engine_death")
    if payload["trace"]:
        last = payload["trace"][-1]
        payload["final_hash"] = last[1]
        payload["deaths_end"] = last[2]
        payload["lives_end"] = last[3]
        payload["bombs_end"] = last[4]
        payload["score_end"] = last[5]
        payload["stage_end"] = last[6]
    if payload["status"] == ARM_STATUS_RUN:
        session.stats["arms"] += 1
        session.stats["branch_s"] += float(payload["wall_s"] or 0.0)
    return payload


def _run_contrast_state(session: _StudentSession, *, state: StateRef, prefix: Prefix,
                        horizon: int, teacher_action: Mapping[str, Any],
                        reference: Mapping[str, Any] | None,
                        arms_per_state: int) -> dict[str, Any]:
    """Every arm of one state: the student's, the teacher's, the verified one."""

    started = time.perf_counter()
    before = session.snapshot()
    recorded_action = recorded_decision_cand(prefix, state.decision_frame)
    reference_row = (teacher_reference_for(reference, seed=state.seed,
                                           frame=state.decision_frame,
                                           horizon=horizon)
                     if reference else None)
    engine_verified = engine_verified_candidates(
        reference, seed=state.seed, frame=state.decision_frame, horizon=horizon)
    verified_note = ()
    if not teacher_action.get("verified_candidates"):
        verified_note = (
            "no alternative: every recorded row of this corpus verifies exactly the "
            "teacher's chosen action (verified_count=1 for every row), so the "
            "verified_mask has no third candidate for this state")
    else:
        verified_note = (
            "the corpus verified_mask marks only the teacher's chosen action for "
            "this state, so it has no third candidate")
    if reference_row is None:
        engine_note = (
            "the T03 teacher-continuation pilot did not run this state (it froze 20 "
            "states, this is one of the additional offsets), so no engine-verified "
            "alternative exists")
    else:
        engine_note = "no unused engine-alive candidate in the T03 reference"

    # The student arm always runs first: its first forward both defines the
    # student's own first action and checks the reconstructed observation.
    results: dict[int, dict[str, Any]] = {}
    student_arm = _run_student_arm(
        session, state=state, prefix=prefix, cand=None, horizon=horizon,
        arm=ARM_STUDENT, recorded_action=recorded_action)
    if student_arm.get("cand") is not None:
        results[int(student_arm["cand"])] = student_arm
    plan = plan_arms(
        teacher_cand=int(teacher_action["cand"]),
        student_cand=(None if student_arm.get("cand") is None
                      else int(student_arm["cand"])),
        verified_candidates=teacher_action.get("verified_candidates") or (),
        engine_verified=engine_verified,
        ranked_alternatives=teacher_action.get("ranked_alternatives") or (),
        verified_note=verified_note, engine_note=engine_note)
    for row in plan["arms"]:
        if row["status"] != ARM_STATUS_RUN:
            continue
        cand = int(row["cand"])
        if cand in results:
            continue
        if len(results) >= int(arms_per_state):
            row["status"] = ARM_STATUS_NA
            row["reason"] = (f"the arm cap for this state ({arms_per_state}) is "
                             f"reached; this arm was not run")
            row["skipped_cand"] = cand
            continue
        results[cand] = _run_student_arm(
            session, state=state, prefix=prefix, cand=cand, horizon=horizon,
            arm=str(row["arm"]), recorded_action=recorded_action)
    names: dict[int, list[str]] = {}
    slots: dict[int, list[int]] = {}
    for row in plan["arms"]:
        if row["status"] not in (ARM_STATUS_RUN, ARM_STATUS_DUPLICATE):
            continue
        if row.get("cand") is None:
            continue
        cand = int(row["cand"])
        names.setdefault(cand, []).append(str(row["arm"]))
        slots.setdefault(cand, []).append(int(row["slot"]))
    arms: list[dict[str, Any]] = []
    for cand in sorted(results):
        payload = results[cand]
        payload["armed_as"] = sorted(names.get(cand, [str(payload["arm"])]))
        payload["slots"] = sorted(slots.get(cand, []))
        arms.append(payload)
    outcomes = contrast_arm_outcomes({"arms": arms})
    safe = sorted(C.safe_action_set(outcomes))
    wall = time.perf_counter() - started
    after = session.snapshot()
    delta = {key: after[key] - before[key] for key in before
             if isinstance(after[key], (int, float))}
    prefix_checks = sum(int((arm.get("prefix") or {}).get("hash_checks") or 0)
                        for arm in arms)
    prefix_mismatches = sum(int((arm.get("prefix") or {}).get("hash_mismatches") or 0)
                            for arm in arms)
    state_both = (any(value == "engine_death" for value in outcomes.values())
                  and any(value in ("engine_alive", "executed")
                          for value in outcomes.values()))
    return {
        "index": state.index,
        "seed": state.seed,
        "ancestor": state.ancestor,
        "kind": state.kind,
        "shard_key": state.shard_key,
        "decision_frame": state.decision_frame,
        "position": state.position,
        "catalog_frames": state.catalog_frames,
        "stratum": state.stratum,
        "reason": state.reason,
        "is_pre_death": state.is_pre_death,
        "death_frame": state.death_frame,
        "offset_to_death": state.offset_to_death,
        "expected_hash": state.expected_hash,
        "prefix_frames": state.prefix_frames,
        "prefix_runs": prefix.runs_to(state.decision_frame),
        "prefix_masks_sha256": masks_sha256(prefix.masks_to(state.decision_frame)),
        "prefix_hash_checks": prefix_checks,
        "prefix_hash_mismatches": prefix_mismatches,
        "recorded_action": recorded_action,
        "student_cand": (None if student_arm.get("cand") is None
                         else int(student_arm["cand"])),
        "student_argmax_matches_recorded": student_arm.get(
            "student_argmax_matches_recorded"),
        "teacher_cand": int(teacher_action["cand"]),
        "teacher_cand_source": teacher_action.get("source"),
        "teacher_action": dict(teacher_action),
        "arm_plan": plan,
        "arms": arms,
        "outcomes": {str(cand): value for cand, value in sorted(outcomes.items())},
        "safe_set": safe,
        "safe_size": len(safe),
        "arms_run": len(outcomes),
        "proper_this_round": state_both,
        "empty": bool(outcomes) and not safe,
        "all_alive": bool(outcomes) and len(safe) == len(outcomes),
        "complete": (len(arms) == len(outcomes) and prefix_mismatches == 0
                     and all(arm.get("trace") is not None for arm in arms)),
        "teacher_round": reference_row,
        "teacher_round_source": (None if reference is None
                                 else (reference.get("path"),
                                       reference.get("sha256"))),
        "teacher_round_missing_reason": (
            None if reference_row is not None else
            "the T03 teacher-continuation pilot froze 20 states; this frame is one "
            "of the additional offsets of the same rule, so it has no 18-candidate "
            "teacher-continuation reference"),
        "student_decisions": sum(int(arm.get("student_decisions") or 0)
                                 for arm in arms),
        "engine_frames": int(delta.get("engine_frames") or 0),
        "student_forwards": int(delta.get("student_forwards") or 0),
        "wall_s": round(wall, 3),
    }


# ---------------------------------------------------------------------------
# 9. payload helpers (dry run, plan freeze, merge entry)
# ---------------------------------------------------------------------------
def _ensure_parent(path: str | Path) -> Path:
    resolved = Path(path)
    resolved.parent.mkdir(parents=True, exist_ok=True)
    return resolved


def _write_json(path: str | Path, payload: Mapping[str, Any]) -> Path:
    target = _ensure_parent(path)
    target.write_text(json.dumps(payload, ensure_ascii=False, indent=1) + "\n",
                      encoding="utf-8")
    return target


def load_states_file(path: str | Path) -> list[StateRef]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if payload.get("schema") not in (PLAN_SCHEMA, SCHEMA + "/states",
                                     CONTRAST_PLAN_SCHEMA):
        raise CounterfactualError(
            f"{path}: schema {payload.get('schema')!r} is not a frozen state list")
    rows = payload.get("states")
    if not isinstance(rows, list) or not rows:
        raise CounterfactualError(f"{path}: no states")
    states = [StateRef.from_json(row) for row in rows]
    indices = [state.index for state in states]
    if indices != list(range(len(states))):
        raise CounterfactualError(
            f"{path}: the state indices are not contiguous 0..{len(states) - 1}")
    return states


def frozen_states_payload(states: Sequence[StateRef], selection: Mapping[str, Any],
                          plan: Mapping[str, Any]) -> dict[str, Any]:
    """The frozen state list: the same states are used by both horizon tiers."""

    return {
        "schema": PLAN_SCHEMA,
        "status": "plan",
        "frozen": True,
        "contract": C.CONTRACT_VERSION,
        "horizon_note": ("the state list is frozen before any run; both the "
                         f"short-horizon ({SHORT_HORIZON_FRAMES}) and the "
                         f"{HORIZON_FRAMES}-frame tier use exactly these states"),
        "plan": dict(plan),
        "selection": dict(selection),
        "states": [state.as_json() for state in states],
        "counts": {
            "states": len(states),
            "per_stratum": _stratum_counts([state.as_json() for state in states]),
            "per_seed": _seed_counts(states),
            "distinct_seed_ancestors": len({state.seed for state in states}),
            "distinct_trajectories": len({state.ancestor for state in states}),
        },
        "limitations": [
            ("3 seed ancestors (10/11/12) and 2 trajectory kinds; WP420-02 asks "
             "for at least 10 distinct training ancestors"),
            ("20 states is the cost pilot, not the 200-state G420-1 sample"),
            ("the pre-death stratum is the frozen 20k student's own rollout; the "
             "teacher corpus is a different trajectory from the same RESET"),
        ],
    }


def frozen_contrast_states_payload(states: Sequence[StateRef],
                                   selection: Mapping[str, Any],
                                   plan: Mapping[str, Any]) -> dict[str, Any]:
    """The contrast pass' frozen state list: written before any arm runs."""

    return {
        "schema": CONTRAST_PLAN_SCHEMA,
        "status": "plan",
        "frozen": True,
        "rollout_policy": ROLLOUT_STUDENT,
        "contract": C.CONTRACT_VERSION,
        "horizon_note": (f"the student-continuation contrast is pre-registered at "
                         f"H={HORIZON_FRAMES} frames per arm"),
        "plan": dict(plan),
        "selection": dict(selection),
        "states": [state.as_json() for state in states],
        "counts": {
            "states": len(states),
            "per_seed": _seed_counts(states),
            "distinct_seed_ancestors": len({state.seed for state in states}),
            "distinct_trajectories": len({state.ancestor for state in states}),
            "offsets": sorted({int(state.offset_to_death or 0) for state in states}),
            "target_states": CONTRAST_TARGET_STATES,
            "plan_target_states": STUDENT_CONTRAST_STATES,
        },
        "limitations": [
            (f"{len(states)} of WP420-02 §5's {STUDENT_CONTRAST_STATES} "
             f"failure-related states; the 200-state gate is untouched"),
            ("every state is on a recorded student trajectory, so the teacher arm is "
             "the corpus' recorded action for the same decision slot, never a teacher "
             "query at that state"),
            ("2-4 first actions per state, not the 18 candidates"),
        ],
    }


def _seed_counts(states: Sequence[StateRef]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for state in states:
        counts[str(state.seed)] = counts.get(str(state.seed), 0) + 1
    return counts


def dry_run_payload(config: Mapping[str, Any], *, horizon: int | None = None,
                    states_file: str | Path | None = None) -> dict[str, Any]:
    """What ``--execute`` would do, and what it would cost.

    Never starts an engine.  When the inputs are absent on this host the plan is
    still reported (``available: false`` plus the reason), because a missing
    corpus is a host fact, not a licence to invent states.
    """

    plan = validate_plan(config, horizon=horizon)
    resolved_horizon = int(plan["horizon_frames"])
    states: list[StateRef] = []
    selection: dict[str, Any] = {}
    available = True
    error: str | None = None
    if states_file:
        try:
            states = load_states_file(states_file)
            selection = {"frozen_from": str(states_file)}
        except (CounterfactualError, OSError) as exc:
            available = False
            error = str(exc)
    else:
        try:
            states, selection = select_states(config)
        except (CounterfactualError, OSError) as exc:
            available = False
            error = str(exc)
            selection = {}
    cost = estimate_cost(states, horizon=resolved_horizon) if states else {}
    payload = {
        "schema": PLAN_SCHEMA,
        "status": "plan",
        "mode": "dry-run",
        "engine_started": False,
        "execute_requested": False,
        "available": available,
        "error": error,
        "plan": plan,
        "horizon_frames": resolved_horizon,
        "candidates": CANDIDATES,
        "states": [state.as_json() for state in states],
        "selection": selection,
        "cost_estimate": cost,
        "shard_plan": _shard_plan(states, resolved_horizon),
        "exit_code": 0,
        "notes": list(NOTES),
    }
    if states:
        payload["counts"] = {
            "states": len(states),
            "per_stratum": _stratum_counts([state.as_json() for state in states]),
            "per_seed": _seed_counts(states),
            "distinct_seed_ancestors": len({state.seed for state in states}),
        }
    return payload


def _shard_plan(states: Sequence[StateRef], horizon: int, *,
                per_shard: int = 4) -> list[dict[str, Any]]:
    """Suggested ``--state-range`` slices that keep each command under 10 minutes."""

    if not states:
        return []
    plan: list[dict[str, Any]] = []
    for start in range(0, len(states), per_shard):
        stop = min(start + per_shard, len(states))
        estimate = estimate_cost(states[start:stop], horizon=horizon)
        plan.append({
            "state_range": f"{start}:{stop}",
            "states": stop - start,
            "branches": (stop - start) * CANDIDATES,
            "estimated_wall_s": estimate["estimated_wall_s"],
            "estimated_wall_min": estimate["estimated_wall_min"],
        })
    return plan


def execute(config: Mapping[str, Any], *, horizon: int, out: str | Path | None,
            states_file: str | Path | None = None,
            state_range: tuple[int, int] | None = None,
            argv: Sequence[str] | None = None, log: Any = print
            ) -> dict[str, Any]:
    """The ``--execute`` path: freeze the states, then run the real branches."""

    plan = validate_plan(config, horizon=horizon)
    if states_file:
        states = load_states_file(states_file)
        selection = {"frozen_from": str(states_file)}
    else:
        states, selection = select_states(config)
        if len(states) != int(plan["states"]):
            raise CounterfactualError(
                f"the selection produced {len(states)} states, the plan asks for "
                f"{plan['states']}")
    tagged = dict(config)
    tagged["_selection"] = selection
    report = run_pilot(tagged, horizon=int(plan["horizon_frames"]), states=states,
                       out=out, argv=argv, state_range=state_range, log=log)
    report["frozen_states"] = [state.as_json() for state in states]
    report["selection"] = selection
    if out is not None:
        _write_json(out, report)
        report["wrote"] = str(out)
    return report


def trim_report(report: Mapping[str, Any], *, keep_traces: bool = False
                ) -> dict[str, Any]:
    """A copy small enough for the evidence tree: verdicts and counts, no traces.

    The per-frame trace stays in the run report (it is the raw record); the
    evidence copy keeps every verdict, the safe sets, the HASH checks and the
    trace digest, so a reader can re-derive each number without carrying
    ``states x candidates x horizon`` rows into git.
    """

    payload = json.loads(json.dumps(report))
    if keep_traces:
        return payload
    for state in payload.get("states") or []:
        for branch in state.get("branches") or []:
            trace = branch.pop("trace", None)
            if trace is not None:
                branch["trace_frames"] = len(trace)
        # The student-continuation contrast stores its per-arm traces under
        # ``arms`` instead of ``branches``; both are dropped the same way.
        for arm in state.get("arms") or []:
            trace = arm.pop("trace", None)
            if trace is not None:
                arm["trace_frames"] = len(trace)
    return payload


def merge_files(paths: Sequence[str | Path], *, out: str | Path | None = None
                ) -> dict[str, Any]:
    """Read shard reports from disk, merge them and (optionally) write the result."""

    reports: list[dict[str, Any]] = []
    for path in paths:
        resolved = Path(path)
        if not resolved.is_file():
            raise CounterfactualError(f"shard report does not exist: {resolved}")
        payload = json.loads(resolved.read_text(encoding="utf-8"))
        if payload.get("schema") != SCHEMA:
            raise CounterfactualError(
                f"{resolved}: schema {payload.get('schema')!r} is not {SCHEMA!r}")
        if payload.get("mode") != "execute":
            raise CounterfactualError(
                f"{resolved}: mode {payload.get('mode')!r} is not an executed run")
        reports.append(payload)
    merged = merge_reports(reports)
    merged["merged_inputs"] = [str(path) for path in paths]
    if out is not None:
        _write_json(out, merged)
        merged["wrote"] = str(out)
    return merged


# ---------------------------------------------------------------------------
# 11. the contrast pass' entry points (dry run, freeze, execute, merge)
# ---------------------------------------------------------------------------
def verified_mask_census(rows_by_seed: Mapping[int, Sequence[Mapping[str, Any]]], *,
                         t04_root: str | Path | None = None,
                         t04_shards: Sequence[str] = ()) -> dict[str, Any]:
    """How many verified alternatives the recorded labels actually offer.

    WP420-02 §5 names ``verified_mask`` as the source of the third arm.  This
    function measures that source instead of assuming it: it counts the rows by
    ``verified_count``, checks whether the single verified candidate is the
    teacher's chosen action, and - when the two-frame dataset is present - repeats
    the census on its ``slots.jsonl`` (the same labels, two-frame slots).
    """

    total = 0
    histogram: dict[str, int] = {}
    verified_is_chosen = 0
    alternatives = 0
    chosen_missing = 0
    per_seed: dict[str, dict[str, int]] = {}
    for seed, rows in sorted(rows_by_seed.items()):
        seed_total = 0
        seed_hist: dict[str, int] = {}
        seed_alt = 0
        for row in rows:
            flags = [int(bool(value)) for value in (row.get("verified_mask") or [])]
            count = sum(flags)
            key = str(count)
            histogram[key] = histogram.get(key, 0) + 1
            seed_hist[key] = seed_hist.get(key, 0) + 1
            total += 1
            seed_total += 1
            chosen = (row.get("chosen_plan") or {}).get("first_action")
            if chosen is None:
                chosen_missing += 1
                continue
            if 0 <= int(chosen) < len(flags) and flags[int(chosen)]:
                verified_is_chosen += 1
            others = [index for index, flag in enumerate(flags)
                      if flag and index != int(chosen)]
            if others:
                alternatives += 1
                seed_alt += 1
        per_seed[str(seed)] = {"rows": seed_total, "verified_count": seed_hist,
                               "rows_with_alternative": seed_alt}
    result: dict[str, Any] = {
        "rows": total,
        "verified_count_histogram": dict(sorted(histogram.items())),
        "rows_whose_single_verified_is_the_chosen_action": verified_is_chosen,
        "rows_with_an_alternative_verified_candidate": alternatives,
        "rows_without_a_chosen_first_action": chosen_missing,
        "per_seed": per_seed,
        "conclusion": (
            "the corpus verified_mask verifies exactly the teacher's chosen action "
            "in every row it verifies, so it never offers the third arm WP420-02 §5 "
            "asks for; that arm is recorded as n/a"
            if alternatives == 0 else
            f"{alternatives} row(s) do offer an alternative verified candidate"),
    }
    if t04_root is not None and Path(t04_root).is_dir():
        t04: dict[str, Any] = {"path": str(t04_root), "per_seed": {}}
        t04_total = 0
        t04_hist: dict[str, int] = {}
        t04_single_is_chosen = 0
        t04_alt = 0
        t04_executed_differs = 0
        for shard_key in t04_shards:
            path = Path(t04_root) / shard_key / "slots.jsonl"
            if not path.is_file():
                continue
            rows = 0
            single = 0
            alt = 0
            executed_differs = 0
            with path.open("r", encoding="utf-8") as handle:
                for line in handle:
                    if not line.strip():
                        continue
                    slot = json.loads(line)
                    flags = [int(bool(value)) for value in (slot.get("verified_mask") or [])]
                    count = sum(flags)
                    t04_hist[str(count)] = t04_hist.get(str(count), 0) + 1
                    rows += 1
                    # The 2-frame slot's *executed* action is not the label: a
                    # four-frame block verifies only the candidate the teacher
                    # chose, and the block's second slot executes that block's
                    # second sub-action.  The verified candidate is therefore
                    # compared with ``chosen``, never with ``executed_cand``.
                    chosen = slot.get("chosen")
                    if chosen is None:
                        continue
                    if count == 1 and flags[int(chosen)]:
                        single += 1
                    if any(flag and index != int(chosen)
                           for index, flag in enumerate(flags)):
                        alt += 1
                    if int(slot.get("executed_cand", -1)) != int(chosen):
                        executed_differs += 1
            t04_total += rows
            t04_single_is_chosen += single
            t04_alt += alt
            t04_executed_differs += executed_differs
            t04["per_seed"][shard_key] = {
                "rows": rows,
                "rows_whose_single_verified_is_the_chosen_action": single,
                "rows_with_an_alternative_verified_candidate": alt,
                "rows_whose_executed_action_is_not_the_chosen_one": executed_differs,
            }
        t04["rows"] = t04_total
        t04["verified_count_histogram"] = dict(sorted(t04_hist.items()))
        t04["rows_whose_single_verified_is_the_chosen_action"] = t04_single_is_chosen
        t04["rows_with_an_alternative_verified_candidate"] = t04_alt
        t04["rows_whose_executed_action_is_not_the_chosen_one"] = t04_executed_differs
        t04["comparison_note"] = (
            "the census compares the verified candidate with the slot's ``chosen`` "
            "label, not with ``executed_cand``: a four-frame block verifies only the "
            "candidate the teacher chose, while the block's second two-frame slot "
            "executes the block's second sub-action")
        result["t04_two_frame_dataset"] = t04
    return result


def dry_run_contrast_payload(config: Mapping[str, Any], *, horizon: int | None = None,
                             states_file: str | Path | None = None) -> dict[str, Any]:
    """What ``--execute --rollout-policy student`` would run, and what it costs."""

    plan = validate_contrast_plan(config, horizon=horizon)
    resolved = int(plan["horizon_frames"])
    states: list[StateRef] = []
    selection: dict[str, Any] = {}
    available = True
    error: str | None = None
    if states_file:
        try:
            states = load_states_file(states_file)
            selection = {"frozen_from": str(states_file)}
        except (CounterfactualError, OSError) as exc:
            available = False
            error = str(exc)
    else:
        try:
            states, selection = contrast_states(
                config, frozen_file=config.get("frozen_states_file"),
                corpus_root=config.get("shard_root"))
        except (CounterfactualError, OSError) as exc:
            available = False
            error = str(exc)
            selection = {}
    payload = {
        "schema": CONTRAST_PLAN_SCHEMA,
        "status": "plan",
        "mode": "dry-run",
        "rollout_policy": ROLLOUT_STUDENT,
        "engine_started": False,
        "execute_requested": False,
        "available": available,
        "error": error,
        "plan": plan,
        "horizon_frames": resolved,
        "states": [state.as_json() for state in states],
        "selection": selection,
        "cost_estimate": (estimate_contrast_cost(
            states, arms_per_state=CONTRAST_ARMS_REQUIRED, horizon=resolved)
            if states else {}),
        "cost_estimate_min_arms": (estimate_contrast_cost(
            states, arms_per_state=CONTRAST_ARMS_REQUIRED - 1, horizon=resolved)
            if states else {}),
        "exit_code": 0,
        "notes": list(CONTRAST_NOTES),
    }
    if states:
        payload["counts"] = {
            "states": len(states),
            "per_seed": _seed_counts(states),
            "distinct_seed_ancestors": len({state.seed for state in states}),
            "distinct_trajectories": len({state.ancestor for state in states}),
            "offsets": sorted({int(state.offset_to_death or 0) for state in states}),
            "target_states": CONTRAST_TARGET_STATES,
            "plan_target_states": STUDENT_CONTRAST_STATES,
        }
    return payload


def merge_contrast_files(paths: Sequence[str | Path], *,
                         out: str | Path | None = None) -> dict[str, Any]:
    """Read contrast shard reports from disk, merge them and optionally write."""

    reports: list[Mapping[str, Any]] = []
    for path in paths:
        resolved = Path(path)
        if not resolved.is_file():
            raise CounterfactualError(f"shard report does not exist: {resolved}")
        payload = json.loads(resolved.read_text(encoding="utf-8"))
        if payload.get("schema") != CONTRAST_SCHEMA:
            raise CounterfactualError(
                f"{resolved}: schema {payload.get('schema')!r} is not "
                f"{CONTRAST_SCHEMA!r}")
        if payload.get("mode") != "execute":
            raise CounterfactualError(
                f"{resolved}: mode {payload.get('mode')!r} is not an executed run")
        reports.append(payload)
    merged = merge_contrast_reports(reports)
    merged["merged_inputs"] = [str(path) for path in paths]
    if out is not None:
        _write_json(out, merged)
        merged["wrote"] = str(out)
    return merged


def execute_contrast(config: Mapping[str, Any], *, horizon: int,
                     out: str | Path | None = None,
                     states_file: str | Path | None = None,
                     state_range: tuple[int, int] | None = None,
                     argv: Sequence[str] | None = None,
                     log: Any = print) -> dict[str, Any]:
    """The ``--execute --rollout-policy student`` path: real env-role arms."""

    from touhou_rl.v400.teacher.engine import check_engine_binary

    plan = validate_contrast_plan(config, horizon=horizon)
    resolved = int(plan["horizon_frames"])
    frozen_file = config.get("frozen_states_file")
    if states_file:
        states = load_states_file(states_file)
        selection: dict[str, Any] = {"frozen_from": str(states_file)}
    else:
        states, selection = contrast_states(
            config, frozen_file=frozen_file, corpus_root=config.get("shard_root"))
        if len(states) < int(plan["target_states"]):
            raise CounterfactualError(
                f"the contrast selection produced {len(states)} states, this round "
                f"needs at least {plan['target_states']}")
    selected = list(states)
    if state_range is not None:
        start, stop = int(state_range[0]), int(state_range[1])
        if not 0 <= start < stop <= len(selected):
            raise CounterfactualError(
                f"state range {start}:{stop} outside 0:{len(selected)}")
        selected = selected[start:stop]
    if not selected:
        raise CounterfactualError("no states to run")
    engine_path = str(config.get("engine420") or "")
    if not engine_path:
        raise CounterfactualError("config.engine420 is required")
    gate = check_engine_binary(engine_path, expected=config.get("engine_sha256") or None)
    shard_root = Path(str(config.get("shard_root") or ""))
    if not shard_root.is_dir():
        raise CounterfactualError(f"config.shard_root does not exist: {shard_root}")
    source_env_root = Path(str(config.get("source_env_root") or ""))
    if not source_env_root.is_dir():
        raise CounterfactualError(
            f"config.source_env_root does not exist: {source_env_root}")
    v420_data = Path(str(config.get("v420_data") or ""))
    if not str(v420_data).strip() or str(v420_data) == ".":
        raise CounterfactualError("config.v420_data is required")
    trace_root = config.get("student_trace_dir")
    traces = load_student_traces(trace_root or "")
    if not traces:
        raise CounterfactualError(
            f"no student traces under {trace_root!r}; the contrast pass replays the "
            f"frozen student's own recorded trajectory")
    run_tag = (f"student-h{resolved}-s{selected[0].index}-{selected[-1].index}")
    work_root = v420_data / "T03" / "run" / run_tag
    bundle = load_student_policy(config)
    checkpoint = bundle["checkpoint"]
    reference_path = config.get("teacher_reference") or TEACHER_REFERENCE_PATH
    reference = load_teacher_reference(reference_path, root=config.get("root420"))
    arms_per_state = int(config.get("contrast_arms_max") or CONTRAST_ARMS_MAX)
    repeat_plan: list[tuple[int, str, int | None]] = []
    for item in config.get("repeat_arms") or []:
        if not isinstance(item, Sequence) or isinstance(item, (str, bytes)) \
                or len(item) not in (2, 3):
            raise CounterfactualError(
                f"repeat_arms entries must be [state_index, arm_name[, cand]], got "
                f"{item!r}")
        repeat_plan.append((int(item[0]), str(item[1]),
                            None if len(item) == 2 else int(item[2])))

    by_seed: dict[int, list[StateRef]] = {}
    for state in selected:
        by_seed.setdefault(state.seed, []).append(state)
    corpus_rows: dict[int, list[dict[str, Any]]] = {}
    for seed in sorted(by_seed):
        _meta, rows = read_shard(shard_root / f"d1-s0d1-n3300-seed{seed}-shard")
        corpus_rows[seed] = rows
    t04_root = config.get("t04_dataset_root")
    census = verified_mask_census(
        corpus_rows, t04_root=t04_root,
        t04_shards=tuple(f"d1-s0d1-n3300-seed{seed}-shard" for seed in sorted(by_seed)))

    state_payloads: list[dict[str, Any]] = []
    repeats: list[dict[str, Any]] = []
    cost: dict[str, Any] = {
        "teacher_queries": 0, "teacher_internal_frames": 0,
        "engine_starts": 0, "resets": 0, "reset_s": 0.0,
        "prefix_frames": 0, "prefix_s": 0.0,
        "branch_frames": 0, "branch_s": 0.0,
        "engine_frames": 0, "student_forwards": 0, "student_s": 0.0,
        "encode_s": 0.0, "arms": 0, "states": 0, "repeat_arms": 0,
    }
    started_all = time.perf_counter()
    for seed in sorted(by_seed):
        group = by_seed[seed]
        trace = traces.get(seed)
        if trace is None:
            raise CounterfactualError(f"no student trace for seed {seed}")
        prefix = trace_prefix(trace)
        data_dir = work_root / f"data-s{seed}-{os.getpid()}"
        source_env_dir = (source_env_root
                          / f"d1-s0d1-n3300-seed{seed}-shard" / "env")
        session = _StudentSession(
            engine_path=engine_path, data_dir=data_dir,
            source_env_dir=source_env_dir, stage=int(config.get("stage", 0)),
            difficulty=int(config.get("difficulty", 1)), bundle=bundle,
            gate=gate, log=log)
        log(f"[contrast] seed {seed}: {len(group)} states, data {data_dir}")
        try:
            session.start()
            cost["engine_starts"] += 1
        except BaseException as exc:  # noqa: BLE001
            raise CounterfactualError(
                f"cannot start the env engine for seed {seed}: "
                f"{type(exc).__name__}: {exc}") from exc
        before = session.snapshot()
        try:
            for state in group:
                teacher_action = corpus_teacher_action(corpus_rows[seed],
                                                       state.decision_frame)
                log(f"[contrast] state {state.index} seed {seed} frame "
                    f"{state.decision_frame} (offset {state.offset_to_death})")
                payload = _run_contrast_state(
                    session, state=state, prefix=prefix, horizon=resolved,
                    teacher_action=teacher_action, reference=reference,
                    arms_per_state=arms_per_state)
                state_payloads.append(payload)
                log(f"[contrast] state {state.index}: {payload['outcomes']}")
                for index, arm_name, want_cand in repeat_plan:
                    if int(index) != int(state.index):
                        continue
                    row = next((item for item in payload["arm_plan"]["arms"]
                                if item["arm"] == arm_name
                                and item["status"] == ARM_STATUS_RUN
                                and (want_cand is None
                                     or int(item.get("cand") or -1) == int(want_cand))),
                               None)
                    if row is None:
                        repeats.append({"index": int(index), "arm": arm_name,
                                        "cand": want_cand, "status": "not_run",
                                        "reason": "that arm is not runnable here"})
                        continue
                    again = _run_student_arm(
                        session, state=state, prefix=prefix,
                        cand=int(row["cand"]), horizon=resolved, arm=arm_name,
                        recorded_action=recorded_decision_cand(
                            prefix, state.decision_frame))
                    first = next(item for item in payload["arms"]
                                 if int(item["cand"]) == int(row["cand"]))
                    agree = (first.get("trace_sha256") == again.get("trace_sha256")
                             and first.get("outcome") == again.get("outcome")
                             and first.get("first_death_frame")
                             == again.get("first_death_frame"))
                    repeats.append({
                        "index": int(index), "seed": state.seed,
                        "decision_frame": state.decision_frame, "arm": arm_name,
                        "cand": int(row["cand"]),
                        "trace_sha256_first": first.get("trace_sha256"),
                        "trace_sha256_repeat": again.get("trace_sha256"),
                        "outcome_first": first.get("outcome"),
                        "outcome_repeat": again.get("outcome"),
                        "first_death_frame_first": first.get("first_death_frame"),
                        "first_death_frame_repeat": again.get("first_death_frame"),
                        "agree": bool(agree),
                    })
                    cost["repeat_arms"] += 1
        finally:
            session.close()
            shutil.rmtree(data_dir, ignore_errors=True)
        after = session.snapshot()
        for key in ("resets", "engine_frames", "prefix_frames", "branch_frames",
                    "student_forwards"):
            cost[key] = cost.get(key, 0) + int(after[key] - before[key])
        for key in ("reset_s", "prefix_s", "student_s", "encode_s", "branch_s"):
            cost[key] = round(cost.get(key, 0.0) + float(after[key] - before[key]), 3)
    wall = time.perf_counter() - started_all
    state_payloads.sort(key=lambda item: int(item["index"]))
    cost["states"] = len(state_payloads)
    cost["wall_s"] = round(wall, 3)
    cost["arms"] = sum(int(payload.get("arms_run") or 0) for payload in state_payloads)
    cost["ms_per_arm"] = (round(1000.0 * wall / cost["arms"], 2)
                          if cost["arms"] else None)
    cost["env_fps"] = (round(cost["engine_frames"] / wall, 2) if wall else None)
    cost["ms_per_frame"] = (round(1000.0 * wall / cost["engine_frames"], 3)
                            if cost["engine_frames"] else None)
    cost["ms_per_student_forward"] = (
        round(1000.0 * cost["student_s"] / cost["student_forwards"], 3)
        if cost["student_forwards"] else None)
    cost["predicted"] = estimate_contrast_cost(
        selected, arms_per_state=CONTRAST_ARMS_REQUIRED, horizon=resolved)
    cost["teacher_queries_expected"] = 0
    failures: list[dict[str, Any]] = []
    for payload in state_payloads:
        unknown = [arm for arm in payload["arms"] if arm.get("outcome") == "unknown"]
        if unknown or not payload.get("complete"):
            failures.append({
                "state": payload["index"], "seed": payload["seed"],
                "decision_frame": payload["decision_frame"],
                "unknown_arms": [{"arm": arm.get("arm"), "cand": arm.get("cand"),
                                  "error": arm.get("error")} for arm in unknown],
                "prefix_hash_mismatches": payload.get("prefix_hash_mismatches"),
                "arms_run": payload.get("arms_run"),
            })
    agreement = {
        "pairs": sum(1 for row in repeats if row.get("agree") is not None),
        "agreed": sum(1 for row in repeats if row.get("agree")),
        "rows": repeats,
        "note": ("the same (state, arm) run twice in the same process; the per-frame "
                 "HASH trace digest and the verdict must match"),
    }
    status = "pass" if not failures else "failed"
    report: dict[str, Any] = {
        "schema": CONTRAST_SCHEMA,
        "status": status,
        "exit_code": 0 if status == "pass" else 5,
        "mode": "execute",
        "argv": list(argv or []),
        "shard_tag": run_tag,
        "state_range": list(state_range) if state_range else [0, len(selected)],
        "rollout_policy": ROLLOUT_STUDENT,
        "horizon_frames": resolved,
        "commit_frames": COMMIT_FRAMES,
        "candidates": CANDIDATES,
        "contract": C.CONTRACT_VERSION,
        "arms_per_state_max": arms_per_state,
        "selection": selection,
        "plan": plan,
        "engine": {key: gate.get(key) for key in ("path", "sha256", "expected",
                                                  "match", "role")},
        "student": {
            "path": bundle["path"],
            "sha256": checkpoint.sha256,
            "parameters": int(checkpoint.parameters),
            "arm": checkpoint.arm,
            "device": STUDENT_DEVICE,
            "actuation": ("argmax over the 18 move logits; bomb pinned to 0 and never "
                          "actuated; one forward per two-frame decision"),
            "loader": "tools/rl/v410_student_eval.py::load_v410_checkpoint (read-only)",
        },
        "teacher_reference": {
            "path": reference.get("path"),
            "sha256": reference.get("sha256"),
            "horizons": reference.get("horizons"),
            "source_note": reference.get("source_note"),
        },
        "verified_mask_census": census,
        "provenance": {
            "python": __import__("sys").version.split()[0],
            "cwd": os.getcwd(),
            "host": os.uname().nodename if hasattr(os, "uname") else None,
            "module": "touhou_rl/v420/counterfactual.py",
            "module_sha256": _sha256_file(Path(__file__).resolve()),
            "contracts_sha256": _sha256_file(
                Path(__file__).resolve().with_name("contracts.py")),
            "readonly_inputs": {
                "shard_root": str(shard_root),
                "source_env_root": str(source_env_root),
                "student_trace_dir": str(trace_root),
                "teacher_reference": str(reference.get("path")),
            },
        },
        "states": state_payloads,
        "failures": failures,
        "repeat_agreement": agreement,
        "cost": cost,
        "student_rollout": True,
        "notes": list(CONTRAST_NOTES),
        "engine_started": True,
    }
    report["summary"] = summarise_contrast(report)
    if out is not None:
        _write_json(out, report)
        report["wrote"] = str(out)
    return report
