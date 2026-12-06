"""WP05.3 -- DAgger shard label conversion + the B0 training smoke on S1+DAgger.

This module is the third WP05 stage.  WP05.0 collects ``v410-dagger-shard/1``
shards, WP05.2 (``touhou_rl.v410.dagger.labels``) relabels them into
``labels_v410.jsonl``; this stage **only trains and reports**:

* it validates every converted shard (``shard.json`` vs the conversion summary vs
  the bytes on disk: decisions, frame count, label rows, labels sha256, the three
  obs planes' sha256) and aggregates the six shards' counts;
* it builds one mixed stream out of the **D410-S1 train split** (seeds 1-14, the
  frozen ``bc.SPLIT_SEEDS`` -- the val/test shards are never opened) and the
  converted DAgger rows, with the pre-registered **S1 20 % / DAgger 80 %** sample
  mix.  ``s1_data.parse_label_row`` is the label validator for *both* sources, so
  ``unknown`` can never silently become a negative: the loss is the chosen
  one-hot cross entropy, the only place another candidate appears is the CE
  softmax denominator;
* it trains **B0** (``ProbeNet``, 731,802 parameters) for a **fixed 1,000 steps**
  at batch 128 with AdamW 3e-4 / wd 1e-4 / clip 5.0 / seed 0, on the train split
  only, and records loss / top-1 / macro recall, samples/s and the GPU peak;
* it writes a checkpoint the WP04.3 evaluator accepts (``B0`` probe family,
  ``v410-wp04-bc-arm-checkpoint/1``);
* the ``report`` sub command merges the run JSON and the two dev-episode results
  into the WP05.3 evidence payload, with the B0 baseline (WP04.3) side by side.

What this stage is **not**: it is not the 50k-decision DAgger round, not a
β=0.5 round, not a G410-2 measurement, and not a development score.  Two dev
episodes are a smoke (n=2, no interval).

WP05.12 adds one optional, **default-off** knob on top of exactly this training
run: ``--class-weight-mode {none,invfreq,idle-cap}`` multiplies each row's chosen
one-hot cross entropy by a per-class weight, and ``--idle-target-share`` (0.44)
is the *effective* idle share ``idle-cap`` down-weights candidate 0 to.  The
weights are a loss weighting only: no row is resampled, relabelled, reordered or
dropped, and ``none`` (the default) leaves the model, the streams, the optimiser
and the loss term bit-for-bit identical to the pre-WP05.12 run.

WP05.13 adds a second optional, **default-off** knob: ``--target-mode
{chosen,tie-nonidle}``.  ``chosen`` (the default) is the pre-WP05.13 target --
``chosen_plan.first_action`` -- and changes nothing.  ``tie-nonidle`` re-labels
**only** the DAgger rows whose chosen action is idle (candidate 0) *and* whose
recovered 18-way score has a non-idle candidate tied for the maximum: the target
becomes a deterministic rotation over that tie set
(:mod:`touhou_rl.v410.dagger.tiebreak`).  Every other row keeps its chosen
action, the S1 half is untouched, and the plan is cross-checked row by row
against the converted labels before a single batch is drawn.  Those re-labelled
targets are **engine-unverified** (the teacher only verified the chosen
candidate), so a ``tie-nonidle`` run is an exploratory test of the tie-break
prior, not a new safe label set.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from touhou_rl.v410.dagger import labels as dagger_labels
from touhou_rl.v410.dagger import tiebreak as dagger_tiebreak
from touhou_rl.v410.student import bc, s1_data
from touhou_rl.v410.student.diagnostics import (
    device_report,
    jsonable,
    resolve_device,
    sha256_file,
    utc_now,
)

# ---------------------------------------------------------------------------
# schemas / defaults / the pre-registered smoke budget
# ---------------------------------------------------------------------------
#: The evidence payload written by ``report``.
SCHEMA_TRAIN = "v410-wp05-dagger-train-smoke/1"
#: The raw run payload written by ``train``.
SCHEMA_RUN = "v410-wp05-dagger-train-run/1"
#: The aggregate label-conversion payload inside the run/evidence.
SCHEMA_LABELS = "v410-wp05-dagger-labels-aggregate/1"
#: The checkpoint schema -- the WP04.2 four-arm writer, so ``v410_student_eval.py``
#: accepts the checkpoint without a new loader.
CHECKPOINT_SCHEMA = "v410-wp04-bc-arm-checkpoint/1"

DEFAULT_SHARDS_ROOT = ".tmp_v410_wp05_round1/shards"
DEFAULT_LABELS_DIR = ".tmp_v410_wp05_train/labels"
DEFAULT_WORKDIR = ".tmp_v410_wp05_train"
DEFAULT_OUT = ".tmp_v410_wp05_train/train_run.json"
DEFAULT_BASELINE_EVAL = "Document/Update/Alpha/v4.1.0/evidence/WP04/eval_smoke.json"
DEFAULT_SHARD_SEEDS: tuple[int, ...] = tuple(range(2000, 2006))
SHARD_PREFIX = "dagger-s0d1seed"

#: The pre-registered smoke budget (fixed, not tuned).
STEPS = 1_000
BATCH_SIZE = 128
LR = 3e-4
WEIGHT_DECAY = 1e-4
GRAD_CLIP = 5.0
TRAIN_SEED = 0
S1_SHARE = 0.2
DAGGER_SHARE = 0.8
#: DAgger decision period: one decision every two frames.
DECISION_FRAMES = 2

#: WP05.12 optional class weighting.  ``none`` is the pre-WP05.12 loss: every
#: training row keeps a per-sample loss weight of exactly 1.0.
CLASS_WEIGHT_MODES: tuple[str, ...] = ("none", "invfreq", "idle-cap")
DEFAULT_CLASS_WEIGHT_MODE = "none"
#: ``WP05.12``: the IDLE_DIAG.md R2 target -- idle at the D410-S1 level
#: (43.96 %) or below instead of the 61.72 % S1+DAgger mix label prior.
DEFAULT_IDLE_TARGET_SHARE = 0.44
#: ``candidate 0`` = focus 0 + move idle (``touhou_rl/v400/gym/actions.py``); the
#: evaluator histogram uses the same index, so ``weights[0]`` is the idle weight.
IDLE_ACTION = 0
#: The class-weight table embedded in the run JSON (and in a weighted checkpoint).
SCHEMA_CLASS_WEIGHT = "v410-wp05-class-weight-table/1"

#: WP05.13 optional label target.  ``chosen`` is the pre-WP05.13
#: ``chosen_plan.first_action`` target; ``tie-nonidle`` re-labels only the idle rows
#: whose recovered score tie set holds a non-idle candidate (see
#: :mod:`touhou_rl.v410.dagger.tiebreak`).
TARGET_MODES: tuple[str, ...] = ("chosen", "tie-nonidle")
DEFAULT_TARGET_MODE = "chosen"

EXIT_OK = 0
EXIT_INPUT_MISSING = 2
EXIT_TRAIN_FAILED = 3


class DaggerTrainError(RuntimeError):
    """A WP05.3 input, loader or training invariant failed (fail closed)."""


class DaggerInputError(DaggerTrainError):
    """A required input (shard, labels, audit, run JSON) is missing."""


# ---------------------------------------------------------------------------
# small JSON helpers
# ---------------------------------------------------------------------------
def _read_json(path: str | Path, *, what: str) -> dict[str, Any]:
    resolved = Path(path)
    try:
        payload = json.loads(resolved.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise DaggerInputError(f"missing {what}: {resolved}") from exc
    except json.JSONDecodeError as exc:
        raise DaggerTrainError(f"{resolved}: not JSON ({exc})") from exc
    if not isinstance(payload, dict):
        raise DaggerTrainError(f"{resolved}: {what} must be a JSON object")
    return payload


def _write_json(path: str | Path, payload: Mapping[str, Any]) -> Path:
    resolved = Path(path)
    resolved.parent.mkdir(parents=True, exist_ok=True)
    resolved.write_text(json.dumps(jsonable(payload), indent=2, ensure_ascii=False) + "\n",
                        encoding="utf-8")
    return resolved


def _positive_int(value: Any, *, what: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise DaggerTrainError(f"{what} must be a positive int, got {value!r}")
    return int(value)


# ---------------------------------------------------------------------------
# shard inventory / label-output validation
# ---------------------------------------------------------------------------
def shard_dir_of(root: str | Path, seed: int) -> Path:
    return Path(root) / f"{SHARD_PREFIX}{int(seed)}"


def shard_dirs(root: str | Path, seeds: Sequence[int] = DEFAULT_SHARD_SEEDS) -> list[Path]:
    """The six (or ``seeds``) shard directories, each required to exist."""

    paths = [shard_dir_of(root, seed) for seed in seeds]
    missing = [str(path) for path in paths if not path.is_dir()]
    if missing:
        raise DaggerInputError(f"missing DAgger shard director(ies): {missing}")
    return paths


def load_shard_meta(shard_dir: str | Path) -> dict[str, Any]:
    """Read and validate one WP05.0 ``shard.json``.

    A shard is usable only when it is a ``v410-dagger-shard/1`` document that
    says ``complete: true``, declares the same decisions/frames as its file
    listing, and has a labels/obs row count equal to ``decisions``.
    """

    path = Path(shard_dir)
    payload = _read_json(path / "shard.json", what="DAgger shard.json")
    schema = payload.get("schema")
    if schema != dagger_labels.SHARD_SCHEMA:
        raise DaggerTrainError(
            f"{path}: shard schema {schema!r} is not {dagger_labels.SHARD_SCHEMA!r}")
    if payload.get("complete") is not True:
        raise DaggerTrainError(
            f"{path}: shard complete={payload.get('complete')!r}; an incomplete shard "
            "may not be trained on")
    decisions = _positive_int(payload.get("decisions"), what=f"{path}: decisions")
    frames_per_decision = payload.get("frames_per_decision", DECISION_FRAMES)
    if int(frames_per_decision) != DECISION_FRAMES:
        raise DaggerTrainError(
            f"{path}: frames_per_decision {frames_per_decision!r} != {DECISION_FRAMES}")
    frames = _positive_int(payload.get("frames"), what=f"{path}: frames")
    if frames != decisions * DECISION_FRAMES:
        raise DaggerTrainError(
            f"{path}: frames {frames} != decisions {decisions} x {DECISION_FRAMES}")
    labels = payload.get("labels") or {}
    if int(labels.get("rows", -1)) != decisions:
        raise DaggerTrainError(
            f"{path}: shard.labels.rows {labels.get('rows')!r} != decisions {decisions}")
    obs = payload.get("obs") or {}
    if obs.get("rows") is not None and int(obs["rows"]) != decisions:
        raise DaggerTrainError(
            f"{path}: shard.obs.rows {obs.get('rows')!r} != decisions {decisions}")
    files = (obs.get("files") or {})
    for name in ("play96x112", "hud", "act_hist"):
        entry = files.get(name) or {}
        if not entry.get("sha256"):
            raise DaggerTrainError(f"{path}: shard.obs.files[{name!r}] has no sha256")
    seed = payload.get("seed")
    if not isinstance(seed, int):
        raise DaggerTrainError(f"{path}: shard seed {seed!r} is not an int")
    return {
        "shard": str(payload.get("name") or path.name),
        "seed": int(seed),
        "stage": int(payload.get("stage", 0)),
        "difficulty": payload.get("difficulty"),
        "beta": payload.get("beta"),
        "decisions": decisions,
        "frames": frames,
        "frames_per_decision": DECISION_FRAMES,
        "labels_sha256": labels.get("sha256"),
        "obs_sha256": {name: (files.get(name) or {}).get("sha256")
                       for name in ("play96x112", "hud", "act_hist")},
        "checkpoint_sha256": (payload.get("checkpoint") or {}).get("sha256"),
        "engine_sha256": (payload.get("engine") or {}).get("sha256"),
        "injection_agreement": (payload.get("injection") or {}).get("agreement"),
        "injection_disagreement": (payload.get("injection") or {}).get("disagreement"),
        "shard_dir": str(path),
    }


def verify_labels_output(shard_dir: str | Path, labels_dir: str | Path,
                         meta: Mapping[str, Any]) -> dict[str, Any]:
    """Cross-check one WP05.2 conversion against the shard it claims to describe.

    The conversion itself already verified the raw labels/obs sha256; what is
    checked here is that *this* conversion describes *this* shard (seed/name/
    decisions) and that the bytes on disk still hash to the recorded digest.
    """

    shard_path = Path(shard_dir)
    out = Path(labels_dir)
    summary_path = out / dagger_labels.SUMMARY_FILE
    labels_path = out / dagger_labels.LABELS_FILE
    summary = _read_json(summary_path, what="WP05.2 conversion summary")
    if summary.get("schema") != dagger_labels.SUMMARY_SCHEMA:
        raise DaggerTrainError(
            f"{summary_path}: schema {summary.get('schema')!r} is not "
            f"{dagger_labels.SUMMARY_SCHEMA!r}")
    source = summary.get("source") or {}
    decisions = int(meta["decisions"])
    if int(source.get("seed", -1)) != int(meta["seed"]):
        raise DaggerTrainError(
            f"{summary_path}: converted seed {source.get('seed')!r} != shard seed "
            f"{meta['seed']}")
    if int(source.get("decisions", -1)) != decisions:
        raise DaggerTrainError(
            f"{summary_path}: converted decisions {source.get('decisions')!r} != "
            f"{decisions}")
    if not labels_path.is_file():
        raise DaggerInputError(f"missing converted labels: {labels_path}")
    output = summary.get("output") or {}
    labels_out = output.get("labels") or {}
    if source.get("shard") is not None and str(source["shard"]) != str(meta["shard"]):
        raise DaggerTrainError(
            f"{summary_path}: converted shard {source['shard']!r} != shard "
            f"{meta['shard']!r}")
    if int(labels_out.get("rows", -1)) != decisions:
        raise DaggerTrainError(
            f"{summary_path}: output rows {labels_out.get('rows')!r} != {decisions}")
    digest = sha256_file(labels_path)
    if labels_out.get("sha256") and labels_out["sha256"] != digest:
        raise DaggerTrainError(
            f"{labels_path}: sha256 {digest} != the conversion summary's "
            f"{labels_out['sha256']}")
    checks = summary.get("checks") or {}
    for key in ("labels_sha256_verified", "obs_sha256_verified"):
        if checks.get(key) is not True:
            raise DaggerTrainError(f"{summary_path}: {key} is not true")
    if int(checks.get("labels_rows", -1)) != decisions:
        raise DaggerTrainError(
            f"{summary_path}: checks.labels_rows {checks.get('labels_rows')!r} != "
            f"{decisions}")
    if int(checks.get("obs_rows", -1)) != decisions:
        raise DaggerTrainError(
            f"{summary_path}: checks.obs_rows {checks.get('obs_rows')!r} != "
            f"{decisions}")
    counts = summary.get("counts") or {}
    query = summary.get("query") or {}
    injection = summary.get("injection") or {}
    return {
        "shard": str(meta["shard"]),
        "seed": int(meta["seed"]),
        "decisions": decisions,
        "frames": int(meta["frames"]),
        "labels": {
            "path": str(labels_path),
            "rows": int(labels_out.get("rows", 0)),
            "bytes": int(labels_out.get("bytes", labels_path.stat().st_size)),
            "sha256": digest,
        },
        "labels_sha_verified": True,
        "obs_sha_verified": True,
        "counts": {
            "decisions": int(counts.get("decisions", 0)),
            "alive": int(counts.get("alive", 0)),
            "dead": int(counts.get("dead", 0)),
            "unknown": int(counts.get("unknown", 0)),
            "model_mismatch": int(counts.get("model_mismatch", 0)),
            "injected_decisions": int(counts.get("injected_decisions", 0)),
            "teacher_student_agreement": int(counts.get("teacher_student_agreement", 0)),
            "teacher_student_disagreement": int(
                counts.get("teacher_student_disagreement", 0)),
        },
        "query": {
            "verified_candidates": int(query.get("verified_candidates", 0)),
            "candidate_grid": int(query.get("candidate_grid", 0)),
            "candidate_coverage": float(query.get("candidate_coverage", 0.0)),
        },
        "injection": {
            "injected": int(injection.get("injected", 0)),
            "agreement": int(injection.get("agreement", 0)),
            "disagreement": int(injection.get("disagreement", 0)),
        },
        "calibration": {
            "tolerance": (summary.get("calibration") or {}).get("tolerance"),
            "tolerance_source": (summary.get("calibration") or {}).get("tolerance_source"),
            "horizon": (summary.get("calibration") or {}).get("horizon"),
        },
        "not_claimed": list(summary.get("not_claimed") or []),
        "summary_path": str(summary_path),
    }


def aggregate_labels(per_shard: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Sum the per-shard conversion counts into the evidence block."""

    if not per_shard:
        raise DaggerTrainError("no converted shard to aggregate")
    total = {"shards": len(per_shard), "decisions": 0, "frames": 0, "alive": 0,
             "dead": 0, "unknown": 0, "model_mismatch": 0, "injected": 0,
             "agreement": 0, "disagreement": 0, "verified_candidates": 0,
             "candidate_grid": 0}
    for entry in per_shard:
        total["decisions"] += int(entry["counts"]["decisions"])
        total["frames"] += int(entry["frames"])
        total["alive"] += int(entry["counts"]["alive"])
        total["dead"] += int(entry["counts"]["dead"])
        total["unknown"] += int(entry["counts"]["unknown"])
        total["model_mismatch"] += int(entry["counts"]["model_mismatch"])
        total["injected"] += int(entry["injection"]["injected"])
        total["agreement"] += int(entry["injection"]["agreement"])
        total["disagreement"] += int(entry["injection"]["disagreement"])
        total["verified_candidates"] += int(entry["query"]["verified_candidates"])
        total["candidate_grid"] += int(entry["query"]["candidate_grid"])
    if total["decisions"] != sum(int(entry["decisions"]) for entry in per_shard):
        raise DaggerTrainError("aggregate decisions disagree with the per-shard rows")
    total["candidate_coverage"] = (total["verified_candidates"] / total["candidate_grid"]
                                   if total["candidate_grid"] else 0.0)
    total["agreement_rate"] = (total["agreement"] / total["injected"]
                               if total["injected"] else 0.0)
    total["tolerance"] = sorted({entry["calibration"]["tolerance"] for entry in per_shard},
                                key=lambda value: (value is None, value))
    total["horizon"] = sorted({entry["calibration"]["horizon"] for entry in per_shard},
                              key=lambda value: (value is None, value))
    return {"schema": SCHEMA_LABELS, "totals": total,
            "shards": [dict(entry) for entry in per_shard]}


# ---------------------------------------------------------------------------
# DAgger shard refs + label rows
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class DaggerShardRef:
    """A converted DAgger shard: the planes in the shard, the labels elsewhere.

    The field names mirror :class:`touhou_rl.v410.student.s1_data.ShardRef` so the
    WP04 readers (``ShardPlanes``, ``pack_batch``) can be reused unchanged; the
    class deliberately does **not** go through ``ShardRef.__post_init__``, whose
    seed policy only allows the D410-S1 corpus seeds 1-20.
    """

    shard: str
    seed: int
    stage: int
    decisions: int
    obs_dir: Path
    labels_path: Path


def read_dagger_targets(ref: DaggerShardRef
                        ) -> tuple[list[tuple[str, int]], np.ndarray, np.ndarray,
                                   dict[str, Any]]:
    """Parse one converted shard into ``(keys, targets, bombs, diagnostics)``.

    Each row goes through :func:`touhou_rl.v410.student.s1_data.parse_label_row`,
    the same validator the D410-S1 loader uses, after the DAgger row kind
    (``dagger-label``) is checked.  A row without ``chosen_plan`` has no target
    and is **excluded and counted**, never mapped onto a class; ``unknown``
    candidates never enter the target at all.
    """

    keys: list[tuple[str, int]] = []
    targets: list[int] = []
    bombs: list[int] = []
    rows = 0
    chosen_verified = 0
    verified_candidates = 0
    dead_candidates = 0
    unknown_candidates = 0
    with open(ref.labels_path, "r", encoding="utf-8") as handle:
        for index, line in enumerate(handle):
            text = line.strip()
            if not text:
                raise DaggerTrainError(
                    f"{ref.labels_path}:{index + 1}: blank line in labels_v410.jsonl")
            try:
                payload = json.loads(text)
            except json.JSONDecodeError as exc:
                raise DaggerTrainError(
                    f"{ref.labels_path}:{index + 1}: not JSON ({exc})") from exc
            if payload.get("kind") != "dagger-label":
                raise DaggerTrainError(
                    f"{ref.labels_path}:{index + 1}: kind {payload.get('kind')!r} is "
                    "not a converted DAgger label row")
            try:
                sample = s1_data.parse_label_row(payload, shard=ref.shard,
                                                 seed=ref.seed, row=index)
            except s1_data.S1DataError as exc:
                raise DaggerTrainError(
                    f"{ref.labels_path}:{index + 1}: {exc}") from exc
            if sample.bomb not in (0, 1):
                raise DaggerTrainError(
                    f"{ref.labels_path}:{index + 1}: bomb {sample.bomb!r} is not 0/1")
            rows += 1
            verified_candidates += sample.n_verified
            dead_candidates += int(sample.dead_mask.sum())
            unknown_candidates += int(sample.unknown_mask.sum())
            chosen_verified += int(sample.chosen_verified)
            if sample.chosen >= 0:
                keys.append((ref.shard, index))
                targets.append(int(sample.chosen))
                bombs.append(int(sample.bomb))
    if rows != ref.decisions:
        raise DaggerTrainError(
            f"{ref.labels_path}: read {rows} rows but shard.json declares "
            f"{ref.decisions} decisions")
    diagnostics = {
        "source": "dagger",
        "shard": ref.shard,
        "seed": int(ref.seed),
        "rows": rows,
        "rows_with_target": len(targets),
        "rows_without_target": rows - len(targets),
        "chosen_verified_rows": chosen_verified,
        "verified_candidates": verified_candidates,
        "dead_candidates": dead_candidates,
        "unknown_candidates": unknown_candidates,
        "target_rule": "chosen_plan.first_action as a one-hot cross entropy",
        "unknown_role": "diagnostic only (never a negative label, never a loss weight)",
    }
    return (keys, np.asarray(targets, dtype=np.int64),
            np.asarray(bombs, dtype=np.float32), diagnostics)


def build_dagger_source(labels_dir: str | Path, shards_root: str | Path,
                        seeds: Sequence[int] = DEFAULT_SHARD_SEEDS
                        ) -> tuple["LabelledSource", dict[str, Any]]:
    """Validate the converted shards and build the DAgger source."""

    refs: list[DaggerShardRef] = []
    metas: list[dict[str, Any]] = []
    summaries: list[dict[str, Any]] = []
    for path in shard_dirs(shards_root, seeds):
        meta = load_shard_meta(path)
        if meta["seed"] not in set(int(seed) for seed in seeds):
            raise DaggerTrainError(
                f"{path}: shard.json seed {meta['seed']} is not one of {list(seeds)}")
        summary_dir = Path(labels_dir) / path.name
        summary = verify_labels_output(path, summary_dir, meta)
        metas.append(meta)
        summaries.append(summary)
        refs.append(DaggerShardRef(
            shard=str(meta["shard"]), seed=int(meta["seed"]),
            stage=int(meta["stage"]), decisions=int(meta["decisions"]),
            obs_dir=path / "obs",
            labels_path=summary_dir / dagger_labels.LABELS_FILE))
    return (LabelledSource.from_refs("dagger", refs, read_dagger_targets,
                                     plane_factory=DaggerPlanes),
            aggregate_labels(summaries))


# ---------------------------------------------------------------------------
# sources: mem-mapped planes + one-hot chosen targets
# ---------------------------------------------------------------------------
class DaggerPlanes:
    """Memory-mapped obs-v3 planes of one converted DAgger shard.

    A WP05.0 DAgger shard stores ``hud`` with the training-batch channel axis
    (``(N,1,56,160)``) instead of the D410-S1 ``(N,56,160)`` layout, so the S1
    :class:`~touhou_rl.v410.student.s1_data.ShardPlanes` reader cannot be used
    as-is.  This reader accepts either layout, squeezes the channel axis, and
    otherwise performs the same dtype/shape/row checks.
    """

    HUD_SHAPES = ((1, *s1_data.HUD_SHAPE), s1_data.HUD_SHAPE)

    def __init__(self, ref: DaggerShardRef, *, mmap: bool = True) -> None:
        self.ref = ref
        self.play = self._open(ref.obs_dir / s1_data.PLAY_FILE,
                               (ref.decisions, *s1_data.PLAY_SHAPE), mmap)
        self.hud = self._open_hud(ref.obs_dir / s1_data.HUD_FILE, ref.decisions, mmap)
        self.act_hist = self._open(ref.obs_dir / s1_data.ACT_HIST_FILE,
                                   (ref.decisions, *s1_data.ACT_HIST_SHAPE), mmap)

    @staticmethod
    def _open(path: Path, shape: tuple[int, ...], mmap: bool) -> np.ndarray:
        try:
            array = np.load(path, mmap_mode="r" if mmap else None)
        except (OSError, ValueError) as exc:
            raise DaggerTrainError(f"{path}: not a readable npy ({exc})") from exc
        if array.dtype != np.uint8:
            raise DaggerTrainError(f"{path}: dtype {array.dtype} is not uint8")
        if tuple(array.shape) != shape:
            raise DaggerTrainError(f"{path}: shape {tuple(array.shape)} != {shape}")
        return array

    @classmethod
    def _open_hud(cls, path: Path, decisions: int, mmap: bool) -> np.ndarray:
        try:
            array = np.load(path, mmap_mode="r" if mmap else None)
        except (OSError, ValueError) as exc:
            raise DaggerTrainError(f"{path}: not a readable npy ({exc})") from exc
        if array.dtype != np.uint8:
            raise DaggerTrainError(f"{path}: dtype {array.dtype} is not uint8")
        expected = {f"{decisions}x{shape}" for shape in cls.HUD_SHAPES}
        if tuple(array.shape) not in [(decisions, *shape) for shape in cls.HUD_SHAPES]:
            raise DaggerTrainError(
                f"{path}: shape {tuple(array.shape)} is neither of the accepted hud "
                f"layouts {sorted(expected)}")
        return array

    def take(self, rows: Sequence[int]) -> dict[str, np.ndarray]:
        indices = np.asarray([int(entry) for entry in rows], dtype=np.int64)
        if indices.size and (indices.min() < 0 or indices.max() >= self.ref.decisions):
            raise DaggerTrainError(
                f"{self.ref.shard}: row indices out of range "
                f"[{int(indices.min())}, {int(indices.max())}] for "
                f"{self.ref.decisions} decisions")
        hud = np.asarray(self.hud[indices], dtype=np.uint8)
        if hud.ndim == 4 and hud.shape[1] == 1:
            hud = hud[:, 0]
        return {
            "play": np.asarray(self.play[indices], dtype=np.uint8),
            "hud": hud,
            "act_hist": np.asarray(self.act_hist[indices], dtype=np.uint8),
        }


@dataclass
class LabelledSource:
    """One label source (D410-S1 train split or the converted DAgger shards)."""

    name: str
    refs: list[Any]
    keys: list[tuple[str, int]]
    targets: np.ndarray
    bombs: np.ndarray
    diagnostics: dict[str, Any]
    plane_factory: Any = s1_data.ShardPlanes
    _shard_pos: np.ndarray = field(init=False, repr=False)
    _rows: np.ndarray = field(init=False, repr=False)
    _planes: dict[str, Any] = field(init=False, repr=False, default_factory=dict)

    def __post_init__(self) -> None:
        if not self.refs:
            raise DaggerTrainError(f"source {self.name!r} has no shard")
        if not self.keys:
            raise DaggerTrainError(f"source {self.name!r} has no row with a target")
        if self.targets.shape[0] != len(self.keys):
            raise DaggerTrainError(f"source {self.name!r}: keys/targets length mismatch")
        positions = {ref.shard: index for index, ref in enumerate(self.refs)}
        try:
            self._shard_pos = np.asarray([positions[shard] for shard, _ in self.keys],
                                         dtype=np.int64)
        except KeyError as exc:  # pragma: no cover - constructed above
            raise DaggerTrainError(f"source {self.name!r}: unknown shard {exc}") from exc
        self._rows = np.asarray([row for _, row in self.keys], dtype=np.int64)

    @classmethod
    def from_refs(cls, name: str, refs: Sequence[Any], reader,
                  *, plane_factory: Any = s1_data.ShardPlanes) -> "LabelledSource":
        keys: list[tuple[str, int]] = []
        targets: list[np.ndarray] = []
        bombs: list[np.ndarray] = []
        parts: list[Mapping[str, Any]] = []
        for ref in refs:
            shard_keys, shard_targets, shard_bombs, diagnostics = reader(ref)
            keys.extend(shard_keys)
            targets.append(shard_targets)
            bombs.append(shard_bombs)
            parts.append(diagnostics)
        merged: dict[str, Any] = {"per_shard": [dict(part) for part in parts],
                                  "rows": 0, "rows_with_target": 0,
                                  "rows_without_target": 0, "unknown_candidates": 0,
                                  "dead_candidates": 0, "verified_candidates": 0,
                                  "chosen_verified_rows": 0}
        for part in parts:
            for key in ("rows", "rows_with_target", "rows_without_target",
                        "unknown_candidates", "dead_candidates",
                        "verified_candidates", "chosen_verified_rows"):
                merged[key] += int(part.get(key, 0))
        merged["note"] = ("unknown candidates are diagnostics only: the target is the "
                          "chosen one-hot action, never an unknown negative")
        return cls(name=str(name), refs=list(refs), keys=keys,
                   targets=np.concatenate(targets), bombs=np.concatenate(bombs),
                   diagnostics=merged, plane_factory=plane_factory)

    def __len__(self) -> int:
        return int(self.targets.shape[0])

    @property
    def seeds(self) -> tuple[int, ...]:
        return tuple(int(ref.seed) for ref in self.refs)

    def planes(self, shard: str) -> Any:
        if shard not in self._planes:
            ref = next((item for item in self.refs if item.shard == shard), None)
            if ref is None:  # pragma: no cover - constructed above
                raise DaggerTrainError(f"source {self.name!r}: unknown shard {shard!r}")
            self._planes[shard] = self.plane_factory(ref, mmap=True)
        return self._planes[shard]

    def gather(self, index: np.ndarray) -> dict[str, np.ndarray]:
        """Rows -> the obs-v3 normalised float32 planes + int64 targets."""

        indices = np.asarray(index, dtype=np.int64)
        if indices.ndim != 1:
            raise DaggerTrainError("gather expects a 1-D index array")
        if indices.size and (indices.min() < 0 or indices.max() >= len(self)):
            raise DaggerTrainError(f"source {self.name!r}: row index out of range")
        count = int(indices.size)
        play = np.empty((count, *s1_data.PLAY_SHAPE), dtype=np.uint8)
        hud = np.empty((count, *s1_data.HUD_SHAPE), dtype=np.uint8)
        hist = np.empty((count, *s1_data.ACT_HIST_SHAPE), dtype=np.uint8)
        positions = self._shard_pos[indices]
        rows = self._rows[indices]
        for position in np.unique(positions):
            mask = positions == position
            arrays = self.planes(self.refs[int(position)].shard).take(
                rows[mask].tolist())
            play[mask] = arrays["play"]
            hud[mask] = arrays["hud"]
            hist[mask] = arrays["act_hist"]
        packed = s1_data.pack_batch(play, hud, hist)
        return {
            "play": packed["play"],
            "hud": packed["hud"],
            "act_hist": packed["act_hist"],
            "target": self.targets[indices],
            "bomb": self.bombs[indices],
        }

    def summary(self) -> dict[str, Any]:
        return {
            "source": self.name,
            "samples": len(self),
            "seeds": sorted(self.seeds),
            "shards": [ref.shard for ref in self.refs],
            "target_counts": {str(action): int(count) for action, count in
                              enumerate(np.bincount(self.targets, minlength=s1_data.N_ACTIONS))
                              if int(count) > 0},
            "majority_baseline_top1": (
                float(np.bincount(self.targets, minlength=s1_data.N_ACTIONS).max()
                      / max(1, len(self)))),
            "label_diagnostics": dict(self.diagnostics),
        }


def build_s1_source(audit_path: str | Path, *, repo_root: str | Path) -> LabelledSource:
    """The D410-S1 **train** split (seeds 1-14); val/test shards are never opened."""

    refs = s1_data.load_shards(audit_path, repo_root=repo_root,
                               seeds=bc.SPLIT_SEEDS["train"])
    return LabelledSource.from_refs("s1_train", refs, _read_s1_targets)


def _read_s1_targets(ref: Any) -> tuple[list[tuple[str, int]], np.ndarray,
                                        np.ndarray, dict[str, Any]]:
    rows = s1_data.read_label_rows(ref)
    keys: list[tuple[str, int]] = []
    targets: list[int] = []
    bombs: list[int] = []
    for index, sample in enumerate(rows):
        if sample.bomb not in (0, 1):
            raise DaggerTrainError(f"{ref.shard}:{index}: bomb {sample.bomb!r} is not 0/1")
        if sample.chosen >= 0:
            keys.append((ref.shard, index))
            targets.append(int(sample.chosen))
            bombs.append(int(sample.bomb))
    diagnostics = {
        "source": "s1_train",
        "shard": ref.shard,
        "seed": int(ref.seed),
        "rows": len(rows),
        "rows_with_target": len(targets),
        "rows_without_target": len(rows) - len(targets),
        "chosen_verified_rows": int(sum(sample.chosen_verified for sample in rows)),
        "verified_candidates": int(sum(sample.n_verified for sample in rows)),
        "dead_candidates": int(sum(int(sample.dead_mask.sum()) for sample in rows)),
        "unknown_candidates": int(sum(int(sample.unknown_mask.sum()) for sample in rows)),
        "target_rule": "chosen_plan.first_action as a one-hot cross entropy",
        "unknown_role": "diagnostic only (never a negative label, never a loss weight)",
    }
    return (keys, np.asarray(targets, dtype=np.int64),
            np.asarray(bombs, dtype=np.float32), diagnostics)


# ---------------------------------------------------------------------------
# the pre-registered mix
# ---------------------------------------------------------------------------
def s1_rows_for_step(step: int, steps: int, batch_size: int, share: float) -> int:
    """Cumulative allocation: exactly ``round(steps*batch*share)`` S1 rows in total.

    ``floor((step+1)*batch*share) - floor(step*batch*share)`` keeps every step
    within one row of ``batch*share`` and the run total exact, so a 1,000 x 128
    smoke consumes exactly 25,600 S1 / 102,400 DAgger samples (20 % / 80 %).
    """

    if steps < 1 or batch_size < 1:
        raise DaggerTrainError("steps and batch_size must be positive")
    if not 0.0 < float(share) < 1.0:
        raise DaggerTrainError(f"s1 share must be in (0,1), got {share!r}")
    if not 0 <= int(step) < int(steps):
        raise DaggerTrainError(f"step {step} is outside [0,{steps})")
    scaled = int(batch_size) * float(share)
    high = int(math.floor((int(step) + 1) * scaled))
    low = int(math.floor(int(step) * scaled))
    return int(high - low)


class ShuffledStream:
    """A deterministic epoch-shuffled cursor over one source's rows."""

    def __init__(self, source: LabelledSource, *, seed: int) -> None:
        self.source = source
        self.seed = int(seed)
        self.epoch = 0
        self.order: np.ndarray = np.empty(0, dtype=np.int64)
        self.cursor = 0
        self.epochs_started = 0
        self._refill()

    def _refill(self) -> None:
        generator = np.random.default_rng(
            (self.seed * 1_000_003 + self.epoch * 7919) % (2 ** 31 - 1))
        self.order = generator.permutation(len(self.source)).astype(np.int64)
        self.cursor = 0
        self.epoch += 1
        self.epochs_started += 1

    def take(self, count: int) -> np.ndarray:
        if count < 0:
            raise DaggerTrainError(f"cannot take {count} rows")
        chunks: list[np.ndarray] = []
        remaining = int(count)
        while remaining > 0:
            if self.cursor >= self.order.size:
                self._refill()
            take = min(remaining, int(self.order.size - self.cursor))
            chunks.append(self.order[self.cursor:self.cursor + take])
            self.cursor += take
            remaining -= take
        if not chunks:
            return np.empty(0, dtype=np.int64)
        return np.concatenate(chunks)


# ---------------------------------------------------------------------------
# optional class weights (WP05.12): loss weights only, no resampling
# ---------------------------------------------------------------------------
def expected_mix_counts(s1_counts: np.ndarray, dagger_counts: np.ndarray, *,
                        s1_samples: int, dagger_samples: int) -> np.ndarray:
    """The expected 18-way label counts of the sampled S1+DAgger stream.

    Both streams are epoch-shuffled draws *without* replacement until an epoch is
    exhausted, so over a fixed-step run a source's expected class counts are its
    own class counts scaled by ``samples / rows``.  ``s1_samples + dagger_samples``
    is exactly the number of rows the run consumes, which makes this the label
    prior the loss sees -- the quantity a class weight has to be derived from.
    """

    s1 = np.asarray(s1_counts, dtype=np.float64)
    dagger = np.asarray(dagger_counts, dtype=np.float64)
    if s1.shape != dagger.shape:
        raise DaggerTrainError(
            f"S1/DAgger class-count vectors differ: {s1.shape} vs {dagger.shape}")
    if s1.ndim != 1 or s1.size < 2:
        raise DaggerTrainError(
            f"class counts must be a 1-D vector with >= 2 classes, got {s1.shape}")
    for name, values in (("s1", s1), ("dagger", dagger)):
        if not np.all(np.isfinite(values)) or np.any(values < 0):
            raise DaggerTrainError(f"{name} class counts must be finite and >= 0")
    s1_samples = int(s1_samples)
    dagger_samples = int(dagger_samples)
    if s1_samples < 0 or dagger_samples < 0:
        raise DaggerTrainError("s1/dagger sample counts must be >= 0")
    if s1_samples + dagger_samples <= 0:
        raise DaggerTrainError("the mix has no sample to weight")
    expected = np.zeros_like(s1)
    for name, values, samples in (("s1", s1, s1_samples), ("dagger", dagger,
                                                           dagger_samples)):
        total = float(values.sum())
        if samples and total <= 0:
            raise DaggerTrainError(f"{name} has {samples} samples but no labelled row")
        if samples:
            expected += values * (float(samples) / total)
    return expected


def class_weight_table(counts: Sequence[float], *,
                       mode: str = DEFAULT_CLASS_WEIGHT_MODE,
                       idle_target_share: float = DEFAULT_IDLE_TARGET_SHARE,
                       idle_action: int = IDLE_ACTION,
                       n_actions: int | None = None) -> dict[str, Any]:
    """Label prior -> one per-class loss weight, plus the implied class share.

    ``none`` returns all-ones weights (``applied: false``).  ``invfreq`` sets the
    multiplier to ``1 / prior`` for every class that has a label, so every present
    class gets the same *implied* share.  ``idle-cap`` keeps the other classes at
    1.0 and solves the idle multiplier ``λ`` from
    ``λ·p_idle / (λ·p_idle + 1 - p_idle) == idle_target_share``, i.e.

    ``λ = t·(1 - p_idle) / (p_idle·(1 - t))``,

    which is a *down*-weight (``λ < 1``) and is refused when the target is not
    below the label prior.  Every mode is then divided by
    ``sum_c prior_c · multiplier_c`` so the sample-weighted mean weight is exactly
    1: the loss keeps the unweighted run's scale and only the *relative* class
    emphasis changes.

    Weights never touch the data: this table is a ``weights[target]`` lookup on
    the chosen one-hot cross entropy.
    """

    if str(mode) not in CLASS_WEIGHT_MODES:
        raise DaggerTrainError(
            f"class weight mode {mode!r} is not one of {list(CLASS_WEIGHT_MODES)}")
    action_count = int(s1_data.N_ACTIONS if n_actions is None else n_actions)
    if action_count < 2:
        raise DaggerTrainError(f"class weight table needs >= 2 classes, got {action_count}")
    if (isinstance(idle_action, bool) or not isinstance(idle_action, int)
            or not 0 <= idle_action < action_count):
        raise DaggerTrainError(
            f"idle action {idle_action!r} is not a class index in [0,{action_count})")
    share = float(idle_target_share)
    if not 0.0 < share < 1.0:
        raise DaggerTrainError(
            f"idle target share must be in (0,1), got {idle_target_share!r}")
    values = np.asarray(counts, dtype=np.float64)
    if values.ndim != 1 or values.size != action_count:
        raise DaggerTrainError(
            f"class weight table expects {action_count} counts, got shape {values.shape}")
    if not np.all(np.isfinite(values)) or np.any(values < 0):
        raise DaggerTrainError("class counts must be finite and >= 0")
    total = float(values.sum())
    if total <= 0:
        raise DaggerTrainError("class weight table needs at least one labelled row")

    prior = values / total
    multipliers = np.ones(action_count, dtype=np.float64)
    target_share: float | None = None
    if mode == "invfreq":
        multipliers[:] = 0.0
        present = prior > 0.0
        multipliers[present] = 1.0 / prior[present]
    elif mode == "idle-cap":
        idle_prior = float(prior[idle_action])
        if idle_prior <= 0.0:
            raise DaggerTrainError(
                "idle-cap needs idle rows; the idle class has no label in this mix")
        if share >= idle_prior:
            raise DaggerTrainError(
                f"idle-cap only down-weights idle: target share {share} is not below "
                f"the label prior {idle_prior:.6f}")
        multipliers[idle_action] = (share * (1.0 - idle_prior)
                                    / (idle_prior * (1.0 - share)))
        target_share = share
    normaliser = float((prior * multipliers).sum())
    if not np.isfinite(normaliser) or normaliser <= 0.0:
        raise DaggerTrainError(f"the class weight normaliser is {normaliser!r}")
    # ``none`` keeps the multipliers (exactly 1.0) instead of dividing by the
    # round-off-sized normaliser, so the default table is literally all ones.
    weights = multipliers if mode == "none" else multipliers / normaliser
    implied = weights * prior
    implied = implied / float(implied.sum())
    if mode == "idle-cap":
        if abs(float(implied[idle_action]) - share) > 1e-9:  # pragma: no cover
            raise DaggerTrainError(
                "internal: idle-cap did not reach the requested target share")
    return {
        "schema": SCHEMA_CLASS_WEIGHT,
        "mode": str(mode),
        "applied": str(mode) != "none",
        "idle_action": int(idle_action),
        "idle_label": "idle (candidate 0: focus 0 + move 0)",
        "idle_target_share": target_share,
        "n_actions": action_count,
        "rows": int(round(total)),
        "counts": [int(round(value)) for value in values],
        "label_prior": [round(float(value), 6) for value in prior],
        "idle_prior": float(prior[idle_action]),
        "multipliers": [round(float(value), 9) for value in multipliers],
        "weights": [round(float(value), 9) for value in weights],
        "implied_share": [round(float(value), 9) for value in implied],
        "idle_weight": float(weights[idle_action]),
        "idle_implied_share": float(implied[idle_action]),
        "mean_sample_weight": float((prior * weights).sum()),
        "normalisation": ("weights = multipliers / sum_c(prior_c * multiplier_c), so "
                          "sum_c(prior_c * weights_c) == 1: the mean per-sample loss "
                          "weight is 1 and the loss scale is comparable to "
                          "--class-weight-mode none"),
        "loss": ("per-row chosen one-hot CE times weights[target], normalised by the "
                 "batch's weight mass sum_i weights[target_i] (a weighted mean)"),
        "rules": {
            "resampling": "none",
            "relabelling": "none",
            "row_order": "unchanged",
            "rows_dropped": 0,
            "note": ("the class weight is a loss weight only; the streams, the shuffle, "
                     "the batch composition and the labels are the pre-WP05.12 ones"),
        },
        "not_claimed": [
            "a class weight is not new data: it cannot add a state the corpus "
            "never visited and it cannot change a teacher label",
            "it is not G410-2 and not a development score: the 20 dev episodes "
            "stay descriptive",
        ],
    }


def class_weighted_ce(logits: torch.Tensor, onehot: torch.Tensor,
                      target: torch.Tensor, weights: torch.Tensor
                      ) -> tuple[torch.Tensor, dict[str, float]]:
    """The chosen one-hot CE with ``weights[target]``, as a weighted mean.

    ``sum_i w[y_i] * CE_i / sum_i w[y_i]``: the denominator is the batch's weight
    mass, so the loss scale does not follow the batch's class mix, and because the
    table has a sample-weighted mean of 1 it is on the unweighted CE's scale.
    """

    per_row = F.cross_entropy(logits, onehot, reduction="none")
    row_weight = weights.gather(0, target.to(dtype=torch.long))
    mass = row_weight.sum()
    if float(mass) <= 0.0:  # pragma: no cover - the table has a positive mass
        raise DaggerTrainError("a batch has zero class-weight mass")
    total = (per_row * row_weight).sum() / mass
    parts = {"ce": float(total.detach()),
             "unweighted_ce": float(per_row.mean().detach()),
             "bomb_bce": 0.0,
             "bomb_aux_weight": 0.0,
             "total": float(total.detach())}
    return total, parts


# ---------------------------------------------------------------------------
# training
# ---------------------------------------------------------------------------
def _gpu_peak(device: torch.device) -> dict[str, Any]:
    if device.type != "cuda":
        return {"device": str(device), "cuda": False,
                "peak_memory_note": "CPU run: torch.cuda memory counters are empty"}
    allocated = int(torch.cuda.max_memory_allocated(device))
    reserved = int(torch.cuda.max_memory_reserved(device))
    return {
        "device": str(device),
        "cuda": True,
        "device_name": torch.cuda.get_device_name(device),
        "max_memory_allocated_mib": round(allocated / (1024 ** 2), 2),
        "max_memory_reserved_mib": round(reserved / (1024 ** 2), 2),
        "total_memory_mib": round(
            torch.cuda.get_device_properties(device).total_memory / (1024 ** 2), 2),
        "peak_memory_note": ("torch.cuda.max_memory_{allocated,reserved} over this "
                             "run; reset immediately before the first step"),
    }


def _chosen_onehot(targets: np.ndarray) -> np.ndarray:
    return bc.one_hot_targets(np.asarray(targets, dtype=np.int64))


def _checkpoint_payload(model: torch.nn.Module, *, steps: int, batch_size: int,
                        samples: Mapping[str, int], metrics: Mapping[str, Any],
                        mix: Mapping[str, Any], config: Mapping[str, Any],
                        seed: int) -> dict[str, Any]:
    spec = bc.formal_arm_spec("B0")
    return {
        "schema": CHECKPOINT_SCHEMA,
        "wp": "WP05.3",
        "created_at": utc_now(),
        "arm": "B0",
        "arm_spec": spec.as_json(),
        "family": spec.family,
        "seed": int(seed),
        "epochs": 1,
        "last_epoch": 1,
        "steps": int(steps),
        "model_class": spec.model_class,
        "model_config": bc.model_config_of(model),
        "parameters": int(bc.parameters_count(model)),
        "state_dict": {key: value.detach().cpu()
                       for key, value in model.state_dict().items()},
        "optimiser": {"name": "AdamW", "lr": LR, "weight_decay": WEIGHT_DECAY,
                      "grad_clip": GRAD_CLIP},
        "split": {
            "method": "frozen seed split (bc.SPLIT_SEEDS)",
            "by": "seed",
            "seeds": {name: list(values) for name, values in bc.SPLIT_SEEDS.items()},
            "counts": {name: len(values) for name, values in bc.SPLIT_SEEDS.items()},
            "train_only": True,
            "val_read": False,
            "test_read": False,
            "note": ("this smoke reads the D410-S1 train seeds 1-14 only; the val "
                     "and test shards are never opened"),
        },
        "budget": {
            "epochs": 1,
            "batch_size": int(batch_size),
            "steps_per_epoch": int(steps),
            "steps": int(steps),
            "samples_seen": int(sum(samples.values())),
            "samples": dict(samples),
        },
        "metrics": {
            "train": {key: metrics.get(key) for key in
                      ("loss", "top1", "macro_recall", "samples", "steps")},
            "val": {},
        },
        "config": dict(config),
        "data_mix": dict(mix),
    }


def train_smoke(*, shards_root: str | Path = DEFAULT_SHARDS_ROOT,
                labels_dir: str | Path = DEFAULT_LABELS_DIR,
                audit_path: str | Path = bc.DEFAULT_AUDIT,
                repo_root: str | Path = bc.DEFAULT_REPO_ROOT,
                workdir: str | Path = DEFAULT_WORKDIR,
                out: str | Path | None = DEFAULT_OUT,
                steps: int = STEPS, batch_size: int = BATCH_SIZE,
                seed: int = TRAIN_SEED, device: str = "auto",
                s1_share: float = S1_SHARE,
                class_weight_mode: str = DEFAULT_CLASS_WEIGHT_MODE,
                idle_target_share: float = DEFAULT_IDLE_TARGET_SHARE,
                target_mode: str = DEFAULT_TARGET_MODE,
                shard_seeds: Sequence[int] = DEFAULT_SHARD_SEEDS,
                save_checkpoint: bool = True,
                argv: Sequence[str] | None = None,
                log: Any = print) -> dict[str, Any]:
    """Run the fixed-step B0 smoke on the S1+DAgger mix and return the payload."""

    started = time.perf_counter()
    steps = int(steps)
    batch_size = int(batch_size)
    seed = int(seed)
    if steps < 1:
        raise DaggerTrainError(f"steps must be >= 1, got {steps}")
    if batch_size < 1:
        raise DaggerTrainError(f"batch_size must be >= 1, got {batch_size}")
    if not 0.0 < float(s1_share) < 1.0:
        raise DaggerTrainError(f"s1 share must be in (0,1), got {s1_share!r}")
    if str(class_weight_mode) not in CLASS_WEIGHT_MODES:
        raise DaggerTrainError(
            f"class weight mode {class_weight_mode!r} is not one of "
            f"{list(CLASS_WEIGHT_MODES)}")
    if not 0.0 < float(idle_target_share) < 1.0:
        raise DaggerTrainError(
            f"idle target share must be in (0,1), got {idle_target_share!r}")
    if str(target_mode) not in TARGET_MODES:
        raise DaggerTrainError(
            f"target mode {target_mode!r} is not one of {list(TARGET_MODES)}")

    def emit(message: str) -> None:
        if log is not None:
            log(message)

    repo_root = Path(repo_root)
    audit = Path(audit_path)
    if not audit.is_absolute():
        audit = repo_root / audit
    if not audit.is_file():
        raise DaggerInputError(f"missing D410-S1 audit: {audit}")
    workdir = Path(workdir)
    if not Path(shards_root).is_dir():
        raise DaggerInputError(f"missing DAgger shards root: {shards_root}")
    if not Path(labels_dir).is_dir():
        raise DaggerInputError(f"missing converted labels root: {labels_dir} "
                               "(run the WP05.2 CLI first)")

    emit(f"[WP05.3] device={device} steps={steps} batch={batch_size} seed={seed} "
         f"s1_share={s1_share}")
    dagger_source, labels_block = build_dagger_source(labels_dir, shards_root,
                                                      shard_seeds)
    emit(f"[WP05.3] DAgger: {len(dagger_source)} rows with a chosen target from "
         f"{len(dagger_source.refs)} shards")
    # WP05.13: optional tie-break re-targeting.  The raw shard labels -- not the
    # converted ones -- are the source of ``raw_geo_score`` + the shard's own
    # ``teacher.unverified_discount``, so the plan is rebuilt here and then aligned
    # against this source's keys/targets before any batch is drawn.  ``chosen`` (the
    # default) never builds a plan, so the default run is unchanged.
    target_block: dict[str, Any] | None = None
    if str(target_mode) != DEFAULT_TARGET_MODE:
        try:
            plan = dagger_tiebreak.build_overrides(shards_root, shard_seeds)
            new_targets, applied = dagger_tiebreak.apply_to_targets(
                plan, dagger_source.keys, dagger_source.targets)
        except dagger_tiebreak.TieBreakError as exc:
            raise DaggerTrainError(
                f"tie-break re-targeting failed (fail-closed): {exc}") from exc
        target_block = plan.summary()
        target_block["applied"] = applied
        target_block["label_status"] = (
            "exploratory: the tie-break target was never verified by the engine, only "
            "the original chosen candidate was")
        dagger_source.targets = np.asarray(new_targets, dtype=np.int64)
        emit(f"[WP05.3] target mode tie-nonidle: changed "
             f"{applied['changed_rows']}/{applied['matched_rows']} DAgger rows "
             f"({applied['changed_share']:.6f}); target idle share "
             f"{target_block['aggregates']['idle_before']:.6f} -> "
             f"{target_block['aggregates']['idle_after']:.6f}")
    s1_source = build_s1_source(audit, repo_root=repo_root)
    emit(f"[WP05.3] D410-S1 train: {len(s1_source)} rows from seeds "
         f"{s1_source.seeds[0]}-{s1_source.seeds[-1]}")

    # WP05.12: the class weight table.  It reads the two sources' label counts and
    # the fixed-step quota (no RNG, no data change), so ``none`` is a table of ones.
    s1_quota = int(math.floor(steps * batch_size * float(s1_share)))
    dagger_quota = steps * batch_size - s1_quota
    s1_counts = np.bincount(s1_source.targets, minlength=s1_data.N_ACTIONS)
    dagger_counts = np.bincount(dagger_source.targets, minlength=s1_data.N_ACTIONS)
    expected_counts = expected_mix_counts(s1_counts, dagger_counts,
                                          s1_samples=s1_quota,
                                          dagger_samples=dagger_quota)
    weight_block = class_weight_table(expected_counts, mode=class_weight_mode,
                                      idle_target_share=idle_target_share)
    weight_block["prior_counts"] = {
        "source": ("expected class counts of the fixed-step stream: "
                   "s1_quota * s1_frequency + dagger_quota * dagger_frequency"),
        "s1_samples": s1_quota,
        "dagger_samples": dagger_quota,
        "mix_samples": int(steps * batch_size),
        "s1_rows": len(s1_source),
        "dagger_rows": len(dagger_source),
        "s1": [int(value) for value in s1_counts],
        "dagger": [int(value) for value in dagger_counts],
        "expected_mix": [round(float(value), 4) for value in expected_counts],
        "mix_label_prior": [round(float(value), 6)
                            for value in expected_counts / float(expected_counts.sum())],
        "note": ("the loss sees weights[target], so this prior -- not a resampled "
                 "count -- is what the class weight and the implied share describe"),
    }
    emit(f"[WP05.3] class weights: mode={weight_block['mode']} "
         f"idle_prior={weight_block['idle_prior']:.6f} "
         f"idle_weight={weight_block['idle_weight']:.6f} "
         f"idle_implied_share={weight_block['idle_implied_share']:.6f} "
         f"mean_weight={weight_block['mean_sample_weight']:.6f}")

    resolved = resolve_device(str(device))
    if resolved.type == "cuda":
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.cuda.synchronize(resolved)
        torch.cuda.reset_peak_memory_stats(resolved)
    torch.manual_seed(seed)
    np.random.seed(seed % (2 ** 32))
    model = bc.build_model("B0")
    parameter_count = bc.parameters_count(model)
    if parameter_count != bc.B0_PARAMETERS:
        raise DaggerTrainError(
            f"B0 built {parameter_count} parameters, the pre-registration pins "
            f"{bc.B0_PARAMETERS}")
    model.to(resolved)
    optimiser = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    # WP05.12: a lookup table on the device, or ``None`` for the pre-WP05.12 loss.
    class_weights = (torch.as_tensor(
        np.asarray(weight_block["weights"], dtype=np.float32), device=resolved)
        if weight_block["applied"] else None)

    s1_stream = ShuffledStream(s1_source, seed=seed)
    dagger_stream = ShuffledStream(dagger_source, seed=seed)
    shuffle_rng = np.random.default_rng((seed * 1_000_003 + 17) % (2 ** 31 - 1))
    per_step_s1: list[int] = []
    step_losses: list[float] = []
    weighted_step_losses: list[float] = []
    target_hist = np.zeros(s1_data.N_ACTIONS, dtype=np.int64)
    step_seconds: list[float] = []
    grad_pre: list[float] = []
    grad_post: list[float] = []
    data_seconds = 0.0
    conf = {"overall": np.zeros((s1_data.N_ACTIONS, s1_data.N_ACTIONS), dtype=np.int64),
            "s1": np.zeros((s1_data.N_ACTIONS, s1_data.N_ACTIONS), dtype=np.int64),
            "dagger": np.zeros((s1_data.N_ACTIONS, s1_data.N_ACTIONS), dtype=np.int64)}
    ce_sum = {"overall": 0.0, "s1": 0.0, "dagger": 0.0}
    counts = {"overall": 0, "s1": 0, "dagger": 0}
    blocks: list[dict[str, Any]] = []

    def new_block() -> dict[str, Any]:
        return {"steps": 0, "loss": 0.0,
                "s1": {"loss": 0.0, "samples": 0,
                       "conf": np.zeros((s1_data.N_ACTIONS, s1_data.N_ACTIONS),
                                        dtype=np.int64)},
                "dagger": {"loss": 0.0, "samples": 0,
                           "conf": np.zeros((s1_data.N_ACTIONS, s1_data.N_ACTIONS),
                                            dtype=np.int64)}}

    block = new_block()
    model.train()
    train_started = time.perf_counter()
    for step in range(steps):
        step_started = time.perf_counter()
        n_s1 = s1_rows_for_step(step, steps, batch_size, s1_share)
        n_dagger = batch_size - n_s1
        per_step_s1.append(n_s1)
        s1_index = s1_stream.take(n_s1)
        dagger_index = dagger_stream.take(n_dagger)
        gathered = time.perf_counter()
        s1_batch = s1_source.gather(s1_index)
        dagger_batch = dagger_source.gather(dagger_index)
        order = shuffle_rng.permutation(batch_size)
        play = np.concatenate([s1_batch["play"], dagger_batch["play"]])[order]
        hud = np.concatenate([s1_batch["hud"], dagger_batch["hud"]])[order]
        hist = np.concatenate([s1_batch["act_hist"], dagger_batch["act_hist"]])[order]
        target = np.concatenate([s1_batch["target"], dagger_batch["target"]])[order]
        data_seconds += time.perf_counter() - gathered
        tensors = {
            "play": torch.from_numpy(play).to(resolved),
            "hud": torch.from_numpy(hud).to(resolved),
            "act_hist": torch.from_numpy(hist).to(resolved),
            "target": torch.from_numpy(target).to(resolved),
            "onehot": torch.from_numpy(_chosen_onehot(target)).to(resolved),
        }
        logits, bomb_logits = bc.forward_logits(model, tensors)
        if class_weights is None:
            loss, parts = bc.bc_loss(logits, tensors["onehot"], bomb_logits=bomb_logits)
        else:
            if bomb_logits is not None:  # pragma: no cover - B0 has no bomb head
                raise DaggerTrainError(
                    "class weights are implemented for the B0 head only (no bomb head)")
            loss, parts = class_weighted_ce(logits, tensors["onehot"],
                                            tensors["target"], class_weights)
        optimiser.zero_grad(set_to_none=True)
        loss.backward()
        norm_before = bc.grad_norm(model)
        norm_after = bc.clip_gradients(model, GRAD_CLIP) if GRAD_CLIP > 0 else norm_before
        optimiser.step()
        grad_pre.append(float(norm_before))
        grad_post.append(float(norm_after))
        with torch.no_grad():
            nll = F.cross_entropy(logits, tensors["onehot"], reduction="none")
            predicted = logits.argmax(dim=1).cpu().numpy()
            nll_np = nll.cpu().numpy()
        # ``order`` permutes the concatenated batch, so output slot ``i`` holds the
        # row of concatenated position ``order[i]``: positions < n_s1 are S1 rows.
        s1_mask = order < n_s1
        for name, mask in (("overall", np.ones_like(s1_mask)),
                           ("s1", s1_mask), ("dagger", ~s1_mask)):
            if not mask.any():
                continue
            conf[name] += bc.confusion_matrix(predicted[mask], target[mask])
            ce_sum[name] += float(nll_np[mask].sum())
            counts[name] += int(mask.sum())
        block["steps"] += 1
        # ``parts["unweighted_ce"]`` only exists in a weighted run; the reported
        # loss/top1/macroR blocks therefore stay the unweighted chosen one-hot CE.
        block["loss"] += float(parts.get("unweighted_ce", parts["ce"]))
        if class_weights is not None:
            block["weighted_loss"] = (block.get("weighted_loss", 0.0)
                                      + float(parts["ce"]))
        for name, mask in (("s1", s1_mask), ("dagger", ~s1_mask)):
            if not mask.any():
                continue
            block[name]["loss"] += float(nll_np[mask].sum())
            block[name]["samples"] += int(mask.sum())
            block[name]["conf"] += bc.confusion_matrix(predicted[mask], target[mask])
        target_hist += np.bincount(target, minlength=s1_data.N_ACTIONS)
        step_losses.append(float(parts.get("unweighted_ce", parts["ce"])))
        if class_weights is not None:
            weighted_step_losses.append(float(parts["ce"]))
        step_seconds.append(time.perf_counter() - step_started)
        if (step + 1) % 100 == 0 or step == steps - 1:
            entry: dict[str, Any] = {
                "steps": [step + 1 - block["steps"] + 1, step + 1],
                "count": block["steps"],
                "loss": block["loss"] / max(1, block["steps"]),
                "per_source": {},
            }
            if "weighted_loss" in block:
                entry["weighted_loss"] = block["weighted_loss"] / max(1, block["steps"])
            for name in ("s1", "dagger"):
                if block[name]["samples"]:
                    metrics = bc.metrics_from_confusion(
                        block[name]["conf"],
                        loss=block[name]["loss"] / block[name]["samples"])
                    entry["per_source"][name] = {
                        "samples": block[name]["samples"],
                        "loss": metrics["loss"],
                        "top1": metrics["top1"],
                        "macro_recall": metrics["macro_recall"],
                    }
                else:
                    entry["per_source"][name] = {"samples": 0}
            blocks.append(entry)
            block = new_block()
        if (step + 1) % 100 == 0 or step == 0:
            emit(f"[WP05.3] step {step + 1}/{steps} loss {step_losses[-1]:.4f} "
                 f"s1 {n_s1}/dagger {n_dagger} {step_seconds[-1] * 1000:.1f} ms")
    train_seconds = time.perf_counter() - train_started
    if resolved.type == "cuda":
        torch.cuda.synchronize(resolved)
    gpu = _gpu_peak(resolved)
    if counts["overall"] != steps * batch_size:
        raise DaggerTrainError(
            f"consumed {counts['overall']} samples, the fixed budget is "
            f"{steps * batch_size}")

    overall = bc.metrics_from_confusion(conf["overall"],
                                        loss=ce_sum["overall"] / counts["overall"])
    per_source = {}
    for name in ("s1", "dagger"):
        metrics = bc.metrics_from_confusion(conf[name], loss=ce_sum[name] / counts[name])
        per_source[name] = {
            "samples": int(counts[name]),
            "loss": metrics["loss"],
            "top1": metrics["top1"],
            "macro_recall": metrics["macro_recall"],
            "majority_baseline_top1": metrics["majority_baseline_top1"],
            "per_class_recall": metrics["per_class_recall"],
        }
    real_s1 = int(sum(per_step_s1))
    real_dagger = int(steps * batch_size - real_s1)
    weight_phrase = ("per-sample loss weight 1.0" if class_weights is None
                     else "per-class loss weights (class_weight.weights), no resampling")
    mix = {
        "nominal": {"s1": float(s1_share), "dagger": float(1.0 - s1_share)},
        "rule": ("per-step cumulative allocation floor((step+1)*steps*batch*share) - "
                 "floor(step*steps*batch*share) S1 rows; " + weight_phrase + "; "
                 "the batch order is shuffled per step, so the mix is the only source "
                 "signal"),
        "realized": {
            "steps": steps,
            "batch_size": batch_size,
            "samples": int(steps * batch_size),
            "s1_samples": real_s1,
            "dagger_samples": real_dagger,
            "s1_share": real_s1 / float(steps * batch_size),
            "dagger_share": real_dagger / float(steps * batch_size),
            "s1_rows_per_step": {str(count): int(per_step_s1.count(count))
                                 for count in sorted(set(per_step_s1))},
            "sample_weight": 1.0 if class_weights is None else "per-class",
            "class_weight_mode": str(class_weight_mode),
            "s1_stream_epochs": int(s1_stream.epochs_started),
            "dagger_stream_epochs": int(dagger_stream.epochs_started),
        },
        "dataset": {"s1_rows": len(s1_source), "dagger_rows": len(dagger_source)},
    }
    samples_seen = {"s1": real_s1, "dagger": real_dagger}
    metrics_block = {
        "loss": overall["loss"],
        "top1": overall["top1"],
        "macro_recall": overall["macro_recall"],
        "macro_recall_classes": overall["macro_recall_classes"],
        "samples": int(counts["overall"]),
        "steps": steps,
        "loss_first_step": step_losses[0],
        "loss_last_step": step_losses[-1],
        "loss_first_100": float(np.mean(step_losses[:min(100, len(step_losses))])),
        "loss_last_100": float(np.mean(step_losses[-min(100, len(step_losses)):])),
        "per_source": per_source,
        "blocks": blocks,
        "confusion_matrix": overall["confusion_matrix"],
        "confusion_matrix_orientation": overall["confusion_matrix_orientation"],
        "majority_baseline_top1": overall["majority_baseline_top1"],
        "per_class_recall": overall["per_class_recall"],
        "sampled_label_counts": [int(value) for value in target_hist],
        "sampled_label_share": [round(float(value) / max(1, int(target_hist.sum())), 6)
                                for value in target_hist],
        "label_rule": {
            "target": "one_hot(chosen_plan.first_action) cross entropy (B0)",
            "unknown_used_as_negative": False,
            "rows_without_target": {
                "s1": int(s1_source.diagnostics["rows_without_target"]),
                "dagger": int(dagger_source.diagnostics["rows_without_target"]),
            },
            "note": ("chosen one-hot CE only; the other 17 logits appear solely in the "
                     "softmax denominator"),
        },
    }
    if target_block is not None:
        # WP05.13: the target *rule* is no longer the chosen action, so say so here
        # instead of letting the default label_rule text describe this run.
        metrics_block["label_rule"]["target"] = (
            "one_hot(tie_break_target) cross entropy (B0); idle-tied DAgger rows are "
            "re-labelled to a deterministic non-idle member of the teacher's tie set")
        metrics_block["label_rule"]["tie_break_target"] = {
            "rows": int(target_block["rows"]),
            "changed_rows": int(target_block["changed_rows"]),
            "changed_share": float(target_block["changed_share"]),
            "epsilon": float(target_block["rule"]["epsilon"]),
            "discount": float(target_block["rule"]["discount"]),
            "label_status": target_block["label_status"],
        }
        metrics_block["label_rule"]["unchanged"] = (
            "every row whose chosen action is not idle keeps it, and an idle row whose "
            "tie set holds no non-idle candidate keeps idle too")
    if class_weights is not None:
        metrics_block["weighted_loss"] = {
            "objective": ("sum_i weights[target_i] * CE_i / sum_i weights[target_i] "
                          "(the term this run optimised)"),
            "mean": float(np.mean(weighted_step_losses)),
            "first_step": weighted_step_losses[0],
            "last_step": weighted_step_losses[-1],
            "first_100": float(np.mean(weighted_step_losses[:min(100,
                                                                len(weighted_step_losses))])),
            "last_100": float(np.mean(weighted_step_losses[-min(100,
                                                               len(weighted_step_losses)):])),
            "unweighted_counterpart": ("metrics.loss / loss_first_step / loss_last_step "
                                       "/ loss_first_100 / loss_last_100 are the "
                                       "unweighted chosen one-hot CE, so they are "
                                       "comparable with --class-weight-mode none"),
        }
    throughput = {
        "steps": steps,
        "samples_seen": int(counts["overall"]),
        "train_seconds": round(train_seconds, 4),
        "samples_per_second": round(counts["overall"] / train_seconds, 2)
                              if train_seconds > 0 else 0.0,
        "steps_per_second": round(steps / train_seconds, 2) if train_seconds > 0 else 0.0,
        "data_seconds": round(data_seconds, 4),
        "data_fraction": round(data_seconds / train_seconds, 4)
                         if train_seconds > 0 else 0.0,
        "median_step_seconds": round(float(np.median(step_seconds)), 4),
        "max_step_seconds": round(float(np.max(step_seconds)), 4),
        "first_step_seconds": round(float(step_seconds[0]), 4),
    }
    checkpoint: dict[str, Any] | None = None
    if save_checkpoint:
        directory = workdir
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"b0_s0_dagger_step{steps}.pt"
        config = {
            "purpose": "WP05.3 DAgger+S1 B0 training smoke",
            "s1_share": float(s1_share),
            "steps": steps,
            "batch_size": batch_size,
            "seed": seed,
            "optimizer": "AdamW",
            "lr": LR,
            "weight_decay": WEIGHT_DECAY,
            "grad_clip": GRAD_CLIP,
            "train_split_only": True,
        }
        if class_weights is not None:
            # only a weighted run carries the table: a ``none`` checkpoint stays
            # bit-for-bit the pre-WP05.12 payload.
            config["class_weight"] = {
                "mode": weight_block["mode"],
                "idle_target_share": weight_block["idle_target_share"],
                "idle_action": weight_block["idle_action"],
                "weights": weight_block["weights"],
                "idle_weight": weight_block["idle_weight"],
                "idle_implied_share": weight_block["idle_implied_share"],
                "mean_sample_weight": weight_block["mean_sample_weight"],
            }
        if target_block is not None:
            # only a re-targeted run carries the rule: a ``chosen`` checkpoint stays
            # bit-for-bit the pre-WP05.13 payload.
            config["target_mode"] = {
                "mode": str(target_mode),
                "rows": int(target_block["rows"]),
                "changed_rows": int(target_block["changed_rows"]),
                "changed_share": float(target_block["changed_share"]),
                "epsilon": float(target_block["rule"]["epsilon"]),
                "discount": float(target_block["rule"]["discount"]),
                "discount_source": target_block["rule"]["discount_source"],
                "target_rule": target_block["rule"]["target_rule"],
                "label_status": target_block["label_status"],
            }
        checkpoint_metrics = {
            "loss": overall["loss"],
            "top1": overall["top1"],
            "macro_recall": overall["macro_recall"],
            "samples": int(counts["overall"]),
            "steps": steps,
        }
        torch.save(_checkpoint_payload(model, steps=steps, batch_size=batch_size,
                                       samples=samples_seen, metrics=checkpoint_metrics,
                                       mix=mix, config=config, seed=seed), path)
        checkpoint = {
            "path": str(path),
            "bytes": int(path.stat().st_size),
            "sha256": sha256_file(path),
            "schema": CHECKPOINT_SCHEMA,
            "arm": "B0",
            "parameters": parameter_count,
            "format": "torch.save (schema v410-wp04-bc-arm-checkpoint/1)",
            "in_repo": False,
        }
    payload: dict[str, Any] = {
        "schema": SCHEMA_RUN,
        "kind": "dagger-train-run",
        "wp": "WP05.3",
        "version": "4.1.0",
        "generated_at": utc_now(),
        "tool": "python -m touhou_rl.v410.dagger.train",
        "argv": list(sys.argv[1:] if argv is None else argv),
        "device": {**device_report(resolved), "requested": str(device),
                   "runtime_device": str(resolved)},
        "model": {
            "arm": "B0",
            "class": bc.formal_arm_spec("B0").model_class,
            "config": bc.model_config_of(model),
            "parameters": parameter_count,
            "pinned_parameters": bc.B0_PARAMETERS,
        },
        "labels": labels_block,
        "data": {
            "s1_train": s1_source.summary(),
            "dagger": dagger_source.summary(),
            "split": {
                "train_seeds": list(bc.SPLIT_SEEDS["train"]),
                "val_seeds": list(bc.SPLIT_SEEDS["val"]),
                "test_seeds": list(bc.SPLIT_SEEDS["test"]),
                "train_only": True,
                "val_read": False,
                "test_read": False,
            },
        },
        "mix": mix,
        "class_weight": weight_block,
        "budget": {            "steps": steps,
            "batch_size": batch_size,
            "optimizer": "AdamW",
            "lr": LR,
            "weight_decay": WEIGHT_DECAY,
            "grad_clip": GRAD_CLIP,
            "seed": seed,
            "epochs": 1,
            "steps_per_epoch": steps,
        },
        "metrics": metrics_block,
        "grad_norm": {
            "preclip_mean": float(np.mean(grad_pre)),
            "preclip_max": float(np.max(grad_pre)),
            "postclip_mean": float(np.mean(grad_post)),
            "postclip_max": float(np.max(grad_post)),
            "clip": GRAD_CLIP,
        },
        "throughput": throughput,
        "gpu": gpu,
        "checkpoint": checkpoint,
        "elapsed_seconds": round(time.perf_counter() - started, 4),
        "scope": {
            "purpose": "WP05.3 DAgger-labelled B0 smoke (1,000 steps)",
            "formal_50k": False,
            "beta_0.5_round": False,
            "g410_2": False,
            "new_collection": False,
            "game_launched": False,
            "test_split_read": False,
            "val_split_read": False,
            "train_split_only": True,
            "class_weight_mode": str(class_weight_mode),
            "label_resampled": False,
            "labels_changed": False,
        },
        "not_claimed": [
            "not the 50k-decision first DAgger round: this smoke trains 1,000 steps on "
            "the six completed shards (21,000 decisions, ~42 % of the 50k target)",
            "not a β=0.5 round: every shard here used β=1.0 (full teacher injection)",
            "not G410-2: no confirm-split run, no 20-episode protocol, no four-arm matrix",
            "not a development score: the offline metrics are in-sample on the exact "
            "train batches this run consumed, so they are optimisation diagnostics, "
            "not held-out skill",
            "no new data collection and no engine run: the game is never launched by "
            "this module; the two dev episodes are a separate evaluator invocation",
            "one model arm (B0), one seed (0), one fixed step budget (1,000): no "
            "variance estimate and no convergence claim",
            "rows without a chosen plan are excluded, and unknown candidates are never "
            "negative labels; that rule is not a learned preference over unknowns",
            "a class weight is a loss weight only: no row is resampled, relabelled, "
            "reordered or dropped, and it adds no data and no teacher signal",
        ],
    }
    if target_block is not None:
        # WP05.13: only a tie-nonidle run adds these keys, so the default payload is
        # exactly the pre-WP05.13 document.
        payload["target_mode"] = target_block
        payload["scope"]["target_mode"] = str(target_mode)
        payload["scope"]["labels_changed"] = True
        payload["not_claimed"].extend([
            "the tie-nonidle targets are re-labelled, engine-unverified decisions: the "
            "teacher verified only the chosen candidate of each decision, so a tied "
            "direction is not a verified-safe label",
            "the re-targeting is a controlled test of the tie-break prior (WP05.11 "
            "H2), not a teacher preference, not a new dataset and not G410-2",
        ])
    if out is not None:
        payload["out"] = str(_write_json(out, payload))
    return payload


# ---------------------------------------------------------------------------
# evidence assembly
# ---------------------------------------------------------------------------
def _baseline_frames(baseline_path: str | Path) -> dict[str, Any]:
    payload = _read_json(baseline_path, what="WP04.3 baseline eval")
    episodes = payload.get("episodes")
    if not isinstance(episodes, list) or not episodes:
        raise DaggerTrainError(f"{baseline_path}: no episodes list")
    frames: dict[str, int] = {}
    rows: list[dict[str, Any]] = []
    for record in episodes:
        seed = record.get("seed")
        if not isinstance(seed, int):
            raise DaggerTrainError(f"{baseline_path}: an episode has no int seed")
        frames[str(seed)] = int(record.get("frames", -1))
        rows.append({"seed": seed, "frames": int(record.get("frames", -1)),
                     "deaths": record.get("deaths"),
                     "stop_reason": record.get("stop_reason"),
                     "stage_clear": record.get("stage_clear")})
    checkpoint = payload.get("checkpoint") or {}
    return {
        "source": str(baseline_path),
        "checkpoint": {
            "arm": checkpoint.get("arm"),
            "train_seed": checkpoint.get("train_seed"),
            "epochs": checkpoint.get("epochs"),
            "sha256": checkpoint.get("sha256"),
            "parameters": checkpoint.get("parameters"),
        },
        "episodes": rows,
        "frames": frames,
        "suite": payload.get("suite"),
        "note": "WP04.3 B0_s0 baseline (20 epochs on D410-S1) under the same S1N suite",
    }


def build_report(*, run_path: str | Path, eval_path: str | Path,
                 out: str | Path, baseline_path: str | Path = DEFAULT_BASELINE_EVAL,
                 argv: Sequence[str] | None = None) -> dict[str, Any]:
    """Merge the training run and the two dev episodes into the WP05.3 evidence."""

    run = _read_json(run_path, what="WP05.3 train run")
    if run.get("schema") != SCHEMA_RUN:
        raise DaggerTrainError(
            f"{run_path}: schema {run.get('schema')!r} is not {SCHEMA_RUN!r}")
    evaluation = _read_json(eval_path, what="WP04.3/4.4 dev evaluation")
    episodes = evaluation.get("episodes")
    if not isinstance(episodes, list) or len(episodes) != 2:
        raise DaggerTrainError(f"{eval_path}: expected 2 dev episodes, got "
                               f"{len(episodes) if isinstance(episodes, list) else 'n/a'}")
    checkpoint = run.get("checkpoint")
    if not isinstance(checkpoint, dict) or not checkpoint.get("sha256"):
        raise DaggerTrainError(f"{run_path}: no checkpoint sha256 to compare")
    evaluated = evaluation.get("checkpoint") or {}
    if str(evaluated.get("sha256")) != str(checkpoint["sha256"]):
        raise DaggerTrainError(
            f"{eval_path}: evaluated checkpoint sha256 {evaluated.get('sha256')!r} != "
            f"the trained {checkpoint['sha256']!r}")
    dev: list[dict[str, Any]] = []
    for record in episodes:
        seed = record.get("seed")
        if not isinstance(seed, int):
            raise DaggerTrainError(f"{eval_path}: an episode has no int seed")
        error = record.get("error")
        dev.append({
            "seed": seed,
            "frames": int(record.get("frames", -1)),
            "steps": record.get("steps"),
            "deaths": record.get("deaths"),
            "lives_end": record.get("lives_end"),
            "score": record.get("score"),
            "stop_reason": record.get("stop_reason"),
            "stage_clear": bool(record.get("stage_clear")),
            "stage_start": record.get("stage_start"),
            "stage_end": record.get("stage_end"),
            "wall_s": record.get("wall_s"),
            "error": error,
        })
    if {entry["seed"] for entry in dev} != {1000, 1001}:
        raise DaggerTrainError(f"{eval_path}: expected dev seeds 1000,1001, got "
                               f"{sorted(entry['seed'] for entry in dev)}")
    baseline = _baseline_frames(baseline_path)
    delta = {}
    for entry in dev:
        base = baseline["frames"].get(str(entry["seed"]))
        delta[str(entry["seed"])] = (None if base is None
                                     else int(entry["frames"]) - int(base))
    suite = evaluation.get("suite") or {}
    report: dict[str, Any] = {
        "schema": SCHEMA_TRAIN,
        "kind": "dagger-train-smoke",
        "wp": "WP05.3",
        "version": "4.1.0",
        "generated_at": utc_now(),
        "tool": "python -m touhou_rl.v410.dagger.train",
        "argv": list(sys.argv[1:] if argv is None else argv),
        "purpose": ("one B0 training smoke on the six completed DAgger shards mixed "
                    "with the D410-S1 train split (20 %/80 %), plus a 2-episode dev "
                    "check; not the 50k round and not G410-2"),
        "labels": {
            "schema": run["labels"]["schema"],
            "totals": run["labels"]["totals"],
            "shards": [{key: value for key, value in entry.items()
                        if key != "not_claimed"}
                       for entry in run["labels"]["shards"]],
        },
        "shards": [
            {"shard": entry["shard"], "seed": entry["seed"],
             "decisions": entry["decisions"], "frames": entry["frames"],
             "alive": entry["counts"]["alive"], "dead": entry["counts"]["dead"],
             "unknown": entry["counts"]["unknown"],
             "injected": entry["injection"]["injected"],
             "agreement": entry["injection"]["agreement"],
             "disagreement": entry["injection"]["disagreement"],
             "labels_sha256": entry["labels"]["sha256"],
             "labels_sha_verified": entry["labels_sha_verified"],
             "obs_sha_verified": entry["obs_sha_verified"]}
            for entry in run["labels"]["shards"]
        ],
        "decisions": run["labels"]["totals"]["decisions"],
        "frames": run["labels"]["totals"]["frames"],
        "data": run["data"],
        "mix": run["mix"],
        "model": run["model"],
        "budget": run["budget"],
        "train": {
            "metrics": run["metrics"],
            "grad_norm": run["grad_norm"],
            "throughput": run["throughput"],
            "gpu": run["gpu"],
            "elapsed_seconds": run.get("elapsed_seconds"),
        },
        "checkpoint": checkpoint,
        "dev_eval": {
            "source": str(eval_path),
            "schema": evaluation.get("schema"),
            "engine": evaluation.get("engine"),
            "suite": suite,
            "seeds": [entry["seed"] for entry in dev],
            "episodes": dev,
            "n": len(dev),
            "baseline": baseline,
            "delta_frames_vs_baseline": delta,
            "not_a_development_score": True,
            "is_a_gate": False,
            "ci_reportable": False,
            "note": ("n=2 dev episodes; no interval, no ranking, no pass/fail. The "
                     "baseline is the WP04.3 B0_s0 checkpoint on the same S1N suite."),
        },
        "scope": run["scope"],
        "not_claimed": list(run["not_claimed"]) + [
            "the 2-episode dev result is not a development score and not a gate: n=2 "
            "has no interval and cannot rank arms",
            "the comparison with the WP04.3 B0_s0 checkpoint is descriptive only: the "
            "two checkpoints differ in data mix and step budget, so a frame-count "
            "delta is not an effect estimate",
        ],
        "limits": [
            "one arm (B0), one training seed (0), 1,000 steps: no variance estimate",
            "β=1.0 shards only: the β=0.5 second round is not run here",
            "21,000 of the 50,000 planned DAgger decisions (~42 %)",
            "offline metrics are in-sample train-batch metrics, not held-out accuracy",
            "dev episodes use seeds 1000/1001 only; the confirm split 60000-60199 is "
            "never read and G410-2 is not measured",
        ],
    }
    report["out"] = str(_write_json(out, report))
    return report


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _parse_seed_list(spec: str) -> list[int]:
    seeds: list[int] = []
    for chunk in str(spec).split(","):
        text = chunk.strip()
        if not text:
            raise DaggerTrainError(f"empty shard seed in {spec!r}")
        if "-" in text:
            low_text, high_text = text.split("-", 1)
            try:
                low, high = int(low_text), int(high_text)
            except ValueError as exc:
                raise DaggerTrainError(f"bad shard seed range {text!r}") from exc
            if high < low:
                raise DaggerTrainError(f"reversed shard seed range {text!r}")
            seeds.extend(range(low, high + 1))
        else:
            try:
                seeds.append(int(text))
            except ValueError as exc:
                raise DaggerTrainError(f"bad shard seed {text!r}") from exc
    if len(set(seeds)) != len(seeds):
        raise DaggerTrainError(f"duplicate shard seed in {spec!r}")
    return seeds


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m touhou_rl.v410.dagger.train",
        description=(
            "WP05.3 DAgger+S1 B0 training smoke. Offline only: it reads converted "
            "WP05.2 labels and the D410-S1 train split, trains one fixed-step B0, "
            "and never launches the game or collects data."
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    train = sub.add_parser("train", help="run the fixed-step B0 smoke")
    train.add_argument("--shards-root", default=DEFAULT_SHARDS_ROOT)
    train.add_argument("--labels-dir", default=DEFAULT_LABELS_DIR)
    train.add_argument("--shard-seeds", default="2000-2005",
                       help="comma/range list of converted DAgger shard seeds")
    train.add_argument("--audit", default=bc.DEFAULT_AUDIT,
                       help="WP03 S1 audit (the train split is read from it)")
    train.add_argument("--repo-root", default=bc.DEFAULT_REPO_ROOT)
    train.add_argument("--workdir", default=DEFAULT_WORKDIR)
    train.add_argument("--out", default=DEFAULT_OUT)
    train.add_argument("--steps", type=int, default=STEPS)
    train.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    train.add_argument("--seed", type=int, default=TRAIN_SEED)
    train.add_argument("--device", default="auto")
    train.add_argument("--s1-share", type=float, default=S1_SHARE)
    train.add_argument("--class-weight-mode", default=DEFAULT_CLASS_WEIGHT_MODE,
                       metavar="{" + ",".join(CLASS_WEIGHT_MODES) + "}",
                       help=("optional per-class loss weight (WP05.12): none (default, "
                             "the pre-WP05.12 loss), invfreq (1/prior), or idle-cap "
                             "(down-weight candidate 0 to --idle-target-share)"))
    train.add_argument("--idle-target-share", type=float,
                       default=DEFAULT_IDLE_TARGET_SHARE,
                       help=("the effective idle share --class-weight-mode idle-cap "
                             "drives the loss to; must be below the idle label prior "
                             f"(default {DEFAULT_IDLE_TARGET_SHARE}, the D410-S1 level)"))
    train.add_argument("--target-mode", default=DEFAULT_TARGET_MODE,
                       metavar="{" + ",".join(TARGET_MODES) + "}",
                       help=("WP05.13 label target: chosen (default, the pre-WP05.13 "
                             "chosen_plan.first_action) or tie-nonidle (re-label only "
                             "the idle rows whose recovered score tie set holds a "
                             "non-idle candidate, by deterministic rotation)"))
    train.add_argument("--no-checkpoint", action="store_true")
    train.add_argument("--quiet", action="store_true")

    report = sub.add_parser("report", help="merge the run and the dev episodes")
    report.add_argument("--run", required=True)
    report.add_argument("--eval", required=True)
    report.add_argument("--baseline", default=DEFAULT_BASELINE_EVAL)
    report.add_argument("--out", required=True)
    report.add_argument("--quiet", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    recorded = list(sys.argv[1:] if argv is None else argv)
    args = build_parser().parse_args(recorded)
    try:
        if args.command == "train":
            if int(args.steps) < 1:
                raise DaggerTrainError(f"--steps must be >= 1, got {args.steps}")
            if int(args.batch_size) < 1:
                raise DaggerTrainError(
                    f"--batch-size must be >= 1, got {args.batch_size}")
            if not 0.0 < float(args.s1_share) < 1.0:
                raise DaggerTrainError(
                    f"--s1-share must be in (0,1), got {args.s1_share}")
            if str(args.class_weight_mode) not in CLASS_WEIGHT_MODES:
                raise DaggerTrainError(
                    f"--class-weight-mode must be one of {list(CLASS_WEIGHT_MODES)}, "
                    f"got {args.class_weight_mode!r}")
            if not 0.0 < float(args.idle_target_share) < 1.0:
                raise DaggerTrainError(
                    f"--idle-target-share must be in (0,1), got "
                    f"{args.idle_target_share}")
            if str(args.target_mode) not in TARGET_MODES:
                raise DaggerTrainError(
                    f"--target-mode must be one of {list(TARGET_MODES)}, got "
                    f"{args.target_mode!r}")
            seeds = _parse_seed_list(args.shard_seeds)
            for path, what in ((args.shards_root, "DAgger shards root"),
                               (args.labels_dir, "converted labels root")):
                if not Path(path).is_dir():
                    raise DaggerInputError(f"missing {what}: {path}")
            payload = train_smoke(
                shards_root=args.shards_root, labels_dir=args.labels_dir,
                audit_path=args.audit, repo_root=args.repo_root,
                workdir=args.workdir, out=args.out, steps=int(args.steps),
                batch_size=int(args.batch_size), seed=int(args.seed),
                device=str(args.device), s1_share=float(args.s1_share),
                class_weight_mode=str(args.class_weight_mode),
                idle_target_share=float(args.idle_target_share),
                target_mode=str(args.target_mode),
                shard_seeds=seeds,
                save_checkpoint=not bool(args.no_checkpoint),
                argv=recorded,
                log=None if args.quiet else print)
            if not args.quiet:
                train = payload["metrics"]
                print(
                    "dagger_train: steps={steps} samples={samples} "
                    "s1={s1} dagger={dagger} loss={loss:.4f} top1={top1:.4f} "
                    "macroR={macro:.4f} {sps:.1f} samples/s checkpoint={ckpt}".format(
                        steps=payload["budget"]["steps"],
                        samples=train["samples"],
                        s1=payload["mix"]["realized"]["s1_samples"],
                        dagger=payload["mix"]["realized"]["dagger_samples"],
                        loss=train["loss"], top1=train["top1"],
                        macro=train["macro_recall"],
                        sps=payload["throughput"]["samples_per_second"],
                        ckpt=(payload["checkpoint"] or {}).get("path")))
                weight = payload["class_weight"]
                if weight["applied"]:
                    print("dagger_train: class_weight mode={} idle_weight={:.6f} "
                          "idle_implied_share={:.6f} weighted_loss={:.4f}".format(
                              weight["mode"], weight["idle_weight"],
                              weight["idle_implied_share"],
                              train["weighted_loss"]["mean"]))
                target_mode = payload.get("target_mode")
                if target_mode is not None:
                    print("dagger_train: target_mode={} changed_rows={}/{} ({:.6f}) "
                          "epsilon={} discount={}".format(
                              str(args.target_mode),
                              target_mode["changed_rows"], target_mode["rows"],
                              target_mode["changed_share"],
                              target_mode["rule"]["epsilon"],
                              target_mode["rule"]["discount"]))
                print(f"dagger_train: run -> {payload.get('out')}")
            return EXIT_OK
        report = build_report(run_path=args.run, eval_path=args.eval, out=args.out,
                              baseline_path=args.baseline, argv=recorded)
        if not args.quiet:
            dev = report["dev_eval"]
            print("dagger_report: decisions={} frames={} dev={} baseline={}".format(
                report["decisions"], report["frames"],
                {entry["seed"]: entry["frames"] for entry in dev["episodes"]},
                dev["baseline"]["frames"]))
            print(f"dagger_report: evidence -> {report['out']}")
        return EXIT_OK
    except DaggerInputError as exc:
        print(f"dagger_train: FAILED (fail-closed): {exc}", file=sys.stderr)
        return EXIT_INPUT_MISSING
    except DaggerTrainError as exc:
        print(f"dagger_train: FAILED (fail-closed): {exc}", file=sys.stderr)
        return EXIT_TRAIN_FAILED


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
