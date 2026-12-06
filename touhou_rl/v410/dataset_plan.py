"""v4.1.0 WP03.0 — D410-S1 / D410-MULTI dataset plans and fail-closed coverage.

What this module is for
-----------------------
WP03 has to produce two datasets: ``D410-S1`` (at least 50,000 unique decision
points over at least 20 independent start seeds, every 2-frame decision
labelled) and ``D410-MULTI`` (at least 2,000,000 real committed frames, at least
150,000 per stage over the eight stages).  This module is the *pre-registration*
and the *audit* for that work package — not the collection:

* :func:`build_s1_plan` / :func:`build_multi_plan` — the JSON-ready plans,
  including the observation planes, the required label fields, the split rule,
  the start mix and the explicit ``no_synthetic_padding`` / observations
  requirements;
* :func:`validate_s1_coverage` — fail-closed S1 coverage validator.  Label
  counts alone can never pass it: ``observations_present`` must be explicitly
  ``true``, otherwise the status is ``blocked_missing_observations`` even when
  the label counts are perfect;
* :func:`validate_multi_coverage` — fail-closed MULTI validator: total frames,
  per-stage frames, all eight stages, unique trajectories, no synthetic padding,
  and observations *and* labels for every stage;
* :func:`audit_teacher_label_file` / :func:`audit_teacher_label_dir` — a
  streaming audit of the existing teacher JSONL runs.  It converts every
  decision row with the calibrated converter
  (:func:`touhou_rl.v410.teacher_calibration.convert_teacher_row_calibrated`),
  so ``alive`` / ``dead`` / ``unknown`` are the WP02.4 calibrated verdicts, not
  ``trajectory_matches``; it reports decisions, verified plans, query coverage,
  the first-action distribution, duplicate decision keys and whether any
  observation bytes are actually present.  A bad line fails the audit closed;
* ``python -m touhou_rl.v410.dataset_plan`` — builds both plans, audits a
  directory of teacher runs, writes the plan evidence and the S1 audit JSON.

Why the S1 audit is blocked on the existing 20 fast runs
--------------------------------------------------------
The 20 fast teacher runs (seeds 1000–1019) are *teacher JSONL*: they record
state scalars, candidate scores, verified plans and timings.  They do **not**
record the 112x96 play plane, the 56x160 HUD plane, the frame stack or the
action history any supervised student would consume.  So the label coverage can
be complete while the dataset is still unusable for BC/perception training.
The validator therefore separates two facts:

* ``labels_cover_s1`` — do the label counts meet 50,000 decisions / 20 seeds?
* ``observations_present`` — does the data carry the observation bytes?

Only both together can pass.  In this work package the second is false, so the
S1 status is ``blocked_missing_observations``; WP03.1 must collect the
observations, and the audit numbers here are the label-side evidence only.

Fail-closed rules
-----------------
* plan builders reject fewer than 20 S1 seeds, duplicate seeds, an empty MULTI
  stage set, duplicate stages and non-integer seed/stage values;
* validators never coerce: an ``observations_present`` value of ``"true"`` is
  not ``true``; a missing ``synthetic_padding`` is not ``false``; a malformed
  audit/manifest cannot pass;
* the audit raises :class:`DatasetPlanError` on a blank line, bad JSON, a
  non-object row, an unknown ``kind``, a row the calibrated converter rejects,
  or a report seed that disagrees with the file name — a holed corpus never
  produces a clean-looking summary;
* duplicate decision keys are counted per run and across repeated runs; they
  are never silently collapsed, and a non-zero count fails the label coverage
  check when the field is present.

Nothing here launches the game, trains, collects new data, rewrites a D1 shard
or touches ``state.json`` / ``journal.jsonl`` / ``budget.jsonl``.  See the
``not_claimed`` block the CLI writes: this is a plan plus an offline label
audit, not a G410-1 pass and not a new dataset.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from touhou_rl.v410 import __version__ as PACKAGE_VERSION
from touhou_rl.v410 import teacher_calibration as tc
from touhou_rl.v410 import teacher_labels as tl
from touhou_rl.v410.protocol import (
    ACTION_HISTORY,
    DECISION_FRAMES,
    FRAME_STACK,
    HUD_SHAPE,
    PLAY_SHAPE,
)

__all__ = [
    "ACTION_HISTORY",
    "DECISION_FRAMES",
    "HUD_SHAPE",
    "MULTI_MIN_FRAMES_PER_STAGE",
    "MULTI_STAGES",
    "MULTI_TARGET_FRAMES",
    "PLAN_SCHEMA",
    "PLAY_SHAPE",
    "S1_MIN_DECISIONS",
    "S1_MIN_SEEDS",
    "DatasetPlanError",
    "audit_teacher_label_dir",
    "audit_teacher_label_file",
    "build_multi_plan",
    "build_s1_plan",
    "main",
    "required_label_fields",
    "required_obs_planes",
    "validate_multi_coverage",
    "validate_s1_coverage",
]

#: Schema tag shared by both dataset plans.
PLAN_SCHEMA = "v410-dataset-plan/1"
#: Schema tag of one audited teacher run.
FILE_AUDIT_SCHEMA = "v410-teacher-label-audit/1"
#: Schema tag of the aggregated 20-run S1 label audit.
S1_AUDIT_SCHEMA = "v410-s1-label-audit/1"
#: Schema tag of :func:`validate_s1_coverage`'s payload.
S1_COVERAGE_SCHEMA = "v410-s1-coverage/1"
#: Schema tag of :func:`validate_multi_coverage`'s payload.
MULTI_COVERAGE_SCHEMA = "v410-multi-coverage/1"
#: Schema tag of the plan evidence document the CLI writes.
PLAN_EVIDENCE_SCHEMA = "v410-wp03-plan-evidence/1"

#: S1 must contain at least this many unique decision points.
S1_MIN_DECISIONS = 50_000
#: S1 must start from at least this many independent seeds.
S1_MIN_SEEDS = 20
#: MULTI must contain at least this many real committed frames.
MULTI_TARGET_FRAMES = 2_000_000
#: Every MULTI stage must contain at least this many real committed frames.
MULTI_MIN_FRAMES_PER_STAGE = 150_000
#: The eight stages of the first game a full multi-stage dataset must cover.
MULTI_STAGES: tuple[int, ...] = (0, 1, 2, 3, 4, 5, 6, 7)

#: Scope tags used in the plan and in evidence filenames.
S1_SCOPE = "D410-S1"
MULTI_SCOPE = "D410-MULTI"
#: The observation specification the plans are written against.
OBS_SPEC = "v410"

#: S1 start mode: one independent shard start per seed.
S1_START_MODES: tuple[str, ...] = ("shard",)
#: MULTI start modes, with the README's target mix.
MULTI_START_MODES: tuple[str, ...] = (
    "midway",
    "natural_late",
    "student_failure",
)
#: README WP03 target mix for MULTI start points.  ``student_failure`` cannot
#: be filled before a student trajectory exists; the plan says so instead of
#: silently treating the missing 20% as satisfied.
MULTI_START_MIX: tuple[dict[str, Any], ...] = (
    {
        "start_mode": "midway",
        "min_fraction": 0.50,
        "note": "mid-run start; a distinct start point, not a new trajectory",
    },
    {
        "start_mode": "natural_late",
        "min_fraction": 0.30,
        "note": "late segment of a real continuous trajectory",
    },
    {
        "start_mode": "student_failure",
        "min_fraction": 0.20,
        "note": (
            "pre-death student state; unavailable until a student trajectory "
            "exists, and its absence must be declared, never silently zeroed"
        ),
    },
)

#: The trajectory-grouped split required by README WP03.
SPLIT_RULE = {
    "train": 0.70,
    "val": 0.15,
    "test": 0.15,
    "group_by": "trajectory_parent",
    "note": "a complete trajectory is never cut across splits",
}

#: Top-level label fields the plans require.  The current teacher JSONL is the
#: *source* for these labels; it does not already carry all of them (notably
#: ``obs_sha``), which is exactly why the audit separates labels from obs.
REQUIRED_LABEL_FIELDS: tuple[str, ...] = (
    "schema",
    "source_run_id",
    "trajectory_id",
    "trajectory_parent",
    "engine_sha",
    "protocol_sha",
    "obs_sha",
    "teacher_config_sha",
    "seed",
    "stage",
    "difficulty",
    "team",
    "frame",
    "decision",
    "decision_frames",
    "start_mode",
    "burn_in_frames",
    "obs_available",
    "frame_stack",
    "chosen_first_action",
    "action_history",
    "bomb",
    "verified",
    "query_status",
    "survival_status",
    "died",
    "death_frame",
    "frames_advanced",
    "max_position_error",
    "duration",
    "events",
    "termination_type",
)

#: Top-level keys an observation-bearing decision row may use.  The audit scans
#: for these (plus any ``obs_*`` key) instead of assuming observations exist.
OBSERVATION_KEYS: frozenset[str] = frozenset(
    {
        "observations",
        "observation",
        "obs",
        "obs_sha",
        "obs_path",
        "obs_file",
        "obs_npz",
        "obs_npy",
        "pixel_obs",
        "pixels",
        "frame_png",
        "frame_bytes",
        "screenshot",
        "play",
        "hud",
    }
)

EXIT_OK = 0
EXIT_INPUT = 2
EXIT_AUDIT_FAILED = 3
EXIT_GATE_FAILED = 4

#: Rows keep at most this many duplicate-key samples in the audit.
MAX_RECORDED_DUPLICATES = 20


class DatasetPlanError(ValueError):
    """A plan, audit or manifest cannot be interpreted without guessing."""


# ---------------------------------------------------------------------------
# small fail-closed field readers
# ---------------------------------------------------------------------------


def _require_int(value: Any, name: str, *, minimum: int = 0) -> int:
    """Return ``value`` as an int >= ``minimum`` or raise."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise DatasetPlanError(
            f"{name}: expected int, got {type(value).__name__} ({value!r})"
        )
    if value < minimum:
        raise DatasetPlanError(f"{name}: expected int >= {minimum}, got {value}")
    return value


def _try_int(value: Any, *, minimum: int = 0) -> int | None:
    """Return ``value`` as an int >= ``minimum``, or ``None`` (never coerces)."""
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    if value < minimum:
        return None
    return value


def _seed_list(seeds: Iterable[int]) -> list[int]:
    """Normalise a seed iterable, rejecting duplicates and non-integers."""
    if isinstance(seeds, (str, bytes)) or not isinstance(seeds, Iterable):
        raise DatasetPlanError(f"seeds: expected an iterable of ints, got {seeds!r}")
    values = [_require_int(seed, "seeds[]") for seed in seeds]
    if not values:
        raise DatasetPlanError("seeds: at least one seed is required")
    if len(set(values)) != len(values):
        raise DatasetPlanError("seeds: duplicate seed values are not allowed")
    return sorted(values)


def _stage_list(stages: Iterable[int]) -> list[int]:
    if isinstance(stages, (str, bytes)) or not isinstance(stages, Iterable):
        raise DatasetPlanError(f"stages: expected an iterable of ints, got {stages!r}")
    values = [_require_int(stage, "stages[]") for stage in stages]
    if not values:
        raise DatasetPlanError("stages: at least one stage is required")
    if len(set(values)) != len(values):
        raise DatasetPlanError("stages: duplicate stage values are not allowed")
    return sorted(values)


# ---------------------------------------------------------------------------
# plan contracts
# ---------------------------------------------------------------------------


def required_obs_planes() -> list[dict[str, Any]]:
    """The observation planes every S1/MULTI sample must carry."""
    return [
        {
            "plane": "play",
            "shape": list(PLAY_SHAPE),
            "dtype": "uint8",
            "frame_stack": FRAME_STACK,
            "normalize": "float32 / 255.0",
        },
        {
            "plane": "hud",
            "shape": list(HUD_SHAPE),
            "dtype": "uint8",
            "frame_stack": FRAME_STACK,
            "normalize": "float32 / 255.0",
        },
        {
            "plane": "action_history",
            "shape": [ACTION_HISTORY],
            "dtype": "int64",
            "frame_stack": None,
            "note": "last 8 executed actions, oldest-first, excluding the current action",
        },
        {
            "plane": "bomb",
            "shape": [],
            "dtype": "uint8",
            "frame_stack": None,
            "note": "binary bomb channel of the current decision",
        },
    ]


def required_label_fields() -> list[str]:
    """The label fields the plans require (a copy, so callers cannot mutate it)."""
    return list(REQUIRED_LABEL_FIELDS)


def build_s1_plan(
    seeds: Iterable[int] = range(1000, 1020),
    stage: int = 0,
    difficulty: str = "normal",
    team: int = 0,
    start_modes: Sequence[str] = S1_START_MODES,
) -> dict[str, Any]:
    """Build the ``D410-S1`` pre-registration.

    ``seeds`` must contain at least :data:`S1_MIN_SEEDS` distinct integers; the
    default is the existing fast teacher seed block 1000–1019.  The plan is
    deliberately explicit about the observation planes, because the label-only
    teacher JSONL cannot satisfy this dataset.
    """
    seed_values = _seed_list(seeds)
    if len(seed_values) < S1_MIN_SEEDS:
        raise DatasetPlanError(
            f"seeds: D410-S1 needs at least {S1_MIN_SEEDS} distinct seeds, "
            f"got {len(seed_values)}"
        )
    stage_value = _require_int(stage, "stage")
    team_value = _require_int(team, "team")
    if not isinstance(difficulty, str) or not difficulty:
        raise DatasetPlanError(f"difficulty: expected a non-empty string, got {difficulty!r}")
    if isinstance(start_modes, (str, bytes)):
        raise DatasetPlanError("start_modes: expected a sequence of strings")
    modes = list(start_modes)
    if not modes or any(not isinstance(mode, str) or not mode for mode in modes):
        raise DatasetPlanError(f"start_modes: expected non-empty strings, got {modes!r}")
    if len(set(modes)) != len(modes):
        raise DatasetPlanError("start_modes: duplicate modes are not allowed")

    return {
        "schema": PLAN_SCHEMA,
        "scope": S1_SCOPE,
        "stage": stage_value,
        "difficulty": difficulty,
        "team": team_value,
        "seeds": seed_values,
        "seed_count": len(seed_values),
        "start_modes": modes,
        "min_decisions": S1_MIN_DECISIONS,
        "min_seeds": S1_MIN_SEEDS,
        "min_decisions_per_seed": 1,
        "unique_decision_points": True,
        "all_decisions_labelled": True,
        "decision_frames": DECISION_FRAMES,
        "obs_spec": OBS_SPEC,
        "obs_planes": required_obs_planes(),
        "required_label_fields": required_label_fields(),
        "observations_required": True,
        "labels_required": True,
        "no_synthetic_padding": True,
        "split": dict(SPLIT_RULE),
        "acceptance": {
            "min_total_decisions": S1_MIN_DECISIONS,
            "min_unique_seeds": S1_MIN_SEEDS,
            "min_decisions_per_seed": 1,
            "duplicate_decision_keys_allowed": 0,
            "synthetic_padding_allowed": False,
            "observations_present_required": True,
            "note": (
                "label counts and observation bytes are separate checks; a label-only "
                "corpus is blocked, never passed"
            ),
        },
        "note": (
            "D410-S1: 18-way move/focus actions, 2-frame decisions, 4-frame stacked "
            "observations, trajectory-grouped 70/15/15 split"
        ),
    }


def build_multi_plan(
    stages: Iterable[int] = MULTI_STAGES,
    difficulty: str = "normal",
    team: int = 0,
    start_modes: Sequence[str] = MULTI_START_MODES,
) -> dict[str, Any]:
    """Build the ``D410-MULTI`` pre-registration.

    The total target is never lowered below :data:`MULTI_TARGET_FRAMES` and the
    per-stage target is never lowered below
    :data:`MULTI_MIN_FRAMES_PER_STAGE`.  With the default eight stages the
    per-stage target is 250,000 frames (2,000,000 / 8), comfortably above the
    150,000 floor.  A custom stage set that would make the two requirements
    inconsistent is resolved *upwards* (the total target rises), never by
    relaxing the per-stage floor.
    """
    stage_values = _stage_list(stages)
    team_value = _require_int(team, "team")
    if not isinstance(difficulty, str) or not difficulty:
        raise DatasetPlanError(f"difficulty: expected a non-empty string, got {difficulty!r}")
    if isinstance(start_modes, (str, bytes)):
        raise DatasetPlanError("start_modes: expected a sequence of strings")
    modes = list(start_modes)
    if not modes or any(not isinstance(mode, str) or not mode for mode in modes):
        raise DatasetPlanError(f"start_modes: expected non-empty strings, got {modes!r}")
    if len(set(modes)) != len(modes):
        raise DatasetPlanError("start_modes: duplicate modes are not allowed")
    mix_modes = {str(item["start_mode"]) for item in MULTI_START_MIX}
    if not mix_modes.issubset(set(modes)):
        missing = sorted(mix_modes - set(modes))
        raise DatasetPlanError(
            f"start_modes: missing required MULTI start modes {missing}"
        )

    per_stage_target = max(
        MULTI_MIN_FRAMES_PER_STAGE,
        math.ceil(MULTI_TARGET_FRAMES / len(stage_values)),
    )
    total_target = max(MULTI_TARGET_FRAMES, per_stage_target * len(stage_values))
    stage_plan = [
        {
            "stage": stage,
            "target_frames": per_stage_target,
            "min_frames": MULTI_MIN_FRAMES_PER_STAGE,
        }
        for stage in stage_values
    ]
    return {
        "schema": PLAN_SCHEMA,
        "scope": MULTI_SCOPE,
        "stages": stage_values,
        "stage_count": len(stage_values),
        "difficulty": difficulty,
        "team": team_value,
        "total_frames_target": total_target,
        "min_total_frames": MULTI_TARGET_FRAMES,
        "min_frames_per_stage": MULTI_MIN_FRAMES_PER_STAGE,
        "frames_per_stage_target": per_stage_target,
        "target_stage_frames": {str(stage): per_stage_target for stage in stage_values},
        "stage_plan": stage_plan,
        "start_modes": modes,
        "start_mix": [dict(item) for item in MULTI_START_MIX],
        "unique_trajectories_required": True,
        "min_unique_trajectories": len(stage_values),
        "unique_trajectory_rule": (
            "trajectory ids are unique and are never counted twice; a complete "
            "trajectory cut into k slices is one trajectory, not k episodes"
        ),
        "min_decisions": S1_MIN_DECISIONS,
        "decision_frames": DECISION_FRAMES,
        "obs_spec": OBS_SPEC,
        "obs_planes": required_obs_planes(),
        "required_label_fields": required_label_fields(),
        "observations_required": True,
        "labels_required": True,
        "no_synthetic_padding": True,
        "split": dict(SPLIT_RULE),
        "acceptance": {
            "min_total_frames": MULTI_TARGET_FRAMES,
            "min_frames_per_stage": MULTI_MIN_FRAMES_PER_STAGE,
            "required_stages": list(MULTI_STAGES),
            "min_unique_trajectories": len(stage_values),
            "duplicate_trajectory_ids_allowed": 0,
            "duplicate_frames_allowed": 0,
            "synthetic_padding_allowed": False,
            "observations_present_required": True,
            "labels_present_required": True,
            "note": (
                "a missing observation or label for any stage fails the dataset; "
                "frames are real committed frames, never padded"
            ),
        },
        "note": (
            "D410-MULTI: eight stages, at least 2,000,000 real committed frames, "
            "at least 150,000 per stage; the 50/30/20 start mix is a target, and "
            "student_failure must be declared unavailable rather than zeroed"
        ),
    }


# ---------------------------------------------------------------------------
# validators
# ---------------------------------------------------------------------------


def _check(
    checks: list[dict[str, Any]],
    reasons: list[str],
    name: str,
    ok: bool,
    detail: str,
    *,
    severity: str = "label",
) -> None:
    checks.append(
        {
            "name": name,
            "ok": bool(ok),
            "detail": detail,
            "severity": severity,
        }
    )
    if not ok:
        reasons.append(f"{name}: {detail}")


def _normalise_per_seed(
    raw: Any,
) -> tuple[dict[int, int] | None, str | None]:
    """Normalise ``{seed: decisions}``; returns ``(mapping, error)``."""
    if not isinstance(raw, Mapping):
        return None, f"per_seed: expected an object, got {type(raw).__name__}"
    normalised: dict[int, int] = {}
    for key, value in raw.items():
        seed = _try_int(key, minimum=0) if not isinstance(key, str) else None
        if seed is None and isinstance(key, str) and key.isdigit():
            seed = int(key)
        if seed is None:
            return None, f"per_seed: invalid seed key {key!r}"
        if isinstance(value, Mapping):
            value = value.get("decisions")
        count = _try_int(value, minimum=0)
        if count is None:
            return None, f"per_seed[{key!r}]: expected a non-negative int, got {value!r}"
        if seed in normalised:
            return None, f"per_seed: duplicate seed key {seed}"
        normalised[seed] = count
    return normalised, None


def validate_s1_coverage(audit: Mapping[str, Any]) -> dict[str, Any]:
    """Validate an S1 label audit against the D410-S1 targets, fail-closed.

    The label-side checks are total decisions, unique seeds, a positive count
    for every seed, no duplicate decision keys (when the audit reports them)
    and ``synthetic_padding is false``.  The observation check is separate and
    strict: only ``observations_present is true`` can pass; a missing value,
    ``false`` or a truthy string makes the status
    ``blocked_missing_observations``.

    Precedence: malformed audit -> ``failed_invalid_audit``; synthetic padding
    -> ``failed_synthetic_padding``; missing observations ->
    ``blocked_missing_observations``; label shortfall ->
    ``failed_label_coverage``; otherwise ``passed``.  ``labels_cover_s1`` is
    reported independently, so "labels complete, observations missing" is
    visible instead of being flattened into one boolean.
    """
    if not isinstance(audit, Mapping):
        raise DatasetPlanError(
            f"audit: expected an object, got {type(audit).__name__}"
        )

    checks: list[dict[str, Any]] = []
    reasons: list[str] = []
    invalid = False

    total = _try_int(audit.get("total_decisions"), minimum=0)
    if total is None:
        invalid = True
        _check(
            checks,
            reasons,
            "total_decisions_present",
            False,
            f"expected a non-negative int, got {audit.get('total_decisions')!r}",
            severity="invalid",
        )
    else:
        _check(
            checks,
            reasons,
            "total_decisions_ge_min",
            total >= S1_MIN_DECISIONS,
            f"{total} >= {S1_MIN_DECISIONS}",
        )

    seed_list: list[int] | None = None
    raw_seeds = audit.get("seeds")
    if raw_seeds is not None:
        if isinstance(raw_seeds, (str, bytes)) or not isinstance(
            raw_seeds, (list, tuple)
        ):
            invalid = True
            _check(
                checks,
                reasons,
                "seeds_present",
                False,
                f"expected a list of ints, got {type(raw_seeds).__name__}",
                severity="invalid",
            )
        else:
            parsed: list[int] = []
            bad_seed: Any = None
            for item in raw_seeds:
                seed = _try_int(item, minimum=0)
                if seed is None:
                    bad_seed = item
                    break
                parsed.append(seed)
            if bad_seed is not None:
                invalid = True
                _check(
                    checks,
                    reasons,
                    "seeds_present",
                    False,
                    f"invalid seed {bad_seed!r}",
                    severity="invalid",
                )
            elif len(set(parsed)) != len(parsed):
                invalid = True
                _check(
                    checks,
                    reasons,
                    "seeds_unique",
                    False,
                    "duplicate seed values in seeds",
                    severity="invalid",
                )
            else:
                seed_list = parsed

    declared_unique = _try_int(audit.get("unique_seeds"), minimum=0)
    if declared_unique is None and seed_list is None:
        invalid = True
        _check(
            checks,
            reasons,
            "unique_seeds_present",
            False,
            "neither a valid seeds list nor unique_seeds was provided",
            severity="invalid",
        )
    else:
        if declared_unique is None:
            declared_unique = len(set(seed_list or []))
        if seed_list is not None and declared_unique != len(set(seed_list)):
            invalid = True
            _check(
                checks,
                reasons,
                "unique_seeds_consistent",
                False,
                f"unique_seeds={declared_unique} but the seeds list has "
                f"{len(set(seed_list))} distinct values",
                severity="invalid",
            )
        _check(
            checks,
            reasons,
            "unique_seeds_ge_min",
            declared_unique >= S1_MIN_SEEDS,
            f"{declared_unique} >= {S1_MIN_SEEDS}",
        )

    per_seed, per_seed_error = _normalise_per_seed(audit.get("per_seed"))
    min_seed_decisions: int | None = None
    if per_seed_error is not None:
        invalid = True
        _check(
            checks,
            reasons,
            "per_seed_present",
            False,
            per_seed_error,
            severity="invalid",
        )
    else:
        assert per_seed is not None
        if seed_list is not None and set(per_seed) != set(seed_list):
            invalid = True
            missing = sorted(set(seed_list) - set(per_seed))
            extra = sorted(set(per_seed) - set(seed_list))
            _check(
                checks,
                reasons,
                "per_seed_matches_seeds",
                False,
                f"missing={missing} extra={extra}",
                severity="invalid",
            )
        empty = sorted(seed for seed, count in per_seed.items() if count <= 0)
        _check(
            checks,
            reasons,
            "every_seed_has_decisions",
            not empty,
            "all seeds have decisions > 0"
            if not empty
            else f"zero-decision seeds: {empty}",
        )
        if per_seed:
            min_seed_decisions = min(per_seed.values())
        if total is not None:
            per_seed_total = sum(per_seed.values())
            if per_seed_total != total:
                invalid = True
            _check(
                checks,
                reasons,
                "per_seed_total_matches_total_decisions",
                per_seed_total == total,
                f"{per_seed_total} == {total}",
                severity="invalid",
            )

    synthetic = audit.get("synthetic_padding")
    synthetic_declared = isinstance(synthetic, bool)
    if not synthetic_declared:
        invalid = True
        _check(
            checks,
            reasons,
            "synthetic_padding_present",
            False,
            f"expected bool false, got {synthetic!r}",
            severity="invalid",
        )
        synthetic_ok = False
    else:
        synthetic_ok = synthetic is False
        _check(
            checks,
            reasons,
            "synthetic_padding_is_false",
            synthetic_ok,
            "synthetic_padding is false" if synthetic_ok else "synthetic_padding is true",
            severity="integrity",
        )

    duplicate = audit.get("duplicate_decision_keys")
    duplicates_checked = duplicate is not None
    if duplicate is not None:
        duplicate_count = _try_int(duplicate, minimum=0)
        if duplicate_count is None:
            invalid = True
            _check(
                checks,
                reasons,
                "duplicate_decision_keys_valid",
                False,
                f"expected a non-negative int, got {duplicate!r}",
                severity="invalid",
            )
        else:
            _check(
                checks,
                reasons,
                "duplicate_decision_keys_zero",
                duplicate_count == 0,
                f"{duplicate_count} duplicate key(s)",
            )

    unique_decisions = audit.get("unique_decisions")
    if unique_decisions is not None:
        unique_count = _try_int(unique_decisions, minimum=0)
        if unique_count is None:
            invalid = True
            _check(
                checks,
                reasons,
                "unique_decisions_valid",
                False,
                f"expected a non-negative int, got {unique_decisions!r}",
                severity="invalid",
            )
        else:
            _check(
                checks,
                reasons,
                "unique_decisions_ge_min",
                unique_count >= S1_MIN_DECISIONS,
                f"{unique_count} >= {S1_MIN_DECISIONS}",
            )

    observations = audit.get("observations_present")
    observations_ok = observations is True
    _check(
        checks,
        reasons,
        "observations_present_is_true",
        observations_ok,
        "observations_present is true"
        if observations_ok
        else (
            "observations_present is missing or not explicitly true "
            f"({observations!r}); labels alone cannot satisfy D410-S1"
        ),
        severity="observation",
    )

    label_checks_ok = all(
        item["ok"] for item in checks if item["severity"] in ("label", "integrity")
    ) and not invalid
    passed = bool(label_checks_ok and synthetic_ok and observations_ok)
    if invalid:
        status = "failed_invalid_audit"
    elif not synthetic_ok:
        status = "failed_synthetic_padding"
    elif not observations_ok:
        status = "blocked_missing_observations"
    elif not label_checks_ok:
        status = "failed_label_coverage"
    else:
        status = "passed"
    assert passed == (status == "passed")

    return {
        "schema": S1_COVERAGE_SCHEMA,
        "scope": S1_SCOPE,
        "passed": passed,
        "status": status,
        "blocked": status == "blocked_missing_observations",
        "labels_cover_s1": bool(label_checks_ok),
        "observations_ok": observations_ok,
        "thresholds": {
            "min_decisions": S1_MIN_DECISIONS,
            "min_seeds": S1_MIN_SEEDS,
            "min_decisions_per_seed": 1,
            "duplicate_decision_keys_allowed": 0,
            "synthetic_padding_allowed": False,
            "observations_present_required": True,
        },
        "metrics": {
            "total_decisions": total,
            "unique_decisions": _try_int(unique_decisions, minimum=0),
            "unique_seeds": declared_unique,
            "seed_count": None if seed_list is None else len(seed_list),
            "min_seed_decisions": min_seed_decisions,
            "synthetic_padding": synthetic,
            "duplicate_decision_keys": _try_int(duplicate, minimum=0),
            "duplicates_checked": duplicates_checked,
            "observations_present": observations,
        },
        "checks": checks,
        "reasons": reasons,
        "note": (
            "labels_cover_s1 is the label-side verdict; passed additionally requires "
            "observations_present is true and synthetic_padding is false"
        ),
    }


def _normalise_stage_manifest(
    raw: Any,
) -> tuple[dict[int, dict[str, Any]] | None, str | None]:
    """Normalise a stage mapping/list to ``{stage: entry}``."""
    stages: dict[int, dict[str, Any]] = {}
    if isinstance(raw, Mapping):
        items: Iterable[tuple[Any, Any]] = raw.items()
    elif isinstance(raw, (list, tuple)):
        items = [
            (entry.get("stage"), entry) if isinstance(entry, Mapping) else (None, entry)
            for entry in raw
        ]
    else:
        return None, f"stages: expected an object or a list, got {type(raw).__name__}"

    for key, value in items:
        stage = _try_int(key, minimum=0)
        if stage is None and isinstance(key, str) and key.isdigit():
            stage = int(key)
        if stage is None:
            return None, f"stages: invalid stage key {key!r}"
        if stage in stages:
            return None, f"stages: duplicate stage {stage}"
        if isinstance(value, Mapping):
            entry = dict(value)
        else:
            frames = _try_int(value, minimum=0)
            if frames is None:
                return None, f"stages[{stage}]: expected an object or frame count, got {value!r}"
            entry = {"frames": frames}
        stages[stage] = entry
    return stages, None


def validate_multi_coverage(manifest: Mapping[str, Any]) -> dict[str, Any]:
    """Validate a D410-MULTI manifest, fail-closed.

    Required facts: total frames >= 2,000,000; every one of the eight stages
    present with >= 150,000 frames; unique trajectory ids (at least one per
    stage, no duplicates); ``synthetic_padding is false``; explicit
    ``observations_present is true`` and ``labels_present is true``.  A stage
    entry may declare its own flags, and an explicit ``false`` on a stage fails
    the whole dataset even when the global flag is true.
    """
    if not isinstance(manifest, Mapping):
        raise DatasetPlanError(
            f"manifest: expected an object, got {type(manifest).__name__}"
        )

    checks: list[dict[str, Any]] = []
    reasons: list[str] = []
    invalid = False

    total_frames = _try_int(manifest.get("total_frames"), minimum=0)
    if total_frames is None:
        invalid = True
        _check(
            checks,
            reasons,
            "total_frames_present",
            False,
            f"expected a non-negative int, got {manifest.get('total_frames')!r}",
            severity="invalid",
        )
    else:
        _check(
            checks,
            reasons,
            "total_frames_ge_target",
            total_frames >= MULTI_TARGET_FRAMES,
            f"{total_frames} >= {MULTI_TARGET_FRAMES}",
            severity="integrity",
        )

    stages, stages_error = _normalise_stage_manifest(manifest.get("stages", {}))
    stage_frames_sum = 0
    stages_with_target: list[int] = []
    stages_below_min: list[int] = []
    stage_observation_errors: list[str] = []
    stage_label_errors: list[str] = []
    stages_ok = False
    trajectories_ok = False
    if stages_error is not None:
        invalid = True
        _check(
            checks,
            reasons,
            "stages_present",
            False,
            stages_error,
            severity="invalid",
        )
        stages = {}
    else:
        assert stages is not None
        stage_frames_sum = sum(
            _try_int(entry.get("frames"), minimum=0) or 0 for entry in stages.values()
        )
        for stage in MULTI_STAGES:
            if stage not in stages:
                continue
            frames = _try_int(stages[stage].get("frames"), minimum=0)
            if frames is None:
                invalid = True
                _check(
                    checks,
                    reasons,
                    f"stage_{stage}_frames_valid",
                    False,
                    f"stage {stage}: invalid frames {stages[stage].get('frames')!r}",
                    severity="invalid",
                )
                continue
            if frames >= MULTI_MIN_FRAMES_PER_STAGE:
                stages_with_target.append(stage)
            else:
                stages_below_min.append(stage)
        missing_stages = sorted(set(MULTI_STAGES) - set(stages))
        _check(
            checks,
            reasons,
            "all_stages_present",
            not missing_stages,
            "all 8 stages present" if not missing_stages else f"missing stages: {missing_stages}",
            severity="integrity",
        )
        _check(
            checks,
            reasons,
            "stages_covered",
            len(stages_with_target) == len(MULTI_STAGES),
            f"{len(stages_with_target)} of {len(MULTI_STAGES)} stages have >= "
            f"{MULTI_MIN_FRAMES_PER_STAGE} frames",
            severity="integrity",
        )
        for stage in stages_below_min:
            _check(
                checks,
                reasons,
                f"stage_{stage}_frames_ge_min",
                False,
                f"stage {stage}: {_try_int(stages[stage].get('frames'), minimum=0)} < "
                f"{MULTI_MIN_FRAMES_PER_STAGE}",
                severity="integrity",
            )

        for stage, entry in sorted(stages.items()):
            if "observations_present" in entry:
                flag = entry.get("observations_present")
                if flag is not True:
                    stage_observation_errors.append(
                        f"stage {stage}: observations_present={flag!r}"
                    )
            if "labels_present" in entry:
                flag = entry.get("labels_present")
                if flag is not True:
                    stage_label_errors.append(f"stage {stage}: labels_present={flag!r}")
        stages_ok = (
            not missing_stages
            and len(stages_with_target) == len(MULTI_STAGES)
            and not stages_below_min
            and all(
                _try_int(stages[stage].get("frames"), minimum=0) is not None
                for stage in stages
            )
        )

    raw_trajectories = manifest.get("trajectories")
    trajectories: list[Any] | None = None
    unique_trajectories: set[Any] = set()
    if raw_trajectories is None:
        invalid = True
        _check(
            checks,
            reasons,
            "trajectories_present",
            False,
            "expected a list of trajectory ids",
            severity="invalid",
        )
    elif isinstance(raw_trajectories, (str, bytes)) or not isinstance(
        raw_trajectories, (list, tuple)
    ):
        invalid = True
        _check(
            checks,
            reasons,
            "trajectories_present",
            False,
            f"expected a list, got {type(raw_trajectories).__name__}",
            severity="invalid",
        )
    else:
        trajectories = list(raw_trajectories)
        try:
            unique_trajectories = set(trajectories)
        except TypeError:
            invalid = True
            _check(
                checks,
                reasons,
                "trajectories_hashable",
                False,
                "trajectory ids must be strings or integers",
                severity="invalid",
            )
            unique_trajectories = set()
        else:
            _check(
                checks,
                reasons,
                "trajectory_ids_unique",
                len(unique_trajectories) == len(trajectories),
                f"{len(unique_trajectories)} unique of {len(trajectories)}",
                severity="integrity",
            )
            trajectories_ok = len(unique_trajectories) == len(trajectories)
        if trajectories is not None:
            _check(
                checks,
                reasons,
                "unique_trajectories_ge_min",
                len(unique_trajectories) >= len(MULTI_STAGES),
                f"{len(unique_trajectories)} >= {len(MULTI_STAGES)}",
                severity="integrity",
            )
            trajectories_ok = trajectories_ok and (
                len(unique_trajectories) >= len(MULTI_STAGES)
            )

    synthetic = manifest.get("synthetic_padding")
    if not isinstance(synthetic, bool):
        invalid = True
        _check(
            checks,
            reasons,
            "synthetic_padding_present",
            False,
            f"expected bool false, got {synthetic!r}",
            severity="invalid",
        )
        synthetic_ok = False
    else:
        synthetic_ok = synthetic is False
        _check(
            checks,
            reasons,
            "synthetic_padding_is_false",
            synthetic_ok,
            "synthetic_padding is false" if synthetic_ok else "synthetic_padding is true",
            severity="integrity",
        )

    observations = manifest.get("observations_present")
    observations_ok = observations is True and not stage_observation_errors
    _check(
        checks,
        reasons,
        "observations_present_is_true",
        observations_ok,
        "observations_present is true for the dataset and every stage"
        if observations_ok
        else (
            f"observations_present={observations!r}; stage flags: "
            f"{stage_observation_errors or 'ok'}"
        ),
        severity="observation",
    )

    labels = manifest.get("labels_present")
    labels_ok = labels is True and not stage_label_errors
    _check(
        checks,
        reasons,
        "labels_present_is_true",
        labels_ok,
        "labels_present is true for the dataset and every stage"
        if labels_ok
        else f"labels_present={labels!r}; stage flags: {stage_label_errors or 'ok'}",
        severity="label",
    )

    all_ok = all(item["ok"] for item in checks) and not invalid
    if invalid:
        status = "failed_invalid_manifest"
    elif not synthetic_ok:
        status = "failed_synthetic_padding"
    elif total_frames is not None and total_frames < MULTI_TARGET_FRAMES:
        status = "failed_total_frames"
    elif not stages_ok:
        status = "failed_stage_coverage"
    elif not trajectories_ok:
        status = "failed_trajectory_coverage"
    elif not observations_ok:
        status = "blocked_missing_observations"
    elif not labels_ok:
        status = "blocked_missing_labels"
    else:
        status = "passed"
    passed = all_ok and status == "passed"

    return {
        "schema": MULTI_COVERAGE_SCHEMA,
        "scope": MULTI_SCOPE,
        "passed": passed,
        "status": status,
        "blocked": status.startswith("blocked_"),
        "thresholds": {
            "min_total_frames": MULTI_TARGET_FRAMES,
            "min_frames_per_stage": MULTI_MIN_FRAMES_PER_STAGE,
            "required_stages": list(MULTI_STAGES),
            "min_unique_trajectories": len(MULTI_STAGES),
            "synthetic_padding_allowed": False,
            "observations_present_required": True,
            "labels_present_required": True,
        },
        "metrics": {
            "total_frames": total_frames,
            "stage_frames_sum": stage_frames_sum,
            "stages_present": sorted(stages),
            "stages_with_target": stages_with_target,
            "stages_below_min": stages_below_min,
            "missing_stages": sorted(set(MULTI_STAGES) - set(stages)),
            "unique_trajectories": (
                None if trajectories is None else len(set(trajectories))
            ),
            "trajectory_rows": None if trajectories is None else len(trajectories),
            "stages_ok": stages_ok,
            "trajectories_ok": trajectories_ok,
            "stage_observation_errors": stage_observation_errors,
            "stage_label_errors": stage_label_errors,
            "synthetic_padding": synthetic,
            "observations_present": observations,
            "labels_present": labels,
        },
        "checks": checks,
        "reasons": reasons,
        "note": (
            "passed requires real frames, all eight stage floors, unique trajectories, "
            "no synthetic padding, and observations and labels for every stage"
        ),
    }


# ---------------------------------------------------------------------------
# teacher label audit
# ---------------------------------------------------------------------------


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _require_tolerance(value: Any) -> float:
    if value is None:
        try:
            return tc.require_model_match_tolerance()
        except tc.TeacherCalibrationError as exc:
            raise DatasetPlanError(
                f"calibrated model-match tolerance unavailable: {exc}"
            ) from exc
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise DatasetPlanError(
            f"tolerance: expected a number, got {type(value).__name__} ({value!r})"
        )
    tolerance = float(value)
    if not math.isfinite(tolerance) or tolerance <= 0.0:
        raise DatasetPlanError(f"tolerance: expected a finite number > 0, got {value!r}")
    return tolerance


def _has_value(value: Any) -> bool:
    if value is None or value is False:
        return False
    if isinstance(value, (str, list, tuple, dict)) and not value:
        return False
    return True


def _row_observations(row: Mapping[str, Any]) -> tuple[bool, tuple[str, ...]]:
    """Whether one decision row carries observation bytes, and under which keys."""
    keys: list[str] = []
    for key, value in row.items():
        name = str(key).lower()
        if name in OBSERVATION_KEYS or name.startswith("obs_"):
            if _has_value(value):
                keys.append(str(key))
    return bool(keys), tuple(sorted(keys))


def _read_report(row: Mapping[str, Any]) -> dict[str, Any]:
    config = row.get("config") if isinstance(row.get("config"), Mapping) else {}
    engine = row.get("engine") if isinstance(row.get("engine"), Mapping) else {}
    return {
        "status": row.get("status"),
        "stop_reason": row.get("stop_reason"),
        "mode": row.get("mode"),
        "stage": row.get("stage"),
        "difficulty": row.get("difficulty"),
        "team": row.get("team"),
        "seed": row.get("seed"),
        "decisions": row.get("decisions"),
        "requested_decisions": row.get("requested_decisions"),
        "decisions_per_decision_frames": row.get("decisions_per_decision_frames"),
        "committed_frames_per_decision": row.get("committed_frames_per_decision"),
        "frames_committed": row.get("frames_committed"),
        "survival_frames": row.get("survival_frames"),
        "stage_clear": row.get("stage_clear"),
        "deaths_observed": row.get("deaths_observed"),
        "engine_sha256": engine.get("sha256"),
        "engine_match": engine.get("match"),
        "config": {
            key: config.get(key)
            for key in ("horizon", "beam", "verify_k", "durations")
            if key in config
        },
    }


def _frames_per_decision_from_report(row: Mapping[str, Any]) -> tuple[int, str]:
    """The frames one decision slot advances, taken from the report or protocol."""
    slots = row.get("decisions_per_decision_frames")
    committed = row.get("committed_frames_per_decision")
    if (
        not isinstance(slots, bool)
        and isinstance(slots, int)
        and slots > 0
        and not isinstance(committed, bool)
        and isinstance(committed, int)
        and committed > 0
        and committed % slots == 0
    ):
        return committed // slots, (
            "report.committed_frames_per_decision/report.decisions_per_decision_frames"
        )
    config = row.get("config")
    if isinstance(config, Mapping):
        frames = config.get("decision_frames")
        if not isinstance(frames, bool) and isinstance(frames, int) and frames > 0:
            return frames, "report.config.decision_frames"
    return DECISION_FRAMES, "protocol.DECISION_FRAMES"


def _seed_from_filename(source: Path) -> int | None:
    stem = source.stem
    if stem.isdigit():
        return int(stem)
    return None


def _empty_action_counts() -> list[dict[str, Any]]:
    return [
        {
            "action": action,
            "verified_plans": 0,
            "verified_alive": 0,
            "verified_dead": 0,
            "unknown": 0,
        }
        for action in range(tl.N_CAND)
    ]


def _audit_teacher_label_file(
    source: str | Path,
    *,
    tolerance: float | None,
    collect_keys: bool,
) -> tuple[dict[str, Any], set[int]]:
    """Stream one teacher JSONL; return ``(summary, decision_keys)``."""
    path = Path(source)
    if not path.is_file():
        raise DatasetPlanError(f"{path}: input file does not exist")
    tol = _require_tolerance(tolerance)

    report: dict[str, Any] | None = None
    report_rows = 0
    decisions = 0
    decisions_before_report = 0
    verified_plans = 0
    alive = dead = unknown = 0
    died_true = died_false = 0
    query_verified = query_unknown = 0
    action_counts = _empty_action_counts()
    decision_keys: set[int] = set()
    duplicate_keys: list[int] = []
    duplicate_count = 0
    decisions_with_observations = 0
    observation_keys: set[str] = set()
    frames_per_decision = DECISION_FRAMES
    frames_per_decision_source = "protocol.DECISION_FRAMES"
    seed_from_report: int | None = None

    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            text = line.strip()
            if not text:
                raise DatasetPlanError(f"{path}: line {line_no}: blank line")
            try:
                decoded = json.loads(text)
            except json.JSONDecodeError as exc:
                raise DatasetPlanError(
                    f"{path}: line {line_no}: bad JSON: {exc.msg}"
                ) from exc
            if not isinstance(decoded, Mapping):
                raise DatasetPlanError(
                    f"{path}: line {line_no}: row is {type(decoded).__name__}, not an object"
                )
            kind = decoded.get("kind")
            if kind == "report":
                report_rows += 1
                if report is None:
                    report = _read_report(decoded)
                    seed_from_report = _try_int(report.get("seed"), minimum=0)
                    frames_per_decision, frames_per_decision_source = (
                        _frames_per_decision_from_report(decoded)
                    )
                continue
            if kind != "decision":
                raise DatasetPlanError(
                    f"{path}: line {line_no}: kind={kind!r}; expected 'decision' or 'report'"
                )
            if report is None:
                decisions_before_report += 1
            try:
                label = tc.convert_teacher_row_calibrated(
                    decoded,
                    tolerance=tol,
                    decision_frames=frames_per_decision,
                )
            except tc.TeacherCalibrationError as exc:
                raise DatasetPlanError(f"{path}: line {line_no}: {exc}") from exc
            if label is None:  # pragma: no cover - report handled above
                report_rows += 1
                continue

            decisions += 1
            key = _try_int(label.get("decision"), minimum=0)
            if key is None:
                raise DatasetPlanError(
                    f"{path}: line {line_no}: converted decision key is invalid"
                )
            if key in decision_keys:
                duplicate_count += 1
                if len(duplicate_keys) < MAX_RECORDED_DUPLICATES:
                    duplicate_keys.append(key)
            else:
                decision_keys.add(key)

            plans = label.get("verified")
            statuses = label.get("survival_status")
            if not isinstance(plans, list) or not isinstance(statuses, list):
                raise DatasetPlanError(
                    f"{path}: line {line_no}: calibrated label lacks verified/status lists"
                )
            if len(plans) != len(statuses):
                raise DatasetPlanError(
                    f"{path}: line {line_no}: {len(plans)} plan(s) but "
                    f"{len(statuses)} survival status(es)"
                )
            for index, (plan, status) in enumerate(zip(plans, statuses)):
                if not isinstance(plan, Mapping):
                    raise DatasetPlanError(
                        f"{path}: line {line_no}: verified[{index}] is not an object"
                    )
                action = _try_int(plan.get("first_action"), minimum=0)
                if action is None or action >= tl.N_CAND:
                    raise DatasetPlanError(
                        f"{path}: line {line_no}: verified[{index}].first_action invalid "
                        f"({plan.get('first_action')!r})"
                    )
                if status not in tl.SURVIVAL_STATUSES:
                    raise DatasetPlanError(
                        f"{path}: line {line_no}: verified[{index}].survival_status "
                        f"{status!r} is not one of {tl.SURVIVAL_STATUSES}"
                    )
                verified_plans += 1
                bucket = action_counts[action]
                bucket["verified_plans"] += 1
                if plan.get("died") is True:
                    died_true += 1
                elif plan.get("died") is False:
                    died_false += 1
                if status == "verified_alive":
                    alive += 1
                    bucket["verified_alive"] += 1
                elif status == "verified_dead":
                    dead += 1
                    bucket["verified_dead"] += 1
                else:
                    unknown += 1
                    bucket["unknown"] += 1

            query_status = label.get("query_status")
            if not isinstance(query_status, list) or len(query_status) != tl.N_CAND:
                raise DatasetPlanError(
                    f"{path}: line {line_no}: query_status is not a "
                    f"{tl.N_CAND}-entry list"
                )
            for status in query_status:
                if status == tl.QUERY_STATUSES[0]:
                    query_verified += 1
                elif status == tl.QUERY_STATUSES[1]:
                    query_unknown += 1
                else:
                    raise DatasetPlanError(
                        f"{path}: line {line_no}: query_status value {status!r} is not "
                        f"one of {tl.QUERY_STATUSES}"
                    )

            row_has_obs, row_obs_keys = _row_observations(decoded)
            if row_has_obs:
                decisions_with_observations += 1
                observation_keys.update(row_obs_keys)

    seed = seed_from_report
    filename_seed = _seed_from_filename(path)
    if seed is not None and filename_seed is not None and seed != filename_seed:
        raise DatasetPlanError(
            f"{path}: report seed {seed} disagrees with file name seed {filename_seed}"
        )
    if seed is None:
        seed = filename_seed

    observations_present = decisions > 0 and decisions_with_observations == decisions
    if report is None:
        raise DatasetPlanError(
            f"{path}: no report row; a teacher run must start with kind='report'"
        )
    query_entries = decisions * tl.N_CAND
    summary: dict[str, Any] = {
        "schema": FILE_AUDIT_SCHEMA,
        "scope": S1_SCOPE,
        "path": str(path),
        "sha256": _sha256_file(path),
        "bytes": path.stat().st_size,
        "seed": seed,
        "report": report,
        "report_rows": report_rows,
        "decisions": decisions,
        "decisions_before_report": decisions_before_report,
        "unique_decisions": len(decision_keys),
        "duplicate_decision_keys": duplicate_count,
        "duplicate_decisions": duplicate_keys,
        "verified_plans": verified_plans,
        "alive": alive,
        "dead": dead,
        "unknown": unknown,
        "survival_counts": {
            "verified_alive": alive,
            "verified_dead": dead,
            "unknown": unknown,
        },
        "died_true_plans": died_true,
        "died_false_plans": died_false,
        "query": {
            "candidates_per_decision": tl.N_CAND,
            "entries": query_entries,
            "verified": query_verified,
            "unknown": query_unknown,
            "coverage": round(query_verified / query_entries, 6)
            if query_entries
            else 0.0,
        },
        "first_action": action_counts,
        "observations_present": observations_present,
        "decisions_with_observations": decisions_with_observations,
        "observation_keys_seen": sorted(observation_keys),
        "tolerance": tol,
        "decision_frames": frames_per_decision,
        "decision_frames_source": frames_per_decision_source,
    }
    return summary, decision_keys


def audit_teacher_label_file(
    path: str | Path, *, tolerance: float | None = None
) -> dict[str, Any]:
    """Audit one teacher JSONL and return its JSON-ready summary.

    The file is streamed; ``report`` rows are recorded, every ``decision`` row
    goes through :func:`touhou_rl.v410.teacher_calibration.convert_teacher_row_calibrated`,
    and any bad line raises :class:`DatasetPlanError`.  The summary reports the
    calibrated survival counts, query coverage, the per-first-action
    distribution, duplicate decision keys and whether the rows carry
    observation bytes at all.
    """
    summary, _ = _audit_teacher_label_file(
        path, tolerance=tolerance, collect_keys=False
    )
    return summary


def _resolve_audit_paths(paths: str | Path | Iterable[str | Path]) -> list[Path]:
    """Resolve a directory, a file or an iterable of files to a sorted list."""
    if isinstance(paths, (str, Path)):
        base = Path(paths)
        if base.is_dir():
            return sorted(
                child
                for child in base.glob("*.jsonl")
                if child.is_file() and child.stem.isdigit() and len(child.stem) == 4
            )
        if base.is_file():
            return [base]
        raise DatasetPlanError(f"{base}: directory or file does not exist")
    if isinstance(paths, bytes) or isinstance(paths, Mapping):
        raise DatasetPlanError(f"paths: unsupported type {type(paths).__name__}")
    files = [Path(item) for item in paths]
    if not files:
        raise DatasetPlanError("paths: at least one teacher JSONL is required")
    for file in files:
        if not file.is_file():
            raise DatasetPlanError(f"{file}: input file does not exist")
    return sorted(files)


def audit_teacher_label_dir(
    paths: str | Path | Iterable[str | Path],
    *,
    expected_seeds: Iterable[int] = range(1000, 1020),
    tolerance: float | None = None,
    command: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Aggregate the 20 fast teacher runs into one S1 label audit.

    ``paths`` may be a directory (its four-digit ``*.jsonl`` files are used, so
    ``smoke.jsonl`` is ignored), one file, or an explicit iterable.  Seeds are
    taken from each report row and cross-checked against the file name; a
    missing or mismatching seed fails the audit.  The result includes
    ``per_seed`` decisions, duplicate ``(seed, decision)`` counts, the
    calibrated survival totals, query coverage, first-action distribution,
    ``observations_present`` and the embedded :func:`validate_s1_coverage`
    verdict (``against_s1``).
    """
    files = _resolve_audit_paths(paths)
    if not files:
        raise DatasetPlanError(
            f"{paths}: no four-digit *.jsonl teacher run found in the directory"
        )
    expected = _seed_list(expected_seeds)

    runs: list[dict[str, Any]] = []
    run_seeds: list[int] = []
    per_seed: dict[int, int] = {}
    seen_seed_keys: dict[tuple[int, int], str] = {}
    cross_file_samples: list[dict[str, Any]] = []
    first_action = _empty_action_counts()
    total_decisions = 0
    total_verified = 0
    alive = dead = unknown = 0
    died_true = died_false = 0
    query_entries = query_verified = query_unknown = 0
    decisions_with_observations = 0
    observation_keys: set[str] = set()
    tolerances: set[float] = set()
    decision_frames: set[int] = set()
    total_bytes = 0

    for file in files:
        summary, keys = _audit_teacher_label_file(
            file, tolerance=tolerance, collect_keys=True
        )
        seed = summary.get("seed")
        if seed is None:
            raise DatasetPlanError(
                f"{file}: no seed in the report row and no four-digit file name"
            )
        runs.append(summary)
        run_seeds.append(seed)
        per_seed[seed] = per_seed.get(seed, 0) + int(summary["decisions"])
        total_decisions += int(summary["decisions"])
        total_verified += int(summary["verified_plans"])
        alive += int(summary["alive"])
        dead += int(summary["dead"])
        unknown += int(summary["unknown"])
        died_true += int(summary["died_true_plans"])
        died_false += int(summary["died_false_plans"])
        query = summary["query"]
        query_entries += int(query["entries"])
        query_verified += int(query["verified"])
        query_unknown += int(query["unknown"])
        decisions_with_observations += int(summary["decisions_with_observations"])
        observation_keys.update(summary["observation_keys_seen"])
        tolerances.add(float(summary["tolerance"]))
        decision_frames.add(int(summary["decision_frames"]))
        total_bytes += int(summary["bytes"])
        for action in range(tl.N_CAND):
            target = first_action[action]
            source = summary["first_action"][action]
            for field in ("verified_plans", "verified_alive", "verified_dead", "unknown"):
                target[field] += int(source[field])
        for key in keys:
            compound = (seed, key)
            if compound in seen_seed_keys:
                if len(cross_file_samples) < MAX_RECORDED_DUPLICATES:
                    cross_file_samples.append(
                        {
                            "seed": seed,
                            "decision": key,
                            "first_path": seen_seed_keys[compound],
                            "duplicate_path": str(file),
                        }
                    )
            else:
                seen_seed_keys[compound] = str(file)

    within_run_duplicates = sum(
        int(run["duplicate_decision_keys"]) for run in runs
    )
    # ``seen_seed_keys`` holds every unique (seed, decision) pair, so it is the
    # global unique decision count even when the same seed appears twice.
    unique_decisions = len(seen_seed_keys)
    total_duplicates = total_decisions - unique_decisions
    cross_file_duplicates = total_duplicates - within_run_duplicates
    observations_present = bool(
        runs and all(run["observations_present"] for run in runs)
    )
    seeds = sorted(per_seed)
    expected_values = sorted(expected)
    missing_seeds = sorted(set(expected_values) - set(seeds))
    unexpected_seeds = sorted(set(seeds) - set(expected_values))
    duplicate_seed_runs = sorted(
        seed for seed in set(run_seeds) if run_seeds.count(seed) > 1
    )
    seed_coverage = {
        "expected": expected_values,
        "observed": seeds,
        "missing": missing_seeds,
        "unexpected": unexpected_seeds,
        "one_run_per_seed": len(seeds) == len(runs),
        "complete": (
            not missing_seeds
            and not unexpected_seeds
            and len(seeds) == len(runs)
        ),
    }

    core: dict[str, Any] = {
        "schema": S1_AUDIT_SCHEMA,
        "scope": S1_SCOPE,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "tool": {
            "module": "touhou_rl.v410.dataset_plan",
            "version": PACKAGE_VERSION,
            "python": platform.python_version(),
            "command": list(command) if command is not None else None,
        },
        "mode": "fast",
        "source": {
            "kind": "directory" if isinstance(paths, (str, Path)) else "files",
            "root": str(paths) if isinstance(paths, (str, Path)) else None,
            "paths": [str(file) for file in files],
            "runs": len(files),
            "bytes": total_bytes,
        },
        "runs": len(files),
        "seeds": seeds,
        "unique_seeds": len(seeds),
        "expected_seeds": expected_values,
        "seed_coverage": seed_coverage,
        "duplicate_seed_runs": duplicate_seed_runs,
        "per_seed": {str(seed): per_seed[seed] for seed in seeds},
        "total_decisions": total_decisions,
        "unique_decisions": unique_decisions,
        "total_verified_plans": total_verified,
        "alive": alive,
        "dead": dead,
        "unknown": unknown,
        "survival_counts": {
            "verified_alive": alive,
            "verified_dead": dead,
            "unknown": unknown,
        },
        "died_true_plans": died_true,
        "died_false_plans": died_false,
        "query": {
            "candidates_per_decision": tl.N_CAND,
            "entries": query_entries,
            "verified": query_verified,
            "unknown": query_unknown,
            "coverage": round(query_verified / query_entries, 6)
            if query_entries
            else 0.0,
        },
        "first_action": first_action,
        "duplicate_decision_keys": total_duplicates,
        "duplicate_keys": {
            "within_run": within_run_duplicates,
            "cross_file": cross_file_duplicates,
            "total": total_duplicates,
            "samples": cross_file_samples,
        },
        "observations_present": observations_present,
        "decisions_with_observations": decisions_with_observations,
        "observation_keys_seen": sorted(observation_keys),
        "tolerance": next(iter(tolerances)) if len(tolerances) == 1 else sorted(tolerances),
        "decision_frames": sorted(decision_frames),
        "synthetic_padding": False,
        "per_run": [
            {
                "path": run["path"],
                "seed": run["seed"],
                "sha256": run["sha256"],
                "bytes": run["bytes"],
                "decisions": run["decisions"],
                "verified_plans": run["verified_plans"],
                "alive": run["alive"],
                "dead": run["dead"],
                "unknown": run["unknown"],
                "query_coverage": run["query"]["coverage"],
                "duplicate_decision_keys": run["duplicate_decision_keys"],
                "observations_present": run["observations_present"],
                "stop_reason": None
                if run["report"] is None
                else run["report"].get("stop_reason"),
                "stage_clear": None
                if run["report"] is None
                else run["report"].get("stage_clear"),
                "deaths_observed": None
                if run["report"] is None
                else run["report"].get("deaths_observed"),
            }
            for run in runs
        ],
    }
    core["against_s1"] = validate_s1_coverage(core)
    core["not_claimed"] = _audit_not_claimed()
    core["limits"] = _audit_limits(core)
    return core


def _audit_not_claimed() -> list[str]:
    return [
        "not a G410-1 pass: this is an offline label audit of existing fast teacher "
        "JSONL, not a gate, dataset acceptance or capability result",
        "not a new dataset: no run was launched, no data was collected, and the 20 "
        "teacher JSONL files are read-only inputs",
        "not an observation dataset: the teacher rows carry no play/HUD pixels, so "
        "the S1 audit is blocked on observations even when labels are complete",
        "verified_alive is the WP02.4 calibrated model-consistency verdict, not a "
        "survival guarantee; unknown is never a death",
    ]


def _audit_limits(audit: Mapping[str, Any]) -> list[str]:
    limits = [
        "label coverage and observation coverage are separate: this audit can only "
        "measure the first; observations_present is false for the existing runs",
        "the 20 fast runs are one mode (fast), one stage (0) and one difficulty "
        "(normal); they are not a multi-stage or multi-difficulty dataset",
        "the first_action distribution counts verified plans, not decisions: one "
        "decision can carry several verified plans",
        "duplicate decision keys are counted per run and for repeated runs; the "
        "audit never collapses them",
    ]
    if audit.get("dead") == 0:
        limits.append(
            "verified_dead is 0 because the 20 runs observed no deaths; the death "
            "branch is covered by WP02 tests, not by this corpus"
        )
    if audit.get("unknown", 0) > 0:
        limits.append(
            f"{audit.get('unknown')} verified plan(s) are unknown under the "
            "calibrated rule and are not negative samples"
        )
    if isinstance(audit.get("tolerance"), list):
        limits.append("the runs used different calibrated tolerances")
    return limits


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _parse_seed_spec(text: str) -> list[int]:
    """Parse ``1000-1019`` or comma-separated seeds into a sorted list."""
    if not isinstance(text, str) or not text.strip():
        raise DatasetPlanError(f"seed spec: expected 'A-B' or a list, got {text!r}")
    text = text.strip()
    if "-" in text and "," not in text:
        start_text, _, end_text = text.partition("-")
        if start_text.strip().isdigit() and end_text.strip().isdigit():
            start, end = int(start_text), int(end_text)
            if start > end:
                raise DatasetPlanError(f"seed spec: start {start} > end {end}")
            return list(range(start, end + 1))
    parts = [part.strip() for part in text.split(",") if part.strip()]
    values = [int(part) for part in parts if part.isdigit()]
    if not values or len(values) != len(parts):
        raise DatasetPlanError(f"seed spec: invalid value in {text!r}")
    return sorted(set(values))


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m touhou_rl.v410.dataset_plan",
        description=(
            "WP03.0: write the D410-S1 / D410-MULTI dataset plans, audit existing "
            "fast teacher JSONL for S1 label coverage, and validate both datasets "
            "fail-closed.  Offline only: never launches the game, trains or collects."
        ),
    )
    parser.add_argument(
        "--audit-dir",
        type=Path,
        required=True,
        help="directory with four-digit teacher JSONL files (e.g. /tmp/v410_fast20)",
    )
    parser.add_argument(
        "--audit-out", type=Path, default=None, help="write the S1 label audit JSON here"
    )
    parser.add_argument(
        "--plan-out", type=Path, default=None, help="write the plan evidence JSON here"
    )
    parser.add_argument(
        "--expected-seeds",
        default="1000-1019",
        help="expected S1 seed block, e.g. 1000-1019 (default: 1000-1019)",
    )
    parser.add_argument(
        "--require-pass",
        action="store_true",
        help="exit non-zero unless both the S1 and MULTI validators pass",
    )
    parser.add_argument("--quiet", action="store_true", help="only print failures")
    return parser


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def _multi_probe_manifest() -> dict[str, Any]:
    """An honest empty MULTI manifest: no multi-stage data was collected."""
    return {
        "schema": "v410-multi-coverage-manifest/1",
        "total_frames": 0,
        "stages": {},
        "trajectories": [],
        "observations_present": False,
        "labels_present": False,
        "synthetic_padding": False,
        "data_status": "not_collected",
        "note": (
            "WP03.0 only pre-registers D410-MULTI; no multi-stage frames were "
            "collected in this work package, so the validator fails closed"
        ),
    }


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point.  Returns 0 on evidence written, 2/3/4 on failures."""
    parser = _build_parser()
    args = parser.parse_args(argv)
    command = [
        "python",
        "-m",
        "touhou_rl.v410.dataset_plan",
        *(list(argv) if argv is not None else list(sys.argv[1:])),
    ]
    try:
        expected_seeds = _parse_seed_spec(args.expected_seeds)
        s1_plan = build_s1_plan(seeds=expected_seeds)
        multi_plan = build_multi_plan()
        audit = audit_teacher_label_dir(
            args.audit_dir,
            expected_seeds=expected_seeds,
            command=command,
        )
    except (DatasetPlanError, OSError) as exc:
        print(f"dataset_plan: FAILED (fail-closed): {exc}", file=sys.stderr)
        return EXIT_AUDIT_FAILED

    s1_coverage = audit["against_s1"]
    multi_probe = _multi_probe_manifest()
    multi_coverage = validate_multi_coverage(multi_probe)
    audit_sha = None
    audit_bytes = None
    if args.audit_out is not None:
        try:
            _write_json(args.audit_out, audit)
            audit_sha = _sha256_file(args.audit_out)
            audit_bytes = args.audit_out.stat().st_size
        except OSError as exc:
            print(f"dataset_plan: FAILED writing audit: {exc}", file=sys.stderr)
            return EXIT_AUDIT_FAILED

    plan_payload: dict[str, Any] = {
        "schema": PLAN_EVIDENCE_SCHEMA,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "tool": {
            "module": "touhou_rl.v410.dataset_plan",
            "version": PACKAGE_VERSION,
            "python": platform.python_version(),
            "command": command,
        },
        "work_package": "WP03.0",
        "s1_plan": s1_plan,
        "multi_plan": multi_plan,
        "s1_coverage": s1_coverage,
        "multi_coverage": multi_coverage,
        "multi_coverage_probe": multi_probe,
        "s1_label_audit": {
            "path": None if args.audit_out is None else str(args.audit_out),
            "sha256": audit_sha,
            "bytes": audit_bytes,
            "runs": audit["runs"],
            "total_decisions": audit["total_decisions"],
            "unique_seeds": audit["unique_seeds"],
            "observations_present": audit["observations_present"],
            "status": s1_coverage["status"],
        },
        "pytest": {
            "command": (
                "python -m pytest -p no:cacheprovider "
                "--basetemp .tmp_v410_wp03_pytest -q tests/test_v410_dataset_plan.py"
            ),
            "note": "the WP03.0 pytest statistics are recorded in PLAN.md",
        },
        "not_claimed": [
            "not a G410-1 pass: this writes plans and audits existing teacher labels; "
            "no dataset acceptance gate is satisfied",
            "not a new dataset: no game run, collection, training or D1 rewrite happened",
            "not D410-MULTI data: the multi validator is run against an explicit "
            "not_collected manifest and fails closed",
            "not observation coverage: the S1 audit reports observations_present=false, "
            "so the dataset is blocked until WP03.1 collects real observation bytes",
        ],
        "limits": [
            "the S1 label audit covers 20 fast teacher runs on stage 0 / normal; it is "
            "not a multi-stage or multi-difficulty coverage claim",
            "the teacher JSONL has no play/HUD pixels, frame stack or action history, "
            "so label coverage is not observation coverage",
            "the MULTI plan is pre-registration only; no frames exist yet",
        ],
        "next": [
            "WP03.1: collect real observations (play 112x96, HUD 56x160, 4-frame "
            "stack, 8-action history) for the 20 S1 seeds, then re-run this audit",
            "WP03.1: make the observation writer emit obs_sha per decision and per "
            "run, so observations_present can be proven rather than inferred",
            "WP03.2: start the MULTI collection after S1 observations exist; the "
            "validator already rejects missing stages, short stages, duplicate "
            "trajectories, synthetic padding and missing obs/labels",
        ],
    }

    if args.plan_out is not None:
        try:
            _write_json(args.plan_out, plan_payload)
        except OSError as exc:
            print(f"dataset_plan: FAILED writing plan: {exc}", file=sys.stderr)
            return EXIT_AUDIT_FAILED

    if not args.quiet:
        print(
            "dataset_plan: runs={runs} decisions={decisions} unique_decisions={unique} "
            "seeds={seeds} alive={alive} dead={dead} unknown={unknown} "
            "duplicates={dups} observations_present={obs} s1={s1} multi={multi}".format(
                runs=audit["runs"],
                decisions=audit["total_decisions"],
                unique=audit["unique_decisions"],
                seeds=audit["unique_seeds"],
                alive=audit["alive"],
                dead=audit["dead"],
                unknown=audit["unknown"],
                dups=audit["duplicate_decision_keys"],
                obs=str(audit["observations_present"]).lower(),
                s1=s1_coverage["status"],
                multi=multi_coverage["status"],
            )
        )
        if args.audit_out is not None:
            print(
                f"dataset_plan: audit -> {args.audit_out} "
                f"(sha256={audit_sha}, bytes={audit_bytes})"
            )
        if args.plan_out is not None:
            print(f"dataset_plan: plan -> {args.plan_out}")

    if args.require_pass and not (
        s1_coverage["passed"] and multi_coverage["passed"]
    ):
        print(
            "dataset_plan: FAILED (fail-closed): --require-pass set and coverage did "
            f"not pass (s1={s1_coverage['status']}, multi={multi_coverage['status']})",
            file=sys.stderr,
        )
        return EXIT_GATE_FAILED
    return EXIT_OK


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
