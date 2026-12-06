"""T05 / WP420-04: the bounded DAgger collector (rounds D1 ``beta = 0.25``,
D2/D3 ``beta = 0``).

What this module is
-------------------
The **student-visit** collector of WP420-04.  It runs the frozen pixel student
closed-loop in ``role="env"`` at the two-frame beat of ``obs-v420-2f``, queries a
frozen shadow teacher on *every* decision point, and mixes the executed action:

===========  ===========================================================
``beta``     what is executed
===========  ===========================================================
``0.25``     the teacher's action with probability ``beta`` (D1: "move away
             from the current candidate's error region, keep the
             interventions on record"), the student's own action otherwise
``0``        the student's action **always**; the teacher still labels every
             decision and never acts (D2/D3 鈥?label-only)
===========  ===========================================================

The teacher is queried whether or not the decision is injected, so a ``beta = 0``
round still produces a complete 18-way label per decision: that is the whole
point of label-only rounds.

What is recorded per decision
----------------------------
One JSON line in the shard's ``slots.jsonl`` carrying the ``slot_id``, the
``decision_frame``, the ``episode_seed``, the three observation planes (as
``obs/<plane>.npy`` row indices plus the files they live in), the student's
candidate, the teacher's 18-way ``scores`` / ``verified_mask`` / chosen action,
``injected``, ``agreement``, ``bomb``, the per-frame button masks, the engine's
own per-frame HASH, and the ``start_kind`` of the episode.  Nothing is
re-derived later: a reader can audit ``injected``, ``agreement`` and the realised
injection rate from the shard alone.

Fail-closed rules (the collector stops instead of guessing)
----------------------------------------------------------
1. **HASH.**  The env and the shadow teacher share one trajectory.  Before each
   decision the two must sit on the same frame with the same HASH, and after
   each frame the two must have advanced to the same frame with the same HASH.
   A single disagreement stops the round, keeps the rows already written
   (``complete: false`` + the mismatch) and never averages over a diverged pair.
2. **No teacher plan, no injection.**  A decision whose teacher produced no plan
   is not injected: substituting the student's action would report a ``beta`` the
   data does not have.
3. **Existing shard.**  A shard directory that already holds slots is refused,
   not appended to: two runs must never share one directory.
4. **Curriculum starts.**  ``natural`` is the only ``start_kind`` implemented in
   this version.  A config that asks for a teacher-mid or previous-failure start
   is *refused*, and a natural-only run reports the two missing kinds (with zero
   counts and the reason) in ``meta.json`` and in the round report.  A curriculum
   start is never simulated.
5. **``beta = 0`` is label-only.**  :func:`require_label_only` re-reads the
   finished round: a single injected decision (or a non-zero
   ``injection_rate``) in a ``beta = 0`` round fails the report closed instead of
   being reported as self-driven coverage.

What it is not
--------------
It is not an evaluation and it is not a capability claim: the episode lengths and
the injection rate measure the *visit distribution*, not the policy's strength.
``G420-3`` needs two ``beta = 0`` rounds and at least 50,000 self-driven
decisions; D1 is one ``beta = 0.25`` round of 5,000 decisions and round D2 is one
``beta = 0`` round of 25,000, so neither opens that gate alone
(``evidence/T05/DAGGER_D1.md``, ``evidence/T05/DAGGER_D2.md``).

It also does not train.  The aggregate that the round's training consumes is
built by :func:`build_aggregate_dataset`, which keeps the plan's fixed
50 / 30 / 20 shape (current round / most recent history round / fixed BC) and
says out loud which of the three it could actually separate — and, when the
history round is short, which share is a declared corpus top-up.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import shutil
import time
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np

from touhou_rl.v420 import contracts as C
from touhou_rl.v420 import dataset_2f as DS
from touhou_rl.v420.eval import (
    EXIT_EVIDENCE,
    EXIT_OK,
    EXIT_USAGE,
    is_absolute_path,
    join_path,
    write_json,
)

SCHEMA = "v420-dagger/1"
ROUND_SCHEMA = "v420-dagger-round/1"
SHARD_SCHEMA = "v420-dagger-shard/1"
SLOT_SCHEMA = "v420-dagger-slot/1"
CONFIG_SCHEMA = "v420-dagger-round-config/1"
AGGREGATE_SCHEMA = "v420-dagger-aggregate/1"
IMPLEMENTED_BY = "T05"

#: Round -> the plan's teacher-execution probability.
BETA_BY_ROUND: dict[str, float] = {"D1": 0.25, "D2": 0.0, "D3": 0.0}
ROUNDS = tuple(BETA_BY_ROUND)

#: ``fast`` at the two-frame beat: one teacher decision per student decision.
TEACHER_PROFILE = "fast"
TEACHER_REPLAN_DECISIONS = 1
#: ``shoot_pulse_period`` is measured in **decisions**, not frames.  The legacy
#: 4-frame block released SHOOT every 24 decisions = 96 frames; at the two-frame
#: beat the same 96-frame cadence is 48 decisions (PROGRESS 搂6.4).
TEACHER_SHOOT_PULSE_PERIOD = 48
#: ``fast`` = horizon 32 / beam 24 / verify_k 1 / 1 iteration; the internal
#: frames one query spends is ``horizon * (1 + verify_k)`` = 64 (T03 搂3).
TEACHER_INTERNAL_FRAMES_PER_QUERY = 64

#: The plan's first-round budget: a 5,000-decision pilot, then at most 25,000.
PILOT_DECISIONS = 5000
MAX_ROUND_DECISIONS = 25000
#: The default train seeds of round D1 (``train`` partition: 1..49999 minus
#: 1000..1099 and 60000..60199).  dev 1000-1019 is never collected here.
DEFAULT_SEEDS = (3000, 3001, 3002, 3003, 3004)

#: Start kinds the plan names, in its own order.
START_NATURAL = "natural"
START_TEACHER_MID = "curriculum_teacher_mid"
START_PREV_FAILURE = "prev_round_failure"
START_KINDS = (START_NATURAL, START_TEACHER_MID, START_PREV_FAILURE)
#: What round D1 can actually produce (the other two are refused, never faked).
IMPLEMENTED_START_KINDS = (START_NATURAL,)

#: The first recorded decision frame: four rendered frames *and* eight executed
#: decisions of history must exist, so ``max(FRAME_STACK, HISTORY_SPAN_FRAMES)``
#: = 16.  The frames before it are the corpus' declared cold start and are never
#: recorded (they are also never padded into a slot).
FIRST_DECISION_FRAME = DS.FIRST_DECISION_FRAME
COLD_START_DECISION_FRAMES = DS.COLD_START_DECISION_FRAMES

#: ``adopted`` aggregates: current round / most recent history round / fixed BC.
AGGREGATE_SHARES = {"current_round": 0.50, "history_round": 0.30, "fixed_bc": 0.20}

#: The frozen v4.1.0 runner whose ``EnvHarnessClient`` the env role uses.
FROZEN_EVALUATOR = "tools/rl/v410_student_eval.py"
#: The frozen model's parameter count (a load that drifts is refused).
B0_PARAMETERS = 731_802
STUDENT_DEVICE = "cpu"

#: Engine replies carry a 16-hex state hash.
_HASH_LEN = 16

OBS_PLANES = ("play96x112", "hud", "act_hist")
OBS_DTYPE = "uint8"
OBS_SHAPES = {
    "play96x112": (C.FRAME_STACK, *C.PLAY_SHAPE),
    "hud": C.HUD_SHAPE,
    "act_hist": (C.ACTION_HISTORY, C.N_MOVE_FOCUS),
}

LIMITS = [
    "this round is a beta = 0.25 collection: its decisions are partly teacher-driven, "
    "so they are not self-driven (beta = 0) coverage and cannot open G420-3",
    "round D1 is 5,000 decisions; the plan's G420-3 evidence needs two beta = 0 "
    "rounds accumulating at least 50,000 self-driven decisions",
    "only natural starts are implemented: the teacher-mid and previous-failure start "
    "kinds of the plan's 50/30/20 split are absent and reported as absent",
    "the aggregate's history-round and fixed-BC shares are both drawn from the one "
    "consumed corpus (19,772 slots) because no earlier v4.2.0 round exists; the "
    "shares are the plan's, the *sources* are the bootstrap recipe",
    "no game metric is produced by a collection round; the trained checkpoint is "
    "measured separately on the frozen development suite",
]

#: What round D2 (``beta = 0``) does **not** claim.  The label-only round is the
#: one place where a mistake shows up as a capability claim, so its limits are
#: spelled out separately from D1's.
LIMITS_LABEL_ONLY = [
    "this round is a beta = 0 collection: the teacher labels every decision and never "
    "executes, so the decisions are the student's own visit distribution",
    "round D2 is 25,000 self-driven decisions; G420-3 needs two beta = 0 rounds "
    "accumulating at least 50,000, so D2 alone cannot open the gate",
    "the rollout student is round D1's trained checkpoint; the round measures the "
    "states *that* student visits, not the states the D2-trained student will visit",
    "only natural starts are implemented: the teacher-mid and previous-failure start "
    "kinds of the plan's 50/30/20 split are absent and reported as absent (a "
    "self-driven round from a natural start is not a curriculum)",
    "the aggregate's history share is round D1's own collection topped up from the "
    "consumed corpus because 5,000 < 15,000; the shares are the plan's, the corpus "
    "top-up is the declared bootstrap",
    "no game metric is produced by a collection round; the trained checkpoint is "
    "measured separately on the frozen development suite",
]


def round_limits(round_id: str) -> list[str]:
    """The limits block a round writes into its shards and its report."""

    return list(LIMITS_LABEL_ONLY) if str(round_id) != "D1" else list(LIMITS)



class DaggerError(RuntimeError):
    """The round configuration, the pair alignment or a shard cannot be trusted."""


class AlignmentError(DaggerError):
    """The env and the shadow teacher are no longer the same trajectory."""


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------
def utc_now() -> str:
    from datetime import datetime, timezone

    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(path: str | Path) -> str | None:
    target = Path(path)
    if not target.is_file():
        return None
    digest = hashlib.sha256()
    with target.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def is_hash(value: Any) -> bool:
    return (isinstance(value, str) and len(value) == _HASH_LEN
            and all(char in "0123456789abcdef" for char in value))


def _require_text(config: Mapping[str, Any], key: str) -> str:
    value = config.get(key)
    if not isinstance(value, str) or not value.strip():
        raise DaggerError(f"config[{key!r}] must be a non-empty path, got {value!r}")
    return value.strip()


def _resolve_path(config: Mapping[str, Any], value: str) -> str:
    text = value.strip()
    if is_absolute_path(text):
        return text
    root = config.get("root420")
    if isinstance(root, str) and root.strip():
        return join_path(root.strip(), text)
    return text


def _jsonable(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist())
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    return value


# ---------------------------------------------------------------------------
# pure logic: beta, draws, mixing
# ---------------------------------------------------------------------------
def check_beta(beta: Any) -> float:
    """Validate the teacher-execution probability."""

    try:
        value = float(beta)
    except (TypeError, ValueError) as exc:
        raise DaggerError(f"beta {beta!r} is not a number: {exc}") from exc
    if not math.isfinite(value):
        raise DaggerError(f"beta {beta!r} is not finite")
    if value < 0.0 or value > 1.0:
        raise DaggerError(f"beta {value} is outside [0, 1]")
    return value


def check_round(round_id: Any, beta: Any) -> tuple[str, float]:
    """Check the round's name against its frozen beta; a drift is refused."""

    name = str(round_id or "").strip()
    if name not in BETA_BY_ROUND:
        raise DaggerError(
            f"round {round_id!r} is not one of {ROUNDS}; the three rounds have "
            f"frozen betas {BETA_BY_ROUND}")
    value = check_beta(beta)
    expected = BETA_BY_ROUND[name]
    if abs(value - expected) > 1e-12:
        raise DaggerError(
            f"round {name} is defined with beta = {expected}, the configuration "
            f"asks for {value}; a round's beta is not a free parameter")
    return name, value


def check_action(value: Any, *, name: str = "action",
                 allow_none: bool = False) -> int | None:
    """Validate one 18-way candidate index before it can reach an engine."""

    if value is None:
        if allow_none:
            return None
        raise DaggerError(f"{name} is None but an action is required")
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise DaggerError(f"{name} must be an int, got {value!r}")
    action = int(value)
    if not 0 <= action < C.N_MOVE_FOCUS:
        raise DaggerError(
            f"{name} {action} is outside [0,{C.N_MOVE_FOCUS}); refusing to act on a "
            f"broken policy or a broken teacher")
    return action


def check_bomb(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise DaggerError(f"bomb must be an int, got {value!r}")
    bomb = int(value)
    if bomb not in (0, 1):
        raise DaggerError(f"bomb must be 0 or 1, got {bomb}")
    return bomb


def check_draw(draw: Any) -> float:
    try:
        value = float(draw)
    except (TypeError, ValueError) as exc:
        raise DaggerError(f"injection draw {draw!r} is not a number: {exc}") from exc
    if not math.isfinite(value):
        raise DaggerError(f"injection draw {draw!r} is not finite")
    if not 0.0 <= value < 1.0:
        raise DaggerError(f"injection draw {draw!r} is not in [0, 1)")
    return value


def inject_decision(draw: float, beta: float, teacher_cand: int | None) -> bool:
    """Should this decision execute the teacher's action?

    ``draw < beta`` is the injection event.  A decision without a teacher plan is
    **never** injected: there is no teacher action to inject, and substituting the
    student's would report a beta the data does not have.
    """

    value = check_beta(beta)
    sample = check_draw(draw)
    if teacher_cand is None:
        return False
    check_action(teacher_cand, name="teacher_cand")
    return sample < value


def episode_rng_seed(rng_seed: int, seed: int) -> int:
    """The per-episode injection-RNG seed (``rng_seed + seed``)."""

    if isinstance(rng_seed, bool) or not isinstance(rng_seed, int) or rng_seed < 0:
        raise DaggerError(f"rng_seed must be a non-negative int, got {rng_seed!r}")
    return int(rng_seed) + int(seed)


class InjectionRng:
    """The per-episode beta-injection RNG (one ``numpy`` PCG64 draw per decision)."""

    def __init__(self, seed: int) -> None:
        if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
            raise DaggerError(f"rng seed must be a non-negative int, got {seed!r}")
        self.seed = int(seed)
        self._generator = np.random.default_rng(self.seed)
        self._digest = hashlib.sha256()
        self.draws = 0

    def draw(self) -> float:
        value = float(self._generator.random())
        if not 0.0 <= value < 1.0:
            raise DaggerError(f"RNG produced draw {value!r} outside [0, 1)")
        self.draws += 1
        self._digest.update(np.asarray([value], dtype=np.float64).tobytes())
        return value

    def digest(self) -> str:
        return self._digest.hexdigest()


def draw_sequence(rng_seed: int, *, count: int) -> list[float]:
    """The first ``count`` draws of one episode (the tests and ``plan`` use this)."""

    if count < 0:
        raise DaggerError(f"count must be >= 0, got {count}")
    rng = InjectionRng(int(rng_seed))
    return [rng.draw() for _ in range(int(count))]


def mix_decision(
    *,
    decision: int,
    frame: int,
    draw: float,
    beta: float,
    student_cand: int,
    teacher_cand: int | None,
    teacher_slots: Sequence[int] = (),
    teacher_bomb: int = 0,
) -> dict[str, Any]:
    """One decision's beta-mixing verdict, validated end to end.

    ``agreement`` is the definition this module uses everywhere: *the teacher's
    chosen action equals the student's argmax at the same decision point*, and it
    is ``False`` when the teacher produced no plan (there is nothing to agree
    with).  ``injected`` is independent of it: a decision can agree and still be
    "injected" (the teacher's and the student's actions coincide, so the executed
    action is both).
    """

    if decision < 0 or frame < 0:
        raise DaggerError(f"decision/frame must be >= 0, got {decision}/{frame}")
    value = check_beta(beta)
    sample = check_draw(draw)
    student = check_action(student_cand, name="student_cand")
    teacher = check_action(teacher_cand, name="teacher_cand", allow_none=True)
    slots = [check_action(item, name=f"teacher_slots[{index}]")
             for index, item in enumerate(teacher_slots)]
    if teacher is not None and not slots:
        slots = [int(teacher)]
    if teacher is None and slots:
        raise DaggerError(
            "teacher_slots is non-empty but teacher_cand is None; the teacher label "
            "is inconsistent")
    injected = inject_decision(sample, value, teacher)
    if injected:
        executed = int(teacher)
        bomb = check_bomb(teacher_bomb)
        source = "teacher"
    else:
        executed = int(student)
        bomb = 0
        source = "student" if teacher is not None else "student_no_teacher"
    return {
        "decision": int(decision),
        "frame": int(frame),
        "beta": value,
        "draw": sample,
        "injected": bool(injected),
        "teacher_available": teacher is not None,
        "student_cand": int(student),
        "teacher_cand": None if teacher is None else int(teacher),
        "teacher_slots": slots,
        "executed_cand": int(executed),
        "executed_bomb": int(bomb),
        "agreement": bool(teacher is not None and int(teacher) == int(student)),
        "source": source,
    }


# ---------------------------------------------------------------------------
# pure logic: HASH alignment
# ---------------------------------------------------------------------------
def align_pair(*, decision: int, boundary: str, frame: int,
               shadow_hash: str, env_hash: str,
               shadow_frames: int | None = None,
               env_frames: int | None = None) -> dict[str, Any]:
    """Compare one checkpoint; ``equal`` also requires both frame counters to agree."""

    for side, value in (("shadow", shadow_hash), ("env", env_hash)):
        if not is_hash(value):
            raise AlignmentError(
                f"decision {decision} {boundary}: {side} hash {value!r} is not a "
                f"16-hex engine hash")
    same_hash = str(shadow_hash) == str(env_hash)
    frames_ok = True
    if shadow_frames is not None and int(shadow_frames) != int(frame):
        frames_ok = False
    if env_frames is not None and int(env_frames) != int(frame):
        frames_ok = False
    return {
        "decision": int(decision),
        "boundary": str(boundary),
        "frame": int(frame),
        "shadow": str(shadow_hash),
        "env": str(env_hash),
        "shadow_frames": None if shadow_frames is None else int(shadow_frames),
        "env_frames": None if env_frames is None else int(env_frames),
        "equal": bool(same_hash and frames_ok),
        "source": "v420 dagger A/B (env x shadow teacher)",
    }


def require_aligned(pairs: Iterable[Mapping[str, Any]], *,
                    decisions: int) -> dict[str, Any]:
    """Count the checkpoints and raise on the first disagreement (fail closed)."""

    rows = [dict(row) for row in pairs]
    bad = [row for row in rows if not row["equal"]]
    report = {
        "method": "hash-checkpoint",
        "decisions": int(decisions),
        "boundaries": len(rows),
        "checkpoints_equal": len(rows) - len(bad),
        "checkpoints_mismatched": len(bad),
        "first_mismatch": bad[0] if bad else None,
        "all_equal": not bad,
        "alignment_rate": (round((len(rows) - len(bad)) / len(rows), 6)
                           if rows else None),
    }
    if bad:
        first = bad[0]
        raise AlignmentError(
            f"checkpoint mismatch at decision {first['decision']} "
            f"{first['boundary']} frame {first['frame']}: shadow={first['shadow']} "
            f"env={first['env']} (shadow frames {first.get('shadow_frames')}, env "
            f"frames {first.get('env_frames')}); the pair is not the same trajectory")
    if not rows:
        raise AlignmentError("no HASH checkpoint was taken; a shard cannot claim "
                             "alignment")
    return report


# ---------------------------------------------------------------------------
# pure logic: the slot row, the counters, the report
# ---------------------------------------------------------------------------
SLOT_FIELDS = (
    "schema", "round", "contract", "obs_contract", "action_contract",
    "shard_key", "episode_seed", "slot_id", "decision_index", "decision_frame",
    "commit_frames", "duration_frames", "frames_advanced", "masks", "mask",
    "student_cand", "teacher_cand", "teacher_slots", "teacher_available",
    "injected", "agreement", "source", "executed_cand", "executed_bomb", "bomb",
    "beta", "draw", "scores", "verified_mask", "verified_count",
    "chosen_verified", "hash_pre", "hash_post", "shadow_hash_pre",
    "shadow_hash_post", "frame_hashes", "obs", "history", "start_kind",
    "release_shoot", "state",
)


def build_slot_row(
    *,
    round_id: str,
    shard_key: str,
    episode_seed: int,
    slot_id: int,
    decision_index: int,
    decision_frame: int,
    mixing: Mapping[str, Any],
    teacher_label: Mapping[str, Any],
    start_kind: str,
    episode_rng_seed_value: int,
    obs_row: int,
    history: Sequence[int],
    state: Mapping[str, Any],
    masks: Sequence[int],
    frames_advanced: int,
    env_pre: Mapping[str, Any],
    shadow_pre: Mapping[str, Any],
    env_post: Mapping[str, Any],
    shadow_post: Mapping[str, Any],
    frame_hashes: Sequence[str],
    release_shoot: bool,
) -> dict[str, Any]:
    """One ``slots.jsonl`` row, validated before it can be written.

    Everything the plan names for a decision is here; nothing is later
    re-derived.  The two label columns the aggregate needs (``executed_cand`` and
    the verified teacher choice) are kept apart exactly like the T04 corpus keeps
    them.
    """

    if start_kind not in START_KINDS:
        raise DaggerError(f"start_kind {start_kind!r} is not one of {START_KINDS}")
    if start_kind not in IMPLEMENTED_START_KINDS:
        raise DaggerError(
            f"start_kind {start_kind!r} is not implemented in this round; only "
            f"{IMPLEMENTED_START_KINDS} exist, and a curriculum start is never "
            f"simulated")
    scores = [float(value) for value in teacher_label.get("scores") or ()]
    if len(scores) != C.N_MOVE_FOCUS:
        raise DaggerError(
            f"decision {decision_index}: the teacher produced {len(scores)} scores, "
            f"{C.N_MOVE_FOCUS} are required")
    if not np.all(np.isfinite(np.asarray(scores, dtype=np.float64))):
        raise DaggerError(f"decision {decision_index}: teacher scores are not finite")
    mask_bools = [bool(value) for value in teacher_label.get("verified_mask") or ()]
    if len(mask_bools) != C.N_MOVE_FOCUS:
        raise DaggerError(
            f"decision {decision_index}: verified_mask has {len(mask_bools)} entries, "
            f"{C.N_MOVE_FOCUS} are required")
    verified_count = int(sum(1 for value in mask_bools if value))
    teacher_cand = mixing.get("teacher_cand")
    chosen_verified = bool(teacher_cand is not None
                           and mask_bools[int(teacher_cand)])
    executed = check_action(mixing.get("executed_cand"), name="executed_cand")
    frames = [int(value) for value in masks]
    if not frames:
        raise DaggerError(f"decision {decision_index}: no frame mask was executed")
    if int(frames_advanced) != len(frames):
        raise DaggerError(
            f"decision {decision_index}: {len(frames)} recorded masks for "
            f"{frames_advanced} advanced frames")
    if int(frames_advanced) > C.DECISION_FRAMES:
        raise DaggerError(
            f"decision {decision_index}: {frames_advanced} frames advanced inside one "
            f"two-frame decision")
    start = int(decision_frame)
    row = {
        "schema": SLOT_SCHEMA,
        "round": str(round_id),
        "contract": C.CONTRACT_VERSION,
        "obs_contract": C.OBS_CONTRACT,
        "action_contract": C.ACTION_CONTRACT,
        "shard_key": str(shard_key),
        "episode_seed": int(episode_seed),
        "slot_id": int(slot_id),
        "decision_index": int(decision_index),
        "decision_frame": start,
        "commit_frames": [start, start + C.DECISION_FRAMES],
        "duration_frames": C.DECISION_FRAMES,
        "frames_advanced": int(frames_advanced),
        "masks": frames,
        "mask": int(C.cand_to_mask(int(executed),
                                   check_bomb(mixing.get("executed_bomb", 0)))),
        "student_cand": int(mixing["student_cand"]),
        "teacher_cand": None if teacher_cand is None else int(teacher_cand),
        "teacher_slots": [int(value) for value in mixing.get("teacher_slots") or ()],
        "teacher_available": bool(mixing["teacher_available"]),
        "injected": bool(mixing["injected"]),
        "agreement": bool(mixing["agreement"]),
        "source": str(mixing["source"]),
        "executed_cand": int(executed),
        "executed_bomb": check_bomb(mixing.get("executed_bomb", 0)),
        "bomb": check_bomb(mixing.get("executed_bomb", 0)),
        "beta": float(mixing["beta"]),
        "draw": float(mixing["draw"]),
        "scores": scores,
        "verified_mask": mask_bools,
        "verified_count": verified_count,
        "chosen_verified": chosen_verified,
        "hash_pre": str(env_pre["hash"]),
        "hash_post": str(env_post["hash"]),
        "shadow_hash_pre": str(shadow_pre["hash"]),
        "shadow_hash_post": str(shadow_post["hash"]),
        "frame_hashes": [str(value) for value in frame_hashes],
        "obs": {
            "play": f"{DS.OBS_DIR}/play96x112.npy",
            "hud": f"{DS.OBS_DIR}/hud.npy",
            "act_hist": f"{DS.OBS_DIR}/act_hist.npy",
            "row": int(obs_row),
            "hud_frame": start - 1,
            "play_frames": [start - C.FRAME_STACK + offset
                            for offset in range(C.FRAME_STACK)],
            "history_frames": list(DS.history_window(start)),
        },
        "history": [int(value) for value in history],
        "start_kind": str(start_kind),
        "release_shoot": bool(release_shoot),
        "rng_seed": int(episode_rng_seed_value),
        "state": {
            "deaths": float(state.get("deaths") or 0.0),
            "lives_remaining": float(state.get("lives_remaining") or 0.0),
            "bombs_remaining": float(state.get("bombs_remaining") or 0.0),
            "score": int(state.get("score") or 0),
            "stage": int(state.get("stage") or 0),
            "power": float(state.get("power") or 0.0),
        },
    }
    check_slot_row(row)
    return row


def check_slot_row(row: Mapping[str, Any]) -> dict[str, str]:
    """Every consistency rule a written row must satisfy (fail closed)."""

    errors: dict[str, str] = {}

    def expect(condition: Any, message: str) -> None:
        if not condition:
            raise DaggerError(message)

    def run(name: str, fn: Callable[[], Any]) -> None:
        try:
            fn()
        except (DaggerError, C.ContractError) as exc:
            errors.setdefault(name, str(exc))
        except (KeyError, TypeError, ValueError) as exc:
            errors.setdefault(name, f"{type(exc).__name__}: {exc}")

    missing = [key for key in SLOT_FIELDS if key not in row]
    if missing:
        raise DaggerError(f"a slot row is missing {missing}")
    teacher = row.get("teacher_cand")
    student = row.get("student_cand")
    injected = bool(row.get("injected"))
    executed = row.get("executed_cand")
    beta = float(row.get("beta"))
    draw = float(row.get("draw"))
    run("injection_needs_teacher", lambda: expect(
        not injected or teacher is not None,
        f"decision {row.get('decision_index')}: injected without a teacher action"))
    run("injection_needs_beta", lambda: expect(
        not injected or draw < beta,
        f"decision {row.get('decision_index')}: injected with draw {draw} >= beta "
        f"{beta}"))
    run("injection_is_executed", lambda: expect(
        (executed == teacher) if injected else (executed == student),
        f"decision {row.get('decision_index')}: executed {executed} is not the "
        f"{'injected teacher' if injected else 'student'} action"))
    run("agreement_definition", lambda: expect(
        bool(row.get("agreement")) == (teacher is not None and teacher == student),
        f"decision {row.get('decision_index')}: the agreement flag is not "
        f"'teacher cand == student cand'"))
    run("mask_roundtrip", lambda: expect(
        C.mask_to_cand(int(row.get("mask"))) == (int(executed),
                                                 int(row.get("executed_bomb"))),
        f"decision {row.get('decision_index')}: the committed mask does not decode "
        f"back to (executed_cand, bomb)"))
    run("verified_count", lambda: expect(
        int(row.get("verified_count"))
        == sum(1 for value in row.get("verified_mask") or () if value),
        f"decision {row.get('decision_index')}: verified_count disagrees with the "
        f"mask"))
    run("chosen_verified", lambda: expect(
        bool(row.get("chosen_verified"))
        == (teacher is not None
            and bool((row.get("verified_mask") or ())[int(teacher)])),
        f"decision {row.get('decision_index')}: chosen_verified disagrees with the "
        f"teacher's mask"))
    run("hashes", lambda: expect(
        all(is_hash(row.get(key)) for key in
            ("hash_pre", "hash_post", "shadow_hash_pre", "shadow_hash_post")),
        f"decision {row.get('decision_index')}: a HASH field is not a 16-hex engine "
        f"hash"))
    run("history_length", lambda: expect(
        len(row.get("history") or ()) == C.ACTION_HISTORY,
        f"decision {row.get('decision_index')}: history has "
        f"{len(row.get('history') or ())} entries, {C.ACTION_HISTORY} are required"))
    run("start_kind", lambda: expect(
        row.get("start_kind") in START_KINDS,
        f"decision {row.get('decision_index')}: unknown start_kind "
        f"{row.get('start_kind')!r}"))
    run("frame_hashes", lambda: expect(
        len(row.get("frame_hashes") or ()) == int(row.get("frames_advanced")),
        f"decision {row.get('decision_index')}: {len(row.get('frame_hashes') or ())} "
        f"frame hashes for {row.get('frames_advanced')} frames"))
    run("masks", lambda: expect(
        1 <= int(row.get("frames_advanced")) <= C.DECISION_FRAMES
        and len(row.get("masks") or ()) == int(row.get("frames_advanced")),
        f"decision {row.get('decision_index')}: {len(row.get('masks') or ())} "
        f"recorded masks for {row.get('frames_advanced')} advanced frames (one "
        f"decision covers 1..{C.DECISION_FRAMES} frames)"))
    if errors:
        raise DaggerError(f"the slot row violates the contract: {errors}")
    return errors


def summarise_injection(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """The injection / agreement accounting of one finished shard."""

    decisions = len(rows)
    available = sum(1 for row in rows if row["teacher_available"])
    injections = sum(1 for row in rows if row["injected"])
    agree = sum(1 for row in rows if row["agreement"])
    bombs = sum(1 for row in rows if int(row.get("executed_bomb") or 0) == 1)
    releases = sum(1 for row in rows if row.get("release_shoot"))
    if decisions and injections > available:
        raise DaggerError("more injections than teacher-labelled decisions")
    frames = sum(int(row["frames_advanced"]) for row in rows)
    betas = sorted({float(row["beta"]) for row in rows})
    return {
        "decisions": int(decisions),
        "frames": int(frames),
        "teacher_available": int(available),
        "injections": int(injections),
        "injection_rate": round(injections / decisions, 6) if decisions else None,
        "injection_rate_over_available": (round(injections / available, 6)
                                          if available else None),
        "agreement": int(agree),
        "agreement_rate": round(agree / decisions, 6) if decisions else None,
        "disagreement": int(decisions - agree),
        "disagreement_rate": (round((decisions - agree) / decisions, 6)
                              if decisions else None),
        "bomb_decisions": int(bombs),
        "shoot_release_decisions": int(releases),
        "beta_values": betas,
        "definitions": {
            "injected": "this decision executed the teacher's chosen action because "
                        "its seeded draw was < beta",
            "agreement": "the teacher's chosen action equals the student's argmax at "
                         "the same decision point (independent of injected)",
        },
    }


def require_label_only(*, beta: Any, decisions: int, injections: int,
                       rounds: Sequence[Mapping[str, Any]] = ()) -> dict[str, Any]:
    """``beta = 0`` means the executed action is 100 % the student's (fail closed).

    The plan's rule for a label-only round is hard: the teacher labels, never
    acts.  So a ``beta = 0`` round whose shard reports a single injected decision
    — or a non-zero ``injection_rate`` — is not a weak round, it is a round that
    measured something else; this function refuses it instead of reporting a
    ``beta`` the data does not have.

    Round D1 (``beta = 0.25``) is not affected: there the injections are the
    round's design and only the reported rate has to match.
    """

    value = check_beta(beta)
    count = int(decisions)
    injected = int(injections)
    if count < 0 or injected < 0:
        raise DaggerError(
            f"decisions/injections must be >= 0, got {count}/{injected}")
    if injected > count:
        raise DaggerError(
            f"{injected} injected decisions out of {count}; more injections than "
            f"decisions is not a rounding error")
    per_shard: list[dict[str, Any]] = []
    for entry in rounds:
        shard_decisions = int(entry.get("decisions") or 0)
        shard_injections = int(entry.get("injections") or 0)
        if shard_injections > shard_decisions:
            raise DaggerError(
                f"shard {entry.get('shard_key')!r} reports {shard_injections} "
                f"injections out of {shard_decisions} decisions")
        per_shard.append({"shard_key": entry.get("shard_key"),
                          "decisions": shard_decisions,
                          "injections": shard_injections,
                          "injection_rate": entry.get("injection_rate")})
    rate = round(injected / count, 6) if count else None
    label_only = abs(value) <= 1e-12
    bad_shards = [row for row in per_shard if int(row["injections"]) != 0]
    if label_only:
        if injected != 0:
            raise DaggerError(
                f"beta = 0 refuses this round: {injected} of {count} decisions were "
                f"injected (injection_rate {rate}); a label-only round executes the "
                f"student's action on every decision, so the shard does not measure "
                f"the round it claims")
        if rate not in (0.0, None):
            raise DaggerError(
                f"beta = 0 refuses this round: the reported injection_rate is {rate}, "
                f"not 0")
        if bad_shards:
            raise DaggerError(
                f"beta = 0 refuses this round: {len(bad_shards)} shard(s) report an "
                f"injection ({bad_shards[0]})")
    return {
        "beta": value,
        "label_only": bool(label_only),
        "decisions": count,
        "injections": injected,
        "injection_rate": rate,
        "injection_rate_is_zero": (rate == 0.0) if count else None,
        "passed": bool((not label_only) or injected == 0),
        "per_shard": per_shard,
        "rule": ("beta = 0 => the executed action is the student's on every decision; "
                 "a non-zero injection rate fails the round closed"),
    }


def summarise_alignment(pairs: Sequence[Mapping[str, Any]], *,
                        hash_checks: int) -> dict[str, Any]:
    """Count the HASH checkpoints of one shard without ever hiding a mismatch."""

    bad = [row for row in pairs if not row["equal"]]
    return {
        "hash_checks": int(hash_checks),
        "boundaries": len(pairs),
        "pre_boundaries": sum(1 for row in pairs if row["boundary"] == "pre"),
        "post_boundaries": sum(1 for row in pairs if row["boundary"] == "post"),
        "checkpoints_equal": len(pairs) - len(bad),
        "checkpoints_mismatched": len(bad),
        "first_mismatch": bad[0] if bad else None,
        "all_equal": not bad,
        "rule": ("the env and the shadow teacher must sit on the same frame with the "
                 "same per-frame HASH before every decision and after every executed "
                 "frame; one disagreement stops the round"),
    }


def start_kind_counts(rows: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    """How many decisions each start kind contributed (all three, zeros included)."""

    counts = {kind: 0 for kind in START_KINDS}
    for row in rows:
        kind = str(row.get("start_kind"))
        if kind not in counts:
            raise DaggerError(f"a row carries unknown start_kind {kind!r}")
        counts[kind] += 1
    return counts


def shard_key(round_id: str, seed: int) -> str:
    """``dagger-D1-s0d1-seed3000``: one shard per episode seed, per round."""

    return f"dagger-{round_id}-s0d1-seed{int(seed)}"


# ---------------------------------------------------------------------------
# configuration
# ---------------------------------------------------------------------------
@dataclasses.dataclass(frozen=True)
class EpisodePlan:
    """One episode: which seed, how many decisions, which kind of start."""

    seed: int
    shard_key: str
    start_kind: str
    decisions: int

    def as_json(self) -> dict[str, Any]:
        return {
            "seed": int(self.seed),
            "shard_key": self.shard_key,
            "start_kind": self.start_kind,
            "decisions": int(self.decisions),
        }


@dataclasses.dataclass(frozen=True)
class RoundConfig:
    """Everything a collection round reads, validated once."""

    round_id: str
    beta: float
    seeds: tuple[int, ...]
    decisions: int
    episodes: tuple[EpisodePlan, ...]
    rng_seed: int
    stage: int
    difficulty: int
    team: int
    max_frames: int
    student_checkpoint: str
    student_checkpoint_sha256: str | None
    teacher_profile: str
    teacher_replan_decisions: int
    teacher_shoot_pulse_period: int
    engine: str
    engine_sha256: str | None
    data_template: str
    shard_root: Path
    work_root: Path
    v420_data: Path
    record_planes: bool
    resume_mode: str

    def as_json(self) -> dict[str, Any]:
        return {
            "round": self.round_id,
            "beta": self.beta,
            "seeds": list(self.seeds),
            "decisions": int(self.decisions),
            "decisions_per_episode": [plan.decisions for plan in self.episodes],
            "episodes": [plan.as_json() for plan in self.episodes],
            "total_decisions_planned": sum(plan.decisions for plan in self.episodes),
            "rng_seed": int(self.rng_seed),
            "stage": int(self.stage),
            "difficulty": int(self.difficulty),
            "team": int(self.team),
            "max_frames": int(self.max_frames),
            "student_checkpoint": self.student_checkpoint,
            "student_checkpoint_sha256": self.student_checkpoint_sha256,
            "teacher_profile": self.teacher_profile,
            "teacher_replan_decisions": int(self.teacher_replan_decisions),
            "teacher_shoot_pulse_period": int(self.teacher_shoot_pulse_period),
            "engine": self.engine,
            "engine_sha256": self.engine_sha256,
            "data_template": self.data_template,
            "shard_root": str(self.shard_root),
            "work_root": str(self.work_root),
            "record_planes": bool(self.record_planes),
            "resume_mode": self.resume_mode,
            "first_decision_frame": FIRST_DECISION_FRAME,
            "cold_start_decision_frames": list(COLD_START_DECISION_FRAMES),
        }


def _require_int(config: Mapping[str, Any], key: str, *, minimum: int,
                 default: int | None = None) -> int:
    value = config.get(key, default)
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise DaggerError(f"config[{key!r}] must be an int >= {minimum}, got {value!r}")
    return int(value)


def build_round_config(config: Mapping[str, Any]) -> RoundConfig:
    """Validate the configuration and resolve every path (fail closed)."""

    if not isinstance(config, Mapping):
        raise DaggerError(f"config must be a mapping, got {type(config).__name__}")
    schema = config.get("schema")
    if schema is not None and schema != CONFIG_SCHEMA:
        raise DaggerError(f"config schema {schema!r} != {CONFIG_SCHEMA!r}")

    round_id, beta = check_round(config.get("round", "D1"), config.get("beta", 0.25))

    root = _require_text(config, "root420")
    v420_data = _require_text(config, "v420_data")
    engine = _require_text(config, "engine420")
    data_template = _require_text(config, "data_dir")
    student = _resolve_path(config, _require_text(config, "student_checkpoint"))

    seeds = config.get("seeds")
    if not isinstance(seeds, Sequence) or isinstance(seeds, (str, bytes)) or not seeds:
        raise DaggerError("config.seeds must be a non-empty list of train seeds")
    seed_list = tuple(int(seed) for seed in seeds)
    try:
        C.assert_seeds_allowed(seed_list, "train")
    except C.ContractError as exc:
        raise DaggerError(f"seed partition: {exc}") from exc

    decisions = _require_int(config, "decisions", minimum=1, default=PILOT_DECISIONS)
    if decisions > MAX_ROUND_DECISIONS:
        raise DaggerError(
            f"config.decisions {decisions} is above the plan's per-round cap "
            f"{MAX_ROUND_DECISIONS}; a round's budget is not a suggestion")

    starts = config.get("starts") or {}
    if not isinstance(starts, Mapping):
        raise DaggerError("config.starts must be an object mapping seed -> start_kind")
    default_start = str(config.get("start_kind") or START_NATURAL)
    plans: list[EpisodePlan] = []
    per_episode = _require_int(config, "decisions_per_episode", minimum=1,
                               default=int(math.ceil(decisions / len(seed_list))))
    for index, seed in enumerate(seed_list):
        kind = str(starts.get(str(seed), starts.get(seed, default_start)))
        if kind not in START_KINDS:
            raise DaggerError(f"seed {seed}: unknown start_kind {kind!r}")
        if kind not in IMPLEMENTED_START_KINDS:
            raise DaggerError(
                f"seed {seed}: start_kind {kind!r} needs a curriculum that this round "
                f"does not implement ({IMPLEMENTED_START_KINDS} only); refusing instead "
                f"of simulating it")
        capacity = decisions - sum(plan.decisions for plan in plans)
        count = min(int(per_episode), int(capacity))
        if count <= 0:
            break
        plans.append(EpisodePlan(seed=int(seed), shard_key=shard_key(round_id, seed),
                                 start_kind=kind, decisions=int(count)))
    if not plans:  # pragma: no cover - decisions >= 1 and seeds non-empty
        raise DaggerError("the configuration produced no episode")
    if sum(plan.decisions for plan in plans) != decisions:
        raise DaggerError(
            f"the episode budgets sum to "
            f"{sum(plan.decisions for plan in plans)}, config.decisions is {decisions}")

    shard_root_text = config.get("shard_root")
    if not isinstance(shard_root_text, str) or not shard_root_text.strip():
        raise DaggerError("config.shard_root must be a non-empty path")
    shard_root = Path(_resolve_path(config, shard_root_text.strip()))
    try:
        DS.check_output_path(shard_root, v420_data)
    except DS.Dataset2FError as exc:
        raise DaggerError(f"shard_root: {exc}") from exc
    work_text = config.get("work_root") or str(Path(v420_data) / "T05" / "work")
    if not isinstance(work_text, str) or not work_text.strip():
        raise DaggerError("config.work_root must be a non-empty path")
    work_root = Path(_resolve_path(config, work_text.strip()))
    try:
        DS.check_output_path(work_root, v420_data)
    except DS.Dataset2FError as exc:
        raise DaggerError(f"work_root: {exc}") from exc

    profile = str(config.get("teacher_profile") or TEACHER_PROFILE).strip()
    replan = _require_int(config, "teacher_replan_decisions", minimum=1,
                          default=TEACHER_REPLAN_DECISIONS)
    if replan != TEACHER_REPLAN_DECISIONS:
        raise DaggerError(
            f"teacher_replan_decisions {replan} != {TEACHER_REPLAN_DECISIONS}: the "
            f"two-frame beat has exactly one teacher slot per student decision")
    pulse = _require_int(config, "teacher_shoot_pulse_period", minimum=0,
                         default=TEACHER_SHOOT_PULSE_PERIOD)

    resume_mode = config.get("resume_mode")
    if not isinstance(resume_mode, str) or not resume_mode.strip():
        raise DaggerError(
            "config.resume_mode must be declared (this collector refuses an existing "
            "shard; declare \"refuse_existing\" to say so)")

    expected_sha = config.get("student_checkpoint_sha256")
    if expected_sha is not None and not isinstance(expected_sha, str):
        raise DaggerError("config.student_checkpoint_sha256 must be a string")
    engine_sha = config.get("engine420_sha256")
    if engine_sha is not None and not isinstance(engine_sha, str):
        raise DaggerError("config.engine420_sha256 must be a string")

    return RoundConfig(
        round_id=round_id,
        beta=beta,
        seeds=seed_list,
        decisions=decisions,
        episodes=tuple(plans),
        rng_seed=_require_int(config, "rng_seed", minimum=0, default=42000),
        stage=_require_int(config, "stage", minimum=0, default=0),
        difficulty=_require_int(config, "difficulty", minimum=0, default=1),
        team=_require_int(config, "team", minimum=0, default=0),
        max_frames=_require_int(config, "max_frames", minimum=1, default=19887),
        student_checkpoint=student,
        student_checkpoint_sha256=(None if expected_sha is None
                                   else expected_sha.strip().lower()),
        teacher_profile=profile,
        teacher_replan_decisions=replan,
        teacher_shoot_pulse_period=pulse,
        engine=engine,
        engine_sha256=None if engine_sha is None else engine_sha.strip().lower(),
        data_template=data_template,
        shard_root=shard_root,
        work_root=work_root,
        v420_data=Path(v420_data),
        record_planes=bool(config.get("record_planes", True)),
        resume_mode=resume_mode.strip(),
    )


# ---------------------------------------------------------------------------
# the shard writer
# ---------------------------------------------------------------------------
class ShardWriter:
    """Accumulate one shard's rows and planes, then write them (fail closed)."""

    def __init__(self, *, shard_dir: Path, key: str, obs_planes: bool = True) -> None:
        self.shard_dir = Path(shard_dir)
        self.key = str(key)
        self.obs_planes = bool(obs_planes)
        self.rows: list[dict[str, Any]] = []
        self.play: list[np.ndarray] = []
        self.hud: list[np.ndarray] = []
        self.act_hist: list[np.ndarray] = []

    def __len__(self) -> int:
        return len(self.rows)

    def add(self, *, row: Mapping[str, Any], play_u8: np.ndarray,
            hud_u8: np.ndarray, hist_u8: np.ndarray) -> dict[str, Any]:
        checked = dict(row)
        check_slot_row(checked)
        if int(checked["obs"]["row"]) != len(self.rows):
            raise DaggerError(
                f"{self.key}: row {checked['decision_index']} claims obs row "
                f"{checked['obs']['row']}, the writer holds {len(self.rows)}")
        self.rows.append(checked)
        if not self.obs_planes:
            return checked
        play = np.asarray(play_u8, dtype=np.uint8)
        hud = np.asarray(hud_u8, dtype=np.uint8)
        hist = np.asarray(hist_u8, dtype=np.uint8)
        if play.shape != OBS_SHAPES["play96x112"]:
            raise DaggerError(f"{self.key}: play row {play.shape} != "
                              f"{OBS_SHAPES['play96x112']}")
        if hud.shape != OBS_SHAPES["hud"]:
            raise DaggerError(f"{self.key}: hud row {hud.shape} != "
                              f"{OBS_SHAPES['hud']}")
        if hist.shape != OBS_SHAPES["act_hist"]:
            raise DaggerError(f"{self.key}: act_hist row {hist.shape} != "
                              f"{OBS_SHAPES['act_hist']}")
        self.play.append(play)
        self.hud.append(hud)
        self.act_hist.append(hist)
        return checked

    def _write_planes(self) -> dict[str, Any]:
        arrays = {
            "play96x112": np.stack(self.play, axis=0),
            "hud": np.stack(self.hud, axis=0),
            "act_hist": np.stack(self.act_hist, axis=0),
        }
        files: dict[str, Any] = {}
        obs_dir = self.shard_dir / DS.OBS_DIR
        obs_dir.mkdir(parents=True, exist_ok=True)
        names = {"play96x112": "play96x112.npy", "hud": "hud.npy",
                 "act_hist": "act_hist.npy"}
        for plane, name in names.items():
            path = obs_dir / name
            np.save(path, arrays[plane])
            files[plane] = {
                "path": f"{DS.OBS_DIR}/{name}",
                "shape": [int(value) for value in arrays[plane].shape],
                "dtype": str(arrays[plane].dtype),
                "bytes": int(arrays[plane].nbytes),
                "sha256": sha256_file(path),
            }
        return {
            "spec_version": "obs-v420-2f",
            "source": "role=env readback encoded by the frozen obs_spec_v3 helpers",
            "planes": list(OBS_PLANES),
            "dtype": OBS_DTYPE,
            "shapes": {key: list(value) for key, value in OBS_SHAPES.items()},
            "files": files,
            "rows": int(len(self.rows)),
        }

    def write(self, *, meta: Mapping[str, Any]) -> dict[str, Any]:
        """Write ``slots.jsonl`` + ``obs/`` + ``meta.json`` into ``shard_dir``."""

        if not self.rows:
            raise DaggerError(f"{self.key}: no decision was recorded; no shard")
        self.shard_dir.mkdir(parents=True, exist_ok=True)
        slots_path = self.shard_dir / DS.SLOT_FILE
        with slots_path.open("w", encoding="utf-8") as handle:
            for row in self.rows:
                handle.write(json.dumps(_jsonable(row), ensure_ascii=False,
                                        sort_keys=True) + "\n")
        payload = dict(_jsonable(meta))
        payload.update({
            "schema": SHARD_SCHEMA,
            "shard_key": self.key,
            "slots": {
                "file": DS.SLOT_FILE,
                "rows": int(len(self.rows)),
                "bytes": int(slots_path.stat().st_size),
                "sha256": sha256_file(slots_path),
                "schema": SLOT_SCHEMA,
            },
        })
        if self.obs_planes:
            payload["obs"] = self._write_planes()
        write_json(self.shard_dir / DS.META_FILE, payload)
        return {
            "shard_key": self.key,
            "path": str(self.shard_dir),
            "rows": int(len(self.rows)),
            "slots_sha256": payload["slots"]["sha256"],
            "meta_sha256": sha256_file(self.shard_dir / DS.META_FILE),
            "obs_sha256": {plane: payload["obs"]["files"][plane]["sha256"]
                           for plane in OBS_PLANES} if self.obs_planes else {},
            "frames": int(payload.get("frames") or 0),
        }


# ---------------------------------------------------------------------------
# the real engines
# ---------------------------------------------------------------------------
def load_student_policy(config: Mapping[str, Any] | RoundConfig) -> dict[str, Any]:
    """Load the round's *student* through the frozen v4.1.0 loader (digest-checked)."""

    if isinstance(config, RoundConfig):
        checkpoint_path = Path(config.student_checkpoint)
        expected = config.student_checkpoint_sha256
    else:
        checkpoint_path = Path(_resolve_path(config,
                                            _require_text(config, "student_checkpoint")))
        expected = config.get("student_checkpoint_sha256")
        expected = None if expected is None else str(expected).strip().lower()
    if not checkpoint_path.is_file():
        raise DaggerError(f"student checkpoint does not exist: {checkpoint_path}")
    evaluator = _load_evaluator()
    info, model = evaluator.load_v410_checkpoint(checkpoint_path, device=STUDENT_DEVICE)
    if expected and str(info.sha256).lower() != expected:
        raise DaggerError(
            f"student checkpoint sha256 {info.sha256} != the configured {expected}")
    policy = evaluator.ProbePolicy(model, device=STUDENT_DEVICE)
    payload = getattr(info, "payload", None)
    return {
        "evaluator": evaluator,
        "obs_spec": evaluator.obs_spec_v3,
        "policy": policy,
        "checkpoint": info,
        "path": str(checkpoint_path),
        "sha256": str(info.sha256),
        "arm": str(getattr(info, "arm", "B0")),
        "parameters": int(getattr(info, "parameters", B0_PARAMETERS)),
        "v420_arm": (payload.get("v420_arm")
                     if isinstance(payload, Mapping) else None),
    }


def _load_evaluator():
    """Import ``tools/rl/v410_student_eval.py`` read-only (no edits, no copies)."""

    import importlib.util

    path = Path(__file__).resolve().parents[2] / FROZEN_EVALUATOR
    if not path.is_file():
        raise DaggerError(f"missing frozen evaluator module: {path}")
    spec = importlib.util.spec_from_file_location("v420_t05_v410_student_eval", path)
    if spec is None or spec.loader is None:  # pragma: no cover - defensive
        raise DaggerError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class EnvSession:
    """One ``role="env"`` engine process plus the obs-v420-2f buffers.

    The role is not a choice: ``obs-v420-2f`` is built from rendered pixels, so the
    student's own decisions can only be taken here.  The class is thin on purpose 鈥?    every heavy decision (encoding, normalising, argmax) stays in the frozen
    modules it reuses.
    """

    def __init__(self, *, engine_path: str, data_dir: Path, source_env_dir: Path,
                 stage: int, difficulty: int, team: int, log: Callable[[str], None]
                 ) -> None:
        self.engine_path = str(engine_path)
        self.data_dir = Path(data_dir)
        self.source_env_dir = Path(source_env_dir)
        self.stage = int(stage)
        self.difficulty = int(difficulty)
        self.team = int(team)
        self.log = log
        self.evaluator: Any = None
        self.obs_spec: Any = None
        self.policy: Any = None
        self.client: Any = None
        self.shm: Any = None
        self.shm_name = ""
        self.buffer: Any = None
        self.history: Any = None
        self.stats = {
            "process_starts": 0, "resets": 0, "reset_refusals": 0,
            "engine_frames": 0, "student_forwards": 0, "renders": 0,
            "warmup_frames": 0, "student_s": 0.0, "encode_s": 0.0,
        }

    def bind(self, *, obs_spec: Any, policy: Any, shm_block: Any = None) -> None:
        """Attach the frozen obs spec and the frozen student policy."""

        self.obs_spec = obs_spec
        self.policy = policy
        self.shm_block = shm_block

    def start(self) -> None:
        if self.data_dir.exists():
            shutil.rmtree(self.data_dir)
        if not self.source_env_dir.is_dir():
            raise DaggerError(f"missing engine data directory: {self.source_env_dir}")
        self.data_dir.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(self.source_env_dir, self.data_dir, symlinks=True)
        self.shm_name = f"v420t05s{abs(hash((str(self.data_dir), id(self)))) % 100000}"
        client = self.shim_client(self.engine_path, str(self.data_dir),
                                  self.shm_name)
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
        self.stats["process_starts"] += 1

    def shim_client(self, engine: str, data_dir: str, shm_name: str) -> Any:
        return self.evaluator.EnvHarnessClient(engine, data_dir, shm_name=shm_name,
                                               timeout=240.0)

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

    # -- primitives ---------------------------------------------------------
    def reset(self, seed: int) -> tuple[int, str]:
        reply = self.client.reset(stage=self.stage, difficulty=self.difficulty,
                                  team=self.team, seed=int(seed))
        self.stats["resets"] += 1
        if str(reply.get("ready")) != "1":
            raise DaggerError(f"RESET did not reach a playable state: {dict(reply)}")
        frame = int(self.client.frame())
        if frame != 0:
            raise DaggerError(f"the env sits on frame {frame} after RESET, not 0")
        self.buffer = self.obs_spec.ObservationBufferV3()
        self.history = self.evaluator.ActionHistoryBuffer()
        if not (int(self.shm.header()["flags"]) & int(self.evaluator.FLAG_PIXELS_VALID)):
            warm = self.client.step(C.cand_to_mask(0, 0), 1)
            advanced = int(warm.get("advanced", 0))
            self.stats["warmup_frames"] += advanced
            self.stats["engine_frames"] += advanced
        self._require_pixels()
        return int(self.client.frame()), self.hash()

    def _require_pixels(self) -> None:
        flags = int(self.shm.header()["flags"])
        if not flags & int(self.evaluator.FLAG_PIXELS_VALID):
            raise DaggerError(
                "the readback did not report valid pixels after RESET; the obs-v420-2f "
                "stack would be misaligned, so the episode is refused instead of "
                "guessing a warm-up frame")

    def hash(self) -> str:
        return parse_hash_reply(self.client.request("HASH"), side="env")["hash"]

    def checkpoint(self) -> dict[str, Any]:
        return parse_hash_reply(self.client.request("HASH"), side="env")

    def frame(self) -> int:
        return int(self.client.frame())

    def state(self) -> dict[str, Any]:
        return self.evaluator.state_from_reply(self.client.request("STATE"))

    def pixels(self) -> tuple[np.ndarray, np.ndarray]:
        return self.obs_spec.encode_planes_v3(self.shm.pixels())

    def step(self, mask: int, count: int = 1) -> dict[str, Any]:
        reply = self.client.step(int(mask), int(count))
        advanced = int(reply.get("advanced", 0))
        if advanced != int(count):
            raise DaggerError(
                f"STEP advanced {advanced} of {count} frames: {dict(reply)}")
        self.stats["engine_frames"] += advanced
        value = str(reply.get("hash") or "").strip().lower()
        if not is_hash(value):
            value = self.hash()
        return {
            "hash": value,
            "exited": str(reply.get("exit") or "0") == "1",
            "game_over": str(reply.get("game_over") or "0") == "1",
            "advanced": advanced,
        }

    def student_forward(self) -> int:
        """One frozen-student decision: argmax over the 18 move logits, bomb never."""

        obs = self.obs_spec
        play = obs.normalize_play(self.buffer.stack())
        hud = obs.normalize_hud(self.buffer.hud())
        hist = obs.normalize_action_history(self.history.rows()).reshape(
            obs.ACTION_HISTORY_SHAPE)
        started = time.perf_counter()
        cand, _bomb = self.policy.act_with_bomb(play, hud, hist)
        self.stats["student_s"] += time.perf_counter() - started
        self.stats["student_forwards"] += 1
        if not 0 <= int(cand) < C.N_MOVE_FOCUS:
            raise DaggerError(
                f"the student returned candidate {cand} outside 0..{C.N_MOVE_FOCUS - 1}")
        return int(cand)

    def snapshot(self) -> dict[str, Any]:
        return dict(self.stats)


def _hash_field(value: Any) -> str:
    text = str(value or "").strip().lower()
    if not is_hash(text):
        raise DaggerError(f"engine reply carries no 16-hex hash: {value!r}")
    return text


def parse_hash_reply(reply: Any, *, side: str) -> dict[str, Any]:
    """Parse one ``HASH`` reply (``OK hash=<16 hex> frames=<n>``) fail-closed."""

    text = str(reply or "")
    tokens = {part.split("=", 1)[0]: part.split("=", 1)[1]
              for part in text.split()[1:] if "=" in part}
    value = str(tokens.get("hash", "")).strip().lower()
    if not is_hash(value):
        raise DaggerError(f"{side} HASH reply has no 16-hex hash: {text[:160]!r}")
    if "frames" not in tokens:
        raise DaggerError(f"{side} HASH reply has no frame counter: {text[:160]!r}")
    try:
        frames = int(tokens["frames"])
    except (TypeError, ValueError) as exc:
        raise DaggerError(
            f"{side} HASH frame counter is not an int: {text[:160]!r}") from exc
    if frames < 0:
        raise DaggerError(f"{side} HASH frame counter is negative: {frames}")
    return {"hash": value, "frames": frames, "side": str(side)}


class TeacherSide:
    """One ``role="shadow"`` teacher process at the two-frame beat (``fast`` @ 1)."""

    def __init__(self, *, engine_path: str, data_dir: Path, source_env_dir: Path,
                 profile: str, replan_decisions: int, shoot_pulse_period: int,
                 stage: int, difficulty: int, team: int, log: Callable[[str], None]
                 ) -> None:
        self.engine_path = str(engine_path)
        self.data_dir = Path(data_dir)
        self.source_env_dir = Path(source_env_dir)
        self.profile = str(profile)
        self.replan_decisions = int(replan_decisions)
        self.shoot_pulse_period = int(shoot_pulse_period)
        self.stage = int(stage)
        self.difficulty = int(difficulty)
        self.team = int(team)
        self.log = log
        self.config: Any = None
        self.engine: Any = None
        self.consistency: Any = None
        self.probes: dict[str, Any] = {}
        self.stats = {
            "process_starts": 0, "resets": 0, "queries": 0, "teacher_s": 0.0,
            "shadow_frames": 0, "releases": 0,
        }

    def start(self) -> None:
        from dataclasses import replace

        from touhou_rl.v400.teacher import get_config
        from touhou_rl.v400.teacher.engine import TeacherEngine
        from touhou_rl.v400.teacher.verify import Consistency

        if self.config is None:
            base = get_config(self.profile)
            self.config = replace(base,
                                  replan_decisions=self.replan_decisions,
                                  shoot_pulse_period=self.shoot_pulse_period)
            if int(self.config.decision_frames) != C.DECISION_FRAMES:
                raise DaggerError(
                    f"teacher profile {self.profile!r} commits "
                    f"{int(self.config.decision_frames)} frames per slot, obs-v420-2f's "
                    f"decision period is {C.DECISION_FRAMES}")
        if self.data_dir.exists():
            shutil.rmtree(self.data_dir)
        if not self.source_env_dir.is_dir():
            raise DaggerError(f"missing engine data directory: {self.source_env_dir}")
        self.data_dir.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(self.source_env_dir, self.data_dir, symlinks=True)
        engine = TeacherEngine(self.engine_path, str(self.data_dir), role="shadow",
                               timeout=240.0)
        engine.start()
        engine.hello()
        self.engine = engine
        self.consistency = Consistency()
        self.probes = {}
        self.stats["process_starts"] += 1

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

    def reset(self, seed: int) -> dict[str, Any]:
        info = self.engine.reset(stage=self.stage, difficulty=self.difficulty,
                                 team=self.team, seed=int(seed))
        self.stats["resets"] += 1
        if str(info.get("ready")) != "1":
            raise DaggerError(f"shadow RESET did not become ready: {dict(info)}")
        if int(self.engine.frame()) != 0:
            raise DaggerError(
                f"the shadow sits on frame {int(self.engine.frame())} after RESET, not 0")
        # ``record_child_tape`` calls ``probe_child_hazards`` itself and that probe
        # PARKs the shadow, releasing the template ``decide`` just took 鈥?the
        # recorded failure is ``ERR spawn-template expected=2``.  Probing once here,
        # right after RESET and before the first ``decide``, is what makes the first
        # query work (TEACHER_2F_COST 搂3.2).
        capabilities = self.engine.probe_capabilities()
        child_hazards = self.engine.probe_child_hazards()
        if not child_hazards.get("available"):
            raise DaggerError(
                f"the engine cannot serve CHILD <h> HAZARDS ({child_hazards.get('reason')!r}); "
                f"the teacher cannot label on the shadow process")
        self.probes = {"capabilities": capabilities,
                       "child_hazards": child_hazards}
        return {"reset_hash": self.hash(), "frame": int(self.engine.frame())}

    def hash(self) -> str:
        return parse_hash_reply(self.engine.ask("HASH"), side="shadow")["hash"]

    def frame(self) -> int:
        return int(self.engine.frame())

    def checkpoint(self) -> dict[str, Any]:
        return parse_hash_reply(self.engine.ask("HASH"), side="shadow")

    def step(self, mask: int, count: int = 1) -> dict[str, Any]:
        reply = str(self.engine.ask(f"STEP {int(mask)} {int(count)}"))
        tokens = {part.split("=", 1)[0]: part.split("=", 1)[1]
                  for part in reply.split()[1:] if "=" in part}
        advanced = int(tokens.get("advanced", 1))
        if advanced != int(count):
            raise DaggerError(
                f"shadow STEP advanced {advanced} of {count} frames: {reply[:160]!r}")
        self.stats["shadow_frames"] += advanced
        value = str(tokens.get("hash", "")).strip().lower()
        if not is_hash(value):
            value = self.hash()
        return {"hash": value, "advanced": advanced,
                "exited": tokens.get("exit") == "1",
                "game_over": tokens.get("game_over") == "1"}

    def decide(self, *, frame: int, committed: Sequence[int],
               release: bool) -> dict[str, Any]:
        """One teacher query at the current decision point (18-way label)."""

        from touhou_rl.v400.teacher.decide import decide as teacher_decide

        started = time.perf_counter()
        decision = teacher_decide(
            self.engine,
            self.config,
            committed=list(int(value) for value in committed),
            frame=int(frame),
            stage=self.stage,
            difficulty=self.difficulty,
            consistency=self.consistency,
            record_source="child",
            shoot_release=bool(release),
        )
        self.stats["teacher_s"] += time.perf_counter() - started
        self.stats["queries"] += 1
        if release:
            self.stats["releases"] += 1
        label = getattr(decision, "label", None)
        if label is None:
            raise DaggerError(f"the teacher returned no label at frame {frame}")
        chosen = getattr(decision, "chosen", None)
        slots = ([int(value) for value in (chosen.slots or [])]
                 if chosen is not None else [])
        scores = [float(value) for value in np.asarray(label.scores).tolist()]
        mask = [bool(value) for value in np.asarray(label.verified_mask).tolist()]
        if len(scores) != C.N_MOVE_FOCUS or len(mask) != C.N_MOVE_FOCUS:
            raise DaggerError(
                f"the teacher label at frame {frame} is not {C.N_MOVE_FOCUS}-wide "
                f"({len(scores)} scores, {len(mask)} mask entries)")
        return {
            "scores": scores,
            "verified_mask": mask,
            "teacher_slots": slots,
            "teacher_cand": slots[0] if slots else None,
            "bomb": check_bomb(int(getattr(label, "bomb", 0) or 0)),
            "margin": float(getattr(label, "margin", 0.0) or 0.0),
            "seconds": time.perf_counter() - started,
        }

    def snapshot(self) -> dict[str, Any]:
        payload = dict(self.stats)
        payload["profile"] = self.profile
        payload["replan_decisions"] = int(self.replan_decisions)
        payload["shoot_pulse_period"] = int(self.shoot_pulse_period)
        if self.config is not None:
            payload["config"] = {
                "mode": str(self.config.mode),
                "horizon": int(self.config.horizon),
                "beam": int(self.config.beam),
                "verify_k": int(self.config.verify_k),
                "max_iterations": int(self.config.max_iterations),
                "decision_frames": int(self.config.decision_frames),
                "replan_decisions": int(self.config.replan_decisions),
                "shoot_pulse_period": int(self.config.shoot_pulse_period),
                "internal_frames_per_query": TEACHER_INTERNAL_FRAMES_PER_QUERY,
            }
        return payload


# ---------------------------------------------------------------------------
# one episode
# ---------------------------------------------------------------------------
def _apply_release(mask: int) -> int:
    """Drop SHOOT (and BOMB) from one frame 鈥?the rising edge a stage needs."""

    from touhou_rl.spec import BTN_BOMB, BTN_SHOOT

    return int(mask) & ~int(BTN_SHOOT) & ~int(BTN_BOMB)


def collect_episode(*, plan: EpisodePlan, protocol: RoundConfig, env: Any,
                    teacher: Any, writer: ShardWriter,
                    log: Callable[[str], None] | None = None) -> dict[str, Any]:
    """One beta-mixed episode; returns its record and never a guess.

    The loop mirrors the frozen ruler's frame accounting (one decision every
    ``DECISION_FRAMES`` frames, ``STATE`` after every stepped frame) and adds the
    DAgger contract: a shadow teacher on the same decision point, HASH checkpoints
    before and after every decision, a seeded beta draw on every recorded decision
    and the label written next to the executed action.
    """

    emit = log or (lambda message: None)
    started = time.perf_counter()
    rng_seed = episode_rng_seed(protocol.rng_seed, plan.seed)
    rng = InjectionRng(rng_seed)
    rows: list[Mapping[str, Any]] = []
    pairs: list[dict[str, Any]] = []
    frames = 0
    renders = 0
    warmup_decisions = 0
    stop_reason = "decisions"
    error: str | None = None
    alignment_error: str | None = None
    committed: list[int] = []
    history_cands: list[int] = []
    hash_checks = 0
    stage_start = 0
    previous: dict[str, float] = {"deaths": 0.0, "lives": 0.0, "bombs": 0.0}

    reset_info = env.reset(plan.seed)
    frames = int(reset_info[0])
    if frames < 0 or frames > C.DECISION_FRAMES:
        raise DaggerError(
            f"seed {plan.seed}: the env needed {frames} warm-up frame(s) after RESET; "
            f"at most {C.DECISION_FRAMES} can be accounted for without shifting the "
            f"two-frame grid off the cold-start window")
    warmup_frames = int(frames)
    reset_hash = str(reset_info[1])
    teacher.reset(plan.seed)
    if teacher.hash() != reset_hash:
        raise AlignmentError(
            f"seed {plan.seed}: RESET hashes differ (env {reset_hash}, shadow "
            f"{teacher.hash()}); the two processes are not the same seed")
    state = env.state()
    stage_start = int(state.get("stage") or 0)
    previous = {"deaths": float(state.get("deaths") or 0.0),
                "lives": float(state.get("lives_remaining") or 0.0),
                "bombs": float(state.get("bombs_remaining") or 0.0)}
    play, hud = env.pixels()
    env.buffer.push(play, hud)
    renders = 1

    try:
        ended: str | None = None
        while True:
            decision_frame = int(frames)
            if decision_frame < FIRST_DECISION_FRAME:
                # The corpus' declared cold start: executed, never recorded and
                # never padded into a slot.
                cand = env.student_forward()
                masks = [int(C.cand_to_mask(int(cand), 0))
                         for _ in range(C.DECISION_FRAMES)]
                warmup_decisions += 1
            elif len(rows) >= plan.decisions:
                stop_reason = "decisions"
                break
            else:
                # --- the pair must be one trajectory before the decision ---
                env_pre_hash = env.hash()
                shadow_pre = teacher.checkpoint()
                if int(shadow_pre["frames"]) != decision_frame:
                    raise AlignmentError(
                        f"decision {len(rows)}: the shadow sits on frame "
                        f"{shadow_pre['frames']}, the decision point is "
                        f"{decision_frame}")
                pair = align_pair(decision=len(rows), boundary="pre",
                                  frame=decision_frame, shadow_hash=shadow_pre["hash"],
                                  env_hash=env_pre_hash,
                                  shadow_frames=int(shadow_pre["frames"]),
                                  env_frames=int(env.frame()))
                pairs.append(pair)
                hash_checks += 1
                if not pair["equal"]:
                    raise AlignmentError(
                        f"decision {len(rows)} pre (frame {decision_frame}): shadow "
                        f"{shadow_pre['hash']} != env {env_pre_hash}; the pair diverged "
                        f"before the decision")

                stack_u8 = env.buffer.stack()
                hud_u8 = env.buffer.hud()
                hist_u8 = env.history.rows()
                student_cand = env.student_forward()
                release = _release_due(len(rows), protocol.teacher_shoot_pulse_period)
                label = teacher.decide(frame=decision_frame, committed=committed,
                                       release=release)
                draw = rng.draw()
                mixing = mix_decision(
                    decision=len(rows), frame=decision_frame, draw=draw,
                    beta=protocol.beta, student_cand=student_cand,
                    teacher_cand=label["teacher_cand"],
                    teacher_slots=label["teacher_slots"],
                    teacher_bomb=int(label["bomb"]))
                executed_cand = int(mixing["executed_cand"])
                executed_bomb = int(mixing["executed_bomb"])
                committed = [executed_cand]
                base_mask = int(C.cand_to_mask(executed_cand, executed_bomb))

                frame_masks: list[int] = []
                frame_hashes: list[str] = []
                advanced_total = 0
                for offset in range(C.DECISION_FRAMES):
                    mask = base_mask
                    if release and offset == C.DECISION_FRAMES - 1:
                        mask = _apply_release(base_mask)
                    step = env.step(mask, 1)
                    shadow_step = teacher.step(mask, 1)
                    advanced_total += int(step["advanced"])
                    frames += int(step["advanced"])
                    frame_masks.append(int(mask))
                    frame_hashes.append(str(step["hash"]))
                    hash_checks += 1
                    frame_pair = align_pair(
                        decision=len(rows), boundary=f"frame{offset + 1}",
                        frame=int(frames), shadow_hash=str(shadow_step["hash"]),
                        env_hash=str(step["hash"]),
                        shadow_frames=int(teacher.frame()),
                        env_frames=int(env.frame()))
                    pairs.append(frame_pair)
                    if not frame_pair["equal"]:
                        raise AlignmentError(
                            f"decision {len(rows)} frame {offset + 1} (frame "
                            f"{frames}): shadow {shadow_step['hash']} != env "
                            f"{step['hash']}; the pair is not the same trajectory")
                    if step["exited"]:
                        ended = "game_over" if step["game_over"] else "engine_exit"
                        break
                    state = env.state()
                    current = {"deaths": float(state.get("deaths") or 0.0),
                               "lives": float(state.get("lives_remaining") or 0.0),
                               "bombs": float(state.get("bombs_remaining") or 0.0)}
                    if int(state.get("stage") or 0) > stage_start:
                        ended = "stage_clear"
                        break
                    if current["deaths"] > previous["deaths"] and current["lives"] <= 0:
                        ended = "game_over"
                        break
                    previous = current
                    play, hud = env.pixels()
                    env.buffer.push(play, hud)
                    renders += 1
                    env.stats["renders"] = renders

                shadow_post = teacher.checkpoint()
                env_post_hash = env.hash()
                post = align_pair(decision=len(rows), boundary="post",
                                  frame=int(frames), shadow_hash=shadow_post["hash"],
                                  env_hash=env_post_hash,
                                  shadow_frames=int(shadow_post["frames"]),
                                  env_frames=int(env.frame()))
                pairs.append(post)
                hash_checks += 1
                if not post["equal"]:
                    raise AlignmentError(
                        f"decision {len(rows)} post (frame {frames}): shadow "
                        f"{shadow_post['hash']} != env {env_post_hash}; the pair is not "
                        f"the same trajectory")

                history_window = history_candidates(history_cands)
                plane_window = history_from_plane(hist_u8)
                if history_window != plane_window:
                    raise DaggerError(
                        f"decision {len(rows)}: the recorded history "
                        f"{history_window} is not the plane the model saw "
                        f"{plane_window}")
                row = build_slot_row(
                    round_id=protocol.round_id,
                    shard_key=plan.shard_key,
                    episode_seed=plan.seed,
                    slot_id=len(rows),
                    decision_index=len(rows),
                    decision_frame=decision_frame,
                    mixing=mixing,
                    teacher_label=label,
                    start_kind=plan.start_kind,
                    episode_rng_seed_value=rng_seed,
                    obs_row=len(rows),
                    history=history_window,
                    state=state,
                    masks=frame_masks,
                    frames_advanced=advanced_total,
                    env_pre={"hash": env_pre_hash},
                    shadow_pre={"hash": shadow_pre["hash"]},
                    env_post={"hash": env_post_hash},
                    shadow_post={"hash": shadow_post["hash"]},
                    frame_hashes=frame_hashes,
                    release_shoot=release,
                )
                writer.add(row=row, play_u8=stack_u8, hud_u8=hud_u8, hist_u8=hist_u8)
                rows.append(row)
                # The history at decision t must hold a[0..t-1]; push only after the
                # action has been applied, so the current decision can never leak in.
                env.history.push(executed_cand)
                history_cands.append(int(executed_cand))
                if ended is not None:
                    stop_reason = ended
                    break
                if frames >= protocol.max_frames:
                    stop_reason = "frame_cap"
                    break
                continue
            # cold-start / non-recorded path: execute the student block
            for offset in range(C.DECISION_FRAMES):
                mask = masks[offset]
                step = env.step(mask, 1)
                shadow_step = teacher.step(mask, 1)
                frames += int(step["advanced"])
                hash_checks += 1
                frame_pair = align_pair(
                    decision=len(rows), boundary=f"warmup_frame{offset + 1}",
                    frame=int(frames), shadow_hash=str(shadow_step["hash"]),
                    env_hash=str(step["hash"]),
                    shadow_frames=int(teacher.frame()),
                    env_frames=int(env.frame()))
                pairs.append(frame_pair)
                if not frame_pair["equal"]:
                    raise AlignmentError(
                        f"cold start (frame {frames}): shadow {shadow_step['hash']} != "
                        f"env {step['hash']}")
                if step["exited"]:
                    ended = "game_over" if step["game_over"] else "engine_exit"
                    break
                state = env.state()
                current = {"deaths": float(state.get("deaths") or 0.0),
                           "lives": float(state.get("lives_remaining") or 0.0),
                           "bombs": float(state.get("bombs_remaining") or 0.0)}
                if int(state.get("stage") or 0) > stage_start:
                    ended = "stage_clear"
                    break
                if current["deaths"] > previous["deaths"] and current["lives"] <= 0:
                    ended = "game_over"
                    break
                previous = current
                play, hud = env.pixels()
                env.buffer.push(play, hud)
                renders += 1
                env.stats["renders"] = renders
            env.history.push(int(cand))
            history_cands.append(int(cand))
            if ended is not None:
                stop_reason = ended
                break
            if frames >= protocol.max_frames:
                stop_reason = "frame_cap"
                break
    except AlignmentError as exc:
        alignment_error = f"{type(exc).__name__}: {exc}"
        error = alignment_error
        stop_reason = "alignment_failed"
        emit(f"[{plan.shard_key}] FAIL-CLOSED: {alignment_error}")
    except BaseException as exc:  # noqa: BLE001 - a failed episode is a record
        error = f"{type(exc).__name__}: {exc}"
        stop_reason = "error"
        emit(f"[{plan.shard_key}] error: {error}")

    if not rows:
        record = {
            "shard_key": plan.shard_key,
            "seed": int(plan.seed),
            "start_kind": plan.start_kind,
            "status": "failed",
            "decisions": 0,
            "frames": int(frames),
            "stop_reason": stop_reason,
            "error": error,
            "written": False,
            "wall_s": round(time.perf_counter() - started, 3),
        }
        if alignment_error is not None:
            record["alignment_failed"] = True
        return record

    try:
        alignment = summarise_alignment(pairs, hash_checks=hash_checks)
    except AlignmentError as exc:  # pragma: no cover - already raised inside
        alignment = {"all_equal": False, "error": str(exc)}
    injection = summarise_injection(rows)
    counts = start_kind_counts(rows)
    shard_meta = {
        "round": protocol.round_id,
        "round_config": protocol.as_json(),
        "contract": {
            "contract": C.CONTRACT_VERSION,
            "obs_contract": C.OBS_CONTRACT,
            "action_contract": C.ACTION_CONTRACT,
            "decision_frames": C.DECISION_FRAMES,
            "frame_stack": C.FRAME_STACK,
            "action_history": C.ACTION_HISTORY,
        },
        "student": {
            "path": protocol.student_checkpoint,
            "sha256": protocol.student_checkpoint_sha256,
            "loader": FROZEN_EVALUATOR,
            "note": ("the checkpoint this episode's decisions came from; it is the "
                     "round's declared student, loaded through the frozen loader"),
        },
        "episode": plan.as_json(),
        "episode_seed": int(plan.seed),
        "start_kind": plan.start_kind,
        "start_kind_counts": counts,
        "unavailable_start_kinds": [kind for kind in START_KINDS
                                    if kind not in IMPLEMENTED_START_KINDS],
        "beta": protocol.beta,
        "rng_seed": rng_seed,
        "draw_sequence_sha256": rng.digest(),
        "draws": rng.draws,
        "frames": int(frames),
        "renders": int(renders),
        "warmup_decisions": int(warmup_decisions),
        "warmup_frames": int(warmup_frames),
        "first_decision_frame": FIRST_DECISION_FRAME,
        "stop_reason": stop_reason,
        "stage_clear": stop_reason == "stage_clear",
        "complete": alignment_error is None,
        "alignment_failed": alignment_error is not None,
        "error": error,
        "alignment": alignment,
        "injection": injection,
        "teacher": teacher.snapshot(),
        "env": env.snapshot(),
        "generated_by": "touhou_rl/v420/dagger.py (T05/WP420-04 round "
                        f"{protocol.round_id})",
        "created_at": utc_now(),
        "not_claimed": round_limits(protocol.round_id),
    }
    written = writer.write(meta=shard_meta)
    record = {
        "shard_key": plan.shard_key,
        "seed": int(plan.seed),
        "start_kind": plan.start_kind,
        "status": "ok" if alignment_error is None else "partial",
        "decisions": int(len(rows)),
        "frames": int(frames),
        "renders": int(renders),
        "warmup_decisions": int(warmup_decisions),
        "warmup_frames": int(warmup_frames),
        "stop_reason": stop_reason,
        "stage_clear": stop_reason == "stage_clear",
        "alignment": alignment,
        "injection": injection,
        "start_kind_counts": counts,
        "rng_seed": rng_seed,
        "draw_sequence_sha256": rng.digest(),
        "written": True,
        "files": written,
        "error": error,
        "align_checks": hash_checks,
        "wall_s": round(time.perf_counter() - started, 3),
    }
    if alignment_error is not None:
        record["alignment_failed"] = True
    return record


def _release_due(decision_index: int, period: int) -> bool:
    from touhou_rl.v400.teacher.shoot import release_due

    return bool(release_due(int(decision_index), int(period)))


def history_candidates(actions: Sequence[int]) -> list[int]:
    """The eight already-executed candidates, oldest first, zero-padded.

    The padding is ``ACTION_HISTORY_PAD`` (an all-zero one-hot row), which is
    exactly what ``ActionHistoryBuffer.rows()`` produces before eight decisions
    have been pushed 鈥?so the recorded ``history`` field and the plane the model
    sees can never disagree.
    """

    window = [int(value) for value in list(actions)[-C.ACTION_HISTORY:]]
    pad = [0] * (C.ACTION_HISTORY - len(window))
    return pad + window


def history_from_plane(rows_u8: np.ndarray) -> list[int]:
    """Decode the ``(8,18)`` one-hot history plane back into candidate indices."""

    array = np.asarray(rows_u8, dtype=np.uint8)
    if array.shape != (C.ACTION_HISTORY, C.N_MOVE_FOCUS):
        raise DaggerError(f"history plane shape {array.shape} != "
                          f"{(C.ACTION_HISTORY, C.N_MOVE_FOCUS)}")
    out: list[int] = []
    for row in array:
        ones = int(row.sum())
        if ones == 0:
            out.append(0)
        elif ones == 1:
            out.append(int(row.argmax()))
        else:
            raise DaggerError(f"a history row holds {ones} ones, not a one-hot")
    return out


# ---------------------------------------------------------------------------
# the round
# ---------------------------------------------------------------------------
def _round_report(protocol: RoundConfig, *, mode: str) -> dict[str, Any]:
    return {
        "schema": ROUND_SCHEMA,
        "mode": mode,
        "tool": "tools/rl/v420.py collect",
        "task": "T05",
        "wp": "WP420-04",
        "version": "4.2.0",
        "generated_at": utc_now(),
        "round": protocol.round_id,
        "beta": protocol.beta,
        "beta_table": dict(BETA_BY_ROUND),
        "rounds_implemented_here": [protocol.round_id],
        "rounds_not_run": [name for name in ROUNDS if name != protocol.round_id],
        "config": protocol.as_json(),
        "contract": {
            "contract": C.CONTRACT_VERSION,
            "obs_contract": C.OBS_CONTRACT,
            "action_contract": C.ACTION_CONTRACT,
            "decision_frames": C.DECISION_FRAMES,
            "frame_stack": C.FRAME_STACK,
            "action_history": C.ACTION_HISTORY,
        },
        "start_kinds": list(START_KINDS),
        "implemented_start_kinds": list(IMPLEMENTED_START_KINDS),
        "aggregate_plan": dict(AGGREGATE_SHARES),
        "limits": round_limits(protocol.round_id),
    }


def dry_run_payload(config: Mapping[str, Any]) -> dict[str, Any]:
    """Describe the planned round without starting an engine."""

    protocol = build_round_config(config)
    payload = _round_report(protocol, mode="dry-run")
    payload.update({
        "executed": False,
        "engine_started": False,
        "student_checkpoint_exists": Path(protocol.student_checkpoint).is_file(),
        "student_checkpoint_sha256": protocol.student_checkpoint_sha256,
        "engine_exists": Path(protocol.engine).is_file(),
        "data_template_exists": Path(protocol.data_template).is_dir(),
        "shard_root_exists": protocol.shard_root.exists(),
        "planned_episodes": [plan.as_json() for plan in protocol.episodes],
        "planned_decisions": sum(plan.decisions for plan in protocol.episodes),
        "planned_frames": sum(plan.decisions for plan in protocol.episodes)
        * C.DECISION_FRAMES,
        "planned_teacher_queries": sum(plan.decisions for plan in protocol.episodes),
        "planned_internal_frames": (sum(plan.decisions for plan in protocol.episodes)
                                    * TEACHER_INTERNAL_FRAMES_PER_QUERY),
        "existing_shards": [str(protocol.shard_root / plan.shard_key)
                            for plan in protocol.episodes
                            if (protocol.shard_root / plan.shard_key).exists()],
        "exit_code": EXIT_OK,
        "notes": [
            "dry run: no engine is started, no shard is written, no teacher is queried",
            "--execute runs the real two-frame collection (env role + shadow teacher, "
            "xvfb-run for the env role)",
            "only natural starts are implemented; the plan's teacher-mid and "
            "previous-failure starts are absent and reported as absent",
        ],
    })
    return payload


def collect_round(config: Mapping[str, Any], *, execute: bool = False,
                  out: str | Path | None = None,
                  log: Callable[[str], None] | None = None) -> dict[str, Any]:
    """Round D1: collect ``config["decisions"]`` two-frame decisions.

    ``collect_round(config)`` is the plan's entry point; without ``execute`` it
    returns the dry-run plan and touches nothing.
    """

    if not execute:
        payload = dry_run_payload(config)
        if out is not None:
            write_json(out, _jsonable(payload))
            payload["wrote"] = str(out)
        return payload
    emit = log or (lambda message: print(message, flush=True))
    protocol = build_round_config(config)
    started = time.perf_counter()
    payload = _round_report(protocol, mode="execute")
    if not Path(protocol.engine).is_file():
        payload.update({"status": "failed", "executed": True, "engine_started": False,
                        "error": f"engine binary does not exist: {protocol.engine}",
                        "exit_code": EXIT_EVIDENCE, "limit": "external resource missing"})
        if out is not None:
            write_json(out, _jsonable(payload))
            payload["wrote"] = str(out)
        return payload
    if not Path(protocol.data_template).is_dir():
        payload.update({"status": "failed", "executed": True, "engine_started": False,
                        "error": f"data template does not exist: {protocol.data_template}",
                        "exit_code": EXIT_EVIDENCE, "limit": "external resource missing"})
        if out is not None:
            write_json(out, _jsonable(payload))
            payload["wrote"] = str(out)
        return payload
    existing = [str(protocol.shard_root / plan.shard_key) for plan in protocol.episodes
                if (protocol.shard_root / plan.shard_key).exists()]
    if existing:
        payload.update({
            "status": "refused", "executed": False, "engine_started": False,
            "error": ("these shard directories already exist and are never appended "
                      "to; declare a new shard_root"),
            "existing_shards": existing,
            "exit_code": EXIT_USAGE,
        })
        if out is not None:
            write_json(out, _jsonable(payload))
            payload["wrote"] = str(out)
        return payload

    bundle = load_student_policy(protocol)
    emit(f"[collect] teacher={protocol.teacher_profile}@replan"
         f"{protocol.teacher_replan_decisions} pulse="
         f"{protocol.teacher_shoot_pulse_period} beta={protocol.beta} "
         f"student={bundle['sha256'][:8]}")
    protocol.shard_root.mkdir(parents=True, exist_ok=True)
    protocol.work_root.mkdir(parents=True, exist_ok=True)
    env_data = protocol.work_root / "envdata"
    shadow_data = protocol.work_root / "shadowdata"
    env = EnvSession(engine_path=protocol.engine, data_dir=env_data,
                     source_env_dir=Path(protocol.data_template),
                     stage=protocol.stage, difficulty=protocol.difficulty,
                     team=protocol.team, log=emit)
    env.evaluator = bundle["evaluator"]
    env.bind(obs_spec=bundle["obs_spec"], policy=bundle["policy"])
    teacher = TeacherSide(engine_path=protocol.engine, data_dir=shadow_data,
                          source_env_dir=Path(protocol.data_template),
                          profile=protocol.teacher_profile,
                          replan_decisions=protocol.teacher_replan_decisions,
                          shoot_pulse_period=protocol.teacher_shoot_pulse_period,
                          stage=protocol.stage, difficulty=protocol.difficulty,
                          team=protocol.team, log=emit)

    episodes: list[dict[str, Any]] = []
    exit_code = EXIT_OK
    try:
        env.start()
        teacher.start()
        payload["student"] = {
            "path": bundle["path"],
            "sha256": bundle["sha256"],
            "arm": bundle["arm"],
            "parameters": bundle["parameters"],
            "loader": FROZEN_EVALUATOR,
            "note": ("the frozen v4.1.0 loader + ProbePolicy; the student's decision "
                     "rule is never re-implemented here"),
        }
        payload["engine"] = {"path": protocol.engine,
                             "sha256": sha256_file(protocol.engine)}
        payload["teacher"] = teacher.snapshot()
        for plan in protocol.episodes:
            emit(f"[collect] episode seed={plan.seed} start={plan.start_kind} "
                 f"decisions={plan.decisions}")
            writer = ShardWriter(shard_dir=protocol.shard_root / plan.shard_key,
                                 key=plan.shard_key,
                                 obs_planes=protocol.record_planes)
            try:
                record = collect_episode(plan=plan, protocol=protocol, env=env,
                                         teacher=teacher, writer=writer, log=emit)
            except BaseException as exc:  # noqa: BLE001 - a dead episode is a record
                record = {
                    "shard_key": plan.shard_key, "seed": int(plan.seed),
                    "start_kind": plan.start_kind, "status": "failed",
                    "decisions": 0, "frames": 0, "written": False,
                    "error": f"{type(exc).__name__}: {exc}",
                }
                record["engine_restarted"] = True
                try:
                    env.restart()
                    teacher.restart()
                except BaseException as restart_exc:  # noqa: BLE001
                    record["restart_error"] = f"{type(restart_exc).__name__}: {restart_exc}"
            episodes.append(record)
            emit(f"[collect] {plan.shard_key}: {record.get('status')} "
                 f"decisions={record.get('decisions')} frames={record.get('frames')} "
                 f"stop={record.get('stop_reason')} "
                 f"injections={(record.get('injection') or {}).get('injections')} "
                 f"agreement={(record.get('injection') or {}).get('agreement')}")
            if record.get("alignment_failed"):
                exit_code = EXIT_EVIDENCE
                break
            if record.get("status") == "failed":
                exit_code = EXIT_EVIDENCE
                break
    finally:
        try:
            teacher.close()
        finally:
            env.close()

    decisions = sum(int(record.get("decisions") or 0) for record in episodes)
    frames = sum(int(record.get("frames") or 0) for record in episodes)
    injections = sum(int((record.get("injection") or {}).get("injections") or 0)
                     for record in episodes)
    available = sum(int((record.get("injection") or {}).get("teacher_available") or 0)
                    for record in episodes)
    agreement = sum(int((record.get("injection") or {}).get("agreement") or 0)
                    for record in episodes)
    hash_checks = sum(int(record.get("align_checks") or 0) for record in episodes)
    boundaries = sum(int((record.get("alignment") or {}).get("boundaries") or 0)
                     for record in episodes)
    mismatched = sum(int((record.get("alignment") or {}).get("checkpoints_mismatched")
                         or 0) for record in episodes)
    counts = {kind: 0 for kind in START_KINDS}
    for record in episodes:
        for kind, value in (record.get("start_kind_counts") or {}).items():
            counts[kind] = counts.get(kind, 0) + int(value)
    ancestors = sorted({int(record["seed"]) for record in episodes
                        if int(record.get("decisions") or 0) > 0})
    payload.update({
        "status": "pass" if exit_code == EXIT_OK else "failed",
        "executed": True,
        "engine_started": True,
        "episodes": episodes,
        "decisions": decisions,
        "frames": frames,
        "renders": sum(int(record.get("renders") or 0) for record in episodes),
        "warmup_decisions": sum(int(record.get("warmup_decisions") or 0)
                                for record in episodes),
        "teacher_queries": decisions,
        "injections": injections,
        "teacher_available": available,
        "injection_rate": round(injections / decisions, 6) if decisions else None,
        "agreement": agreement,
        "agreement_rate": round(agreement / decisions, 6) if decisions else None,
        "hash_checks": hash_checks,
        "hash_boundaries": boundaries,
        "hash_mismatches": mismatched,
        "start_kind_counts": counts,
        "start_kind_gap": {
            "unavailable": [kind for kind in START_KINDS
                            if kind not in IMPLEMENTED_START_KINDS],
            "counts": {kind: counts.get(kind, 0) for kind in START_KINDS
                       if kind not in IMPLEMENTED_START_KINDS},
            "reason": ("this round implements natural starts only; a curriculum start "
                       "(teacher-mid replay, previous-round failure state) needs the "
                       "branch/replay machinery of a completed evaluation round and is "
                       "never simulated"),
        },
        "ancestors": ancestors,
        "ancestor_count": len(ancestors),
        "decisions_per_episode": {int(record["seed"]): int(record.get("decisions") or 0)
                                  for record in episodes},
        "shard_root": str(protocol.shard_root),
        "wall_s": round(time.perf_counter() - started, 3),
        "exit_code": exit_code,
    })
    try:
        payload["label_only"] = require_label_only(
            beta=protocol.beta, decisions=decisions, injections=injections,
            rounds=[{"shard_key": record.get("shard_key"),
                     "decisions": int(record.get("decisions") or 0),
                     "injections": int((record.get("injection") or {})
                                       .get("injections") or 0),
                     "injection_rate": (record.get("injection") or {})
                     .get("injection_rate")}
                    for record in episodes])
    except DaggerError as exc:
        # fail closed: the round ran, but the numbers do not measure the round it
        # claims, so the report says so and the command exits non-zero
        payload["label_only"] = {"beta": protocol.beta, "passed": False,
                                "error": str(exc)}
        payload["status"] = "failed"
        payload["exit_code"] = EXIT_EVIDENCE
        exit_code = EXIT_EVIDENCE
        emit(f"[collect] FAIL-CLOSED (label-only): {exc}")
    payload["g420_3"] = g420_3_status(payload)
    if out is not None:
        write_json(out, _jsonable(payload))
        payload["wrote"] = str(out)
    return payload


def g420_3_status(report: Mapping[str, Any], *,
                  prior_beta_zero_rounds: Sequence[str] = (),
                  prior_beta_zero_decisions: int = 0) -> dict[str, Any]:
    """The gate's status, judged from the numbers this round actually produced.

    G420-3 asks for **two beta = 0 rounds adding up to at least 50,000 self-driven
    decisions** with an aggregate-source and start-kind breakdown.  A single
    ``beta = 0.25`` round cannot satisfy it whatever its size, and one ``beta = 0``
    round cannot either: the gate is cumulative, so a caller that has earlier
    ``beta = 0`` rounds behind it declares them through
    ``prior_beta_zero_rounds`` / ``prior_beta_zero_decisions`` and the verdict is
    computed from the accumulated numbers — never from the round alone.
    """

    decisions = int(report.get("decisions") or 0)
    beta = float(report.get("beta") or 0.0)
    self_driven = 0 if beta > 0 else decisions
    round_name = str(report.get("round") or "")
    prior = [str(name) for name in prior_beta_zero_rounds]
    if self_driven and round_name:
        rounds = prior + [round_name]
    else:
        rounds = prior
    cumulative = int(prior_beta_zero_decisions) + self_driven
    counts = dict(report.get("start_kind_counts") or {})
    label_only = report.get("label_only") or {}
    return {
        "gate": "G420-3",
        "status": "not_passed",
        "requirements": {
            "beta_zero_rounds": 2,
            "beta_zero_decisions_min": 50_000,
            "aggregate_sources": "current round / most recent history round / fixed BC",
            "start_kind_table": "natural vs curriculum, counted separately",
        },
        "measured_here": {
            "round": report.get("round"),
            "beta": beta,
            "decisions": decisions,
            "self_driven_decisions": self_driven,
            "beta_zero_decisions": self_driven,
            "label_only_audit": label_only.get("passed"),
            "ancestors": int(report.get("ancestor_count") or 0),
            "start_kind_counts": counts,
        },
        "cumulative": {
            "beta_zero_rounds": rounds,
            "beta_zero_rounds_completed": len(rounds),
            "beta_zero_rounds_required": 2,
            "beta_zero_decisions": cumulative,
            "beta_zero_decisions_required": 50_000,
            "prior_beta_zero_rounds": prior,
            "prior_beta_zero_decisions": int(prior_beta_zero_decisions),
            "shortfall_rounds": max(0, 2 - len(rounds)),
            "shortfall_decisions": max(0, 50_000 - cumulative),
        },
        "gaps": [
            f"beta = 0 rounds completed: {len(rounds)} of 2 "
            f"(this round is beta = {beta:g})",
            f"beta = 0 self-driven decisions: {cumulative} of 50,000 "
            f"(this round contributes {self_driven})",
            "the aggregate's history share comes from the most recent earlier round "
            "(round D1's collection) with a declared corpus top-up; only the fixed-BC "
            "share is a pure corpus slice",
            "start kinds: natural = %d decisions; teacher-mid = %d; previous-failure = "
            "%d (the last two are not implemented in this round)"
            % (int(counts.get(START_NATURAL, 0)),
               int(counts.get(START_TEACHER_MID, 0)),
               int(counts.get(START_PREV_FAILURE, 0))),
        ],
        "cannot_claim": [
            "that the visit distribution improved (one round, one training seed)",
            "that recovery works (the development suite is reported separately and "
            "no checkpoint passed it)",
            "that the DAgger recipe is finished (the plan's stop condition needs three "
            "rounds)",
        ],
    }


# ---------------------------------------------------------------------------
# the aggregate dataset (50 / 30 / 20)
# ---------------------------------------------------------------------------
def read_shard_rows(shard_dir: str | Path) -> list[dict[str, Any]]:
    """Read one collection shard's ``slots.jsonl``."""

    path = Path(shard_dir) / DS.SLOT_FILE
    if not path.is_file():
        raise DaggerError(f"{shard_dir} holds no {DS.SLOT_FILE}")
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    if not rows:
        raise DaggerError(f"{path} is empty")
    return rows


def open_shard_planes(shard_dir: str | Path, rows: int) -> dict[str, np.ndarray]:
    """Memory-map one collection shard's three planes and check their shape."""

    root = Path(shard_dir)
    names = {"play96x112": "play96x112.npy", "hud": "hud.npy",
             "act_hist": "act_hist.npy"}
    planes: dict[str, np.ndarray] = {}
    for key, name in names.items():
        path = root / DS.OBS_DIR / name
        if not path.is_file():
            raise DaggerError(f"{path} is missing")
        array = np.load(path, mmap_mode="r")
        expected = OBS_SHAPES[key]
        if array.dtype != np.uint8:
            raise DaggerError(f"{path} has dtype {array.dtype}, expected uint8")
        if array.ndim != len(expected) + 1 or tuple(array.shape[1:]) != expected:
            raise DaggerError(
                f"{path} has shape {tuple(array.shape)}, expected (N,*{expected})")
        if int(array.shape[0]) < int(rows):
            raise DaggerError(
                f"{path} holds {array.shape[0]} rows, the shard has {rows} slots")
        planes[key] = array
    return planes


def plan_aggregate(*, current: int, shares: Mapping[str, float] = AGGREGATE_SHARES,
                   available_history: int, history_round_available: int = 0,
                   allow_shortfall: bool = False) -> dict[str, Any]:
    """The 50 / 30 / 20 row counts, given how many current-round rows exist.

    ``history_round_available`` is how many slots the *most recent history round*
    actually offers.  ``0`` reproduces round D1's situation (there was no earlier
    v4.2.0 round, so the whole history share is a top-up out of the fixed-BC
    corpus); a positive value is round D2's situation, where D1's own collection
    supplies part of the history share and the corpus supplies the rest.

    When the corpus cannot cover ``fixed_bc + the history top-up`` the plan is
    **refused** unless the caller passes ``allow_shortfall=True``; then the
    deficit is taken out of the history share (never out of the fixed BC share,
    which is the plan's floor), the realised counts are returned and the
    difference is declared in ``bootstrap``.  A shortfall is thus either an error
    or an explicit, recorded bootstrap — never a silent re-weighting.
    """

    if current <= 0:
        raise DaggerError("the current round produced no decision; no aggregate")
    total_shares = sum(float(value) for value in shares.values())
    if abs(total_shares - 1.0) > 1e-9:
        raise DaggerError(f"the aggregate shares sum to {total_shares}, not 1")
    if history_round_available < 0:
        raise DaggerError(
            f"history_round_available must be >= 0, got {history_round_available}")
    current_share = float(shares["current_round"])
    total = int(round(current / current_share))
    history_target = int(round(total * float(shares["history_round"])))
    fixed = total - current - history_target
    if history_target <= 0 or fixed <= 0:
        raise DaggerError(
            f"aggregate shares {dict(shares)} give history={history_target} / "
            f"fixed_bc={fixed}; both must be positive")
    from_round = min(int(history_round_available), history_target)
    topup_target = history_target - from_round
    legacy_available = int(available_history)
    topup = topup_target
    if topup + fixed > legacy_available:
        if not allow_shortfall:
            raise DaggerError(
                f"the history source offers {legacy_available} slots but the "
                f"aggregate needs {topup_target + fixed} (history top-up + fixed BC) "
                f"from it; declare allow_shortfall to record the realised shares "
                f"instead of silently re-weighting")
        topup = legacy_available - fixed
        if topup < 0:
            raise DaggerError(
                f"the fixed BC share alone needs {fixed} slots but the consumed "
                f"corpus offers {legacy_available}; the plan's fixed-BC floor cannot "
                f"be met and is not silently shrunk")
    history = from_round + topup
    actual_total = current + history + fixed
    shortfall = history_target - history
    return {
        "current_round": int(current),
        "history_round": int(history),
        "fixed_bc": int(fixed),
        "total": int(actual_total),
        "planned_total": int(total),
        "shares_target": {key: float(value) for key, value in shares.items()},
        "shares_actual": {
            "current_round": round(current / actual_total, 6),
            "history_round": round(history / actual_total, 6),
            "fixed_bc": round(fixed / actual_total, 6),
        },
        "history_round_from_history_source": int(from_round),
        "history_round_topup_from_legacy": int(topup),
        "history_source_capacity": legacy_available,
        "history_round_source_capacity": int(history_round_available),
        "history_source_disjoint": True,
        "bootstrap": {
            "applied": bool(topup > 0 or shortfall > 0),
            "history_round_target": int(history_target),
            "history_round_realised": int(history),
            "history_round_from_round": int(from_round),
            "history_round_topup_from_legacy": int(topup),
            "shortfall": int(shortfall),
            "legacy_rows_used": int(topup + fixed),
            "legacy_rows_available": legacy_available,
            "rule": (
                "the plan's shares are fixed; when a source is short the deficit is "
                "declared here with the realised counts and never silently "
                "re-weighted (the fixed-BC share keeps its floor)"),
        },
    }


def _dagger_aggregate_record(row: Mapping[str, Any], *, source: str,
                             plane_row: int) -> dict[str, Any]:
    """One aggregate row built from a collection (``slots.jsonl``) row."""

    return {
        "source": str(source),
        "source_detail": f"dagger-{row.get('round')}-seed{row.get('episode_seed')}",
        "shard_key_origin": row.get("shard_key"),
        "slot_id_origin": int(row.get("slot_id")),
        "episode_seed": int(row["episode_seed"]),
        "decision_frame": int(row["decision_frame"]),
        "executed_cand": int(row["executed_cand"]),
        "bomb": int(row.get("executed_bomb", 0) or 0),
        "chosen": (None if row.get("teacher_cand") is None
                   else int(row["teacher_cand"])),
        "chosen_verified": bool(row.get("chosen_verified")),
        "scores": [float(value) for value in row["scores"]],
        "verified_mask": [bool(value) for value in row["verified_mask"]],
        "verified_count": int(row["verified_count"]),
        "injected": bool(row.get("injected")),
        "agreement": bool(row.get("agreement")),
        "start_kind": row.get("start_kind"),
        "hash_pre": row.get("hash_pre"),
        "hash_post": row.get("hash_post"),
        "plane_row": int(plane_row),
    }


def _legacy_aggregate_record(record: Mapping[str, Any], *, source: str,
                             shard_key: str, plane_row: tuple[int, int]
                             ) -> dict[str, Any]:
    """One aggregate row built from the consumed ``v420-2f-dataset/1`` corpus."""

    return {
        "source": str(source),
        "source_detail": f"{shard_key}#{int(plane_row[1])}",
        "shard_key_origin": shard_key,
        "slot_id_origin": int(record.get("slot_id") or 0),
        "episode_seed": int(record.get("episode_seed") or 0),
        "decision_frame": int(record.get("decision_frame") or 0),
        "executed_cand": int(record["executed_cand"]),
        "bomb": int(record.get("bomb") or 0),
        "chosen": (None if record.get("chosen") is None
                   else int(record["chosen"])),
        "chosen_verified": bool(record.get("chosen_verified")),
        "scores": [float(value) for value in record.get("scores") or ()],
        "verified_mask": [bool(value) for value in
                          record.get("verified_mask") or ()],
        "verified_count": int(record.get("verified_count") or 0),
        "injected": False,
        "agreement": False,
        "start_kind": START_NATURAL,
        "hash_pre": record.get("hash_pre"),
        "hash_post": record.get("hash_post"),
        "plane_row": (int(plane_row[0]), int(plane_row[1])),
    }


def build_aggregate_dataset(config: Mapping[str, Any], *,
                            log: Callable[[str], None] | None = None
                            ) -> dict[str, Any]:
    """Join one round's shards, the previous round and the corpus into a dataset.

    The plan fixes the aggregate at 50 % current round / 30 % most recent history
    round / 20 % fixed BC.  Which sources can actually supply those shares is a
    per-round fact, and the writer says out loud which one it used:

    * ``current_round`` — the shard directories named in ``round_shards``; every
      row must carry ``round == config.current_round`` (D1 defaults to ``"D1"``);
    * ``history_round`` — the shard directories named in ``history_shards``: the
      **most recent earlier round of this version**, i.e. round D1's collection
      when round D2 is being aggregated.  When that round offers fewer slots than
      the share needs, the balance is topped up from the consumed corpus and the
      deficit is declared in the plan's ``bootstrap`` block (never re-weighted);
    * ``fixed_bc`` — a slice of the consumed ``v420-2f-dataset/1`` corpus that is
      disjoint from the history top-up by construction (one permutation, two
      consecutive slices).

    Round D1 had no earlier round, so both the history and the fixed-BC share came
    from the one corpus; that bootstrap is preserved: with no ``history_shards``
    the history share is entirely a corpus top-up.

    The result is written in the exact ``v420-2f-dataset/1`` layout
    (``slots.jsonl`` + ``targets.jsonl`` + ``obs/{play96x112,hud,act_hist}.npy`` +
    ``meta.json``) so the frozen trainer can consume it unchanged.
    """

    emit = log or (lambda message: None)
    if not isinstance(config, Mapping):
        raise DaggerError("the aggregate config must be a mapping")
    root = _require_text(config, "root420")
    v420_data = _require_text(config, "v420_data")
    current_round = str(config.get("current_round") or "D1").strip()
    if not current_round or "/" in current_round:
        raise DaggerError(
            f"current_round must be a plain round name, got {current_round!r}")
    run_id = str(config.get("dataset_run_id") or f"T05{current_round}agg").strip()
    if not run_id or "/" in run_id:
        raise DaggerError(f"dataset_run_id must be a plain name, got {run_id!r}")
    rounds = config.get("round_shards")
    if not isinstance(rounds, Sequence) or isinstance(rounds, (str, bytes)) or not rounds:
        raise DaggerError("config.round_shards must be a non-empty list of shard dirs")
    legacy_text = _require_text(config, "history_dataset_dir")
    legacy_dir = Path(_resolve_path(config, legacy_text))
    if not legacy_dir.is_dir():
        raise DaggerError(f"history dataset does not exist: {legacy_dir}")
    shares = dict(AGGREGATE_SHARES)
    if isinstance(config.get("shares"), Mapping):
        shares.update({str(key): float(value)
                       for key, value in config["shares"].items()})
    sample_seed = int(config.get("sample_seed", 42050))
    shard_seed = int(config.get("dataset_seed", 3000))
    shard_key = str(config.get("shard_key")
                    or DS.Dataset2FConfig(repo_root=root, v420_data=v420_data
                                          ).shard_key(shard_seed))

    current_rows: list[dict[str, Any]] = []
    current_planes: dict[str, list[np.ndarray]] = {key: [] for key in OBS_PLANES}
    current_dirs: list[Path] = []
    for entry in rounds:
        shard_dir = Path(_resolve_path(config, str(entry)))
        rows = read_shard_rows(shard_dir)
        if any(row.get("round") != current_round for row in rows):
            raise DaggerError(
                f"{shard_dir} holds rows of another round than {current_round!r}")
        planes = open_shard_planes(shard_dir, len(rows))
        current_rows.extend(rows)
        current_dirs.append(shard_dir)
        for key in OBS_PLANES:
            current_planes[key].append(np.asarray(planes[key][: len(rows)],
                                                 dtype=np.uint8))
    emit(f"[aggregate] current round {current_round}: {len(current_rows)} decisions "
         f"from {len(rounds)} shard(s)")

    # -- the most recent earlier round of this version (D1 when this is D2) ----
    history_entries = config.get("history_shards") or []
    if not isinstance(history_entries, Sequence) or isinstance(history_entries,
                                                              (str, bytes)):
        raise DaggerError("config.history_shards must be a list of shard dirs")
    history_rows: list[dict[str, Any]] = []
    history_planes: dict[str, list[np.ndarray]] = {key: [] for key in OBS_PLANES}
    history_dirs: list[Path] = []
    history_round_id: str | None = None
    for entry in history_entries:
        shard_dir = Path(_resolve_path(config, str(entry)))
        if shard_dir in current_dirs:
            raise DaggerError(
                f"{shard_dir} is both a current-round shard and a history-round shard; "
                f"the two shares must not share a directory")
        rows = read_shard_rows(shard_dir)
        rounds_here = {str(row.get("round")) for row in rows}
        if len(rounds_here) != 1:
            raise DaggerError(f"{shard_dir} mixes rounds {sorted(rounds_here)}")
        here = rounds_here.pop()
        if history_round_id is None:
            history_round_id = here
        elif here != history_round_id:
            raise DaggerError(
                f"{shard_dir} is round {here!r}, the other history shards are "
                f"{history_round_id!r}")
        planes = open_shard_planes(shard_dir, len(rows))
        history_rows.extend(rows)
        history_dirs.append(shard_dir)
        for key in OBS_PLANES:
            history_planes[key].append(np.asarray(planes[key][: len(rows)],
                                                 dtype=np.uint8))
    if history_rows and history_round_id == current_round:
        raise DaggerError(
            f"the history round is also the current round ({current_round!r}); the "
            f"aggregate would count the same round twice")
    # the two rounds must not share an ancestor episode (a repeated seed would make
    # "the history round" a re-run of the current round, not a history of it)
    current_seeds = {(str(row.get("round")), int(row["episode_seed"]))
                     for row in current_rows}
    history_seeds = {(str(row.get("round")), int(row["episode_seed"]))
                     for row in history_rows}
    overlap = sorted(current_seeds & history_seeds)
    if overlap:
        raise DaggerError(
            f"the current and history rounds share ancestor (round, seed) pairs "
            f"{overlap}; the rounds are not lineage-disjoint")
    emit(f"[aggregate] history round {history_round_id}: {len(history_rows)} "
         f"decisions from {len(history_dirs)} shard(s)")

    # The history corpus lives under a *different* ``v420_data`` root than this
    # round's output (the frozen trainer derives ``<v420_data>/<run_id>/dataset``),
    # so both roots are declared and the derived path is checked against the one
    # the caller named.
    history_v420_data = _resolve_path(
        config, str(config.get("history_v420_data") or v420_data))
    history_run_id = str(config.get("history_run_id") or "T04")
    legacy_config = DS.Dataset2FConfig(
        repo_root=root, v420_data=history_v420_data,
        seeds=tuple(int(seed) for seed in config.get("history_seeds") or (10, 11, 12)),
        run_id=history_run_id)
    legacy_shards = DS.load_dataset(legacy_config)
    if Path(legacy_config.dataset_root) != legacy_dir:
        raise DaggerError(
            f"the history corpus resolved to {legacy_config.dataset_root}, the "
            f"configuration names {legacy_dir}; refusing to train on a different "
            f"corpus than the one declared")
    legacy_pairs = [(shard_index, row_index)
                    for shard_index, shard in enumerate(legacy_shards)
                    for row_index in range(len(shard))]
    order = np.random.default_rng(int(sample_seed)).permutation(len(legacy_pairs))
    history_order = np.random.default_rng(int(sample_seed) + 2).permutation(
        len(history_rows))
    plan = plan_aggregate(
        current=len(current_rows), shares=shares,
        available_history=len(legacy_pairs),
        history_round_available=len(history_rows),
        allow_shortfall=bool(config.get("allow_history_shortfall", False)))
    if plan["history_round_from_history_source"] > len(history_rows):
        raise DaggerError(
            f"the plan wants {plan['history_round_from_history_source']} history-round "
            f"rows, the round offers {len(history_rows)}")
    history_selected = [int(index) for index in
                        history_order[: plan["history_round_from_history_source"]]]
    history_pairs = [legacy_pairs[int(index)]
                     for index in order[: plan["history_round_topup_from_legacy"]]]
    fixed_pairs = [legacy_pairs[int(index)]
                   for index in order[plan["history_round_topup_from_legacy"]:
                                      plan["history_round_topup_from_legacy"]
                                      + plan["fixed_bc"]]]
    if set(history_pairs) & set(fixed_pairs):  # pragma: no cover - sliced disjointly
        raise DaggerError("the history and fixed-BC selections overlap")
    emit(f"[aggregate] history round rows: {len(history_selected)} from round "
         f"{history_round_id} + {len(history_pairs)} corpus top-up; fixed BC: "
         f"{len(fixed_pairs)} disjoint corpus slots")

    records: list[dict[str, Any]] = []
    plane_kinds: list[tuple[str, Any]] = []
    for index, row in enumerate(current_rows):
        records.append(_dagger_aggregate_record(row, source="current_round",
                                               plane_row=index))
        plane_kinds.append(("current", index))
    for position, row_index in enumerate(history_selected):
        records.append(_dagger_aggregate_record(history_rows[int(row_index)],
                                               source="history_round",
                                               plane_row=position))
        plane_kinds.append(("history", int(row_index)))
    for source, pairs in (("history_round", history_pairs),
                          ("fixed_bc", fixed_pairs)):
        for pair in pairs:
            shard_index, row_index = pair
            shard = legacy_shards[int(shard_index)]
            records.append(_legacy_aggregate_record(
                shard.records[int(row_index)], source=source,
                shard_key=shard.shard_key, plane_row=(int(shard_index),
                                                      int(row_index))))
            plane_kinds.append(("legacy", (int(shard_index), int(row_index))))

    # A deterministic permutation, so a contiguous slice of the shard is a mixture
    # of the three sources instead of one source's prefix.
    mix = [int(index) for index in
           np.random.default_rng(int(sample_seed) + 1).permutation(len(records))]
    records = [records[index] for index in mix]
    plane_kinds = [plane_kinds[index] for index in mix]

    dataset_root = Path(v420_data) / run_id / DS.DATASET_DIR_NAME
    shard_dir = dataset_root / shard_key
    try:
        DS.check_output_path(shard_dir, v420_data)
    except DS.Dataset2FError as exc:
        raise DaggerError(f"aggregate output: {exc}") from exc
    if shard_dir.exists():
        raise DaggerError(
            f"{shard_dir} already exists; an aggregate is written once (declare a new "
            f"run id)")
    obs_dir = shard_dir / DS.OBS_DIR
    obs_dir.mkdir(parents=True, exist_ok=True)

    play = np.empty((len(records), *OBS_SHAPES["play96x112"]), dtype=np.uint8)
    hud = np.empty((len(records), *OBS_SHAPES["hud"]), dtype=np.uint8)
    hist = np.empty((len(records), *OBS_SHAPES["act_hist"]), dtype=np.uint8)
    current_play = np.concatenate(current_planes["play96x112"], axis=0)
    current_hud = np.concatenate(current_planes["hud"], axis=0)
    current_hist = np.concatenate(current_planes["act_hist"], axis=0)
    history_play = (np.concatenate(history_planes["play96x112"], axis=0)
                    if history_planes["play96x112"] else None)
    history_hud = (np.concatenate(history_planes["hud"], axis=0)
                   if history_planes["hud"] else None)
    history_hist = (np.concatenate(history_planes["act_hist"], axis=0)
                    if history_planes["act_hist"] else None)
    for index, record in enumerate(records):
        kind, where = plane_kinds[index]
        if kind == "current":
            play[index] = current_play[int(where)]
            hud[index] = current_hud[int(where)]
            hist[index] = current_hist[int(where)]
        elif kind == "history":
            if history_play is None:  # pragma: no cover - guarded by the plan
                raise DaggerError("a history-round row has no recorded planes")
            play[index] = history_play[int(where)]
            hud[index] = history_hud[int(where)]
            hist[index] = history_hist[int(where)]
        else:
            shard_index, row_index = where
            shard = legacy_shards[int(shard_index)]
            play[index] = shard.planes["play"][int(row_index)]
            hud[index] = shard.planes["hud"][int(row_index)]
            hist[index] = shard.planes["act_hist"][int(row_index)]
        record["slot_id"] = int(index)
        record["decision_index"] = int(index)
        # the two target columns stay apart, exactly like the T04 corpus
        record["chosen_verified_cand"] = record["chosen"]
        del record["plane_row"]
    np.save(obs_dir / "play96x112.npy", play)
    np.save(obs_dir / "hud.npy", hud)
    np.save(obs_dir / "act_hist.npy", hist)

    slots_path = shard_dir / DS.SLOT_FILE
    targets_path = shard_dir / DS.TARGETS_FILE
    with slots_path.open("w", encoding="utf-8") as slots, \
            targets_path.open("w", encoding="utf-8") as targets:
        for record in records:
            row = dict(record)
            row.update({
                "schema": DS.SCHEMA + "/slot",
                "dataset_version": DS.DATASET_VERSION,
                "contract": C.CONTRACT_VERSION,
                "obs_contract": C.OBS_CONTRACT,
                "action_contract": C.ACTION_CONTRACT,
                "shard_key": shard_key,
                "duration_frames": C.DECISION_FRAMES,
                "commit_frames": [int(record["decision_frame"]),
                                  int(record["decision_frame"]) + C.DECISION_FRAMES],
                "mask": int(C.cand_to_mask(int(record["executed_cand"]),
                                           int(record["bomb"]))),
                "obs": {
                    "play": f"{DS.OBS_DIR}/play96x112.npy",
                    "hud": f"{DS.OBS_DIR}/hud.npy",
                    "act_hist": f"{DS.OBS_DIR}/act_hist.npy",
                    "row": int(record["slot_id"]),
                    "hud_frame": int(record["decision_frame"]) - 1,
                },
                "provenance": {
                    "aggregate": f"T05/{current_round} 50-30-20",
                    "source": record["source"],
                    "source_detail": record["source_detail"],
                    "shard_key_origin": record["shard_key_origin"],
                    "slot_id_origin": int(record["slot_id_origin"]),
                },
            })
            slots.write(json.dumps(_jsonable(row), ensure_ascii=False,
                                   sort_keys=True) + "\n")
            targets.write(json.dumps(_jsonable({
                "schema": DS.SCHEMA + "/target",
                "dataset_version": DS.DATASET_VERSION,
                "shard_key": shard_key,
                "episode_seed": row["episode_seed"],
                "slot_id": row["slot_id"],
                "decision_frame": row["decision_frame"],
                "executed_cand": row["executed_cand"],
                "chosen_verified_cand": row["chosen_verified_cand"],
                "chosen_verified": row["chosen_verified"],
                "bomb": row["bomb"],
            }), ensure_ascii=False, sort_keys=True) + "\n")

    counts: dict[str, int] = {}
    holdout: dict[str, int] = {}
    for record in records:
        source = str(record["source"])
        counts[source] = counts.get(source, 0) + 1
        if int(record["slot_id"]) % 5 == 4:
            holdout[source] = holdout.get(source, 0) + 1
    verified = sum(1 for record in records if record["chosen_verified"])
    meta = {
        "schema": DS.SCHEMA + "/meta",
        "dataset_version": DS.DATASET_VERSION,
        "created_at": utc_now(),
        "generated_by": ("touhou_rl/v420/dagger.py::build_aggregate_dataset "
                         f"(T05/{current_round})"),
        "counts": {
            "shard_key": shard_key,
            "seed": int(shard_seed),
            "slots": len(records),
            "verified_slots": int(verified),
            "holdout_slots": sum(holdout.values()),
            "holdout_by_source": holdout,
        },
        "aggregate": {
            "plan": dict(AGGREGATE_SHARES),
            "rows": counts,
            "shares_actual": {key: round(counts.get(key, 0) / len(records), 6)
                              for key in AGGREGATE_SHARES},
            "current_round": {
                "round": current_round,
                "shards": [str(path) for path in current_dirs],
                "slots": len(current_rows),
            },
            "history_round": {
                "round": history_round_id,
                "shards": [str(path) for path in history_dirs],
                "slots": len(history_rows),
                "rows_used": len(history_selected),
            },
            "history_source": {
                "dataset": str(legacy_dir),
                "dataset_version": DS.DATASET_VERSION,
                "shards": [shard.shard_key for shard in legacy_shards],
                "slots": len(legacy_pairs),
            },
            "bootstrap_recipe": (
                ("no earlier v4.2.0 DAgger round exists, so the 'most recent history "
                 "round' and the 'fixed BC' share are two DISJOINT row sets of the one "
                 "consumed corpus; the shares are the plan's, the sources are not yet "
                 "distinct")
                if not history_rows else
                (f"the 'most recent history round' is round {history_round_id}'s own "
                 f"collection ({len(history_rows)} decisions from "
                 f"{len(history_dirs)} shard(s)), of which "
                 f"{len(history_selected)} rows are used; the share it cannot cover is "
                 f"topped up from the consumed corpus ({len(history_pairs)} rows), "
                 f"which is disjoint from the fixed-BC slice "
                 f"({len(fixed_pairs)} rows) by construction")),
            "bootstrap": plan["bootstrap"],
            "current_round_shards": [str(Path(_resolve_path(config, str(entry))))
                                     for entry in rounds],
            "sample_seed": int(sample_seed),
            "history_sample_seed": int(sample_seed) + 2,
            "mix_seed": int(sample_seed) + 1,
            "shares_actual_source": counts,
        },
        "split_rule": {"stride": 5, "offset": 4,
                       "rule": "row_index % 5 == 4 is the in-corpus holdout"},
        "obs": {
            "play96x112": {"path": f"{DS.OBS_DIR}/play96x112.npy",
                           "shape": list(play.shape), "dtype": "uint8",
                           "sha256": sha256_file(obs_dir / "play96x112.npy")},
            "hud": {"path": f"{DS.OBS_DIR}/hud.npy", "shape": list(hud.shape),
                    "dtype": "uint8", "sha256": sha256_file(obs_dir / "hud.npy")},
            "act_hist": {"path": f"{DS.OBS_DIR}/act_hist.npy",
                         "shape": list(hist.shape), "dtype": "uint8",
                         "sha256": sha256_file(obs_dir / "act_hist.npy")},
        },
        "shard_key_note": (
            f"the directory name '{shard_key}' comes from the frozen trainer's own "
            f"shard_key_template; it is a name, not a claim about episode length - "
            f"this shard holds {len(records)} slots"),
        "slots": {"file": DS.SLOT_FILE, "rows": len(records),
                  "sha256": sha256_file(slots_path)},
        "targets": {"file": DS.TARGETS_FILE, "rows": len(records),
                    "sha256": sha256_file(targets_path)},
    }
    write_json(shard_dir / DS.META_FILE, meta)
    write_json(dataset_root / DS.INDEX_FILE, {
        "schema": DS.SCHEMA + "/index",
        "dataset_version": DS.DATASET_VERSION,
        "run_id": run_id,
        "shards": [{
            "shard_key": shard_key,
            "seed": int(shard_seed),
            "slots": len(records),
            "rows": len(records),
            "sources": counts,
            "meta_sha256": sha256_file(shard_dir / DS.META_FILE),
        }],
        "total_slots": len(records),
        "aggregate": dict(AGGREGATE_SHARES),
    })
    emit(f"[aggregate] wrote {shard_dir} ({len(records)} slots: {counts})")
    return {
        "schema": AGGREGATE_SCHEMA,
        "dataset_dir": str(shard_dir),
        "dataset_root": str(dataset_root),
        "run_id": run_id,
        "shard_key": shard_key,
        "dataset_seed": int(shard_seed),
        "current_round": current_round,
        "history_round": history_round_id,
        "history_round_shards": [str(path) for path in history_dirs],
        "slots": len(records),
        "rows_by_source": counts,
        "shares_actual": {key: round(counts.get(key, 0) / len(records), 6)
                          for key in AGGREGATE_SHARES},
        "shares_target": dict(AGGREGATE_SHARES),
        "plan": plan,
        "verified_slots": int(verified),
        "holdout_slots": sum(holdout.values()),
        "train_slots": len(records) - sum(holdout.values()),
        "meta_sha256": sha256_file(shard_dir / DS.META_FILE),
        "slots_sha256": sha256_file(slots_path),
        "targets_sha256": sha256_file(targets_path),
        "obs_sha256": {key: meta["obs"][key]["sha256"] for key in
                       ("play96x112", "hud", "act_hist")},
        "bootstrap_recipe": meta["aggregate"]["bootstrap_recipe"],
    }


__all__ = [
    "AGGREGATE_SCHEMA",
    "AGGREGATE_SHARES",
    "AlignmentError",
    "BETA_BY_ROUND",
    "COLD_START_DECISION_FRAMES",
    "CONFIG_SCHEMA",
    "DaggerError",
    "DEFAULT_SEEDS",
    "EnvSession",
    "EpisodePlan",
    "FIRST_DECISION_FRAME",
    "IMPLEMENTED_START_KINDS",
    "InjectionRng",
    "LIMITS",
    "LIMITS_LABEL_ONLY",
    "MAX_ROUND_DECISIONS",
    "OBS_PLANES",
    "OBS_SHAPES",
    "PILOT_DECISIONS",
    "ROUNDS",
    "ROUND_SCHEMA",
    "RoundConfig",
    "SHARD_SCHEMA",
    "SLOT_SCHEMA",
    "START_KINDS",
    "START_NATURAL",
    "START_PREV_FAILURE",
    "START_TEACHER_MID",
    "ShardWriter",
    "TeacherSide",
    "align_pair",
    "build_aggregate_dataset",
    "build_round_config",
    "build_slot_row",
    "check_action",
    "check_beta",
    "check_bomb",
    "check_draw",
    "check_round",
    "check_slot_row",
    "collect_episode",
    "collect_round",
    "draw_sequence",
    "dry_run_payload",
    "episode_rng_seed",
    "g420_3_status",
    "inject_decision",
    "is_hash",
    "load_student_policy",
    "mix_decision",
    "plan_aggregate",
    "read_shard_rows",
    "require_aligned",
    "require_label_only",
    "round_limits",
    "sha256_file",
    "shard_key",
    "start_kind_counts",
    "summarise_injection",
    "summarise_alignment",
    "utc_now",
]

