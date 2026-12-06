"""v4.1.0 WP05.0 -- DAgger collection adapted to the v410 B0 student and obs-v3.

This is the v4.1.0 adaptation of ``tools/rl/v400_dagger_collect.py`` (read-only
reference; the v4.0 file is **not** modified and is **not** imported here).  The
v4.0 collector recorded obs-v1 (``play64x64``) shards for the D0 schema; the
v4.1.0 students are trained on **obs-v3** (``play96x112`` 4-frame stack, HUD
``56x160``, ``act_hist`` ``8x18``), so the same DAgger idea has to be re-wired
onto the v410 observation contract, the v410 ``ProbeNet`` loader and the v410
shard layout (``shard.json`` + ``labels.jsonl`` + ``obs/*.npy``).

What one episode is
-------------------
A **lockstep pair of engine processes**, exactly as in v4.0:

* ``env`` role -- owns the pixels (obs-v3 planes) and executes the committed
  action for ``DECISION_FRAMES = 2`` frames;
* ``shadow`` role -- runs the *real* v4.0 teacher ``decide()`` at the same
  decision point, so ``scores[18]`` labels **the state the student actually
  visited** (a DAgger query, not the teacher's own trajectory).

Both processes receive the identical per-frame masks, and every decision
boundary is ``HASH``-checkpointed on both sides and compared before the shard is
written (the ``align_pair`` / ``require_aligned`` / ``_checkpoint`` logic of
``tools/rl/v400_dagger_collect.py`` and ``tools/rl/v400_d0_dual.py``, reproduced
here with the same semantics and the same fail-closed contract).  A single
mismatched checkpoint means the shard is never written.

Beta-mixing
-----------
At every decision a seeded RNG draws ``u ~ U[0,1)``: if ``u < beta`` the
**teacher's chosen first action** is executed, otherwise the B0 student's
``argmax`` action.  The draw, ``beta``, both candidates, the executed candidate
and the injection flag are all recorded per decision, so the realised injection
rate and the student/teacher disagreement are auditable from the shard itself.
A decision with no teacher plan is never injected (there is no teacher action to
inject, and substituting the student's would report a ``beta`` the data does not
have -- the v4.0 contract).

Decision period
---------------
``obs_spec_v3.DECISION_FRAMES == 2``.  The v4.0 fast teacher's block is
``replan_decisions x decision_frames == 2 x 2 == 4`` frames, i.e. *two* v410
decisions wide.  This collector therefore commits **one** action per 2-frame
decision (the teacher's ``decision_frames`` is pinned to 2 and checked), passes
the teacher the single-slot ``committed`` prefix it needs and executes only the
teacher's first slot on injection.  That keeps each decision exactly on the
obs-v3 training grid instead of stretching the stack to a 4-frame period.

Label rows
----------
``labels.jsonl`` keeps the **raw teacher channel**: ``raw_geo_score`` (18,
discounted exactly as the teacher stored it), ``verified_mask`` (18),
``verified`` (the full ``VerifiedPlan`` detail: ``died`` / ``death_frame`` /
``margin`` / ``frames_advanced`` / ``max_position_error`` / ``trajectory_matches``
/ ``end_xy``), ``chosen_plan``, ``margin``, ``bomb``.  The v4.0 D0 schema kept
only ``verified_mask`` / ``verified_count`` and therefore lost the verified
detail (``tools/rl/v410_relabel_d1.py``'s module docstring) -- that information
is never dropped here.

``query_status`` is written directly (``verified`` / ``unknown``, the exact
inverse of ``verified_mask``, which is the mapping
``touhou_rl.v410.student.s1_data.parse_label_row`` re-derives).  The *calibrated*
``survival_status`` needs the D1 ``model_match`` channel, which a DAgger shard
does not have, so it is deliberately **deferred** to the v410 relabel stage and
marked as such in every row and in ``shard.json`` -- it is never fabricated.

Fail-closed
-----------
No shard is written when a checkpoint does not match its recorded identity, the
teacher is missing (no binary / no ``CHILD <h> HAZARDS`` capability / shadow
reset fails), an action is out of range, ``beta`` is illegal, the observation
contract drifts, or a ``HASH`` checkpoint disagrees.  The shard is assembled in a
staging directory and renamed into place only after every check passed; a failed
episode leaves no ``shard.json`` behind and never overwrites an existing shard.

This is a **pipeline smoke**, not a gate: two episodes x <=300 decisions prove
the plumbing (checkpoint load, obs-v3 readback, beta-mixing, shadow labelling,
HASH alignment, shard writing).  It is not G410-2, not a training run, not 50k
decisions and not a clear rate.

Run inside WSL (``xvfb-run`` for the SDL window)::

    xvfb-run -a -s "-screen 0 1024x768x24" /root/v400-venv/bin/python \\
      tools/rl/v410_dagger_collect.py \\
      --checkpoint .tmp_v410_wp04_arms/b0_seed0_last.pt \\
      --seeds 2000,2001 --beta 0.5 --decisions 300 --max-frames 1200 \\
      --stage 0 --difficulty normal --stop-on-death \\
      --shard-root .tmp_v410_wp05_smoke/shards \\
      --work-dir .tmp_v410_wp05_smoke/logs \\
      --out Document/Update/Alpha/v4.1.0/evidence/WP05/dagger_smoke.json

Exit codes: ``0`` every episode finished with a shard, ``2`` the invocation was
refused before any engine started (bad seeds / beta / checkpoint / obs contract),
``4`` an episode failed the fail-closed contract (no shard written for it).
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import re
import shutil
import sys
import time
from pathlib import Path
from types import ModuleType
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:  # pragma: no cover - import bootstrap
    sys.path.insert(0, str(REPO_ROOT))

# ---------------------------------------------------------------------------
# schemas / frozen constants
# ---------------------------------------------------------------------------
#: Schema of one shard's ``shard.json``.
SCHEMA_SHARD = "v410-dagger-shard/1"
#: Schema of one line of a shard's ``labels.jsonl``.
SCHEMA_LABEL = "v410-dagger-label/1"
#: Schema of one episode record (also embedded in the smoke report).
SCHEMA_EPISODE = "v410-dagger-episode/1"
#: Schema of the assembed smoke evidence (``evidence/WP05/dagger_smoke.json``).
SCHEMA_SMOKE = "v410-dagger-smoke/1"
#: Schema of the shard-root ``manifest.json``.
SCHEMA_MANIFEST = "v410-dagger-manifest/1"
#: Schema of the ``--phase plan`` output.
SCHEMA_PLAN = "v410-dagger-plan/1"

#: Shard key prefix; the key is ``dagger-s{stage}d{difficulty}seed{seed}``.
SHARD_PREFIX = "dagger"
#: Candidates of the factorised policy head (obs-v1/v2/v3 all use 18).
N_ACTIONS = 18
#: obs-v3 plane files inside a shard's ``obs/`` directory (D410-S1 names).
OBS_PLANES: tuple[str, ...] = ("play96x112", "hud", "act_hist")
#: The only plane that must exist for a shard to be re-labelled (v410 relabel).
REQUIRED_PLANES: tuple[str, ...] = ("play96x112",)
#: obs-v3 shapes, ``(frames, rows, cols)`` style, as stored on disk.
OBS_SHAPES: dict[str, list[int]] = {
    "play96x112": [4, 112, 96],
    "hud": [1, 56, 160],
    "act_hist": [8, 18],
}
#: ``normalize_*`` output dtype the model consumes (float32 in the policy).
OBS_DTYPE = "uint8"

DIFFICULTIES: tuple[str, ...] = ("easy", "normal", "hard", "lunatic")
#: Teacher profiles ``touhou_rl.v400.teacher.get_config`` knows and this tool may use.
TEACHER_MODES: tuple[str, ...] = ("fast", "full")

#: Seed policy (fail closed, no override flag).
#: The confirm split: never read by this collector.
CONFIRM_SEEDS: tuple[int, int] = (60000, 60199)
#: The v4.1.0 development pool: owned by ``tools/rl/v410_student_eval.py``.
DEV_SEEDS: tuple[int, int] = (1000, 1099)
#: The D410-S1 corpus seeds (train 1-14 / val 15-17 / test 18-20): already recorded.
CORPUS_SEEDS: frozenset[int] = frozenset(range(1, 21))
#: The smallest seed a DAgger round may collect on (rows above are excluded).
TRAIN_SEED_MIN = 21

#: Exit codes.
EXIT_OK = 0
EXIT_REFUSED = 2
EXIT_FAIL_CLOSED = 4

#: Stop reasons an episode may end with (``decisions`` is the normal cap).
VALID_STOP_REASONS: frozenset[str] = frozenset({
    "decisions", "frame_cap", "death_stop", "stage_clear", "game_over",
    "engine_exit", "teacher_unavailable", "reset_failed", "error",
})
#: Stop reasons that mean the episode (and therefore its shard) failed.
FAILED_STOP_REASONS: frozenset[str] = frozenset({"reset_failed", "error"})

_HASH_RE = re.compile(r"^[0-9a-f]{16}$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")

#: Data files a private engine data dir symlinks (read-only archives) and copies
#: (writable state).  Same rule as ``tools/rl/v400_d0_dual.py``.
LINKED_FILES: tuple[str, ...] = ("th08.dat", "thbgm.dat")
COPIED_FILES: tuple[str, ...] = ("th08.cfg", "score.dat")

#: The observation contract this collector is written against, pinned by value.
#: ``touhou_rl.v400.student.obs_spec_v3`` recomputes the digest from its own
#: canonical block, so comparing the live module against these two constants is a
#: real fail-closed check: if the obs contract ever drifts, collection refuses
#: instead of silently recording data the WP04 students were not trained for.
EXPECTED_OBS_SPEC_VERSION = "obs-v3"
EXPECTED_OBS_SPEC_DIGEST = (
    "ef2fbd15385f26f425db2bfe855d105ee009023acb08c26916e811963553a105")

#: The default engine build of this work package (rl_v3, SHA 691bfd77...).
DEFAULT_ENGINE = "/root/Touhou_RL/third_party/th08-rl/build/rl_v3/th08-modern"
#: The engine SHA the v4.1.0 data was recorded with.
EXPECTED_ENGINE_SHA256 = (
    "691bfd77b7eca3361aa8bb7af0977556a70cc73a070b29a2447222ba7a568ef6")
DEFAULT_DATA_DIR = "/root/v400-data/game"
DEFAULT_CHECKPOINT = ".tmp_v410_wp04_arms/b0_seed0_last.pt"
DEFAULT_SHARD_ROOT = ".tmp_v410_wp05_smoke"
DEFAULT_WORK_DIR = ".tmp_v410_wp05_smoke/logs"


class DaggerError(RuntimeError):
    """A precondition, a protocol reply or the shard contract failed."""


class AlignError(DaggerError):
    """A HASH checkpoint disagrees; the pair is not the same trajectory."""


class RefusedError(DaggerError):
    """The invocation is outside the WP05.0 contract (nothing is started)."""


# ---------------------------------------------------------------------------
# pure logic -- seeds, beta, injection (unit-testable without an engine)
# ---------------------------------------------------------------------------
def check_seed(seed: Any) -> int:
    """Return ``seed`` when a DAgger round may collect on it; fail closed.

    Checked in order so the error names the reason: the confirm split first
    (never touch it), then the development pool (owned by the v410 evaluator),
    then the D410-S1 corpus seeds (already recorded), then the floor.
    """

    if isinstance(seed, bool) or not isinstance(seed, int):
        raise RefusedError(f"seed must be an int, got {seed!r}")
    if CONFIRM_SEEDS[0] <= seed <= CONFIRM_SEEDS[1]:
        raise RefusedError(
            f"seed {seed} is in the confirm split {CONFIRM_SEEDS[0]}-"
            f"{CONFIRM_SEEDS[1]}; a DAgger round never reads confirm seeds")
    if DEV_SEEDS[0] <= seed <= DEV_SEEDS[1]:
        raise RefusedError(
            f"seed {seed} is a v4.1.0 dev seed ({DEV_SEEDS[0]}-{DEV_SEEDS[1]}, owned "
            f"by tools/rl/v410_student_eval.py); collecting on it would contaminate "
            f"the development ruler")
    if seed in CORPUS_SEEDS:
        raise RefusedError(
            f"seed {seed} is a D410-S1 corpus seed (1-20); its trajectories are "
            f"already recorded and must not be duplicated")
    if seed < TRAIN_SEED_MIN:
        raise RefusedError(
            f"seed {seed} is below the DAgger train floor {TRAIN_SEED_MIN}")
    return int(seed)


def episode_rng_seed(rng_seed: int, seed: int) -> int:
    """The per-episode injection-RNG seed (``rng_seed + seed``, as in v4.0)."""

    if isinstance(rng_seed, bool) or not isinstance(rng_seed, int):
        raise RefusedError(f"rng_seed must be an int, got {rng_seed!r}")
    if rng_seed < 0:
        raise RefusedError(f"rng_seed must be >= 0, got {rng_seed}")
    return int(rng_seed) + int(seed)


def check_beta(beta: Any) -> float:
    """Validate ``beta`` (the teacher-injection probability per decision)."""

    try:
        value = float(beta)
    except (TypeError, ValueError) as exc:
        raise RefusedError(f"beta {beta!r} is not a number: {exc}") from exc
    if not np.isfinite(value):
        raise RefusedError(f"beta {beta!r} is not finite")
    if value < 0.0 or value > 1.0:
        raise RefusedError(f"beta {value} is outside [0, 1]")
    return value


def check_action(value: Any, *, name: str = "action", allow_none: bool = False) -> int | None:
    """Validate one 18-way candidate index; ``None`` only when allowed."""

    if value is None:
        if allow_none:
            return None
        raise DaggerError(f"{name} is None but an action is required")
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise DaggerError(f"{name} must be an int, got {value!r}")
    action = int(value)
    if not 0 <= action < N_ACTIONS:
        raise DaggerError(
            f"{name} {action} is outside [0,{N_ACTIONS}); refusing to act on a "
            f"broken policy or a broken teacher")
    return action


def check_bomb(value: Any) -> int:
    """The B0 student has no bomb head, so the only legal bombs are 0/1."""

    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise DaggerError(f"bomb must be an int, got {value!r}")
    bomb = int(value)
    if bomb not in (0, 1):
        raise DaggerError(f"bomb must be 0 or 1, got {bomb}")
    return bomb


def check_draw(draw: Any) -> float:
    """One augmented-uniform draw must be in ``[0, 1)``."""

    try:
        value = float(draw)
    except (TypeError, ValueError) as exc:
        raise DaggerError(f"injection draw {draw!r} is not a number: {exc}") from exc
    if not np.isfinite(value):
        raise DaggerError(f"injection draw {draw!r} is not finite")
    if not 0.0 <= value < 1.0:
        raise DaggerError(f"injection draw {draw!r} is not in [0, 1)")
    return value


def inject_decision(draw: float, beta: float, teacher_cand: int | None) -> bool:
    """Should this decision execute the teacher's action?

    ``draw`` is the seeded uniform draw in ``[0, 1)``.  A decision with no teacher
    plan (``teacher_cand is None``) is **never** injected: there is no teacher
    action to inject, and silently substituting the student's would report a
    ``beta`` the data does not have.
    """

    beta = check_beta(beta)
    draw = check_draw(draw)
    if teacher_cand is None:
        return False
    check_action(teacher_cand, name="teacher_cand")
    return draw < beta


class InjectionRng:
    """The per-episode beta-injection RNG (``numpy`` PCG64, seeded per episode).

    ``np.random.Generator.random()`` returns a draw in ``[0, 1)``, so
    ``draw < beta`` is the injection event.  The class is deliberately tiny: one
    generator per episode, one ``draw()`` per decision, so the draw sequence of an
    episode is a pure function of ``episode_rng_seed(rng_seed, seed)``.
    """

    def __init__(self, seed: int) -> None:
        if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
            raise DaggerError(f"rng seed must be a non-negative int, got {seed!r}")
        self.seed = int(seed)
        self._generator = np.random.default_rng(self.seed)
        self.draws = 0
        self._digest = hashlib.sha256()

    def draw(self) -> float:
        value = float(self._generator.random())
        # ``random()`` is [0, 1); guard anyway so a broken generator cannot pass.
        if not 0.0 <= value < 1.0:
            raise DaggerError(f"RNG produced draw {value!r} outside [0, 1)")
        self.draws += 1
        self._digest.update(np.asarray([value], dtype=np.float64).tobytes())
        return value

    def digest(self) -> str:
        """sha256 of the draws this episode consumed (provenance of the mixing)."""

        return self._digest.hexdigest()


def draw_sequence(rng_seed: int, *, count: int) -> list[float]:
    """The first ``count`` draws of one episode (used by the tests / ``plan``)."""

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

    Returns the block that is both recorded and executed::

        {"decision", "frame", "beta", "draw", "injected", "teacher_available",
         "student_cand", "teacher_cand", "teacher_slots", "executed_cand",
         "executed_bomb", "agreement", "source"}

    ``source`` is ``"teacher"`` (injected), ``"student"`` (not injected) or
    ``"student_no_teacher"`` (no teacher plan, so injection was impossible).
    Every action is range-checked *before* it can reach an engine.
    """

    if decision < 0 or frame < 0:
        raise DaggerError(f"decision/frame must be >= 0, got {decision}/{frame}")
    beta = check_beta(beta)
    draw = check_draw(draw)
    student = check_action(student_cand, name="student_cand")
    teacher = check_action(teacher_cand, name="teacher_cand", allow_none=True)
    slots = [check_action(value, name=f"teacher_slots[{index}]")
             for index, value in enumerate(teacher_slots)]
    if teacher is not None and not slots:
        slots = [int(teacher)]
    if teacher is None and slots:
        raise DaggerError(
            "teacher_slots is non-empty but teacher_cand is None; the teacher "
            "label is inconsistent")
    injected = inject_decision(draw, beta, teacher)
    if injected and teacher is None:  # pragma: no cover - inject_decision enforces it
        raise DaggerError("injection without a teacher action")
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
        "beta": beta,
        "draw": draw,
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
# pure logic -- HASH checkpoint alignment (v4.0 semantics, reproduced)
# ---------------------------------------------------------------------------
def _parse_tokens(reply: str) -> dict[str, str]:
    """``"OK hash=... frames=..."`` -> ``{"hash": ..., "frames": ...}``."""

    return {part.split("=", 1)[0]: part.split("=", 1)[1]
            for part in str(reply).split()[1:] if "=" in part}


def checkpoint_from_reply(reply: str, *, side: str) -> dict[str, Any]:
    """Parse one ``HASH`` reply into ``{"hash", "frames"}`` or fail closed."""

    fields = _parse_tokens(reply)
    value = str(fields.get("hash", ""))
    if not _HASH_RE.match(value):
        raise AlignError(f"{side} HASH reply is not an engine hash: {fields!r}")
    if "frames" not in fields:
        raise AlignError(f"{side} HASH reply has no frame counter: {fields!r}")
    try:
        frames = int(fields["frames"])
    except (TypeError, ValueError) as exc:
        raise AlignError(f"{side} HASH frame counter is not an int: {fields!r}") from exc
    if frames < 0:
        raise AlignError(f"{side} HASH frame counter is negative: {frames}")
    return {"hash": value, "frames": frames, "side": str(side)}


def check_checkpoint_frames(checkpoint: Mapping[str, Any], *, expected: int,
                            side: str) -> dict[str, Any]:
    """The checkpoint must be on the expected frame; otherwise the pair drifted."""

    frames = int(checkpoint["frames"])
    if frames != int(expected):
        raise AlignError(
            f"{side} checkpoint is at frame {frames}, the decision point is "
            f"{int(expected)}")
    return dict(checkpoint)


def align_pair(decision: int, boundary: str, frame: int, shadow: Mapping[str, Any],
               env: Mapping[str, Any]) -> dict[str, Any]:
    """Compare one checkpoint; ``equal`` also requires the frame counters to agree."""

    for side, value in (("shadow", shadow), ("env", env)):
        if not isinstance(value, Mapping) or "hash" not in value or "frames" not in value:
            raise AlignError(
                f"decision {decision} {boundary}: {side} checkpoint is {value!r}")
        if not _HASH_RE.match(str(value["hash"])):
            raise AlignError(
                f"decision {decision} {boundary}: {side} hash {value['hash']!r} is "
                f"not a 16-hex engine hash")
    return {
        "decision": int(decision),
        "boundary": str(boundary),
        "frame": int(frame),
        "shadow": str(shadow["hash"]),
        "env": str(env["hash"]),
        "shadow_frames": int(shadow["frames"]),
        "env_frames": int(env["frames"]),
        "equal": (str(shadow["hash"]) == str(env["hash"])
                  and int(env["frames"]) == int(frame)
                  and int(shadow["frames"]) == int(frame)),
        "source": "v410 dagger A/B (env x shadow)",
    }


def require_aligned(pairs: Iterable[Mapping[str, Any]], *, decisions: int
                    ) -> dict[str, Any]:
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
        raise AlignError(
            f"checkpoint mismatch at decision {first['decision']} "
            f"{first['boundary']} frame {first['frame']}: shadow={first['shadow']} "
            f"env={first['env']} (shadow frames {first.get('shadow_frames')}, env "
            f"frames {first.get('env_frames')})")
    if not rows:
        raise AlignError("no HASH checkpoint was taken; a shard cannot claim alignment")
    return report


def shard_key(seed: int, *, stage: int = 0, difficulty: int = 1) -> str:
    """``dagger-s<stage>d<difficulty>seed<seed>`` (same shape as the v4.0 keys)."""

    return f"{SHARD_PREFIX}-s{int(stage)}d{int(difficulty)}seed{int(seed)}"


def parse_seeds(spec: str) -> list[int]:
    """``"2000,2001"`` / ``"2000-2003"`` -> validated DAgger seeds.

    Order is preserved and duplicates are dropped (first occurrence wins).  Every
    seed goes through :func:`check_seed`, so one bad entry refuses the whole
    invocation instead of silently running a subset.
    """

    text = str(spec or "").strip()
    if not text:
        raise RefusedError("no seeds given")
    seeds: list[int] = []
    seen: set[int] = set()
    for part in text.split(","):
        piece = part.strip()
        if not piece:
            continue
        if "-" in piece:
            bounds = piece.split("-")
            if len(bounds) != 2:
                raise RefusedError(f"seed range {piece!r} is not 'lo-hi'")
            lo_text, hi_text = bounds[0].strip(), bounds[1].strip()
            if not lo_text.isdigit() or not hi_text.isdigit():
                raise RefusedError(f"seed range {piece!r} is not numeric")
            lo, hi = int(lo_text), int(hi_text)
            if hi < lo:
                raise RefusedError(f"seed range {piece!r} is reversed")
            values: Sequence[int] = range(lo, hi + 1)
        else:
            if not piece.isdigit():
                raise RefusedError(f"seed {piece!r} is not a non-negative integer")
            values = (int(piece),)
        for value in values:
            if value in seen:
                continue
            seen.add(value)
            seeds.append(check_seed(int(value)))
    if not seeds:
        raise RefusedError("no seeds given")
    return seeds


def resolve_difficulty(value: Any) -> tuple[str, int]:
    """Accept ``"normal"`` or ``1``; return ``(name, 0-based index)``."""

    if isinstance(value, bool):
        raise RefusedError(f"difficulty {value!r} is not a name or an index")
    if isinstance(value, int):
        if not 0 <= value < len(DIFFICULTIES):
            raise RefusedError(
                f"difficulty index {value} is outside [0,{len(DIFFICULTIES)})")
        return DIFFICULTIES[value], int(value)
    text = str(value or "").strip().lower()
    if text.isdigit():
        return resolve_difficulty(int(text))
    if text not in DIFFICULTIES:
        raise RefusedError(
            f"difficulty {value!r} is not one of {list(DIFFICULTIES)}")
    return text, DIFFICULTIES.index(text)


# ---------------------------------------------------------------------------
# pure logic -- checkpoint identity (no shard without a matching student)
# ---------------------------------------------------------------------------
#: Model keys the v410 ProbeNet checkpoint must pin (WP04.0 model block).
MODEL_KEYS: tuple[str, ...] = (
    "play_width", "hud_width", "hist_hidden", "readout", "trunk", "groups")
#: Checkpoint schemas a v410 B0 student may carry.
STUDENT_CHECKPOINT_SCHEMAS: frozenset[str] = frozenset({
    "v410-wp04-bc-arm-checkpoint/1",
    "v410-wp04-bc-checkpoint/1",
})
#: The B0 parameter count the pre-registration pins.
B0_PARAMETERS = 731_802


def sha256_file(path: str | Path, *, chunk: int = 1 << 20) -> str:
    """sha256 of a file's bytes (checkpoint, engine, stored planes)."""

    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


def check_obs_contract(version: Any, digest: Any) -> dict[str, Any]:
    """The live obs spec must be exactly the pinned ``obs-v3`` contract."""

    observed_version = str(version)
    observed_digest = str(digest)
    if observed_version != EXPECTED_OBS_SPEC_VERSION:
        raise RefusedError(
            f"obs spec version {observed_version!r} != the pinned "
            f"{EXPECTED_OBS_SPEC_VERSION!r}")
    if observed_digest != EXPECTED_OBS_SPEC_DIGEST:
        raise RefusedError(
            f"obs spec digest {observed_digest} != the pinned "
            f"{EXPECTED_OBS_SPEC_DIGEST}; the observation contract drifted and the "
            f"WP04 students were not trained on it")
    return {
        "spec_version": observed_version,
        "spec_digest": observed_digest,
        "shapes": {key: list(value) for key, value in OBS_SHAPES.items()},
        "dtype": OBS_DTYPE,
    }


def check_student_identity(payload: Mapping[str, Any], *,
                           built_parameters: int) -> dict[str, Any]:
    """Fail closed unless the checkpoint is the B0 probe student of this contract.

    ``payload`` is the checkpoint's own metadata (already loaded).  The
    observation contract is checked separately by :func:`check_obs_contract`,
    because a v410 checkpoint does not record one -- but a checkpoint that is not
    the 731,802-parameter B0 ``ProbeNet`` cannot be used to collect WP05.0 data at
    all, so that is a refusal rather than a warning.
    """

    problems: list[str] = []
    schema = str(payload.get("schema") or "")
    if schema not in STUDENT_CHECKPOINT_SCHEMAS:
        problems.append(f"checkpoint schema {schema!r} is not one of "
                        f"{sorted(STUDENT_CHECKPOINT_SCHEMAS)}")
    arm = str(payload.get("arm") or "").strip().upper()
    if arm != "B0":
        problems.append(f"checkpoint arm {arm!r} is not B0 (WP05.0 collects with B0)")
    model_class = str(payload.get("model_class") or "")
    if not model_class.endswith("ProbeNet"):
        problems.append(f"checkpoint model_class {model_class!r} is not the "
                        f"ProbeNet probe student")
    recorded = payload.get("parameters")
    if recorded is not None and int(recorded) != int(built_parameters):
        problems.append(f"checkpoint records {recorded} parameters, the built "
                        f"ProbeNet has {int(built_parameters)}")
    if int(built_parameters) != B0_PARAMETERS:
        problems.append(f"built student has {int(built_parameters)} parameters, the "
                        f"pre-registration pins {B0_PARAMETERS}")
    config = payload.get("model_config")
    if not isinstance(config, Mapping):
        problems.append(f"checkpoint model_config is {type(config).__name__}, not a dict")
    else:
        missing = [key for key in MODEL_KEYS if key not in config]
        if missing:
            problems.append(f"checkpoint model_config is missing {missing}")
    if problems:
        raise RefusedError(
            "student checkpoint does not match the WP05.0 collection contract:\n  - "
            + "\n  - ".join(problems))
    return {
        "schema": schema,
        "arm": arm,
        "model_class": model_class,
        "model_config": {key: int(config[key]) for key in MODEL_KEYS},  # type: ignore[index]
        "parameters": int(built_parameters),
        "train_seed": (int(payload["seed"]) if payload.get("seed") is not None else None),
        "epochs": (int(payload["epochs"])
                   if payload.get("epochs") is not None else None),
    }


# ---------------------------------------------------------------------------
# pure logic -- label rows, shard metadata, smoke assembly
# ---------------------------------------------------------------------------
def query_status_from_mask(verified_mask: Sequence[Any]) -> list[str]:
    """``verified_mask[18]`` -> ``query_status[18]`` (``verified`` / ``unknown``).

    The exact inverse of ``s1_data.parse_label_row``'s
    ``verified_mask = [item != 'unknown' for item in query_status]``, so keeping
    the query channel here cannot disagree with the v410 reader.
    """

    mask = list(verified_mask)
    if len(mask) != N_ACTIONS:
        raise DaggerError(
            f"verified_mask must have {N_ACTIONS} entries, got {len(mask)}")
    return ["verified" if bool(value) else "unknown" for value in mask]


def _check_resources(resources: Mapping[str, Any] | None) -> dict[str, float] | None:
    """Validate the referee reading at the decision point (deaths/lives/bombs/score)."""

    if resources is None:
        return None
    if not isinstance(resources, Mapping):
        raise DaggerError(f"resources must be a mapping, got {type(resources).__name__}")
    checked: dict[str, float] = {}
    for key in ("deaths", "lives", "bombs", "score"):
        if key not in resources:
            raise DaggerError(f"resources is missing {key!r}")
        value = float(resources[key])
        if not np.isfinite(value) or value < 0.0:
            raise DaggerError(f"resources[{key!r}] = {resources[key]!r} is not a "
                              f"non-negative finite number")
        checked[key] = value
    return checked


def build_label_row(
    *,
    shard: str,
    seed: int,
    mixing: Mapping[str, Any],
    teacher_label: Mapping[str, Any],
    obs_row: int,
    env_pre: Mapping[str, Any],
    shadow_pre: Mapping[str, Any],
    env_post: Mapping[str, Any] | None,
    shadow_post: Mapping[str, Any] | None,
    frames_advanced: int,
    stage: int,
    difficulty: int,
    resources: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build one ``labels.jsonl`` row from a mixing block and a teacher label.

    ``teacher_label`` is the *serialised* v4.0 ``TeacherLabel`` (``as_dict()``), so
    the row carries the raw teacher channel: ``raw_geo_score`` (the stored,
    discounted 18-vector), ``verified_mask``, the full ``verified`` plan detail and
    the chosen plan.  ``resources`` is the referee reading at the decision point
    (deaths / lives / bombs / score); the README's WP05 §5 asks for "resources and
    events" next to the proposals, so both are recorded per decision.
    """

    scores = [float(value) for value in teacher_label["scores"]]
    if len(scores) != N_ACTIONS:
        raise DaggerError(f"teacher scores must have {N_ACTIONS} entries, got {len(scores)}")
    if not np.all(np.isfinite(np.asarray(scores, dtype=np.float64))):
        raise DaggerError("teacher scores contain non-finite values")
    mask = [bool(value) for value in teacher_label["verified_mask"]]
    if len(mask) != N_ACTIONS:
        raise DaggerError(f"teacher verified_mask must have {N_ACTIONS} entries")
    verified = list(teacher_label.get("verified") or [])
    for entry in verified:
        action = int(entry.get("first_action", -1))
        check_action(action, name="verified.first_action")
        if not mask[action]:
            raise DaggerError(
                f"verified plan for action {action} is not marked in verified_mask")
    chosen_plan = teacher_label.get("chosen_plan")
    chosen = None
    if isinstance(chosen_plan, Mapping):
        chosen = check_action(chosen_plan.get("first_action"), name="chosen_plan.first_action")
    bomb = check_bomb(teacher_label.get("bomb", 0))
    row: dict[str, Any] = {
        "schema": SCHEMA_LABEL,
        "shard": str(shard),
        "seed": int(seed),
        "decision": int(mixing["decision"]),
        "frame": int(mixing["frame"]),
        "obs_row": int(obs_row),
        "stage": int(stage),
        "difficulty": int(difficulty),
        # -- beta-mixing: student / teacher / executed ----------------------
        "beta": float(mixing["beta"]),
        "draw": float(mixing["draw"]),
        "injected": bool(mixing["injected"]),
        "teacher_available": bool(mixing["teacher_available"]),
        "student_cand": int(mixing["student_cand"]),
        "teacher_cand": mixing["teacher_cand"],
        "teacher_slots": [int(value) for value in mixing["teacher_slots"]],
        "executed_cand": int(mixing["executed_cand"]),
        "executed_bomb": int(mixing["executed_bomb"]),
        "agreement": bool(mixing["agreement"]),
        "mixing_source": str(mixing["source"]),
        "decisions_aligned_at_decision_point": True,
        # -- the raw teacher channel (never dropped) -----------------------
        "raw_geo_score": scores,
        "verified_mask": mask,
        "verified": verified,
        "verified_count": len(verified),
        "verified_mask_count": int(sum(1 for value in mask if value)),
        "query_status": query_status_from_mask(mask),
        "query_status_source": ("written directly from verified_mask "
                                "(verified|unknown)"),
        "survival_status": None,
        "survival_status_source": (
            "deferred to the v410 relabel stage: a DAgger shard has no D1 "
            "model_match channel, so the calibrated per-plan survival status is "
            "computed later and is never fabricated here"),
        "chosen_plan": dict(chosen_plan) if isinstance(chosen_plan, Mapping) else None,
        "chosen": chosen,
        "chosen_verified": bool(chosen is not None and mask[chosen]),
        "margin": float(teacher_label.get("margin", 0.0)),
        "bomb": bomb,
        "bomb_death_available": bool(teacher_label.get("bomb_death_available", False)),
        "frame_event_flags": teacher_label.get("frame_event_flags"),
        "teacher_events": list(teacher_label.get("events") or []),
        "shoot_release": bool(teacher_label.get("shoot_release", False)),
        "resources": _check_resources(resources),
        # -- alignment / provenance -----------------------------------------
        "hash_pre": str(shadow_pre["hash"]),
        "env_hash_pre": str(env_pre["hash"]),
        "hash_post": None if shadow_post is None else str(shadow_post["hash"]),
        "env_hash_post": None if env_post is None else str(env_post["hash"]),
        "frames_advanced": int(frames_advanced),
        "hashes_equal_pre": str(shadow_pre["hash"]) == str(env_pre["hash"]),
        "hashes_equal_post": (None if (shadow_post is None or env_post is None)
                              else str(shadow_post["hash"]) == str(env_post["hash"])),
    }
    return validate_label_row(row)


def validate_label_row(row: Mapping[str, Any]) -> dict[str, Any]:
    """Re-check the invariants of one label row (the shard contract).

    The invariants proved here are exactly the ones the shard is audited on: the
    executed action is the injected teacher action or the student action, an
    injection implies a teacher plan and ``draw < beta``, and the teacher channel
    is complete.
    """

    required = (
        "schema", "shard", "seed", "decision", "frame", "obs_row",
        "beta", "draw", "injected", "teacher_available", "student_cand",
        "teacher_cand", "executed_cand", "executed_bomb", "agreement",
        "raw_geo_score", "verified_mask", "verified", "query_status",
        "hash_pre", "env_hash_pre",
    )
    missing = [key for key in required if key not in row]
    if missing:
        raise DaggerError(f"label row is missing fields: {missing}")
    if row["schema"] != SCHEMA_LABEL:
        raise DaggerError(f"label schema {row['schema']!r} != {SCHEMA_LABEL!r}")
    beta = check_beta(row["beta"])
    draw = check_draw(row["draw"])
    student = check_action(row["student_cand"], name="student_cand")
    teacher = check_action(row["teacher_cand"], name="teacher_cand", allow_none=True)
    executed = check_action(row["executed_cand"], name="executed_cand")
    bomb = check_bomb(row["executed_bomb"])
    injected = bool(row["injected"])
    available = bool(row["teacher_available"])
    if available != (teacher is not None):
        raise DaggerError(
            f"decision {row['decision']}: teacher_available={available} disagrees with "
            f"teacher_cand={teacher}")
    if injected:
        if teacher is None:
            raise DaggerError(f"decision {row['decision']}: injected without a teacher")
        if not draw < beta:
            raise DaggerError(
                f"decision {row['decision']}: injected with draw {draw} >= beta {beta}")
        if executed != teacher:
            raise DaggerError(
                f"decision {row['decision']}: executed {executed} is not the injected "
                f"teacher action {teacher}")
        if bomb not in (0, 1):
            raise DaggerError(f"decision {row['decision']}: bad bomb {bomb}")
    else:
        if teacher is not None and draw < beta:
            raise DaggerError(
                f"decision {row['decision']}: draw {draw} < beta {beta} but the "
                f"decision was not injected")
        if executed != student:
            raise DaggerError(
                f"decision {row['decision']}: executed {executed} is not the student "
                f"action {student}")
        if bomb != 0:
            raise DaggerError(
                f"decision {row['decision']}: the student has no bomb head, so a "
                f"student action must be (cand, bomb=0), got bomb {bomb}")
    if bool(row["agreement"]) != (teacher is not None and teacher == student):
        raise DaggerError(f"decision {row['decision']}: agreement flag is inconsistent")
    scores = list(row["raw_geo_score"])
    mask = list(row["verified_mask"])
    if len(scores) != N_ACTIONS or len(mask) != N_ACTIONS:
        raise DaggerError(
            f"decision {row['decision']}: teacher channel must be {N_ACTIONS}-long")
    query = list(row["query_status"])
    if query != query_status_from_mask(mask):
        raise DaggerError(
            f"decision {row['decision']}: query_status disagrees with verified_mask")
    chosen = row.get("chosen")
    if chosen is not None:
        check_action(chosen, name="chosen")
        if row.get("chosen_verified") != bool(mask[int(chosen)]):
            raise DaggerError(
                f"decision {row['decision']}: chosen_verified disagrees with the mask")
    for key in ("hash_pre", "env_hash_pre"):
        if not _HASH_RE.match(str(row[key])):
            raise DaggerError(
                f"decision {row['decision']}: {key} {row[key]!r} is not a 16-hex hash")
    for key in ("hash_post", "env_hash_post"):
        if row.get(key) is not None and not _HASH_RE.match(str(row[key])):
            raise DaggerError(
                f"decision {row['decision']}: {key} {row[key]!r} is not a 16-hex hash")
    if not 0 <= int(row["obs_row"]):
        raise DaggerError(f"decision {row['decision']}: obs_row must be >= 0")
    if row.get("resources") is not None:
        _check_resources(row["resources"])
    return dict(row)


def summarise_shard(rows: Sequence[Mapping[str, Any]], *, seed: int, beta: float,
                    alignment: Mapping[str, Any],
                    checkpoint: Mapping[str, Any]) -> dict[str, Any]:
    """The injection / disagreement accounting of one finished shard."""

    if not rows:
        raise DaggerError("a shard with no label row cannot be summarised")
    decisions = len(rows)
    injections = sum(1 for row in rows if row["injected"])
    available = sum(1 for row in rows if row["teacher_available"])
    agree = sum(1 for row in rows if row["agreement"])
    disagree = sum(1 for row in rows
                   if row["teacher_available"] and not row["agreement"])
    draws = [float(row["draw"]) for row in rows]
    beta_values = sorted({float(row["beta"]) for row in rows})
    if len(beta_values) != 1:
        raise DaggerError(f"rows carry more than one beta: {beta_values}")
    if abs(beta_values[0] - check_beta(beta)) > 1e-12:
        raise DaggerError(f"rows carry beta {beta_values[0]}, the run used {beta}")
    if sum(1 for row in rows if row["executed_cand"] == row["teacher_cand"]
           and row["teacher_available"]) < injections:
        raise DaggerError("more injections than teacher-executed decisions")
    return {
        "decisions": decisions,
        "beta": float(beta),
        "injections": injections,
        "injection_rate": round(injections / decisions, 6),
        "teacher_available": available,
        "teacher_available_rate": round(available / decisions, 6),
        "injection_rate_over_available": (round(injections / available, 6)
                                          if available else None),
        "agreement": agree,
        "agreement_rate": round(agree / decisions, 6),
        "disagreement": disagree,
        "disagreement_rate": round(disagree / decisions, 6),
        "disagreement_rate_over_available": (round(disagree / available, 6)
                                             if available else None),
        "mean_draw": round(float(np.mean(draws)), 6),
        "min_draw": round(float(np.min(draws)), 6),
        "max_draw": round(float(np.max(draws)), 6),
        "distinct_student_actions": len({int(row["student_cand"]) for row in rows}),
        "distinct_teacher_actions": len({int(row["teacher_cand"]) for row in rows
                                         if row["teacher_available"]}),
        "distinct_executed_actions": len({int(row["executed_cand"]) for row in rows}),
        "checkpoint": str(checkpoint.get("path", "")),
        "checkpoint_sha256": str(checkpoint.get("sha256", "")),
        "alignment": {
            "method": alignment.get("method", "hash-checkpoint"),
            "boundaries": int(alignment.get("boundaries", 0)),
            "checkpoints_equal": int(alignment.get("checkpoints_equal", 0)),
            "checkpoints_mismatched": int(alignment.get("checkpoints_mismatched", 0)),
            "all_equal": bool(alignment.get("all_equal", False)),
        },
        "seed": int(seed),
    }


def not_claimed() -> list[str]:
    """What a two-episode beta-mixing smoke does **not** establish."""

    return [
        "G410-2 (the v4.1.0 acceptance gate) -- not measured, not attempted",
        "any training run (no learner is updated by this tool)",
        "the 50k-decision first DAgger round (this smoke collects <=600)",
        "a clear rate, a death rate or an arm comparison (2 episodes, smoke seeds)",
        "student quality: B0 is the WP04.2 baseline, not a candidate",
        "the calibrated survival_status channel (deferred to the v410 relabel stage)",
        "confirm-split behaviour: seeds 60000-60199 are never read",
    ]


# ---------------------------------------------------------------------------
# heavy reuse -- v410 checkpoint loader / policy (read-only, lazily imported)
# ---------------------------------------------------------------------------
_V410_EVAL: ModuleType | None = None


def _v410_eval() -> ModuleType:
    """Import ``tools/rl/v410_student_eval.py`` **without modifying it**.

    Only the checkpoint loader (:func:`load_v410_checkpoint`) and the deployment
    policy (:class:`ProbePolicy`) are reused, so the student side of the mixer is
    byte-for-byte the same loader the WP04.3 development ruler uses.  The module
    is imported lazily because it pulls in ``torch``.
    """

    global _V410_EVAL
    if _V410_EVAL is not None:
        return _V410_EVAL
    path = REPO_ROOT / "tools" / "rl" / "v410_student_eval.py"
    if not path.is_file():  # pragma: no cover - the repo always has it
        raise DaggerError(f"missing read-only reference loader: {path}")
    spec = importlib.util.spec_from_file_location("v410_dagger_reuse_student_eval", path)
    if spec is None or spec.loader is None:  # pragma: no cover - defensive
        raise DaggerError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    _V410_EVAL = module
    return module


def load_student(checkpoint: str | Path, *, device: str = "cpu"
                 ) -> tuple[dict[str, Any], Any]:
    """Load the v410 B0 student and return ``(identity, policy)``.

    Fail-closed on every field the pre-registration pins: the loader refuses a
    non-B0 / non-probe / non-ParamNet-matching checkpoint itself, and
    :func:`check_student_identity` re-checks the observation contract before an
    engine is even started.
    """

    import torch  # noqa: PLC0415 - lazy on purpose (tests import this module)

    from touhou_rl.v400.student import obs_spec_v3  # noqa: PLC0415

    if str(device) == "cpu":
        torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
    obs = check_obs_contract(obs_spec_v3.OBS_SPEC_VERSION,
                             obs_spec_v3.obs_spec_v3_digest())
    module = _v410_eval()
    info, model = module.load_v410_checkpoint(str(checkpoint), device=str(device))
    payload = module._checkpoint_payload(Path(checkpoint))
    identity = check_student_identity(payload, built_parameters=int(info.parameters))
    identity.update({
        "path": str(info.path),
        "sha256": str(info.sha256),
        "family": str(info.family),
        "obs_spec_version": obs["spec_version"],
        "obs_spec_digest": obs["spec_digest"],
    })
    policy = module.ProbePolicy(model, device=str(device))
    return identity, policy


def student_action(policy: Any, planes: Mapping[str, np.ndarray]) -> int:
    """One deterministic student decision from the three obs-v3 planes.

    ``planes`` must already carry the normalised model input
    (``normalize_play`` / ``normalize_hud`` / ``normalize_action_history``), which
    is what :func:`observation_planes` produces.  The returned action is
    range-checked before it can reach the mixer.
    """

    cand = int(policy.act(planes["play"], planes["hud"], planes["act_hist"]))
    checked = check_action(cand, name="student_cand")
    assert checked is not None  # allow_none is False, so this is an int
    return checked


def observation_planes(play_u8: np.ndarray, hud_u8: np.ndarray,
                       hist_u8: np.ndarray) -> dict[str, np.ndarray]:
    """uint8 obs-v3 arrays -> the model input of one decision (no privileged data)."""

    from touhou_rl.v400.student import obs_spec_v3  # noqa: PLC0415

    play = np.asarray(play_u8)
    hud = np.asarray(hud_u8)
    hist = np.asarray(hist_u8)
    if play.shape != (4, 112, 96):
        raise DaggerError(f"play stack must be (4,112,96), got {play.shape}")
    if hud.shape not in ((56, 160), (1, 56, 160)):
        raise DaggerError(f"hud plane must be (56,160), got {hud.shape}")
    if hist.shape != (8, 18):
        raise DaggerError(f"act_hist must be (8,18), got {hist.shape}")
    return {
        "play": obs_spec_v3.normalize_play(play),
        "hud": obs_spec_v3.normalize_hud(hud),
        # ``normalize_action_history`` returns the flattened (144,) vector; the
        # ProbeNet forward and the WP04.3 ruler both feed the (8,18) grid.
        "act_hist": obs_spec_v3.normalize_action_history(hist).reshape(
            obs_spec_v3.ACTION_HISTORY_SHAPE),
    }


# ---------------------------------------------------------------------------
# shard writer (staging -> atomic rename; never overwrites)
# ---------------------------------------------------------------------------
class ShardWriter:
    """Assemble one shard in a staging directory and rename it into place.

    ``add`` validates and buffers one decision; ``finalize`` writes the three
    obs-v3 ``.npy`` planes, ``labels.jsonl`` and ``shard.json`` (with
    ``complete: true``) and only then renames ``<root>/.<key>.partial`` to
    ``<root>/shards/<key>``.  A failure calls :meth:`abort`, which removes the
    staging directory, so a failed episode leaves **no** shard behind.
    """

    def __init__(self, root: str | Path, *, key: str, meta: Mapping[str, Any]) -> None:
        self.root = Path(root)
        self.key = str(key)
        self.shards_dir = self.root / "shards"
        self.staging = self.root / f".{self.key}.partial"
        self.final = self.shards_dir / self.key
        if self.final.exists():
            raise DaggerError(
                f"shard {self.final} already exists; refusing to overwrite an "
                f"existing shard")
        if self.staging.exists():
            shutil.rmtree(self.staging)
        (self.staging / "obs").mkdir(parents=True, exist_ok=True)
        self.meta = dict(meta)
        self.rows: list[dict[str, Any]] = []
        self.play: list[np.ndarray] = []
        self.hud: list[np.ndarray] = []
        self.act_hist: list[np.ndarray] = []
        self.complete = False

    # -- accumulation -------------------------------------------------------
    def add(self, *, row: Mapping[str, Any], play_u8: np.ndarray, hud_u8: np.ndarray,
            hist_u8: np.ndarray) -> dict[str, Any]:
        checked = validate_label_row(row)
        if int(checked["obs_row"]) != len(self.rows):
            raise DaggerError(
                f"row {checked['decision']} has obs_row {checked['obs_row']}, the "
                f"writer holds {len(self.rows)} row(s)")
        if int(checked["decision"]) != len(self.rows):
            raise DaggerError(
                f"decision {checked['decision']} is out of order (expected "
                f"{len(self.rows)})")
        play = np.asarray(play_u8, dtype=np.uint8)
        hud = np.asarray(hud_u8, dtype=np.uint8).reshape(1, 56, 160)
        hist = np.asarray(hist_u8, dtype=np.uint8)
        if play.shape != (4, 112, 96):
            raise DaggerError(f"play row must be (4,112,96), got {play.shape}")
        if hist.shape != (8, 18):
            raise DaggerError(f"act_hist row must be (8,18), got {hist.shape}")
        self.rows.append(checked)
        self.play.append(play)
        self.hud.append(hud)
        self.act_hist.append(hist)
        return checked

    def __len__(self) -> int:
        return len(self.rows)

    # -- writing ------------------------------------------------------------
    def _write_planes(self) -> dict[str, Any]:
        arrays = {
            "play96x112": np.stack(self.play, axis=0),
            "hud": np.stack(self.hud, axis=0),
            "act_hist": np.stack(self.act_hist, axis=0),
        }
        files: dict[str, Any] = {}
        for plane in OBS_PLANES:
            path = self.staging / "obs" / f"{plane}.npy"
            np.save(path, arrays[plane])
            files[plane] = {
                "path": f"obs/{plane}.npy",
                "shape": [int(value) for value in arrays[plane].shape],
                "dtype": str(arrays[plane].dtype),
                "bytes": int(arrays[plane].nbytes),
                "sha256": sha256_file(path),
            }
        return {
            "spec_version": "obs-v3",
            "planes": list(OBS_PLANES),
            "dtype": OBS_DTYPE,
            "shapes": {key: list(value) for key, value in OBS_SHAPES.items()},
            "files": files,
            "rows": int(len(self.rows)),
        }

    def finalize(self, *, shard_meta: Mapping[str, Any]) -> dict[str, Any]:
        """Write every artifact and move the shard into place (fail closed)."""

        if not self.rows:
            raise DaggerError(f"{self.key}: no decision was recorded; no shard")
        obs = self._write_planes()
        labels_path = self.staging / "labels.jsonl"
        with labels_path.open("w", encoding="utf-8") as handle:
            for row in self.rows:
                handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
        payload = dict(self.meta)
        payload.update(shard_meta)
        payload.update({
            "schema": SCHEMA_SHARD,
            "shard": self.key,
            "complete": True,
            "decisions": int(len(self.rows)),
            "rows": int(len(self.rows)),
            "obs": obs,
            "labels": {
                "file": "labels.jsonl",
                "rows": int(len(self.rows)),
                "schema": SCHEMA_LABEL,
                "bytes": int(labels_path.stat().st_size),
                "sha256": sha256_file(labels_path),
                "raw_teacher_rows_kept": True,
                "raw_teacher_fields": [
                    "raw_geo_score", "verified_mask", "verified", "chosen_plan",
                    "margin", "bomb_death_available", "frame_event_flags",
                ],
                "query_status": "written directly from verified_mask",
                "survival_status": "deferred to the v410 relabel stage",
            },
        })
        (self.staging / "shard.json").write_text(
            json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
            encoding="utf-8")
        self.shards_dir.mkdir(parents=True, exist_ok=True)
        if self.final.exists():  # pragma: no cover - checked in __init__
            raise DaggerError(f"shard {self.final} appeared during the episode")
        self.staging.rename(self.final)
        self.complete = True
        return {
            "shard": self.key,
            "path": str(self.final),
            "shard_json": str(self.final / "shard.json"),
            "labels": str(self.final / "labels.jsonl"),
            "shard_json_sha256": sha256_file(self.final / "shard.json"),
            "labels_sha256": payload["labels"]["sha256"],
            "obs_sha256": {plane: obs["files"][plane]["sha256"] for plane in OBS_PLANES},
            "decisions": int(len(self.rows)),
            "frames": int(payload.get("frames", 0)),
        }

    def abort(self) -> None:
        """Remove the staging directory (a failed episode writes no shard)."""

        if self.staging.exists():
            shutil.rmtree(self.staging, ignore_errors=True)
        self.complete = False


# ---------------------------------------------------------------------------
# engine plumbing (imported lazily; never needed by the unit tests)
# ---------------------------------------------------------------------------
def prepare_data_dir(template: str | Path, target: str | Path) -> dict[str, Any]:
    """A fresh private engine data dir: archives symlinked, state files copied.

    Same rule as ``tools/rl/v400_d0_dual.py``: two simultaneous engines must not
    share a writable ``score.dat`` / ``th08.cfg``.  An existing directory is
    reused, never rewritten.
    """

    source = Path(template)
    destination = Path(target)
    if not source.is_dir():
        raise DaggerError(f"data template {source} is not a directory")
    if destination.exists():
        return {"data_dir": str(destination), "reused": True}
    destination.mkdir(parents=True)
    for name in LINKED_FILES:
        item = source / name
        if not item.exists():
            raise DaggerError(f"data template lacks {item}")
        (destination / name).symlink_to(item)
    copied = []
    for name in COPIED_FILES:
        item = source / name
        if item.exists():
            shutil.copy2(item, destination / name)
            copied.append(name)
    return {"data_dir": str(destination), "reused": False,
            "linked": list(LINKED_FILES), "copied": copied}


def _maybe_reexec_under_xvfb(args: argparse.Namespace) -> None:
    """The env role needs a private Xvfb (WSLg's ``DISPLAY=:0`` hangs before HELLO).

    Skipped when ``--xvfb off``, when this process already re-executed
    (``V410_DAGGER_XVFB=1``), or when ``DISPLAY`` is already a non-default server
    (``xvfb-run`` sets ``:99``-style displays; WSLg sets ``:0``).
    """

    if getattr(args, "xvfb", "auto") == "off":
        return
    if os.environ.get("V410_DAGGER_XVFB") == "1":
        return
    display = os.environ.get("DISPLAY", "")
    if display and display != ":0":
        return
    anchor = sys.argv[0] if sys.argv and sys.argv[0] else __file__
    argv = ["xvfb-run", "-a", sys.executable, str(Path(anchor).resolve()), *sys.argv[1:]]
    env = dict(os.environ, V410_DAGGER_XVFB="1")
    os.execvpe("xvfb-run", argv, env)


def write_json(path: str | Path, payload: Any) -> Path:
    """Write JSON atomically (``<path>.tmp`` then replace)."""

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
                   encoding="utf-8")
    tmp.replace(target)
    return target


def _teacher_side(binary: str, data_dir: str, *, mode: str, timeout: float):
    """The shadow engine plus the v4.0 teacher's per-decision decision function."""

    from touhou_rl.v400.teacher import get_config
    from touhou_rl.v400.teacher.decide import decide
    from touhou_rl.v400.teacher.engine import TeacherEngine
    from touhou_rl.v400.teacher.verify import Consistency

    config = get_config(mode)

    class TeacherSide:
        def __init__(self) -> None:
            self.config = config
            self.engine = TeacherEngine(binary, data_dir, timeout=timeout)
            self.consistency = Consistency()
            self.capabilities: dict[str, Any] = {}

        def start(self, *, stage: int, difficulty: int, team: int, seed: int
                 ) -> dict[str, Any]:
            self.engine.start()
            self.engine.hello()
            info = self.engine.reset(stage=stage, difficulty=difficulty, team=team,
                                     seed=seed)
            if str(info.get("ready")) != "1":
                raise DaggerError(f"shadow RESET did not become ready: {info!r}")
            capabilities = self.engine.probe_capabilities()
            capabilities["child_hazards"] = self.engine.probe_child_hazards()
            if not capabilities["child_hazards"].get("available"):
                raise DaggerError(
                    "the engine cannot serve CHILD <h> HAZARDS, so the teacher "
                    f"cannot label on the shadow process: "
                    f"{capabilities['child_hazards']!r}")
            self.capabilities = capabilities
            return capabilities

        def checkpoint(self) -> dict[str, Any]:
            return checkpoint_from_reply(self.engine.ask("HASH"), side="shadow")

        def decide(self, **kwargs: Any):
            return decide(self.engine, self.config, consistency=self.consistency,
                          record_source="child", **kwargs)

        def close(self) -> None:
            try:
                self.engine.close()
            except Exception:  # noqa: BLE001 - closing must never mask the real error
                pass

    return TeacherSide()


def _env_client(engine: str, data_dir: str, *, shm_name: str, timeout: float):
    """The ``env`` role client the WP04.3 ruler uses (read-only reuse)."""

    module = _v410_eval()
    return module.EnvHarnessClient(engine, data_dir, shm_name=shm_name,
                                   timeout=timeout)


def _readings(state: Mapping[str, Any]) -> dict[str, float]:
    return {
        "deaths": float(state["deaths"]),
        "lives": float(state["lives_remaining"]),
        "bombs": float(state["bombs_remaining"]),
        "score": int(state["score"]),
    }


def run_episode(args: argparse.Namespace, *, seed: int, key: str, policy: Any,
                checkpoint: Mapping[str, Any], engine: Mapping[str, Any],
                difficulty: str, difficulty_index: int) -> dict[str, Any]:
    """One beta-mixed lockstep episode; returns an episode record (never a shard).

    The loop mirrors ``tools/rl/v410_student_eval.py``'s frame accounting
    (one decision every ``DECISION_FRAMES`` frames, ``STATE`` after every stepped
    frame, ``stop_on_death``, stage advance ends the episode) and adds the v4.0
    DAgger contract (a shadow teacher at the same decision point, HASH checkpoints
    before and after every decision, a seeded beta-injection draw).
    """

    from touhou_rl.v400.gym import actions as gym_actions  # noqa: PLC0415
    from touhou_rl.v400.gym.shm import FLAG_PIXELS_VALID, SharedBlock  # noqa: PLC0415
    from touhou_rl.v400.labels.state import state_from_reply  # noqa: PLC0415
    from touhou_rl.v400.student import obs_spec_v3  # noqa: PLC0415
    from touhou_rl.v400.student.obs_spec_v2 import ActionHistoryBuffer  # noqa: PLC0415
    from touhou_rl.v400.teacher.shoot import release_due  # noqa: PLC0415

    started = time.monotonic()
    binary = str(engine["binary"])
    data_template = str(args.data_dir)
    stage = int(args.stage)
    difficulty_index = int(difficulty_index)
    max_frames = int(args.max_frames)
    decision_cap = int(args.decisions)
    beta = check_beta(args.beta)
    rng_seed = episode_rng_seed(int(args.rng_seed), int(seed))
    rng = InjectionRng(rng_seed)
    frames_per_decision = int(obs_spec_v3.DECISION_FRAMES)

    work_dir = Path(args.work_dir) / key
    work_dir.mkdir(parents=True, exist_ok=True)
    env_data = prepare_data_dir(data_template, Path(args.data_root) / f"env-{seed}")
    shadow_data = prepare_data_dir(data_template, Path(args.data_root) / f"shadow-{seed}")
    shm_name = f"v410dagger-{os.getpid()}-{seed}"

    teacher = _teacher_side(binary, shadow_data["data_dir"], mode=str(args.mode),
                            timeout=float(args.timeout))
    if int(teacher.config.decision_frames) != frames_per_decision:
        raise DaggerError(
            f"teacher mode {args.mode!r} commits {teacher.config.decision_frames} "
            f"frames per slot, but obs-v3's decision period is "
            f"{frames_per_decision}; the two contracts would disagree")

    client = None
    block = None
    writer = None
    rows: list[Mapping[str, Any]] = []
    pairs: list[dict[str, Any]] = []
    frames = 0
    renders = 0
    warmup_frames = 0
    decisions = 0
    stage_start = 0
    stage_ended = False
    trim_info: dict[str, Any] | None = None
    stop_reason = "decisions"
    error: str | None = None
    exit_code: int | None = None
    committed: list[int] = []
    teacher_info: dict[str, Any] = {}
    try:
        client = _env_client(binary, env_data["data_dir"], shm_name=shm_name,
                             timeout=float(args.timeout))
        client.start()
        hello = client.hello()
        if str(hello.get("role")) != "env":
            raise DaggerError(f"HELLO did not confirm the env role: {hello!r}")
        client.attach_shm()
        client.readback(True)
        block = SharedBlock(client.shm_name or shm_name)
        reply = client.reset(stage=stage, difficulty=difficulty_index, team=int(args.team),
                             seed=int(seed))
        if reply.get("ready") != "1":
            raise DaggerError(f"env RESET did not reach a playable state: {reply}")
        state = state_from_reply(client.request("STATE"))
        stage_start = int(state["stage"])
        previous = _readings(state)
        if not (block.header()["flags"] & FLAG_PIXELS_VALID):
            warm = client.step(gym_actions.cand_to_mask(0, 0), 1)
            warmup_frames = int(warm.get("advanced", 0))
            frames += warmup_frames
            state = state_from_reply(client.request("STATE"))
            previous = _readings(state)
            stage_start = int(state["stage"])
        teacher.start(stage=stage, difficulty=difficulty_index, team=int(args.team),
                      seed=int(seed))
        teacher_info = {
            "mode": str(args.mode),
            "replan_decisions": int(teacher.config.replan_decisions),
            "decision_frames": int(teacher.config.decision_frames),
            "horizon": int(teacher.config.horizon),
            "beam": int(teacher.config.beam),
            "verify_k": int(teacher.config.verify_k),
            "unverified_discount": float(
                getattr(teacher.config.weights, "unverified_discount", 0.0)),
            "executed_slots_per_decision": 1,
            "note": ("the v410 decision period is 2 frames = one teacher slot; the "
                     "teacher's 2-slot plan is used for labelling, only its first "
                     "slot is ever executed"),
            "child_hazards": teacher.capabilities.get("child_hazards", {}),
        }
        teacher_frame = int(teacher.engine.frame())
        if teacher_frame != 0:
            raise DaggerError(f"shadow RESET left the frame counter at {teacher_frame}")

        buffer = obs_spec_v3.ObservationBufferV3()
        history = ActionHistoryBuffer()
        play, hud = obs_spec_v3.encode_planes_v3(block.pixels())
        buffer.push(play, hud)
        renders = 1

        writer = ShardWriter(args.shard_root, key=key, meta={"shard": key})
        zero_advances = 0
        while decisions < decision_cap and frames < max_frames:
            decision_frame = int(frames)
            play_u8 = buffer.stack()
            hud_u8 = buffer.hud()
            hist_u8 = history.rows()
            student_cand = student_action(policy, observation_planes(
                play_u8, hud_u8, hist_u8))

            # --- HASH checkpoint before anything moves (fail closed) --------
            env_pre = checkpoint_from_reply(client.request("HASH"), side="env")
            shadow_pre = teacher.checkpoint()
            check_checkpoint_frames(env_pre, expected=decision_frame, side="env")
            check_checkpoint_frames(shadow_pre, expected=decision_frame, side="shadow")
            pairs.append(align_pair(decisions, "pre", decision_frame, shadow_pre, env_pre))
            if not pairs[-1]["equal"]:
                raise AlignError(
                    f"decision {decisions} pre: shadow={shadow_pre['hash']} "
                    f"env={env_pre['hash']} -- the pair diverged before the decision")

            # --- the DAgger query: teacher labels *this* state --------------
            release = release_due(decisions, teacher.config.shoot_pulse_period)
            try:
                decision = teacher.decide(
                    committed=list(committed), frame=decision_frame, stage=stage,
                    difficulty=difficulty_index, shoot_release=release)
            except Exception as exc:  # noqa: BLE001 - a state the teacher cannot label
                unlabelable = f"{type(exc).__name__}: {exc}"
                stop_reason = "teacher_unavailable"
                if not args.keep_labelled_segment:
                    raise DaggerError(
                        f"decision {decisions}: the shadow teacher could not label "
                        f"this state ({unlabelable}); fail-closed, no shard "
                        f"(pass --keep-labelled-segment to keep the labelled rows) "
                    ) from exc
                print(f"[daggger] {key}: decision {decisions} unlabelable "
                      f"({unlabelable}); ending the segment with {decisions} rows",
                      flush=True)
                break
            label = decision.label
            teacher_slots = ([int(value) for value in decision.chosen.slots]
                             if decision.chosen is not None else [])
            teacher_cand = teacher_slots[0] if teacher_slots else None
            draw = rng.draw()
            mixing = mix_decision(
                decision=decisions, frame=decision_frame, draw=draw, beta=beta,
                student_cand=student_cand, teacher_cand=teacher_cand,
                teacher_slots=teacher_slots, teacher_bomb=int(round(float(label.bomb))))
            executed_cand = int(mixing["executed_cand"])
            executed_bomb = int(mixing["executed_bomb"])
            committed = [executed_cand]

            # --- commit the identical action on both engines ----------------
            mask = gym_actions.cand_to_mask(executed_cand, executed_bomb)
            advanced_total = 0
            ended: str | None = None
            budget = min(frames_per_decision, max_frames - frames)
            for _unit in range(int(budget)):
                step_reply = client.step(mask, 1)
                advanced = int(step_reply.get("advanced", 0))
                if advanced <= 0:
                    zero_advances += 1
                    if zero_advances >= 3 and step_reply.get("exit") != "1":
                        raise DaggerError(
                            f"decision {decisions}: STEP advanced no frame: {step_reply}")
                    break
                zero_advances = 0
                advanced_total += advanced
                frames += advanced
                if step_reply.get("exit") == "1":
                    ended = "game_over" if step_reply.get("game_over") == "1" else "engine_exit"
                    break
                state = state_from_reply(client.request("STATE"))
                current = _readings(state)
                if int(state["stage"]) > stage_start:
                    ended = "stage_clear"
                    break
                if current["deaths"] > previous["deaths"]:
                    if current["lives"] <= 0:
                        ended = "game_over"
                        break
                    if args.stop_on_death:
                        ended = "death_stop"
                        break
                previous = current
                play, hud = obs_spec_v3.encode_planes_v3(block.pixels())
                buffer.push(play, hud)
                renders += 1
            # The shadow advanced exactly the frames the env actually stepped, so a
            # death inside the block cannot desynchronise the pair.
            shadow_steps = teacher.engine.ask_many([f"STEP {mask} {advanced_total}"]) \
                if advanced_total else []
            shadow_advanced = sum(int(_parse_tokens(reply).get("advanced", 0))
                                  for reply in shadow_steps)
            if shadow_advanced != advanced_total:
                raise DaggerError(
                    f"decision {decisions}: shadow advanced {shadow_advanced} of "
                    f"{advanced_total} frames")
            env_post = checkpoint_from_reply(client.request("HASH"), side="env")
            shadow_post = teacher.checkpoint()
            post = align_pair(decisions, "post", decision_frame + advanced_total,
                              shadow_post, env_post)
            pairs.append(post)

            row = build_label_row(
                shard=key, seed=int(seed), mixing=mixing,
                teacher_label=dict(label.as_dict()), obs_row=decisions,
                env_pre=env_pre, shadow_pre=shadow_pre, env_post=env_post,
                shadow_post=shadow_post, frames_advanced=advanced_total,
                stage=stage, difficulty=difficulty_index, resources=previous)
            writer.add(row=row, play_u8=play_u8, hud_u8=hud_u8, hist_u8=hist_u8)
            rows.append(row)
            # The history at decision t must hold a[0..t-1]; push only after the
            # action has been applied, so the current decision can never leak in.
            history.push(executed_cand)
            decisions += 1
            if not post["equal"]:
                # Only the stage-clear commit may disagree (the v4.0 documented
                # exclusion): prove it from the pairs and drop that one decision.
                if (args.trim_transition and ended == "stage_clear" and decisions >= 2):
                    trim_info = _transition_info(pairs, decisions)
                    if trim_info is not None:
                        trim_info["trimmed_decisions"] = 1
                        rows.pop()
                        decisions -= 1
                        writer.rows.pop()
                        writer.play.pop()
                        writer.hud.pop()
                        writer.act_hist.pop()
                        # The trimmed decision's *post* boundary is the one that
                        # disagreed (the stage advance); it is reported in
                        # ``trim_info`` and must not poison ``require_aligned``.
                        pairs.pop()
                        stage_ended = True
                        stop_reason = "stage_clear"
                        break
                raise AlignError(
                    f"decision {decisions - 1} post: shadow={shadow_post['hash']} "
                    f"env={env_post['hash']} at frame "
                    f"{decision_frame + advanced_total} -- the pair is not the same "
                    f"trajectory")
            if ended is not None:
                stop_reason = ended
                stage_ended = ended == "stage_clear"
                break
            if frames >= max_frames:
                stop_reason = "frame_cap"
                break
        else:
            stop_reason = "frame_cap" if frames >= max_frames else "decisions"

        if not rows:
            raise DaggerError(f"{key}: the episode produced no decision")

        alignment = require_aligned(pairs, decisions=len(rows))
        summary = summarise_shard(rows, seed=int(seed), beta=beta,
                                  alignment=alignment, checkpoint=checkpoint)
        shard_meta = {
            "seed": int(seed),
            "stage": stage,
            "difficulty": difficulty,
            "difficulty_index": difficulty_index,
            "team": int(args.team),
            "frames": int(frames),
            "frames_per_decision": frames_per_decision,
            "decisions_requested": decision_cap,
            "max_frames": max_frames,
            "pixels_warmup_frames": int(warmup_frames),
            "renders": int(renders),
            "stop_reason": stop_reason,
            "stage_clear": bool(stage_ended),
            "trimmed_transition": trim_info,
            "injection": summary,
            "alignment": alignment,
            "checkpoint": dict(checkpoint),
            "engine": dict(engine),
            "teacher": teacher_info,
            "beta": beta,
            "rng_seed": rng_seed,
            "draw_sequence_sha256": rng.digest(),
            "generated_by": "tools/rl/v410_dagger_collect.py (WP05.0)",
            "obs_spec_version": str(obs_spec_v3.OBS_SPEC_VERSION),
            "obs_spec_digest": str(obs_spec_v3.obs_spec_v3_digest()),
            "privilege": "deploy_pixel (the env STATE reply is the referee only)",
            "not_claimed": not_claimed(),
            "created_at": _utc_now(),
        }
        shard_files = writer.finalize(shard_meta=shard_meta)
        exit_code = 0
        record = {
            "schema": SCHEMA_EPISODE,
            "status": "ok",
            "shard": key,
            "seed": int(seed),
            "stage": stage,
            "difficulty": difficulty,
            "decisions": int(len(rows)),
            "frames": int(frames),
            "renders": int(renders),
            "pixels_warmup_frames": int(warmup_frames),
            "stop_reason": stop_reason,
            "stage_clear": bool(stage_ended),
            "injection": summary,
            "alignment": alignment,
            "beta": beta,
            "rng_seed": rng_seed,
            "draw_sequence_sha256": rng.digest(),
            "checkpoint_sha256": str(checkpoint.get("sha256", "")),
            "engine_sha256": str(engine.get("sha256", "")),
            "files": shard_files,
            "wall_s": round(time.monotonic() - started, 3),
            "not_a_gate": True,
        }
    except BaseException as exc:  # noqa: BLE001 - a failed episode is a record, not a shard
        error = f"{type(exc).__name__}: {exc}"
        if writer is not None:
            writer.abort()
        record = {
            "schema": SCHEMA_EPISODE,
            "status": "failed",
            "shard": key,
            "seed": int(seed),
            "stage": stage,
            "difficulty": difficulty,
            "decisions": int(len(rows)),
            "frames": int(frames),
            "stop_reason": stop_reason,
            "error": error,
            "shard_written": False,
            "beta": check_beta(args.beta),
            "rng_seed": rng_seed,
            "checkpoint_sha256": str(checkpoint.get("sha256", "")),
            "engine_sha256": str(engine.get("sha256", "")),
            "alignment": {
                "method": "hash-checkpoint",
                "boundaries": len(pairs),
                "checkpoints_equal": sum(1 for row in pairs if row.get("equal")),
                "checkpoints_mismatched": sum(1 for row in pairs
                                              if not row.get("equal")),
                "all_equal": all(row.get("equal") for row in pairs) if pairs else False,
            },
            "wall_s": round(time.monotonic() - started, 3),
            "not_a_gate": True,
        }
    finally:
        if block is not None:
            try:
                block.close()
            except BaseException:  # noqa: BLE001
                pass
        if client is not None:
            try:
                client.close()
            except BaseException:  # noqa: BLE001
                pass
            try:
                for path in Path("/dev/shm").glob(f"{shm_name}*"):
                    path.unlink()
            except OSError:
                pass
        teacher.close()
    record["exit_code"] = exit_code
    write_json(work_dir / "episode.json", record)
    return record


def _transition_info(pairs: Sequence[Mapping[str, Any]], decisions: int
                     ) -> dict[str, Any] | None:
    """Prove that only the final boundary of a stage-clear commit disagreed.

    Returns a description when the *only* mismatched boundary is the last one (the
    v4.0 ``_transition_info_from_pairs`` contract), otherwise ``None`` so the
    caller can fail closed.
    """

    if len(pairs) < 3 or decisions < 2:
        return None
    bad = [row for row in pairs if not row["equal"]]
    if len(bad) != 1 or pairs[-1] is not bad[0]:
        return None
    return {
        "reason": "stage_transition",
        "decisions": int(decisions),
        "boundaries": len(pairs),
        "mismatched_boundary": {
            "decision": int(bad[0]["decision"]),
            "boundary": str(bad[0]["boundary"]),
            "frame": int(bad[0]["frame"]),
            "shadow": bad[0]["shadow"],
            "env": bad[0]["env"],
        },
        "note": ("the single mismatched boundary is the commit that advanced the "
                 "stage counter; that decision row is dropped (v4.0 semantics)"),
    }


def _utc_now() -> str:
    import datetime as _datetime

    return _datetime.datetime.now(_datetime.timezone.utc).replace(
        microsecond=0).isoformat().replace("+00:00", "Z")


# ---------------------------------------------------------------------------
# smoke assembly / plan
# ---------------------------------------------------------------------------
def episode_plan(args: argparse.Namespace) -> list[dict[str, Any]]:
    """The seeds this run may collect and the shard key each maps to."""

    _, index = resolve_difficulty(args.difficulty)
    return [{"seed": int(seed),
             "key": shard_key(int(seed), stage=int(args.stage), difficulty=index),
             "rng_seed": episode_rng_seed(int(args.rng_seed), int(seed))}
            for seed in args.seed_list]


def build_plan_report(args: argparse.Namespace) -> dict[str, Any]:
    """``--phase plan``: what would run, without starting an engine."""

    plan = episode_plan(args)
    return {
        "schema": SCHEMA_PLAN,
        "wp": "WP05.0",
        "beta": check_beta(args.beta),
        "decisions": int(args.decisions),
        "max_frames": int(args.max_frames),
        "stage": int(args.stage),
        "difficulty": str(args.difficulty),
        "frames_per_decision": 2,
        "episodes": plan,
        "shard_root": str(args.shard_root),
        "out": str(args.out),
        "checkpoint": str(args.checkpoint),
        "engine": str(args.engine),
        "not_a_gate": True,
    }


def summarise_smoke(
    *,
    records: Sequence[Mapping[str, Any]],
    config: Mapping[str, Any],
    checkpoint: Mapping[str, Any],
    engine: Mapping[str, Any],
    obs: Mapping[str, Any],
    shard_root: str,
    started_at: str,
    wall_s: float,
    exit_code: int,
) -> dict[str, Any]:
    """Assemble the WP05.0 smoke evidence from the per-episode records.

    ``status`` is *derived*, never asserted: it is ``ok`` only when every planned
    episode produced a shard, the injections are consistent with the recorded
    draws, and every checkpoint was aligned.  A partial run reports ``failed``.
    """

    episodes = [dict(record) for record in records]
    ok_episodes = [record for record in episodes if record.get("status") == "ok"]
    failed = [record for record in episodes if record.get("status") != "ok"]
    decisions = sum(int(record.get("decisions") or 0) for record in ok_episodes)
    frames = sum(int(record.get("frames") or 0) for record in ok_episodes)
    injections = sum(int((record.get("injection") or {}).get("injections") or 0)
                     for record in ok_episodes)
    available = sum(int((record.get("injection") or {}).get("teacher_available") or 0)
                     for record in ok_episodes)
    agreement = sum(int((record.get("injection") or {}).get("agreement") or 0)
                    for record in ok_episodes)
    disagreement = sum(int((record.get("injection") or {}).get("disagreement") or 0)
                       for record in ok_episodes)
    checkpoints = sum(int((record.get("alignment") or {}).get("boundaries") or 0)
                      for record in ok_episodes)
    checkpoints_equal = sum(int((record.get("alignment") or {}).get("checkpoints_equal") or 0)
                            for record in ok_episodes)
    checkpoints_bad = sum(int((record.get("alignment") or {}).get("checkpoints_mismatched") or 0)
                          for record in ok_episodes)
    problems: list[str] = []
    if failed:
        problems.append(f"{len(failed)} episode(s) did not produce a shard")
    if not ok_episodes:
        problems.append("no episode produced a shard")
    if checkpoints_bad:
        problems.append(f"{checkpoints_bad} HASH checkpoint(s) disagreed")
    if checkpoints and checkpoints != checkpoints_equal:
        problems.append("the alignment counters do not agree")
    if decisions and injections > decisions:
        problems.append("more injections than decisions")
    status = "ok" if not problems else "failed"
    return {
        "schema": SCHEMA_SMOKE,
        "wp": "WP05.0",
        "title": "v410 B0 / obs-v3 DAgger beta-mixing pipeline smoke",
        "status": status,
        "problems": problems,
        "pipeline_smoke_only": True,
        "config": dict(config),
        "checkpoint": dict(checkpoint),
        "engine": dict(engine),
        "obs": dict(obs),
        "episodes": episodes,
        "totals": {
            "episodes_planned": len(episodes),
            "episodes_with_shard": len(ok_episodes),
            "episodes_failed": len(failed),
            "decisions": int(decisions),
            "frames": int(frames),
            "injections": int(injections),
            "injection_rate": round(injections / decisions, 6) if decisions else None,
            "teacher_available": int(available),
            "agreement": int(agreement),
            "disagreement": int(disagreement),
            "disagreement_rate": round(disagreement / decisions, 6) if decisions else None,
            "disagreement_rate_over_available": (round(disagreement / available, 6)
                                                 if available else None),
            "hash_checkpoints": int(checkpoints),
            "hash_checkpoints_equal": int(checkpoints_equal),
            "hash_checkpoints_mismatched": int(checkpoints_bad),
            "hash_alignment_rate": (round(checkpoints_equal / checkpoints, 6)
                                    if checkpoints else None),
            "beta": check_beta(config.get("beta", 0.0)),
        },
        "alignment": {
            "method": "hash-checkpoint",
            "checkpoints": int(checkpoints),
            "checkpoints_equal": int(checkpoints_equal),
            "checkpoints_mismatched": int(checkpoints_bad),
            "all_equal": bool(checkpoints and not checkpoints_bad),
            "per_episode": [
                {
                    "seed": int(record.get("seed") or 0),
                    "shard": record.get("shard"),
                    "boundaries": int((record.get("alignment") or {}).get("boundaries") or 0),
                    "checkpoints_equal": int(
                        (record.get("alignment") or {}).get("checkpoints_equal") or 0),
                    "all_equal": bool((record.get("alignment") or {}).get("all_equal")),
                }
                for record in episodes
            ],
        },
        "outputs": {
            "shard_root": str(shard_root),
            "shards": [
                {
                    "seed": int(record.get("seed") or 0),
                    "shard": record.get("shard"),
                    "path": (record.get("files") or {}).get("path"),
                    "shard_json": (record.get("files") or {}).get("shard_json"),
                    "labels": (record.get("files") or {}).get("labels"),
                    "shard_json_sha256": (record.get("files") or {}).get(
                        "shard_json_sha256"),
                    "labels_sha256": (record.get("files") or {}).get("labels_sha256"),
                    "obs_sha256": (record.get("files") or {}).get("obs_sha256"),
                }
                for record in ok_episodes
            ],
            "work_dir": str(config.get("work_dir", "")),
        },
        "started_at": started_at,
        "wall_s": round(float(wall_s), 3),
        "exit_code": int(exit_code),
        "not_claimed": not_claimed(),
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--phase", choices=("run", "plan"), default="run",
                        help="'run' collects; 'plan' prints the episode plan and exits")
    parser.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT,
                        help="v410 B0 ProbeNet checkpoint (obs-v3)")
    parser.add_argument("--seeds", default="2000,2001",
                        help="DAgger train seeds, e.g. '2000,2001' or '2000-2003'")
    parser.add_argument("--beta", type=float, default=0.5,
                        help="teacher-injection probability per decision")
    parser.add_argument("--decisions", type=int, default=300,
                        help="per-episode decision cap")
    parser.add_argument("--max-frames", type=int, default=1200,
                        help="per-episode committed-frame cap")
    parser.add_argument("--stage", type=int, default=0, help="0-based; 0 = Stage 1")
    parser.add_argument("--difficulty", default="normal",
                        help="'easy'|'normal'|'hard'|'lunatic' or the 0-based index")
    parser.add_argument("--team", type=int, default=0)
    parser.add_argument("--mode", default="fast",
                        help=f"v4.0 teacher profile used for the labels {list(TEACHER_MODES)}")
    parser.add_argument("--engine", default=DEFAULT_ENGINE,
                        help="engine binary (rl_v3 build of this work package)")
    parser.add_argument("--expected-engine-sha", default=EXPECTED_ENGINE_SHA256,
                        help="required sha256 of the engine binary ('' to accept and "
                             "only record it)")
    parser.add_argument("--data-dir", default=DEFAULT_DATA_DIR,
                        help="read-only game data template")
    parser.add_argument("--data-root", default=".tmp_v410_wp05_smoke/data",
                        help="root of the per-episode private data dirs")
    parser.add_argument("--shard-root", default=DEFAULT_SHARD_ROOT,
                        help="root the shards are written to; each episode goes to "
                             "<shard-root>/shards/<key>/")
    parser.add_argument("--work-dir", default=DEFAULT_WORK_DIR,
                        help="per-episode logs / episode.json")
    parser.add_argument("--out", default=None,
                        help="smoke report JSON (evidence/WP05/dagger_smoke.json)")
    parser.add_argument("--report", dest="out", help="alias of --out")
    parser.add_argument("--rng-seed", type=int, default=0,
                        help="beta-injection RNG base seed (per episode: rng_seed+seed)")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--timeout", type=float, default=240.0)
    parser.add_argument("--xvfb", choices=("auto", "off"), default="auto")
    parser.add_argument("--stop-on-death", action="store_true", default=True,
                        help="end the episode at the first death (default)")
    parser.add_argument("--allow-play-on-death", dest="stop_on_death",
                        action="store_false",
                        help="keep playing after the first death")
    parser.add_argument("--trim-transition", action="store_true", default=True,
                        help="drop the single decision whose commit crosses the stage "
                             "boundary (v4.0 semantics)")
    parser.add_argument("--no-trim-transition", dest="trim_transition",
                        action="store_false")
    parser.add_argument("--keep-labelled-segment", action="store_true", default=False,
                        help="when the teacher cannot label a student state, write the "
                             "already-labelled rows instead of failing the episode")
    parser.add_argument("--continue-on-error", action="store_true", default=False,
                        help="record a failed episode and continue with the next seed "
                             "(the failed episode still writes no shard)")
    parser.add_argument("--max-seconds", type=float, default=0.0,
                        help="wall budget for the run (0 = no budget)")
    return parser


def check_invocation(args: argparse.Namespace) -> dict[str, Any]:
    """Every precondition that must hold before an engine is started."""

    beta = check_beta(args.beta)
    seeds = parse_seeds(args.seeds)
    difficulty, index = resolve_difficulty(args.difficulty)
    if int(args.decisions) < 1:
        raise RefusedError(f"--decisions must be >= 1, got {args.decisions}")
    if int(args.max_frames) < 2:
        raise RefusedError(f"--max-frames must be >= 2, got {args.max_frames}")
    if int(args.stage) < 0:
        raise RefusedError(f"--stage must be >= 0, got {args.stage}")
    if not str(args.out or "").strip():
        raise RefusedError("--out <report.json> is required (the smoke evidence path)")
    if str(args.mode) not in TEACHER_MODES:
        raise RefusedError(f"--mode {args.mode!r} is not one of {list(TEACHER_MODES)}")
    engine = Path(str(args.engine))
    if not engine.is_file():
        raise RefusedError(f"engine binary not found: {engine}")
    sha = sha256_file(engine)
    expected = str(getattr(args, "expected_engine_sha", "") or "")
    if expected and sha.lower() != expected.lower():
        raise RefusedError(
            f"{engine}: sha256 {sha} != the pinned engine {expected}; the v4.1.0 data "
            f"was recorded with the pinned build")
    if not Path(str(args.data_dir)).is_dir():
        raise RefusedError(f"data dir not found: {args.data_dir}")
    checkpoint = Path(str(args.checkpoint))
    if not checkpoint.is_file():
        raise RefusedError(f"checkpoint not found: {checkpoint}")
    from touhou_rl.v400.student import obs_spec_v3  # noqa: PLC0415

    obs = check_obs_contract(obs_spec_v3.OBS_SPEC_VERSION,
                             obs_spec_v3.obs_spec_v3_digest())
    args.seed_list = seeds
    return {
        "beta": beta,
        "seeds": seeds,
        "difficulty": difficulty,
        "difficulty_index": index,
        "obs": obs,
        "engine": {"binary": str(engine), "sha256": sha},
    }


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        preflight = check_invocation(args)
    except RefusedError as exc:
        print(f"[v410-dagger] refused: {exc}", file=sys.stderr, flush=True)
        return EXIT_REFUSED
    if args.phase == "plan":
        print(json.dumps(build_plan_report(args), indent=2, ensure_ascii=False))
        return EXIT_OK

    _maybe_reexec_under_xvfb(args)
    try:
        identity, policy = load_student(args.checkpoint, device=str(args.device))
    except Exception as exc:  # noqa: BLE001 - a bad student is a refusal, not a run
        print(f"[v410-dagger] refused: student checkpoint unusable: "
              f"{type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        return EXIT_REFUSED
    engine = preflight["engine"]

    started_at = _utc_now()
    started = time.monotonic()
    Path(args.shard_root).mkdir(parents=True, exist_ok=True)
    Path(args.work_dir).mkdir(parents=True, exist_ok=True)
    Path(args.data_root).mkdir(parents=True, exist_ok=True)
    plan = episode_plan(args)
    records: list[dict[str, Any]] = []
    for entry in plan:
        if args.max_seconds and (time.monotonic() - started) >= float(args.max_seconds):
            print(f"[v410-dagger] wall budget {args.max_seconds:.0f}s reached; stopping",
                  flush=True)
            break
        print(f"[v410-dagger] {entry['key']}: collecting (seed {entry['seed']}, "
              f"beta {preflight['beta']}, <= {args.decisions} decisions)", flush=True)
        record = run_episode(args, seed=int(entry["seed"]), key=str(entry["key"]),
                            policy=policy, checkpoint=identity, engine=engine,
                            difficulty=preflight["difficulty"],
                            difficulty_index=preflight["difficulty_index"])
        records.append(record)
        if record.get("status") == "ok":
            injection = record.get("injection") or {}
            print(f"[v410-dagger] {entry['key']}: {record['decisions']} decisions, "
                  f"{record['frames']} frames, {injection.get('injections')} injections "
                  f"({injection.get('injection_rate')}), "
                  f"{injection.get('disagreement')} disagreements, stop="
                  f"{record['stop_reason']}, wall={record['wall_s']}s", flush=True)
        else:
            print(f"[v410-dagger] {entry['key']}: FAILED (no shard): "
                  f"{record.get('error')}", flush=True)
            if not args.continue_on_error:
                break

    from touhou_rl.v400.student import obs_spec_v3  # noqa: PLC0415

    config = {
        "checkpoint": str(args.checkpoint),
        "seeds": list(preflight["seeds"]),
        "beta": preflight["beta"],
        "decisions": int(args.decisions),
        "max_frames": int(args.max_frames),
        "stage": int(args.stage),
        "difficulty": preflight["difficulty"],
        "difficulty_index": int(preflight["difficulty_index"]),
        "team": int(args.team),
        "mode": str(args.mode),
        "rng_seed": int(args.rng_seed),
        "stop_on_death": bool(args.stop_on_death),
        "trim_transition": bool(args.trim_transition),
        "keep_labelled_segment": bool(args.keep_labelled_segment),
        "device": str(args.device),
        "engine": str(args.engine),
        "data_dir": str(args.data_dir),
        "shard_root": str(args.shard_root),
        "work_dir": str(args.work_dir),
        "argv": [str(item) for item in (argv if argv is not None else sys.argv[1:])],
    }
    obs = {
        "spec_version": str(obs_spec_v3.OBS_SPEC_VERSION),
        "spec_digest": str(obs_spec_v3.obs_spec_v3_digest()),
        "shapes": {key: list(value) for key, value in OBS_SHAPES.items()},
        "dtype": OBS_DTYPE,
        "decision_frames": int(obs_spec_v3.DECISION_FRAMES),
        "frame_stack": int(obs_spec_v3.FRAME_STACK),
    }
    ok = [record for record in records if record.get("status") == "ok"]
    exit_code = EXIT_OK if len(ok) == len(plan) and plan else EXIT_FAIL_CLOSED
    report = summarise_smoke(
        records=records, config=config, checkpoint=identity, engine=engine, obs=obs,
        shard_root=str(args.shard_root), started_at=started_at,
        wall_s=time.monotonic() - started, exit_code=exit_code)
    write_json(args.out, report)
    print(json.dumps({key: report[key] for key in
                      ("schema", "status", "problems", "totals")},
                     indent=2, ensure_ascii=False), flush=True)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
