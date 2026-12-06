"""v4.2.0 T08 — the v4.1.0 dev evaluator with the frozen SHOOT pulse.

This file is a **new instrument**.  ``tools/rl/v410_student_eval.py`` stays
byte-for-byte unchanged (v4.1.0 read-only) and every number it produced stays
bound to it: a row written by this tool says so in its own episode identity
(``controller`` / ``schema`` / ``shoot_pulse_period``), and no v4.2.0 row is
comparable with a v4.1.0 row unless the period is the same.

What is reused
--------------
The whole v4.1.0 ruler, imported read-only through
:func:`_load_v410_eval` and *called*, not copied:

* the engine ``env`` client and the per-window ``decision_steps``
  (``v410`` -> ``v400`` ``EnvHarnessClient``, ``decision_steps``),
* checkpoint loading (``load_v410_checkpoint``: arm pre-registration, strict
  ``load_state_dict``, parameter pins), the argmax policy (``ProbePolicy``),
  the obs-v3 buffer/normalisation, the seed policy (dev 1000-1099 only),
* the episode-record validator (:func:`validate_episode_record` runs the frozen
  validator verbatim on a copy whose only two *identity values* are the frozen
  ones), the record assembly, the descriptive per-arm summary and the Wilson /
  frame statistics,
* the frozen S1N ruler: ``--stage 0``, ``--difficulty normal``,
  ``--max-frames 19887``, ``--stop-on-death`` available, one decision every
  ``DECISION_FRAMES = 2`` game frames, a ``STATE`` read after every stepped
  frame.

The one behaviour difference
----------------------------
``cand_to_mask`` ORs ``BTN_SHOOT`` into every mask, so the v4.1.0 ruler holds
SHOOT on every frame and can never produce the ``SHOOT|ENTER`` **rising edge**
the engine needs to leave an end-of-stage wait state (T08
``CLEAR_REACHABILITY.md``).  This ruler therefore releases the shoot button for
exactly one frame every ``shoot_pulse_period`` decisions:

* decision index ``i`` (0-based) is a release decision iff
  ``release_due(i, period)`` — the frozen training rule
  (``touhou_rl.v400.teacher.shoot``): ``(i + 1) % period == 0``,
* the release frame is that decision's **last STEP frame** and carries
  ``mask & ~(BTN_SHOOT | BTN_BOMB)``; its direction/focus bits are untouched,
* a decision that is one single multi-frame STEP (the ``strided`` obs window, or
  a 1-frame tail budget) has no separate last frame, so the release cannot be
  expressed there — that combination is **refused** instead of silently running
  without a pulse,
* ``period = 48`` (48 decisions x 2 frames = 96 frames) is the value frozen in
  ``configs/v420/rl-engine-{audit,pilot}.json`` ``rollout.shoot_pulse_period``
  and the one the training path uses (``touhou_rl/v420/rl.py``);
  ``--shoot-pulse-period 0`` is refused (fail closed) because it would be a
  hidden "pulse off" switch.  There is no such switch, and no flag that changes
  the candidate set or the observation window.

Record compatibility (why a new schema)
---------------------------------------
An episode record carries **exactly the v4.1.0 field set plus one field**,
``shoot_pulse_period`` (the summary payload likewise).  The ``schema`` value is
new (``v420-eval-shoot-episode/1`` / ``v420-eval-shoot-summary/1``) *on purpose*:
``touhou_rl.v420.eval.load_summary`` accepts only
``("v410-student-eval-smoke/1", "v410-student-eval-arms/1")`` and refuses a
foreign schema, so the existing merge tool cannot silently mix a pulsed row into
a v4.1.0 table.  ``--merge-summaries`` here accepts this tool's summaries only
and refuses inputs whose ``shoot_pulse_period`` is missing or differs.

The control mode (``--replay-tape``)
------------------------------------
A recorded teacher tape is not a policy, so it cannot go through
``--checkpoint``.  ``--replay-tape`` runs the **same loop, the same mask
construction and the same pulse rule** with the recorded candidate schedule as
the action source (the loader is the training code's own
``touhou_rl.v420.rl.load_clear_schedule``, and the shard sha256 is pinned to the
audit's frozen value).  This is the positive control: with ``period = 48`` it
must report ``stage_clear`` on the one recorded real clear; with a period larger
than the episode it must report the un-pulsed outcome (``game_over``).  The tape
record has its own schema (``v420-eval-shoot-tape/1``) and is explicitly
labelled "not a policy result".

Run inside WSL (``xvfb-run`` for the SDL window)::

    xvfb-run -a -s "-screen 0 1024x768x24" /root/v400-venv/bin/python \\
      tools/rl/v420_eval_shoot.py \\
      --engine /root/Touhou_RL/third_party/th08-rl/build/rl_v3/th08-modern \\
      --data-dir .tmp_v420_data/T08/evalpulse-dev-data \\
      --checkpoint .tmp_v420_data/T06/checkpoints/a0_seed0_step5000.pt \\
      --seeds 1000-1004 --stage 0 --difficulty normal --max-frames 19887 \\
      --out .tmp_v420_data/T08/evalpulse-dev/R0-new-1000-1004.json

    # the positive/negative controls (same tape, only the period differs)
    ... --replay-tape --shoot-pulse-period 48 ...
    ... --replay-tape --shoot-pulse-period 1000000007 ...

Exit codes: ``0`` every episode reached a real stop reason, ``1`` at least one
episode failed (``error`` / ``reset_failed``), ``2`` the invocation was refused
before any engine was started.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import platform
import sys
import time
from pathlib import Path
from types import ModuleType
from typing import Any, Mapping, NamedTuple, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from touhou_rl.spec import BTN_BOMB, BTN_SHOOT  # noqa: E402
from touhou_rl.v400.gym import actions as gym_actions  # noqa: E402
from touhou_rl.v400.gym.shm import FLAG_PIXELS_VALID, SharedBlock  # noqa: E402
from touhou_rl.v400.labels.state import state_from_reply  # noqa: E402
from touhou_rl.v400.student import obs_spec_v3  # noqa: E402
from touhou_rl.v400.student.obs_spec_v2 import ActionHistoryBuffer  # noqa: E402
from touhou_rl.v400.teacher.shoot import release_due  # noqa: E402

#: This file, as written into every record it produces.
CONTROLLER = "tools/rl/v420_eval_shoot.py"
#: The frozen v4.1.0 ruler; only *read* (and called) by this module.
V410_CONTROLLER = "tools/rl/v410_student_eval.py"

#: One release frame per ``SHOOT_PULSE_PERIOD`` decisions (48 decisions x 2
#: frames = 96 frames), the value frozen in ``configs/v420/rl-engine-*.json``
#: ``rollout.shoot_pulse_period`` and used by the training path.
SHOOT_PULSE_PERIOD = 48
#: The frozen S1N cap (``tools/rl/v410_student_eval.py`` default,
#: ``rollout.episode_max_frames``).
DEFAULT_MAX_FRAMES = 19887
#: The one recorded real Stage-1 clear tape (``configs/v420/rl-engine-audit.json``
#: ``audit.clear_shard_sha256``); a different shard is a refusal.
CLEAR_SHARD_SHA256 = (
    "f759de7dacc78343dec8825da5de14942e749b8a5a2c5319304e513d1618b7b9")
DEFAULT_CLEAR_SHARD = (
    ".tmp_v420_data/T04/dataset/d1-s0d1-n3300-seed12-shard/slots.jsonl")
#: ``audit.clear_tail_decisions``: the recording ends before the transition.
CLEAR_TAIL_DECISIONS = 64

#: New schemas: the field set is the v4.1.0 one, the instrument name is not.
EPISODE_SCHEMA = "v420-eval-shoot-episode/1"
SUMMARY_SCHEMA = "v420-eval-shoot-summary/1"
ARMS_SUMMARY_SCHEMA = "v420-eval-shoot-arms/1"
TAPE_SCHEMA = "v420-eval-shoot-tape/1"
#: The v4.1.0 identity values the frozen validator pins; this instrument swaps
#: exactly these two while validating (see :func:`validate_episode_record`).
FROZEN_IDENTITY_KEYS = ("schema", "controller")


# ---------------------------------------------------------------------------
# read-only reuse of the v4.1.0 ruler
# ---------------------------------------------------------------------------
def _load_v410_eval() -> ModuleType:
    """Import ``tools/rl/v410_student_eval.py`` **without modifying it**.

    The frozen ruler is *called*, never copied: its checkpoint loader, argmax
    policy, seed policy, record validator, summary statistics and its own
    read-only reuse of the v4.0.0 S1N runner.  The v4.2.0 ruler adds only the
    SHOOT pulse of :func:`pulse_step_mask`.
    """

    path = REPO_ROOT / "tools" / "rl" / "v410_student_eval.py"
    if not path.is_file():
        raise RuntimeError(f"missing read-only reference ruler: {path}")
    spec = importlib.util.spec_from_file_location(
        "v420_reuse_v410_student_eval", path)
    if spec is None or spec.loader is None:  # pragma: no cover - defensive
        raise RuntimeError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_V410 = _load_v410_eval()

#: The frozen ruler's exception class, aliased on purpose: every refusal this
#: ruler makes and every refusal the frozen helpers make are one class, so a
#: caller's ``except EvalError`` handler is unchanged.
EvalError = _V410.EvalError

EnvHarnessClient = _V410.EnvHarnessClient
decision_steps = _V410.decision_steps
DIFFICULTIES = tuple(_V410.DIFFICULTIES)
OBS_WINDOWS = tuple(_V410.OBS_WINDOWS)
CheckpointInfo = _V410.CheckpointInfo
load_v410_checkpoint = _V410.load_v410_checkpoint
ProbePolicy = _V410.ProbePolicy
check_seed_policy = _V410.check_seed_policy
parse_seeds = _V410.parse_seeds
sha256_file = _V410.sha256_file
ARM_PINS = _V410.ARM_PINS
ACTION_LABELS = tuple(_V410.ACTION_LABELS)
N_ACTIONS = int(_V410.N_ACTIONS)
OBS_SHAPES: dict[str, list[int]] = {
    key: list(value) for key, value in _V410.OBS_SHAPES.items()}
DEV_SEEDS = tuple(_V410.DEV_SEEDS)
CONFIRM_SEEDS = tuple(_V410.CONFIRM_SEEDS)
MAX_SEEDS = int(_V410.MAX_SEEDS)
VALID_STOP_REASONS = frozenset(_V410.VALID_STOP_REASONS)
FAILED_STOP_REASONS = frozenset(_V410.FAILED_STOP_REASONS)
VALID_EXITS = frozenset(_V410.VALID_EXITS)
REQUIRED_EPISODE_FIELDS: dict[str, Any] = dict(_V410.REQUIRED_EPISODE_FIELDS)
_V410_validate_episode_record = _V410.validate_episode_record
_V410_readings = _V410._readings
_V410_window_alignment = _V410._window_alignment
_V410_bomb_block = _V410._bomb_block
#: The per-arm descriptive block is the frozen one, unchanged.
summarise_arm = _V410.summarise_arm

#: The episode field the only new field is allowed to sit next to, kept here so
#: a reader can see the whole "old field set + one" claim in one place.
EXTRA_EPISODE_FIELDS: dict[str, Any] = {"shoot_pulse_period": int}
#: Every episode field this instrument writes must be one the v4.1.0 record has
#: (its required table, plus the optional-but-always-written fields) or
#: ``shoot_pulse_period``.  The empirical proof is the 5+5 diff in the T08
#: evidence; this table keeps the claim honest at the code level.
V410_EXTRA_WRITTEN_FIELDS: frozenset[str] = frozenset({
    "pixels_warmup_frames", "lives_end", "bombs_start", "bombs_end",
    "bombs_used", "score_start", "state_frame", "gameplay_frame",
    "harness_role", "error", "action_rule", "checkpoint_train_seed",
    "checkpoint_epochs", "obs_shapes", "window_alignment",
    "stage_argument_semantics", "referee_state_source", "action_sequence_sha256",
    "policy_input_sha256", "not_the_confirm_split",
})


# ---------------------------------------------------------------------------
# the pulse (the one behaviour difference)
# ---------------------------------------------------------------------------
def check_shoot_pulse_period(period: Any) -> int:
    """Return ``period`` as an int >= 1; fail closed otherwise.

    ``0`` (or a negative value, or ``None``) would be a hidden "pulse off"
    switch, so it is refused instead of being accepted as "no release".
    """

    if isinstance(period, bool) or not isinstance(period, int):
        raise EvalError(
            f"shoot_pulse_period must be an int, got {period!r}")
    if int(period) <= 0:
        raise EvalError(
            f"shoot_pulse_period must be >= 1, got {period!r}: 0/negative would "
            f"silently disable the SHOOT release frame, and this ruler has no "
            f"'pulse off' mode")
    return int(period)


def check_obs_window_pulse(obs_window: str, period: Any) -> str:
    """Refuse an observation window in which the release frame cannot exist.

    The release frame is the decision's **last** STEP frame.  ``consecutive``
    sends ``DECISION_FRAMES`` one-frame STEPs, so the last frame is a separate
    command.  ``strided`` collapses a decision into one ``budget``-frame STEP:
    the same mask covers every frame of the decision, so the pulse cannot be
    expressed without changing the observation window.  Refusing is the
    fail-closed choice; running without the pulse would be a hidden switch.
    """

    if obs_window not in OBS_WINDOWS:
        raise EvalError(
            f"obs_window {obs_window!r} not in {list(OBS_WINDOWS)}")
    if str(obs_window) != "consecutive":
        raise EvalError(
            f"obs_window {obs_window!r} is refused by this ruler: the SHOOT "
            f"release frame is a decision's last STEP frame, and that window "
            f"collapses a decision into a single multi-frame STEP, so "
            f"period {period!r} could not be applied without changing the "
            f"observation contract (use 'consecutive')")
    return str(obs_window)


def release_decision(decision_index: int, period: int) -> bool:
    """Is decision ``decision_index`` (0-based) a release decision?

    Exactly the frozen training rule: ``(index + 1) % period == 0``.
    """

    value = check_shoot_pulse_period(period)
    if isinstance(decision_index, bool) or not isinstance(decision_index, int):
        raise EvalError(
            f"decision_index must be an int, got {decision_index!r}")
    if int(decision_index) < 0:
        raise EvalError(
            f"decision_index must be >= 0, got {decision_index!r}")
    return bool(release_due(int(decision_index), value))


def pulse_step_mask(mask: int, *, decision_index: int, unit: int, units: int,
                    period: int) -> int:
    """The exact mask one ``STEP`` carries, release frame included.

    ``units`` STEPs of ``want`` frames make one decision (``consecutive``:
    ``units == DECISION_FRAMES``, ``want == 1``).  The mask is
    ``gym_actions.cand_to_mask(cand, 0)`` for every unit except the decision's
    last one on a release decision, which drops ``SHOOT|BOMB`` and keeps the
    direction/focus bits:

        release i = 47, 95, 143, ...  ->  unit 1 of 2 carries mask & ~0x0003

    A decision with ``units == 1`` has no "last of several" frame, so it never
    releases (it would need a second STEP, which would change the observation
    window).  ``period`` is validated here too, so no caller can pass 0.
    """

    value = check_shoot_pulse_period(period)
    if isinstance(mask, bool) or not isinstance(mask, int):
        raise EvalError(f"mask must be an int, got {mask!r}")
    if isinstance(unit, bool) or not isinstance(unit, int):
        raise EvalError(f"unit must be an int, got {unit!r}")
    if isinstance(units, bool) or not isinstance(units, int):
        raise EvalError(f"units must be an int, got {units!r}")
    if int(units) <= 0:
        raise EvalError(f"units must be >= 1, got {units!r}")
    if not 0 <= int(unit) < int(units):
        raise EvalError(
            f"unit {unit!r} is outside this decision's {units!r} STEP units")
    if not int(mask) & BTN_SHOOT:
        raise EvalError(
            f"incoming mask 0x{int(mask):04x} has no BTN_SHOOT bit; the release "
            f"frame may only *remove* SHOOT from a candidate mask")
    if int(units) > 1 and int(unit) == int(units) - 1:
        if release_decision(int(decision_index), value):
            return int(mask) & ~BTN_SHOOT & ~BTN_BOMB
    return int(mask)


def expected_release_decisions(decisions: int, period: int) -> int:
    """How many of ``decisions`` decisions are release decisions (upper bound)."""

    value = check_shoot_pulse_period(period)
    if isinstance(decisions, bool) or not isinstance(decisions, int):
        raise EvalError(f"decisions must be an int, got {decisions!r}")
    if int(decisions) < 0:
        raise EvalError(f"decisions must be >= 0, got {decisions!r}")
    return int(decisions) // value


class _BombHeadFlag(NamedTuple):
    """Just the attribute ``_bomb_block`` reads from a ``CheckpointInfo``."""

    bomb_head: bool


#: The two ``actions.no_bomb`` strings the v4.1.0 record carries, kept verbatim.
NO_BOMB_WITH_HEAD = (
    "B1/B3 carry a bomb head, but this ruler never actuates it: every action is "
    "(cand, bomb=0)")
NO_BOMB_WITHOUT_HEAD = "B0/B2 have no bomb head; every action is (cand, bomb=0)"


# ---------------------------------------------------------------------------
# the recorded tape (control mode)
# ---------------------------------------------------------------------------
class TapePolicy:
    """A recorded candidate schedule wearing the policy interface.

    It returns the tape's candidate for decision ``i`` and ignores the
    observations (the recorder already made every decision).  Once the tape is
    exhausted the last candidate is repeated, exactly like the audit's replay,
    and the repeats are counted instead of hidden.
    """

    bomb_head = False
    is_a_policy = False

    def __init__(self, candidates: Sequence[int]) -> None:
        values = [int(cand) for cand in candidates]
        if not values:
            raise EvalError("the tape is empty")
        for cand in values:
            if not 0 <= cand < N_ACTIONS:
                raise EvalError(
                    f"tape candidate {cand} is outside the {N_ACTIONS} "
                    f"candidate action space")
        self.candidates = values
        self.decisions = 0
        self.generated_decisions = 0

    def act_with_bomb(self, play: Any, hud: Any, act_hist: Any
                      ) -> tuple[int, float | None]:
        index = self.decisions
        if index < len(self.candidates):
            cand = self.candidates[index]
        else:
            cand = self.candidates[-1]
            self.generated_decisions += 1
        self.decisions += 1
        return cand, None


def load_clear_tape(path: str | Path, *, tail_decisions: int = CLEAR_TAIL_DECISIONS
                    ) -> dict[str, Any]:
    """Rebuild the recorded clear tape with the training code's own loader.

    The sha256 is pinned to the audit's frozen value: replaying a *different*
    shard would not be the positive control this ruler's tape mode exists for.
    """

    if isinstance(tail_decisions, bool) or not isinstance(tail_decisions, int):
        raise EvalError(f"tail must be an int, got {tail_decisions!r}")
    if int(tail_decisions) < 0:
        raise EvalError(f"tail must be >= 0, got {tail_decisions!r}")
    from touhou_rl.v420.rl import load_clear_schedule  # noqa: PLC0415

    shard = Path(path)
    if not shard.is_absolute():
        shard = REPO_ROOT / shard
    if not shard.is_file():
        raise EvalError(f"the recorded clear tape is missing: {shard}")
    info = load_clear_schedule(shard, tail_decisions=int(tail_decisions))
    if info["shard_sha256"] != CLEAR_SHARD_SHA256:
        raise EvalError(
            f"tape shard sha256 {info['shard_sha256']} != the frozen "
            f"{CLEAR_SHARD_SHA256}; this mode replays the one audited clear tape")
    schedule = [(int(frame), int(cand)) for frame, cand in info["schedule"]]
    if not schedule:
        raise EvalError(f"the recorded clear tape {shard} has no decisions")
    return {
        "shard": str(shard.resolve()),
        "shard_sha256": str(info["shard_sha256"]),
        "seed": int(info["seed"]),
        "slots": int(info["slots"]),
        "leading_decisions": int(info["leading_decisions"]),
        "tail_decisions": int(info["tail_decisions"]),
        "schedule_decisions": len(schedule),
        "last_recorded_decision_frame": int(info["last_recorded_decision_frame"]),
        "candidates": [cand for _frame, cand in schedule],
    }


# ---------------------------------------------------------------------------
# one episode: the v4.1.0 frame loop, plus the pulse
# ---------------------------------------------------------------------------
def _run_loop(
    *,
    engine: str,
    data_dir: str,
    policy: Any,
    seed: int,
    stage: int,
    difficulty: str,
    max_frames: int,
    shm_name: str,
    stop_on_death: bool = False,
    timeout: float = 240.0,
    obs_window: str = "consecutive",
    shoot_pulse_period: int = SHOOT_PULSE_PERIOD,
    score_trace_frames: Sequence[int] = (),
) -> dict[str, Any]:
    """One real episode; returns the measured block (no identity, no schema).

    This is the v4.1.0 ``run_episode`` loop with two additions: the per-unit
    mask goes through :func:`pulse_step_mask`, and the release/mask statistics
    behind it are counted so the evidence can show the pulse happened instead of
    asserting it.  Every other counter, check, fallback and stop reason is the
    frozen one.
    """

    period = check_shoot_pulse_period(shoot_pulse_period)
    check_obs_window_pulse(obs_window, period)
    if difficulty not in DIFFICULTIES:
        raise EvalError(f"difficulty {difficulty!r} not in {list(DIFFICULTIES)}")
    if int(stage) < 0:
        raise EvalError(f"stage must be >= 0, got {stage!r}")
    if int(max_frames) <= 0:
        raise EvalError(f"max_frames must be >= 1, got {max_frames!r}")
    trace_frames = {int(value) for value in score_trace_frames}

    started = time.monotonic()
    client = None
    shm = None
    frames = 0
    steps = 0
    renders = 0
    zero_advances = 0
    pixels_warmup_frames = 0
    action_counts = np.zeros(N_ACTIONS, dtype=np.int64)
    bomb_logits: list[float] = []
    action_digest = hashlib.sha256()
    obs_digest = hashlib.sha256()
    mask_digest = hashlib.sha256()
    mask_counts: dict[int, int] = {}
    release_decisions: list[int] = []
    releases_applied = 0
    shoot_frames = 0
    no_shoot_frames = 0
    rising_edges = 0
    prev_shoot = 0
    score_at_frames: dict[str, int] = {}
    stop_reason = "error"
    exit_reason = "none"
    error: str | None = None
    start = None
    previous = None
    end_state = None
    state = None
    stage_start = None
    hello_role = None
    try:
        client = EnvHarnessClient(str(engine), str(data_dir), shm_name=shm_name,
                                  timeout=timeout)
        client.start()
        hello = client.hello()
        hello_role = hello.get("role")
        client.attach_shm()
        client.readback(True)
        shm = SharedBlock(client.shm_name or shm_name)
        reply = client.reset(stage=int(stage),
                             difficulty=DIFFICULTIES.index(difficulty),
                             team=0, seed=int(seed))
        if reply.get("ready") != "1":
            raise EvalError(f"RESET did not reach a playable state: {reply}")
        state = state_from_reply(client.request("STATE"))
        start = _V410_readings(state)
        previous = start
        stage_start = int(state["stage"])
        if not (shm.header()["flags"] & FLAG_PIXELS_VALID):
            # The collector needed one step before the first valid readback; do the
            # same and record how many frames it cost, never hide them.  This is
            # not a decision, so the pulse rule does not apply to it.
            warm = client.step(gym_actions.cand_to_mask(0, 0), 1)
            pixels_warmup_frames += int(warm.get("advanced", 0))
            frames += pixels_warmup_frames
            state = state_from_reply(client.request("STATE"))
            previous = _V410_readings(state)
            stage_start = int(state["stage"])
        buffer = obs_spec_v3.ObservationBufferV3()
        history = ActionHistoryBuffer()
        play, hud = obs_spec_v3.encode_planes_v3(shm.pixels())
        buffer.push(play, hud)
        renders = 1

        while frames < max_frames:
            play_u8 = buffer.stack()
            hud_u8 = buffer.hud()
            hist_u8 = history.rows()
            for plane in (play_u8, hud_u8, hist_u8):
                obs_digest.update(np.ascontiguousarray(plane).tobytes())
            cand, bomb_logit = policy.act_with_bomb(
                obs_spec_v3.normalize_play(play_u8),
                obs_spec_v3.normalize_hud(hud_u8),
                obs_spec_v3.normalize_action_history(hist_u8).reshape(
                    obs_spec_v3.ACTION_HISTORY_SHAPE),
            )
            if bomb_logit is not None:
                bomb_logits.append(float(bomb_logit))
            decision_index = int(steps)
            mask = gym_actions.cand_to_mask(int(cand), 0)
            action_counts[int(cand)] += 1
            action_digest.update(np.asarray([cand], dtype=np.uint8).tobytes())
            budget = min(obs_spec_v3.DECISION_FRAMES, max_frames - frames)
            units, want = decision_steps(obs_window, budget)
            steps += 1
            released = bool(units > 1 and release_decision(decision_index, period))
            if released:
                release_decisions.append(decision_index)
            ended: tuple[str, str] | None = None
            for _unit in range(units):
                step_mask = pulse_step_mask(
                    mask, decision_index=decision_index, unit=_unit, units=units,
                    period=period)
                if step_mask != mask:
                    releases_applied += 1
                step_reply = client.step(step_mask, want)
                advanced = int(step_reply.get("advanced", 0))
                frames += advanced
                mask_digest.update(int(step_mask).to_bytes(2, "little"))
                mask_counts[int(step_mask)] = mask_counts.get(int(step_mask), 0) + 1
                shoot = 1 if int(step_mask) & BTN_SHOOT else 0
                if shoot:
                    shoot_frames += advanced
                else:
                    no_shoot_frames += advanced
                if shoot and not prev_shoot:
                    rising_edges += 1
                prev_shoot = shoot
                if advanced <= 0:
                    zero_advances += 1
                    if zero_advances >= 3 and step_reply.get("exit") != "1":
                        raise EvalError(f"STEP advanced no frames: {step_reply}")
                else:
                    zero_advances = 0
                if step_reply.get("exit") == "1":
                    if step_reply.get("game_over") == "1":
                        ended = ("game_over", "game_over")
                    else:
                        ended = ("engine_exit", "engine_exit")
                    break
                state = state_from_reply(client.request("STATE"))
                current = _V410_readings(state)
                if int(frames) in trace_frames:
                    key = str(int(frames))
                    if key not in score_at_frames:
                        score_at_frames[key] = int(current["score"])
                if int(state["stage"]) > stage_start:
                    # The stage counter advanced: Stage 1 was cleared.  Stop here so
                    # ``frames`` stays Stage-1 time (same rule as EXP-P1-012).
                    ended = ("stage_clear", "controller")
                    break
                if current["deaths"] > previous["deaths"]:
                    if current["lives"] <= 0:
                        ended = ("game_over", "game_over")
                        break
                    if stop_on_death:
                        ended = ("death_stop", "controller")
                        break
                previous = current
                play, hud = obs_spec_v3.encode_planes_v3(shm.pixels())
                buffer.push(play, hud)
                renders += 1
            # The history at decision t must hold a[0..t-1]; push only after the
            # action has been applied, so the current decision can never leak in.
            history.push(cand)
            if ended is not None:
                stop_reason, exit_reason = ended
                break
        else:
            stop_reason = "frame_cap"
            exit_reason = "controller"
        try:
            end_state = state_from_reply(client.request("STATE"))
        except BaseException:  # noqa: BLE001 - keep the last real reading, say so
            end_state = state
    except BaseException as exc:  # noqa: BLE001 - a failed episode is a recorded episode
        error = f"{type(exc).__name__}: {exc}"
        stop_reason = "reset_failed" if start is None else "error"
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
        for path in Path("/dev/shm").glob(f"{shm_name}*"):
            try:
                path.unlink()
            except OSError:
                pass

    finish = (_V410_readings(end_state) if end_state is not None
              else (start or {"deaths": 0.0, "lives": 0.0, "bombs": 0.0, "score": 0}))
    stage_end = int(end_state["stage"]) if end_state is not None else 0
    if stage_start is None:
        stage_start = stage_end
    if exit_reason == "none" and stop_reason not in FAILED_STOP_REASONS:
        exit_reason = "controller"
    return {
        "frames": int(frames),
        "steps": int(steps),
        "renders": int(renders),
        "zero_advances": int(zero_advances),
        "pixels_warmup_frames": int(pixels_warmup_frames),
        "start": start,
        "finish": finish,
        "state": end_state,
        "stage_start": int(stage_start),
        "stage_end": int(stage_end),
        "stage_clear": bool(stage_end > int(stage_start)),
        "stop_reason": str(stop_reason),
        "exit": str(exit_reason),
        "error": error,
        "action_counts": action_counts,
        "bomb_logits": bomb_logits,
        "action_sequence_sha256": action_digest.hexdigest(),
        "policy_input_sha256": obs_digest.hexdigest(),
        "wall_s": round(time.monotonic() - started, 3),
        "harness_role": hello_role,
        "tail_generated_decisions": int(
            getattr(policy, "generated_decisions", 0)),
        "shoot": {
            "pulse_period": int(period),
            "release_rule": ("release_due(i, period): last STEP frame of decision i "
                             "drops BTN_SHOOT|BTN_BOMB"),
            "releases_planned": len(release_decisions),
            "releases_applied": int(releases_applied),
            "release_decision_indices_head": release_decisions[:8],
            "shoot_frames": int(shoot_frames),
            "no_shoot_frames": int(no_shoot_frames),
            "shoot_rising_edges": int(rising_edges),
            "distinct_masks": len(mask_counts),
            "mask_trace_sha256": mask_digest.hexdigest(),
        },
        "score_at_frames": score_at_frames,
    }


# ---------------------------------------------------------------------------
# episode identity + record assembly
# ---------------------------------------------------------------------------
def policy_identity(
    checkpoint: CheckpointInfo,
    *,
    engine: str,
    engine_sha256: str,
    seed: int,
    stage: int,
    difficulty: str,
    max_frames: int,
    obs_window: str,
    stop_on_death: bool,
    shoot_pulse_period: int = SHOOT_PULSE_PERIOD,
) -> dict[str, Any]:
    """The v4.1.0 episode identity, plus ``shoot_pulse_period``.

    Every other key and value is the frozen one, so a diff of a v4.1.0 record
    against a v4.2.0 record shows the instrument (``schema``/``controller``) and
    the one extra field, not a rewritten identity.
    """

    period = check_shoot_pulse_period(shoot_pulse_period)
    check_obs_window_pulse(obs_window, period)
    spec_version = obs_spec_v3.OBS_SPEC_VERSION
    spec_digest = obs_spec_v3.obs_spec_v3_digest()
    return {
        "schema": EPISODE_SCHEMA,
        "controller": CONTROLLER,
        "checkpoint": checkpoint.path,
        "checkpoint_sha256": checkpoint.sha256,
        "checkpoint_schema": checkpoint.schema,
        "arm": checkpoint.arm,
        "arm_family": checkpoint.family,
        "model_class": checkpoint.model_class,
        "parameters": checkpoint.parameters,
        "arm_parameters_pinned": int(checkpoint.parameters_pinned
                                     or ARM_PINS[checkpoint.arm].parameters),
        "arm_bomb_head": bool(checkpoint.bomb_head),
        "arm_bomb_aux_weight": float(checkpoint.bomb_aux_weight),
        "action_rule": ("argmax over the 18 move logits; the bomb channel is never "
                        "actuated (bomb=0 for every decision) so all four arms share "
                        "one actuation rule"),
        "checkpoint_train_seed": checkpoint.seed,
        "checkpoint_epochs": checkpoint.epochs,
        "obs_spec_version": spec_version,
        "obs_spec_digest": spec_digest,
        "obs_shapes": {key: list(value) for key, value in OBS_SHAPES.items()},
        "seed": int(seed),
        "seed_role": "dev",
        "suite": "S1N",
        "stage": int(stage),
        "difficulty": difficulty,
        "max_frames": int(max_frames),
        "decision_frames": int(obs_spec_v3.DECISION_FRAMES),
        "shoot_pulse_period": period,
        "obs_window": obs_window,
        "window_alignment": _V410_window_alignment(obs_window),
        "stage_argument_semantics": "RESET stage is 0-based; S1N = stage 0 (Stage1)",
        "stop_on_death": bool(stop_on_death),
        "privilege": "deploy_pixel",
        "policy_input": ("play96x112 4-frame stack + hud 56x160 + act_hist 8x18 "
                         "one-hot of the policy's own last 8 decisions; no privileged "
                         "state"),
        "referee_state_source": "engine STATE reply after each stepped frame",
        "engine": str(engine),
        "engine_sha256": sha256_file(engine),
        "not_a_gate": True,
        "not_a_dev_score": True,
        "not_the_confirm_split": True,
    }


def _assemble_episode_record(identity: Mapping[str, Any], run: Mapping[str, Any],
                             *, bomb_head: bool,
                             no_bomb_note: str) -> dict[str, Any]:
    """The v4.1.0 record assembly, verbatim apart from the identity it is given."""

    counts = run["action_counts"]
    state = run["state"]
    start = run["start"]
    finish = run["finish"]
    record = dict(identity)
    record.update(
        frames=int(run["frames"]),
        steps=int(run["steps"]),
        renders=int(run["renders"]),
        pixels_warmup_frames=int(run["pixels_warmup_frames"]),
        deaths=float(finish["deaths"]),
        lives_end=float(finish["lives"]),
        bombs_start=float(start["bombs"]) if start else None,
        bombs_end=float(finish["bombs"]),
        bombs_used=(round(start["bombs"] - finish["bombs"], 6) if start else None),
        score=int(finish["score"]),
        score_start=int(start["score"]) if start else None,
        state_frame=int(state["frame"]) if state is not None else 0,
        gameplay_frame=int(state["gameplay_frame"]) if state is not None else 0,
        stage_start=int(run["stage_start"]),
        stage_end=int(run["stage_end"]),
        stage_clear=bool(run["stage_clear"]),
        stop_reason=str(run["stop_reason"]),
        exit=str(run["exit"]),
        actions={
            "histogram": [int(value) for value in counts],
            "decisions": int(run["steps"]),
            "action0_share": (float(counts[0] / counts.sum())
                              if counts.sum() else 0.0),
            "unique_actions": int(np.count_nonzero(counts)),
            "labels": list(ACTION_LABELS),
            "idle_definition": "candidate 0 = focus 0 + move 0 (no direction held)",
            "no_bomb": no_bomb_note,
            "bomb": _V410_bomb_block(_BombHeadFlag(bool(bomb_head)),
                                     run["bomb_logits"], run["steps"]),
        },
        action_sequence_sha256=str(run["action_sequence_sha256"]),
        policy_input_sha256=str(run["policy_input_sha256"]),
        wall_s=float(run["wall_s"]),
        harness_role=run["harness_role"],
        error=run["error"],
    )
    return record


def validate_episode_record(record: Mapping[str, Any], *,
                            expected_spec: tuple[str, str] | None = None) -> None:
    """Validate a v4.2.0 record with the **frozen** v4.1.0 validator.

    The frozen validator pins two identity *values* this instrument must not
    pretend to own (``schema`` and ``controller``).  It is therefore run on a
    shallow copy whose only difference is those two values — every other key,
    type and invariant is exactly what will be written.  The instrument's own
    identity (schema, controller, ``shoot_pulse_period``) is checked here,
    first.
    """

    if not isinstance(record, Mapping):
        raise EvalError(f"episode record must be a mapping, got {record!r}")
    if record.get("schema") != EPISODE_SCHEMA:
        raise EvalError(
            f"episode schema {record.get('schema')!r} != {EPISODE_SCHEMA!r}")
    if record.get("controller") != CONTROLLER:
        raise EvalError(
            f"episode controller {record.get('controller')!r} != {CONTROLLER!r}")
    if "shoot_pulse_period" not in record:
        raise EvalError(
            "episode record has no shoot_pulse_period: a row that does not state "
            "its pulse period cannot be compared with any other row")
    check_shoot_pulse_period(record["shoot_pulse_period"])
    unknown = sorted(set(record) - set(REQUIRED_EPISODE_FIELDS)
                     - V410_EXTRA_WRITTEN_FIELDS - set(EXTRA_EPISODE_FIELDS))
    if unknown:
        raise EvalError(
            f"episode record carries fields the v4.1.0 field set does not have: "
            f"{unknown}")
    frozen_values = {"schema": _V410.EPISODE_SCHEMA,
                     "controller": V410_CONTROLLER}
    probe = dict(record)
    for key in FROZEN_IDENTITY_KEYS:
        probe[key] = frozen_values[key]
    _V410_validate_episode_record(probe, expected_spec=expected_spec)


def run_episode(
    *,
    engine: str,
    data_dir: str,
    checkpoint: CheckpointInfo,
    policy: ProbePolicy,
    seed: int,
    stage: int,
    difficulty: str,
    max_frames: int,
    shm_name: str,
    stop_on_death: bool = False,
    timeout: float = 240.0,
    obs_window: str = "consecutive",
    shoot_pulse_period: int = SHOOT_PULSE_PERIOD,
) -> dict[str, Any]:
    """One real S1N episode under the v4.2.0 ruler (pulse included)."""

    check_seed_policy(seed)
    period = check_shoot_pulse_period(shoot_pulse_period)
    check_obs_window_pulse(obs_window, period)
    if difficulty not in DIFFICULTIES:
        raise EvalError(f"difficulty {difficulty!r} not in {list(DIFFICULTIES)}")
    if int(stage) < 0:
        raise EvalError(f"stage must be >= 0, got {stage!r}")
    if int(max_frames) <= 0:
        raise EvalError(f"max_frames must be >= 1, got {max_frames!r}")
    identity = policy_identity(
        checkpoint, engine=engine, engine_sha256=sha256_file(engine), seed=seed,
        stage=int(stage), difficulty=difficulty, max_frames=int(max_frames),
        obs_window=obs_window, stop_on_death=bool(stop_on_death),
        shoot_pulse_period=period)
    run = _run_loop(
        engine=engine, data_dir=data_dir, policy=policy, seed=int(seed),
        stage=int(stage), difficulty=difficulty, max_frames=int(max_frames),
        shm_name=shm_name, stop_on_death=bool(stop_on_death), timeout=timeout,
        obs_window=obs_window, shoot_pulse_period=period)
    record = _assemble_episode_record(
        identity, run, bomb_head=bool(checkpoint.bomb_head),
        no_bomb_note=(NO_BOMB_WITH_HEAD if checkpoint.bomb_head
                      else NO_BOMB_WITHOUT_HEAD))
    validate_episode_record(
        record, expected_spec=(obs_spec_v3.OBS_SPEC_VERSION,
                               obs_spec_v3.obs_spec_v3_digest()))
    return record


# ---------------------------------------------------------------------------
# control mode: the recorded tape through this ruler's channel
# ---------------------------------------------------------------------------
def tape_identity(
    tape: Mapping[str, Any],
    *,
    engine: str,
    seed: int,
    stage: int,
    difficulty: str,
    max_frames: int,
    obs_window: str,
    stop_on_death: bool,
    shoot_pulse_period: int = SHOOT_PULSE_PERIOD,
) -> dict[str, Any]:
    """The identity of a control run: a tape, not a policy, and it says so."""

    period = check_shoot_pulse_period(shoot_pulse_period)
    check_obs_window_pulse(obs_window, period)
    return {
        "schema": TAPE_SCHEMA,
        "controller": CONTROLLER,
        "kind": "replayed-tape-control",
        "tape": {
            "shard": tape["shard"],
            "shard_sha256": tape["shard_sha256"],
            "shard_sha256_frozen": CLEAR_SHARD_SHA256,
            "slots": int(tape["slots"]),
            "leading_decisions": int(tape["leading_decisions"]),
            "tail_decisions": int(tape["tail_decisions"]),
            "schedule_decisions": int(tape["schedule_decisions"]),
            "last_recorded_decision_frame": int(
                tape["last_recorded_decision_frame"]),
            "loader": "touhou_rl.v420.rl.load_clear_schedule",
        },
        "seed": int(seed),
        "stage": int(stage),
        "difficulty": difficulty,
        "max_frames": int(max_frames),
        "decision_frames": int(obs_spec_v3.DECISION_FRAMES),
        "shoot_pulse_period": period,
        "obs_window": obs_window,
        "window_alignment": _V410_window_alignment(obs_window),
        "stop_on_death": bool(stop_on_death),
        "policy_input": ("none: the action is the recorded teacher tape, the "
                         "observations are read but never acted on"),
        "action_rule": ("STEP mask = gym_actions.cand_to_mask(tape_candidate, 0); "
                        "the decision's last STEP frame drops BTN_SHOOT|BTN_BOMB "
                        "every shoot_pulse_period decisions"),
        "referee_state_source": "engine STATE reply after each stepped frame",
        "engine": str(engine),
        "engine_sha256": sha256_file(engine),
        "not_a_gate": True,
        "not_a_policy_result": True,
        "not_the_confirm_split": True,
    }


def _assemble_tape_record(identity: Mapping[str, Any], run: Mapping[str, Any]
                          ) -> dict[str, Any]:
    counts = run["action_counts"]
    state = run["state"]
    start = run["start"]
    finish = run["finish"]
    record = dict(identity)
    record.update(
        frames=int(run["frames"]),
        decisions=int(run["steps"]),
        renders=int(run["renders"]),
        pixels_warmup_frames=int(run["pixels_warmup_frames"]),
        deaths=float(finish["deaths"]),
        lives_end=float(finish["lives"]),
        score=int(finish["score"]),
        score_start=int(start["score"]) if start else None,
        state_frame=int(state["frame"]) if state is not None else 0,
        gameplay_frame=int(state["gameplay_frame"]) if state is not None else 0,
        stage_start=int(run["stage_start"]),
        stage_end=int(run["stage_end"]),
        stage_clear=bool(run["stage_clear"]),
        stop_reason=str(run["stop_reason"]),
        exit=str(run["exit"]),
        action_histogram=[int(value) for value in counts],
        tail_generated_decisions=int(run["tail_generated_decisions"]),
        action_sequence_sha256=str(run["action_sequence_sha256"]),
        observed_input_sha256=str(run["policy_input_sha256"]),
        score_at_frames={str(key): int(value)
                         for key, value in run["score_at_frames"].items()},
        shoot=dict(run["shoot"]),
        wall_s=float(run["wall_s"]),
        harness_role=run["harness_role"],
        error=run["error"],
    )
    return record


def validate_tape_record(record: Mapping[str, Any]) -> None:
    """Fail closed on a control record that cannot support the claim it makes."""

    if record.get("schema") != TAPE_SCHEMA:
        raise EvalError(
            f"tape schema {record.get('schema')!r} != {TAPE_SCHEMA!r}")
    if record.get("controller") != CONTROLLER:
        raise EvalError(
            f"tape controller {record.get('controller')!r} != {CONTROLLER!r}")
    if record.get("kind") != "replayed-tape-control":
        raise EvalError(f"unexpected tape kind {record.get('kind')!r}")
    period = check_shoot_pulse_period(record.get("shoot_pulse_period"))
    check_obs_window_pulse(str(record.get("obs_window")), period)
    if record.get("not_a_gate") is not True:
        raise EvalError("tape record must be labelled not_a_gate=True")
    if record.get("not_a_policy_result") is not True:
        raise EvalError("tape record must be labelled not_a_policy_result=True")
    for key in ("frames", "decisions", "max_frames", "stage", "stage_start",
                "stage_end", "score"):
        if isinstance(record.get(key), bool) or not isinstance(record.get(key), int):
            raise EvalError(f"tape field {key} must be an int, got {record.get(key)!r}")
    for key in ("deaths", "wall_s"):
        if isinstance(record.get(key), bool) or not isinstance(
                record.get(key), (int, float)):
            raise EvalError(
                f"tape field {key} must be a number, got {record.get(key)!r}")
    if record["frames"] < 0 or record["frames"] > record["max_frames"]:
        raise EvalError(
            f"tape frames {record['frames']} outside [0, {record['max_frames']}]")
    if record["stage_clear"] is not (record["stage_end"] > record["stage_start"]):
        raise EvalError(
            "tape stage_clear disagrees with the stage counter: "
            f"{record['stage_start']} -> {record['stage_end']}")
    if record["stage_clear"] and record["stop_reason"] != "stage_clear":
        raise EvalError(
            f"tape cleared the stage but stopped as {record['stop_reason']!r}")
    if record["stop_reason"] not in VALID_STOP_REASONS:
        raise EvalError(
            f"tape stop_reason {record['stop_reason']!r} not in "
            f"{sorted(VALID_STOP_REASONS)}")
    if record["exit"] not in VALID_EXITS:
        raise EvalError(f"tape exit {record['exit']!r} not in {sorted(VALID_EXITS)}")
    histogram = record.get("action_histogram")
    if (not isinstance(histogram, list) or len(histogram) != N_ACTIONS
            or any((not isinstance(value, int) or isinstance(value, bool)
                    or value < 0) for value in histogram)):
        raise EvalError(f"tape action_histogram must be {N_ACTIONS} counts")
    if sum(histogram) != record["decisions"]:
        raise EvalError(
            f"tape action histogram sums to {sum(histogram)}, decisions is "
            f"{record['decisions']}")
    shoot = record.get("shoot")
    if not isinstance(shoot, Mapping):
        raise EvalError("tape record has no shoot block")
    if int(shoot.get("pulse_period", -1)) != period:
        raise EvalError(
            f"tape shoot.pulse_period {shoot.get('pulse_period')!r} != the record's "
            f"{period}")
    for key in ("releases_planned", "releases_applied", "shoot_frames",
                "no_shoot_frames", "shoot_rising_edges", "distinct_masks"):
        value = shoot.get(key)
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise EvalError(
                f"tape shoot.{key} must be a non-negative int, got {value!r}")
    if shoot["releases_applied"] > shoot["releases_planned"]:
        raise EvalError(
            "tape applied more releases than it planned: "
            f"{shoot['releases_applied']} > {shoot['releases_planned']}")
    counted = (shoot["shoot_frames"] + shoot["no_shoot_frames"]
               + record["pixels_warmup_frames"])
    if counted != record["frames"]:
        raise EvalError(
            f"tape SHOOT frame accounting is incomplete: "
            f"{shoot['shoot_frames']} + {shoot['no_shoot_frames']} + warmup "
            f"{record['pixels_warmup_frames']} != frames {record['frames']}")
    if int(shoot["no_shoot_frames"]) == 0 and int(shoot["releases_applied"]) != 0:
        raise EvalError("tape released frames but counted no un-shot frame")
    ceiling = expected_release_decisions(record["decisions"], period)
    if shoot["releases_applied"] > ceiling:
        raise EvalError(
            f"tape applied {shoot['releases_applied']} releases, the schedule "
            f"allows at most {ceiling} for {record['decisions']} decisions at "
            f"period {period}")
    frames = record.get("score_at_frames")
    if not isinstance(frames, Mapping):
        raise EvalError("tape record has no score_at_frames")
    for key, value in frames.items():
        if not str(key).isdigit():
            raise EvalError(f"tape score_at_frames key {key!r} is not a frame index")
        if isinstance(value, bool) or not isinstance(value, int):
            raise EvalError(
                f"tape score_at_frames[{key!r}] must be an int, got {value!r}")
        if int(key) > record["frames"]:
            raise EvalError(
                f"tape score_at_frames[{key}] is beyond frames {record['frames']}")
    error = record.get("error")
    if error is not None and not isinstance(error, str):
        raise EvalError(f"tape error must be None or str, got {error!r}")
    if record["stop_reason"] in FAILED_STOP_REASONS and not error:
        raise EvalError(
            f"tape stop_reason {record['stop_reason']!r} must carry its error")
    if record["stop_reason"] not in FAILED_STOP_REASONS and error is not None:
        raise EvalError(
            f"tape ended {record['stop_reason']!r} but carries error {error!r}")


def run_tape(
    *,
    engine: str,
    data_dir: str,
    shard: str | Path = DEFAULT_CLEAR_SHARD,
    tail_decisions: int = CLEAR_TAIL_DECISIONS,
    seed: int | None = None,
    stage: int,
    difficulty: str,
    max_frames: int,
    shm_name: str,
    stop_on_death: bool = False,
    timeout: float = 240.0,
    obs_window: str = "consecutive",
    shoot_pulse_period: int = SHOOT_PULSE_PERIOD,
    score_trace_frames: Sequence[int] = (),
) -> dict[str, Any]:
    """Replay the recorded clear tape through this ruler's channel.

    Same loop, same ``cand_to_mask``, same pulse rule as
    :func:`run_episode`; the action source is the tape.  This is the ruler's
    positive/negative control, not a policy evaluation.
    """

    period = check_shoot_pulse_period(shoot_pulse_period)
    check_obs_window_pulse(obs_window, period)
    if difficulty not in DIFFICULTIES:
        raise EvalError(f"difficulty {difficulty!r} not in {list(DIFFICULTIES)}")
    if int(stage) < 0:
        raise EvalError(f"stage must be >= 0, got {stage!r}")
    if int(max_frames) <= 0:
        raise EvalError(f"max_frames must be >= 1, got {max_frames!r}")
    tape = load_clear_tape(shard, tail_decisions=tail_decisions)
    resolved_seed = int(tape["seed"] if seed is None else seed)
    policy = TapePolicy(tape["candidates"])
    identity = tape_identity(
        tape, engine=engine, seed=resolved_seed, stage=int(stage),
        difficulty=difficulty, max_frames=int(max_frames), obs_window=obs_window,
        stop_on_death=bool(stop_on_death), shoot_pulse_period=period)
    run = _run_loop(
        engine=engine, data_dir=data_dir, policy=policy, seed=resolved_seed,
        stage=int(stage), difficulty=difficulty, max_frames=int(max_frames),
        shm_name=shm_name, stop_on_death=bool(stop_on_death), timeout=timeout,
        obs_window=obs_window, shoot_pulse_period=period,
        score_trace_frames=score_trace_frames)
    record = _assemble_tape_record(identity, run)
    validate_tape_record(record)
    return record


# ---------------------------------------------------------------------------
# summary (explicitly not a result)
# ---------------------------------------------------------------------------
PULSE_LIMIT = (
    "The SHOOT release frame is this instrument's only difference from the "
    "v4.1.0 ruler: one frame of every shoot_pulse_period decisions carries "
    "mask & ~(BTN_SHOOT|BTN_BOMB) so the engine sees the rising edge it needs. "
    "A row written by tools/rl/v420_eval_shoot.py is NOT comparable with a "
    "v4.1.0 row (tools/rl/v410_student_eval.py): re-run, never mix.")
PULSE_NOT_CLAIMED = (
    "not comparable with a v4.1.0 (un-pulsed) evaluator row",
)


def summarise(records: Sequence[Mapping[str, Any]], *, checkpoint: CheckpointInfo,
              seeds: Sequence[int], engine: str, engine_sha256: str,
              stage: int, difficulty: str, max_frames: int, stop_on_death: bool,
              obs_window: str, argv: Sequence[str], device: str,
              shoot_pulse_period: int = SHOOT_PULSE_PERIOD) -> dict[str, Any]:
    """The per-arm payload: the frozen v4.1.0 summary plus one field.

    The body is produced by the frozen ``summarise`` (so every field the v4.1.0
    tool writes is present with the same meaning); this ruler only replaces the
    instrument identity and adds ``shoot_pulse_period``.
    """

    period = check_shoot_pulse_period(shoot_pulse_period)
    summary = _V410.summarise(
        records, checkpoint=checkpoint, seeds=seeds, engine=str(engine),
        engine_sha256=str(engine_sha256), stage=int(stage),
        difficulty=difficulty, max_frames=int(max_frames),
        stop_on_death=bool(stop_on_death), obs_window=obs_window,
        argv=argv, device=str(device))
    summary["schema"] = SUMMARY_SCHEMA
    summary["wp"] = "T08"
    summary["version"] = "4.2.0"
    summary["tool"] = CONTROLLER
    summary["command"] = " ".join(["python", CONTROLLER, *map(str, argv)])
    summary["shoot_pulse_period"] = period
    summary["limits"] = list(summary["limits"]) + [PULSE_LIMIT]
    summary["not_claimed"] = list(summary["not_claimed"]) + list(PULSE_NOT_CLAIMED)
    return summary


def write_json(path: str | Path, payload: Mapping[str, Any]) -> Path:
    out_path = Path(path)
    if out_path.parent and not out_path.parent.exists():
        out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
                        encoding="utf-8")
    return out_path


# ---------------------------------------------------------------------------
# merge: refuse mixed tables
# ---------------------------------------------------------------------------
def check_same_pulse_period(periods: Sequence[Any]) -> int:
    """All inputs must come from one pulse period; return it.

    This is the mixed-table refusal: a table that pools rows produced with
    different pulse periods is not a measurement of anything.
    """

    values = [check_shoot_pulse_period(period) for period in periods]
    if not values:
        raise EvalError("no shoot_pulse_period to compare")
    if len(set(values)) != 1:
        raise EvalError(
            f"refusing to merge summaries with different shoot_pulse_period "
            f"values: {sorted(set(values))}; rows produced by different pulse "
            f"periods are not comparable (re-run, never mix)")
    return values[0]


def load_arm_summary(path: str | Path) -> dict[str, Any]:
    """Read one per-arm v4.2.0 ``--out`` JSON; fail closed on any drift.

    A v4.1.0 summary is refused *because* it has no ``shoot_pulse_period``: it
    was produced by the un-pulsed instrument and mixing it in would be exactly
    the mixed table this ruler refuses.
    """

    resolved = Path(path)
    if not resolved.is_file():
        raise EvalError(f"summary does not exist: {resolved}")
    try:
        payload = json.loads(resolved.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001 - any decode failure is a refusal
        raise EvalError(
            f"summary {resolved} is not valid JSON: {type(exc).__name__}: {exc}") from exc
    if not isinstance(payload, dict):
        raise EvalError(f"summary {resolved} must be a JSON object")
    if payload.get("schema") != SUMMARY_SCHEMA:
        raise EvalError(
            f"summary {resolved} schema {payload.get('schema')!r} != "
            f"{SUMMARY_SCHEMA!r}; this merge reads tools/rl/v420_eval_shoot.py "
            f"output only (a v4.1.0 summary has no shoot_pulse_period and is not "
            f"comparable)")
    if payload.get("tool") != CONTROLLER:
        raise EvalError(
            f"summary {resolved} tool {payload.get('tool')!r} != {CONTROLLER!r}")
    if "shoot_pulse_period" not in payload:
        raise EvalError(
            f"summary {resolved} has no shoot_pulse_period; refusing an "
            f"un-identified instrument")
    period = check_shoot_pulse_period(payload["shoot_pulse_period"])
    checkpoint = payload.get("checkpoint")
    if not isinstance(checkpoint, Mapping):
        raise EvalError(f"summary {resolved} has no checkpoint block")
    arm = str(checkpoint.get("arm") or "")
    if arm not in ARM_PINS:
        raise EvalError(
            f"summary {resolved} arm {arm!r} is not one of {list(ARM_PINS)}")
    episodes = payload.get("episodes")
    if not isinstance(episodes, list) or not episodes:
        raise EvalError(f"summary {resolved} has no episodes")
    if len(episodes) > MAX_SEEDS:
        raise EvalError(
            f"summary {resolved} carries {len(episodes)} episodes, the cap is "
            f"{MAX_SEEDS}")
    for record in episodes:
        if not isinstance(record, Mapping):
            raise EvalError(f"summary {resolved} has a non-dict episode")
        if record.get("arm") != arm:
            raise EvalError(
                f"summary {resolved} episode arm {record.get('arm')!r} != "
                f"checkpoint arm {arm!r}")
        validate_episode_record(record)
        if int(record["shoot_pulse_period"]) != period:
            raise EvalError(
                f"summary {resolved} episode seed {record.get('seed')!r} carries "
                f"shoot_pulse_period {record['shoot_pulse_period']!r}, the summary "
                f"says {period!r}: a file may not mix periods")
    payload["_source_path"] = str(resolved)
    payload["_source_sha256"] = sha256_file(resolved)
    payload["_source_period"] = period
    return payload


def build_arms_summary(paths: Sequence[str | Path], *,
                       argv: Sequence[str]) -> dict[str, Any]:
    """Merge per-arm summaries into ``v420-eval-shoot-arms/1`` (fail closed).

    Refusals, in order: duplicate arms, **different ``shoot_pulse_period``
    values**, mixed engines/obs specs/suites/seed lists, and an arm whose
    episode seeds differ from the requested list.
    """

    if not paths:
        raise EvalError("--merge-summaries needs at least one summary")
    summaries: list[dict[str, Any]] = []
    by_arm: dict[str, dict[str, Any]] = {}
    for path in paths:
        summary = load_arm_summary(path)
        by_arm[str(summary["checkpoint"]["arm"])] = summary
        summaries.append(summary)
    period = check_same_pulse_period([summary["_source_period"]
                                      for summary in summaries])
    if len(by_arm) != len(summaries):
        seen: dict[str, str] = {}
        for summary in summaries:
            arm = str(summary["checkpoint"]["arm"])
            if arm in seen:
                raise EvalError(
                    f"arm {arm} appears in two summaries ({seen[arm]} and "
                    f"{summary['_source_path']}); merge one run per arm")
            seen[arm] = summary["_source_path"]

    reference = summaries[0]
    for summary in summaries[1:]:
        for key in ("engine", "obs_spec", "suite", "seed_policy"):
            left = _comparable(reference, key)
            right = _comparable(summary, key)
            if key == "seed_policy":
                left = left.get("seeds_requested")
                right = right.get("seeds_requested")
            if left != right:
                raise EvalError(
                    f"summaries disagree on {key}: {summary['_source_path']} is "
                    f"not comparable with {reference['_source_path']}")
    seeds = [int(seed) for seed in
             (reference.get("seed_policy") or {}).get("seeds_requested") or []]
    if not seeds:
        raise EvalError(
            f"summary {reference['_source_path']} has no seed_policy.seeds_requested")
    for seed in seeds:
        check_seed_policy(seed)
    if len(set(seeds)) != len(seeds):
        raise EvalError("the merged seed list has duplicates")

    arm_order = [arm for arm in ARM_PINS if arm in by_arm]
    episodes_by_arm: dict[str, list[dict[str, Any]]] = {}
    for arm in arm_order:
        records = sorted((dict(record) for record in by_arm[arm]["episodes"]),
                         key=lambda record: int(record["seed"]))
        if [int(record["seed"]) for record in records] != seeds:
            raise EvalError(
                f"arm {arm} covered seeds {[int(record['seed']) for record in records]}, "
                f"the merged list is {seeds}")
        episodes_by_arm[arm] = records

    all_records = [record for arm in arm_order for record in episodes_by_arm[arm]]
    failed = [record for record in all_records
              if record["stop_reason"] in FAILED_STOP_REASONS]
    clears = int(sum(1 for record in all_records if record["stage_clear"]))
    arms = {arm: summarise_arm(episodes_by_arm[arm], arm=arm) for arm in arm_order}
    checkpoints = {arm: dict(by_arm[arm]["checkpoint"]) for arm in arm_order}
    return {
        "schema": ARMS_SUMMARY_SCHEMA,
        "kind": "dev-arms-descriptive",
        "wp": "T08",
        "version": "4.2.0",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "tool": CONTROLLER,
        "command": " ".join(["python", CONTROLLER, *map(str, argv)]),
        "argv": [str(value) for value in argv],
        "python": platform.python_version(),
        "torch": torch.__version__,
        "device": reference.get("device"),
        "platform": platform.platform(),
        "shoot_pulse_period": period,
        "source_summaries": [
            {
                "path": summary["_source_path"],
                "sha256": summary["_source_sha256"],
                "arm": str(summary["checkpoint"]["arm"]),
                "exit_code": summary.get("exit_code"),
                "episodes": len(summary["episodes"]),
                "shoot_pulse_period": summary["_source_period"],
                "checkpoint": dict(summary["checkpoint"]),
                "aggregate": dict(summary.get("aggregate") or {}),
            }
            for summary in summaries
        ],
        "checkpoints": checkpoints,
        "engine": dict(reference["engine"]),
        "obs_spec": dict(reference["obs_spec"]),
        "suite": dict(reference["suite"]),
        "seed_policy": {
            "allowed": reference["seed_policy"].get("allowed"),
            "refused": reference["seed_policy"].get("refused"),
            "seeds_requested": seeds,
            "all_dev": True,
        },
        "arm_order": arm_order,
        "arms": arms,
        "episodes": episodes_by_arm,
        "aggregate": {
            "arms": len(arm_order),
            "complete_arm_matrix": len(arm_order) == len(ARM_PINS),
            "n_episodes": len(all_records),
            "n_measured": len(all_records) - len(failed),
            "clears": clears,
            "clear_rate": (float(clears) / len(all_records) if all_records else None),
            "failed_episodes": len(failed),
            "note": "descriptive only: not a development score, not a gate, and "
                    "the clear count is not a pass rate",
        },
        "verdict": {
            "what_this_is": "descriptive multi-arm development run under the "
                            "v4.2.0 SHOOT-pulse ruler",
            "is_a_gate": False,
            "is_a_development_score": False,
            "is_a_pass_rate": False,
            "is_a_g410_2_measurement": False,
            "conclusion_allowed": False,
        },
        "limits": [_V410.LIMITS[0], PULSE_LIMIT],
        "not_claimed": list(_V410.NOT_CLAIMED) + list(PULSE_NOT_CLAIMED),
        "exit_code": (1 if failed else 0),
    }


def _comparable(summary: Mapping[str, Any], key: str) -> Any:
    value = summary.get(key)
    return json.loads(json.dumps(value, ensure_ascii=False, sort_keys=True))


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--engine",
                        help="th08-modern binary (rl_v3 build) run in the env role")
    parser.add_argument("--data-dir",
                        help="private engine data directory (never /root/v400-data)")
    parser.add_argument("--checkpoint",
                        help="v410 BC checkpoint (.pt) to evaluate; the arm is read "
                             "from the checkpoint (B0/B1/B2/B3)")
    parser.add_argument("--seeds", default="1000,1001",
                        help="dev seeds only: '1000,1001' or '1000-1004' "
                             "(allowed 1000-1099; confirm 60000-60199 and corpus "
                             "1-20 are refused)")
    parser.add_argument("--stage", type=int, default=0,
                        help="RESET stage argument (0-based); S1N = 0")
    parser.add_argument("--difficulty", default="normal", choices=DIFFICULTIES)
    parser.add_argument("--max-frames", type=int, default=DEFAULT_MAX_FRAMES,
                        help="19887 = human_reference cap for S1N (frozen)")
    parser.add_argument("--stop-on-death", action="store_true",
                        help="end the episode on the first death (G1's rule)")
    parser.add_argument("--obs-window", choices=OBS_WINDOWS, default="consecutive",
                        help="'consecutive' renders every game frame so the 4-frame "
                             "stack matches the training window (default); 'strided' "
                             "is refused because it cannot carry the release frame")
    parser.add_argument("--device", default="cpu",
                        help="torch device for the policy (cpu or cuda)")
    parser.add_argument("--timeout", type=float, default=240.0,
                        help="per-request harness timeout in seconds")
    parser.add_argument("--shm-prefix", default="v420shoot",
                        help="shared-memory name prefix for the episodes")
    parser.add_argument("--shoot-pulse-period", type=int, default=SHOOT_PULSE_PERIOD,
                        help="one SHOOT release frame every N decisions (>= 1; 0 is "
                             "refused; default 48 = the training value)")
    parser.add_argument("--replay-tape", action="store_true",
                        help="control mode: replay the recorded clear tape through "
                             "this ruler's channel instead of evaluating a checkpoint")
    parser.add_argument("--shard", default=DEFAULT_CLEAR_SHARD,
                        help="recorded clear tape for --replay-tape (sha256-pinned)")
    parser.add_argument("--tail", type=int, default=CLEAR_TAIL_DECISIONS,
                        help="tail decisions repeated after the tape ends")
    parser.add_argument("--score-trace-frames", default="",
                        help="comma-separated frame indices whose score the tape "
                             "control records (e.g. '13195,13272')")
    parser.add_argument("--merge-summaries", nargs="+", default=None, metavar="JSON",
                        help="merge per-arm --out JSONs into one "
                             "v420-eval-shoot-arms/1 payload (no engine is "
                             "started); refuses mixed shoot_pulse_period values")
    parser.add_argument("--out", required=True,
                        help="output JSON path")
    return parser


def _parse_frames(spec: str) -> tuple[int, ...]:
    values: list[int] = []
    for piece in str(spec or "").split(","):
        text = piece.strip()
        if not text:
            continue
        if not text.isdigit():
            raise EvalError(f"score trace frame {text!r} is not a frame index")
        values.append(int(text))
    return tuple(values)


def _refuse(message: Any) -> int:
    print(f"v420_eval_shoot: refused: {message}", file=sys.stderr, flush=True)
    return 2


def main(argv: list[str] | None = None) -> int:
    recorded_argv = list(sys.argv[1:] if argv is None else argv)
    args = build_parser().parse_args(recorded_argv)

    # A period of 0 is refused in *every* mode, including a merge that would not
    # have used it: there is no invocation of this tool where "pulse off" is a
    # legal state.
    try:
        period = check_shoot_pulse_period(args.shoot_pulse_period)
    except EvalError as exc:
        return _refuse(exc)

    # ---- merge mode: no engine, no checkpoint, one pulse period -----------
    if args.merge_summaries:
        try:
            if args.engine or args.data_dir or args.checkpoint or args.replay_tape:
                raise EvalError(
                    "--merge-summaries cannot be combined with --engine/--data-dir/"
                    "--checkpoint/--replay-tape")
            merged = build_arms_summary(args.merge_summaries, argv=recorded_argv)
        except EvalError as exc:
            return _refuse(exc)
        out_path = write_json(args.out, merged)
        print(json.dumps(merged["aggregate"], indent=2, ensure_ascii=False),
              flush=True)
        print(f"wrote {out_path} (exit {merged['exit_code']})", flush=True)
        return int(merged["exit_code"])

    # ---- fail closed *before* any engine process exists -------------------
    try:
        check_obs_window_pulse(args.obs_window, period)
        if int(args.max_frames) <= 0:
            raise EvalError(f"--max-frames must be >= 1, got {args.max_frames!r}")
        if int(args.stage) < 0:
            raise EvalError(f"--stage must be >= 0, got {args.stage!r}")
        trace_frames = _parse_frames(args.score_trace_frames)
        if not args.engine:
            raise EvalError("--engine is required (or use --merge-summaries)")
        engine = Path(args.engine)
        if not engine.is_file():
            raise EvalError(f"engine binary does not exist: {engine}")
        if not args.data_dir:
            raise EvalError("--data-dir is required (or use --merge-summaries)")
        data_dir = Path(args.data_dir)
        if not data_dir.is_dir():
            raise EvalError(f"data dir does not exist: {data_dir}")
        engine_sha256 = sha256_file(engine)
        if args.replay_tape:
            if args.checkpoint:
                raise EvalError("--replay-tape cannot be combined with --checkpoint")
            if args.stop_on_death:
                raise EvalError(
                    "--replay-tape cannot use --stop-on-death: the control compares "
                    "whole episodes and a first-death stop would change the ruler")
            tape = load_clear_tape(args.shard, tail_decisions=args.tail)
            print(json.dumps({
                "mode": "replay-tape",
                "tape": {key: value for key, value in tape.items()
                         if key != "candidates"},
                "shoot_pulse_period": period,
                "suite": {"stage": args.stage, "difficulty": args.difficulty,
                          "max_frames": args.max_frames,
                          "stop_on_death": False,
                          "obs_window": args.obs_window},
                "engine_sha256": engine_sha256,
                "not_a_policy_result": True,
            }, ensure_ascii=False), flush=True)
            seed = int(tape["seed"])
            record = run_tape(
                engine=str(engine), data_dir=str(data_dir), shard=args.shard,
                tail_decisions=int(args.tail), seed=seed, stage=int(args.stage),
                difficulty=str(args.difficulty), max_frames=int(args.max_frames),
                shm_name=(f"{args.shm_prefix}-tape-{os.getpid()}-"
                          f"{int(time.time() * 1000) % 100000}"),
                stop_on_death=False, timeout=float(args.timeout),
                obs_window=str(args.obs_window), shoot_pulse_period=period,
                score_trace_frames=trace_frames)
            out_path = write_json(args.out, record)
            print(json.dumps({
                "mode": "replay-tape",
                "shoot_pulse_period": period,
                "stage_clear": record["stage_clear"],
                "frames": record["frames"],
                "score": record["score"],
                "stop_reason": record["stop_reason"],
                "exit": record["exit"],
                "deaths": record["deaths"],
                "score_at_frames": record["score_at_frames"],
                "shoot": record["shoot"],
                "out": str(out_path),
            }, indent=2, ensure_ascii=False), flush=True)
            return 0 if record["stop_reason"] not in FAILED_STOP_REASONS else 1
        seeds = parse_seeds(args.seeds)
        if not args.checkpoint:
            raise EvalError("--checkpoint is required (or use --merge-summaries)")
        checkpoint, model = load_v410_checkpoint(args.checkpoint, device=args.device)
        policy = ProbePolicy(model, device=args.device)
    except EvalError as exc:
        return _refuse(exc)

    print(json.dumps({
        "checkpoint": checkpoint.as_json(),
        "seeds": seeds,
        "seed_policy": f"dev only {DEV_SEEDS[0]}-{DEV_SEEDS[1]}",
        "engine_sha256": engine_sha256,
        "shoot_pulse_period": period,
        "shoot_release": ("one frame of every %d decisions carries "
                          "mask & ~(BTN_SHOOT|BTN_BOMB)" % period),
        "suite": {"stage": args.stage, "difficulty": args.difficulty,
                  "max_frames": args.max_frames,
                  "stop_on_death": bool(args.stop_on_death),
                  "obs_window": args.obs_window},
        "not_a_gate": True,
        "not_a_development_score": True,
    }, ensure_ascii=False), flush=True)

    records: list[dict[str, Any]] = []
    for seed in seeds:
        shm_name = (f"{args.shm_prefix}-{os.getpid()}-{seed}-"
                    f"{int(time.time() * 1000) % 100000}")
        record = run_episode(
            engine=str(engine),
            data_dir=str(data_dir),
            checkpoint=checkpoint,
            policy=policy,
            seed=seed,
            stage=int(args.stage),
            difficulty=str(args.difficulty),
            max_frames=int(args.max_frames),
            shm_name=shm_name,
            stop_on_death=bool(args.stop_on_death),
            timeout=float(args.timeout),
            obs_window=str(args.obs_window),
            shoot_pulse_period=period,
        )
        records.append(record)
        print(json.dumps({key: record.get(key) for key in
                          ("arm", "seed", "frames", "steps", "deaths",
                           "stop_reason", "stage_clear", "stage_start", "stage_end",
                           "score", "wall_s", "harness_role", "error",
                           "shoot_pulse_period")},
                         ensure_ascii=False), flush=True)

    summary = summarise(
        records,
        checkpoint=checkpoint,
        seeds=seeds,
        engine=str(engine),
        engine_sha256=engine_sha256,
        stage=int(args.stage),
        difficulty=str(args.difficulty),
        max_frames=int(args.max_frames),
        stop_on_death=bool(args.stop_on_death),
        obs_window=str(args.obs_window),
        argv=recorded_argv,
        device=str(args.device),
        shoot_pulse_period=period,
    )
    failed = [record for record in records
              if record["stop_reason"] in FAILED_STOP_REASONS]
    summary["exit_code"] = (1 if failed else 0)
    out_path = write_json(args.out, summary)
    print(json.dumps(summary["aggregate"], indent=2, ensure_ascii=False), flush=True)
    print(json.dumps(summary["arm_summary"], indent=2, ensure_ascii=False), flush=True)
    print(f"wrote {out_path} (exit {summary['exit_code']})", flush=True)
    return int(summary["exit_code"])


if __name__ == "__main__":
    raise SystemExit(main())
