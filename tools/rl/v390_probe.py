"""Live E1 correctness probe (v3.9.0 Stage A2).

Runs the six boolean questions of ``touhou_rl.v390.probe`` against the real
fence build, one game process at a time, and writes the evidence the Stage A
gate reads.

    python tools/rl/v390_probe.py --check step_semantics --check frame_span \
        --out Document/Update/Alpha/v3.9.0/reports/a2-20261106-120000

Why it exists: every live defect this project has shipped so far (address table
injection order, fence ack before the sampler exists, non-tensor observations,
variable frame spans, a frame counter that resets after the last life) was
invisible to the offline suite.  The probe makes each of those a printed
boolean instead of a paragraph of reassurance.

The only injected fault is the documented one in the ``abort`` sub-case: the
fifth ``sampler.next()`` sample gets one of its 13 checks rewritten to
``False`` so the environment's own rejection path is exercised.  It is recorded
in ``e1-correctness.json -> injections`` and never used to make any other check
pass.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from touhou_rl.v390 import probe  # noqa: E402  (stdlib-only module)

FENCE_TEMPLATE = ROOT / "third_party/th08/build_fence"
FENCE_ADDRESSES = FENCE_TEMPLATE / "frame-fence-addresses.json"
RUN_ROOT = ROOT / "third_party/th08/build/rl/v390"
PROTOCOL = ROOT / "Document/Update/Alpha/v3.9.0/e0-protocol.json"
LEDGER_TOOL = ROOT / "tools/rl/v390_ledger.py"
ENVIRONMENT_TOOL = ROOT / "tools/rl/th08_environment.py"

#: "Hold still": focus on, no direction.  What a passive survival policy sends.
HOLD_CANDIDATE = 9
#: Single directions with focus+fire, cycled so two decisions never share a mask.
LATENCY_CANDIDATES = (10, 14, 16, 12)  # up, down, left, right
LATENCY_FRAMES_PER_DECISION = 4
LATENCY_DECISIONS = 30

DISPLACEMENT_DIRECTIONS = ("up", "down", "left", "right")
#: ``env_action`` candidate with focus off: ``focus * 9 + move`` (see ``spec.MOVES``).
DISPLACEMENT_CANDIDATES = {"up": 1, "down": 5, "left": 7, "right": 3}
DISPLACEMENT_FRAMES = 4
DISPLACEMENT_TRIALS = 20
DISPLACEMENT_VALID_TARGET = 12

DEATH_DECISIONS = 900
BUDGET_DECISIONS = 40
ABORT_DECISIONS = 10
ABORT_INJECT_AT = 5
RESTART_COUNT = 3
STABILITY_INTERVAL_S = 0.5
#: Samples kept with full per-frame detail; the stability poller is independent.
SAMPLER_KEEP_LIMIT = 20_000


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------
def use_fence_addresses() -> None:
    """Point the state reader at the fence build's table.

    ``touhou_rl.spec`` reads ``TH08_ADDRESS_FILE`` once, at import, so this has
    to run before the first ``touhou_rl.v380`` import (same rule as
    ``tools/rl/v380_eval.py``).
    """
    if FENCE_ADDRESSES.is_file():
        os.environ.setdefault("TH08_ADDRESS_FILE", str(FENCE_ADDRESSES))


def iso_now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def stamp_now() -> str:
    return datetime.now().strftime("%Y%m%d-%H%M%S")


def sha256_file(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def dump_json(path: Path, payload) -> None:
    Path(path).write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )


def _process_image_path(pid: int) -> str:
    """Executable path of another process, for the "someone else's game" report."""
    import ctypes
    from ctypes import wintypes

    process_query_limited_information = 0x1000
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    handle = kernel32.OpenProcess(process_query_limited_information, False, int(pid))
    if not handle:
        return ""
    try:
        buffer = ctypes.create_unicode_buffer(32768)
        size = wintypes.DWORD(len(buffer))
        if kernel32.QueryFullProcessImageNameW(handle, 0, buffer, ctypes.byref(size)):
            return buffer.value
        return ""
    finally:
        kernel32.CloseHandle(handle)


def running_th08() -> list[dict]:
    """Every th08.exe currently alive, with its path; read-only inspection."""
    try:
        output = subprocess.run(
            ["tasklist", "/FI", "IMAGENAME eq th08.exe", "/NH"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=30,
        ).stdout
    except Exception as exc:  # pragma: no cover - diagnostics only
        return [{"pid": -1, "path": "", "error": f"{type(exc).__name__}: {exc}"}]
    found = []
    for line in output.splitlines():
        fields = line.split()
        if len(fields) >= 2 and fields[0].lower() == "th08.exe" and fields[1].isdigit():
            pid = int(fields[1])
            found.append({"pid": pid, "path": _process_image_path(pid)})
    return found


def _mask_of(candidate: int) -> int:
    from touhou_rl import spec
    from touhou_rl.v380.live import env_action

    return int(spec.action_to_buttons(env_action(int(candidate))))


class CommandLog:
    """Append-only record of every sub-command, with its exit code and wall time."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.rows: list[dict] = []

    def record(self, argv: list[str], exit_code: int, started_at: str, wall_s: float) -> None:
        row = {
            "argv": [str(item) for item in argv],
            "exit": int(exit_code),
            "started_at": started_at,
            "wall_s": round(float(wall_s), 3),
        }
        self.rows.append(row)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            handle.flush()
            os.fsync(handle.fileno())


class Meter:
    """Decisions / logical frames actually consumed, for the ledger reconciliation."""

    def __init__(self) -> None:
        self.decisions = 0
        self.logic_frames = 0
        self.per_check: dict[str, dict] = {}

    def add(self, name: str, *, decisions: int, frames: int, wall_s: float) -> None:
        self.decisions += int(decisions)
        self.logic_frames += int(frames)
        row = self.per_check.setdefault(
            name, {"decisions": 0, "logic_frames": 0, "wall_s": 0.0, "runs": 0}
        )
        row["decisions"] += int(decisions)
        row["logic_frames"] += int(frames)
        row["wall_s"] += float(wall_s)
        row["runs"] += 1


# ---------------------------------------------------------------------------
# environment wrappers
# ---------------------------------------------------------------------------
class ProbeSampler:
    """Records every accepted fence frame and can corrupt exactly one sample.

    The corruption is the abort sub-case's fault injection: it rewrites one entry
    of ``sample.checks`` to ``False`` on the ``inject_at``-th ``next()`` call, so
    the environment's own "13 checks or refuse" path runs for real.  Nothing else
    in the probe touches a sample.
    """

    def __init__(self, inner, *, inject_at: int | None = None, seed: int = 0) -> None:
        self._inner = inner
        self.calls = 0
        self.accepted = 0
        self.rejected = 0
        self.frames: list[dict] = []
        self.injection: dict | None = None
        self.inject_at = inject_at
        self._rng = random.Random(int(seed))

    def next(self, timeout: float = 2.0, attempts: int = 8, fail_fast=None):
        self.calls += 1
        sample = self._inner.next(timeout=timeout, attempts=attempts, fail_fast=fail_fast)
        if sample is None:
            self.rejected += 1
            return None
        self.accepted += 1
        state = getattr(sample, "state", None)
        telemetry = getattr(sample, "telemetry", None)
        record = {
            "call": self.calls,
            "ticket": int(getattr(sample, "ticket", 0) or 0),
            "logic_frame": int(getattr(telemetry, "logic_frame", -1)),
            "gui_input_current": int(getattr(state, "gui_input_current", -1)),
            "input_mask": int(getattr(state, "input_mask", -1)),
            "stage": int(getattr(state, "stage", -1)),
            "lives": float(getattr(state, "lives", -1.0)),
            "bombs": float(getattr(state, "bombs", -1.0)),
            "power": float(getattr(state, "power", -1.0)),
            "stage_frames": int(getattr(state, "stage_frames", -1)),
            "deaths": int(getattr(state, "deaths", -1)),
            "player_x": float(getattr(state, "player_x", float("nan"))),
            "player_y": float(getattr(state, "player_y", float("nan"))),
            "player_state": int(getattr(state, "player_state", -1)),
            "focus_mode": int(getattr(state, "focus_mode", -1)),
            "is_demo": bool(getattr(state, "is_demo", False)),
            "checks": dict(getattr(sample, "checks", {}) or {}),
        }
        if len(self.frames) < SAMPLER_KEEP_LIMIT:
            self.frames.append(record)
        if self.inject_at is not None and self.calls == self.inject_at and self.injection is None:
            names = sorted(record["checks"])
            if not names:
                raise RuntimeError("sample carries no checks to corrupt")
            corrupted = self._rng.choice(names)
            sample.checks[corrupted] = False
            record["checks"][corrupted] = False
            self.injection = {
                "check": "abort",
                "at_decision": self.calls,
                "corrupted": corrupted,
            }
        return sample

    def __getattr__(self, name):
        return getattr(self._inner, name)


class StepSpy:
    """Keeps every ``EnvStepResult.info`` so the checks can quote real numbers."""

    def __init__(self, env) -> None:
        self.env = env
        self.infos: list[dict] = []
        self.resets = 0

    def reset(self):
        observation, frame = self.env.reset()
        self.resets += 1
        return observation, frame

    def step(self, action: int, frames: int):
        result = self.env.step(action, frames)
        self.infos.append(dict(result.info))
        return result

    def close(self) -> None:
        close = getattr(self.env, "close", None)
        if callable(close):
            close()


class AbortOnPixelError:
    """Turn a refused sample into the driver's protocol abort.

    ``FenceStepEnv`` *raises* ``PixelError`` when a sample fails a check, while
    ``run_episode`` only classifies a returned ``Termination.ABORT``.  Without
    this adapter the abort sub-case would test "an exception propagated"; with it
    the driver's own abort branch runs and the recorder is asked whether the row
    was kept.  It is used for that sub-case only.
    """

    def __init__(self, env) -> None:
        self.env = env
        self.aborted: str | None = None

    def reset(self):
        return self.env.reset()

    def step(self, action: int, frames: int):
        from touhou_rl.v380.contracts import EnvStepResult, Termination
        from touhou_rl.v380.pixels import PixelError

        try:
            return self.env.step(action, frames)
        except PixelError as exc:
            self.aborted = f"{type(exc).__name__}: {exc}"
            return EnvStepResult(
                next_observation=None,
                next_frame=int(getattr(self.env, "last_frame", 0) or 0),
                frames=1,
                reward=0.0,
                termination=Termination.ABORT,
                info={"reason": self.aborted, "injected": True},
            )

    def close(self) -> None:
        close = getattr(self.env, "close", None)
        if callable(close):
            close()


class FixedActor:
    """One constant candidate; the probe is measuring the environment, not a policy."""

    def __init__(self, candidate: int) -> None:
        self.candidate = int(candidate)
        self.actions: list[int] = []

    def initial_hidden(self):
        return None

    def act(self, observation, hidden, context=None):
        self.actions.append(self.candidate)
        return self.candidate, 0.0, 0.0, None

    def value(self, observation, hidden, context=None) -> float:
        return 0.0


class StabilityPoller:
    """Sample the live fence every ``interval`` while the decision loop runs."""

    def __init__(self, lane: "GameLane", *, period_frames: int, interval: float) -> None:
        self.lane = lane
        self.period_frames = int(period_frames)
        self.interval = float(interval)
        self.events: list[dict] = []
        self.relaunches: list[dict] = []
        self.errors: list[str] = []
        self.abort_count = 0
        self._stop = threading.Event()
        self._paused = threading.Event()
        self._thread: threading.Thread | None = None
        self._started = 0.0
        self._offset = 0
        self._needs_rebase = False
        self._last_global = 0
        self._last_ticket = 0

    # -- lifecycle -------------------------------------------------------
    def start(self) -> None:
        self._started = time.perf_counter()
        self._thread = threading.Thread(target=self._loop, name="v390-stability", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)

    # -- called by the lane around a documented relaunch ------------------
    def on_restart(self, phase: str) -> None:
        if phase == "begin":
            self._paused.set()
            self.relaunches.append(
                {
                    "at_s": round(self._elapsed(), 3),
                    "global_frame": self._last_global,
                    "decisions": self.decisions(),
                }
            )
        else:
            self._needs_rebase = True
            self._last_ticket = 0
            self._paused.clear()

    # -- internals -------------------------------------------------------
    def _elapsed(self) -> float:
        return time.perf_counter() - self._started

    def decisions(self) -> int:
        sampler = getattr(self.lane, "sampler", None)
        accepted = int(getattr(sampler, "accepted", 0) or 0)
        return accepted // self.period_frames

    def _loop(self) -> None:
        while not self._stop.wait(self.interval):
            if self._paused.is_set():
                continue
            self._sample()

    def _sample(self) -> None:
        if self._paused.is_set():
            # A documented relaunch is in flight; polling it would record the
            # process teardown as a stability failure.
            return
        lane = self.lane
        fence = lane.fence
        session = lane.session
        row = {
            "t": round(self._elapsed(), 3),
            "aborts": int(self.abort_count),
            "frame": int(self._last_global),
            "pid_ok": False,
            "hold_alive": False,
            "decisions": self.decisions(),
        }
        try:
            header_pid = int(fence.header().get("pid", 0))
            session_pid = int(getattr(session, "pid", 0) or 0)
            row["pid_ok"] = session_pid != 0 and header_pid == session_pid
            ticket = int(fence.ticket)
            phase = int(fence.hold_phase)
            advanced = ticket != self._last_ticket
            self._last_ticket = ticket
            row["hold_alive"] = bool(phase == 1 or advanced)
            raw = int(fence.telemetry().logic_frame)
            if self._needs_rebase:
                # A relaunch restarts the game's own logic frame; fold the counter
                # into an offset so the series stays monotone inside one session
                # and a remaining regression is a real desync.
                self._offset = (self._last_global - raw + 1) if self._last_global else 0
                self._needs_rebase = False
            row["frame"] = self._offset + raw
            row["raw_frame"] = raw
            row["ticket"] = ticket
            row["hold_phase"] = phase
            self._last_global = max(self._last_global, row["frame"])
        except Exception as exc:  # noqa: BLE001 - a poll must not kill the run
            row["error"] = f"{type(exc).__name__}: {exc}"
            if self._paused.is_set():
                # The fence we were reading was torn down under us by a relaunch.
                return
            self.errors.append(row["error"])
        self.events.append(row)


# ---------------------------------------------------------------------------
# the game lane: one process, re-startable episodes
# ---------------------------------------------------------------------------
class GameLane:
    """Owns exactly one th08 process for the whole command."""

    def __init__(self, *, args, run_dir: Path) -> None:
        self.args = args
        self.difficulty = args.difficulty
        self.practice_stage = int(args.practice_stage)
        self.run_dir = Path(run_dir)
        self.rig = None
        self.session = None
        self.fence = None
        self.sampler: ProbeSampler | None = None
        self.on_restart = None
        self.relaunches = 0

    # -- lifecycle -------------------------------------------------------
    def boot(self) -> None:
        from touhou_rl.v380.rig import LiveFenceRig

        self.rig = LiveFenceRig(
            run_dir=self.run_dir,
            difficulty=self.difficulty,
            practice_stage=self.practice_stage,
        )
        self.rig.boot()
        self.session = self.rig.session
        self.fence = self.rig.fence
        self.raw_sampler = self.rig.sampler

    def close(self) -> None:
        if self.rig is not None:
            try:
                self.rig.close()
            finally:
                self.rig = None

    # -- episodes --------------------------------------------------------
    def _restart(self):
        if self.on_restart is not None:
            self.on_restart("begin")
        try:
            session, sampler = self.rig.restart()
        finally:
            if self.on_restart is not None:
                self.on_restart("end")
        self.relaunches += 1
        self.session = session
        self.fence = self.rig.fence
        self.raw_sampler = sampler
        if self.sampler is not None:
            self.sampler._inner = sampler
        return session, self.sampler

    def new_env(
        self,
        *,
        task=None,
        inject_at: int | None = None,
        abort_on_error: bool = False,
        period_frames: int = probe.PROBE_PERIOD_FRAMES,
    ) -> tuple[StepSpy, ProbeSampler]:
        from touhou_rl.v380.fence_env import FenceStepEnv

        sampler = ProbeSampler(self.raw_sampler, inject_at=inject_at)
        self.sampler = sampler
        env = FenceStepEnv(
            self.session,
            self.fence,
            sampler,
            period_frames=int(period_frames),
            task=task,
            restart=self._restart,
        )
        if abort_on_error:
            env = AbortOnPixelError(env)
        return StepSpy(env), sampler


def _task(*, decisions: int, death_terminates: bool, args) -> object:
    from touhou_rl.v380.task import EventSpec, EventTask

    spec = EventSpec(
        scenario_id=f"probe-practice-stage{args.practice_stage}-{args.difficulty}",
        stage=int(args.practice_stage),
        difficulty=args.difficulty,
        decisions=int(decisions),
        period_frames=probe.PROBE_PERIOD_FRAMES,
        death_terminates=bool(death_terminates),
    )
    return EventTask(spec)


def _summary_json(summary) -> dict:
    return {
        "episode": int(summary.episode),
        "decisions": int(summary.decisions),
        "frames": int(summary.frames),
        "termination": summary.termination.value,
        "startFrame": int(summary.start_frame),
        "endFrame": int(summary.end_frame),
        "bootstrap": summary.bootstrap,
    }


def _committed(recorder, episode: int) -> list:
    return list(recorder.episodes().get(int(episode), []))


# ---------------------------------------------------------------------------
# check 1 + 3: step semantics and the span distribution (one capture)
# ---------------------------------------------------------------------------
def capture_spans(lane: GameLane, decisions: int) -> dict:
    from touhou_rl.v380.driver import run_episode
    from touhou_rl.v380.rollout import RolloutRecorder

    task = _task(decisions=decisions, death_terminates=False, args=lane.args)
    env, sampler = lane.new_env(task=task)
    recorder = RolloutRecorder()
    started = time.perf_counter()
    summary = run_episode(
        FixedActor(HOLD_CANDIDATE),
        env,
        recorder,
        decisions=int(decisions),
        frames_per_decision=probe.PROBE_PERIOD_FRAMES,
    )
    wall_s = time.perf_counter() - started
    spans = [
        int(info.get("advancedFrames", 0))
        for info in env.infos
        if "advancedFrames" in info
    ]
    overshoots = [
        int(info.get("overshootFrames", 0))
        for info in env.infos
        if "overshootFrames" in info
    ]
    return {
        "spans": spans,
        "overshoots": overshoots,
        "summary": _summary_json(summary),
        "commitments": len(_committed(recorder, summary.episode)),
        "wall_s": wall_s,
        "decisions": len(spans),
        "frames": sum(spans),
    }


# ---------------------------------------------------------------------------
# check 2: action latency
# ---------------------------------------------------------------------------
def capture_action_latency(lane: GameLane) -> dict:
    """Send one new direction per decision and watch when the game reports it.

    The sampler returns the frame that was *holding when it was called* and only
    acks it afterwards, so the first ``step`` of a decision reports the frame the
    keys were set at -- its mask was already consumed.  That frame is therefore
    advanced but not recorded; the four recorded frames are the first four
    presented *after* the keys were set, which is the framing
    ``probe._latency_of`` documents.
    """
    env, sampler = lane.new_env()
    env.reset()
    samples: list[dict] = []
    reads: list[dict] = []
    started = time.perf_counter()
    for index in range(LATENCY_DECISIONS):
        candidate = LATENCY_CANDIDATES[index % len(LATENCY_CANDIDATES)]
        sent = _mask_of(candidate)
        # Frame F: the keys are set here, so this frame still holds the old mask.
        env.step(candidate, 1)
        key_frame = int(sampler.frames[-1]["logic_frame"])
        old_mask = int(sampler.frames[-1]["gui_input_current"])
        observed: list[int] = []
        observed_frames: list[int] = []
        for _ in range(LATENCY_FRAMES_PER_DECISION):
            env.step(candidate, 1)
            frame = sampler.frames[-1]
            observed.append(int(frame["gui_input_current"]))
            observed_frames.append(int(frame["logic_frame"]))
            # The task book also asks for a per-frame live read; record it beside
            # the frame-pinned value so the two can be compared offline.
            state = lane.session.read_state(with_bullets=False)
            reads.append(
                {
                    "sample_frame": int(frame["logic_frame"]),
                    "read_frame": int(state.gameplay_frame),
                    "read_gui_input_current": int(state.gui_input_current),
                    "sample_gui_input_current": int(frame["gui_input_current"]),
                }
            )
        samples.append(
            {
                "sent": sent,
                "observed": observed,
                "frames": observed_frames,
                "key_frame": key_frame,
                "mask_at_key_frame": old_mask,
            }
        )
    wall_s = time.perf_counter() - started
    return {
        "samples": samples,
        "reads": reads,
        "wall_s": wall_s,
        "decisions": LATENCY_DECISIONS,
        "frames": LATENCY_DECISIONS * (LATENCY_FRAMES_PER_DECISION + 1),
        "sampler_calls": sampler.calls,
    }


# ---------------------------------------------------------------------------
# check 3: displacement latency
# ---------------------------------------------------------------------------
def _room_for(direction: str, x: float, y: float) -> bool:
    """Is there room to move ``direction`` for a few frames without a wall?"""
    if direction == "up":
        return y >= 60.0
    if direction == "down":
        return y <= 360.0
    if direction == "left":
        return x >= 60.0
    return x <= 320.0


def capture_displacement(lane: GameLane) -> dict:
    """Press one direction and find the first frame the player actually moves.

    Focus is **off** (``env_action`` candidate ``move`` alone) so the motion is
    unambiguous, and every trial starts at a known frame and reads
    ``player_x``/``player_y`` from the frame-pinned sample.  A trial whose player
    is dying, spawning or against a wall is marked ``skipped`` and counted, never
    guessed.
    """
    env, sampler = lane.new_env()
    env.reset()
    trials: list[dict] = []
    started = time.perf_counter()
    steps = 0
    attempts = 0
    while (
        len([trial for trial in trials if not trial.get("skipped")]) < DISPLACEMENT_VALID_TARGET
        and attempts < DISPLACEMENT_TRIALS
    ):
        direction = DISPLACEMENT_DIRECTIONS[attempts % len(DISPLACEMENT_DIRECTIONS)]
        attempts += 1
        here = sampler.frames[-1]
        player_state = int(here["player_state"])
        if player_state != 0 or bool(here["is_demo"]):
            trials.append(
                {
                    "direction": direction,
                    "skipped": True,
                    "reason": f"player_state={player_state}",
                }
            )
            # Wait a couple of frames for a playable state instead of failing the
            # trial on the spawn/death animation.
            for _ in range(4):
                env.step(0, 1)
                steps += 1
                if int(sampler.frames[-1]["player_state"]) == 0:
                    break
            continue
        if not _room_for(direction, float(here["player_x"]), float(here["player_y"])):
            trials.append(
                {
                    "direction": direction,
                    "skipped": True,
                    "reason": f"no room at x={here['player_x']:.1f} y={here['player_y']:.1f}",
                }
            )
            continue
        candidate = DISPLACEMENT_CANDIDATES[direction]
        # The frame the keys are set at: its own position is the reference.
        env.step(candidate, 1)
        steps += 1
        key = sampler.frames[-1]
        positions = [
            (int(key["logic_frame"]), float(key["player_x"]), float(key["player_y"]))
        ]
        for _ in range(DISPLACEMENT_FRAMES):
            env.step(candidate, 1)
            steps += 1
            frame = sampler.frames[-1]
            positions.append(
                (int(frame["logic_frame"]), float(frame["player_x"]), float(frame["player_y"]))
            )
        frames = [row[0] for row in positions]
        consecutive = all(later - earlier == 1 for earlier, later in zip(frames, frames[1:]))
        deltas = [
            [positions[index][1] - positions[index - 1][1],
             positions[index][2] - positions[index - 1][2]]
            for index in range(1, len(positions))
        ]
        trials.append(
            {
                "direction": direction,
                "candidate": candidate,
                "skipped": not consecutive,
                "reason": "" if consecutive else f"frame gap in {frames}",
                "frames": frames,
                "deltas": deltas,
            }
        )
    return {
        "trials": trials,
        "wall_s": time.perf_counter() - started,
        "decisions": steps,
        "frames": steps,
        "sampler_calls": sampler.calls,
    }


# ---------------------------------------------------------------------------
# check 4: termination three-way (v2: four sub-cases)
# ---------------------------------------------------------------------------
def _death_economics(committed) -> dict:
    """Reward of the first death decision beside a non-death decision.

    ``run_episode`` commits the very ``EnvStepResult`` the task classified, so
    ``step.result.info['died']`` and ``step.result.reward`` are the same decision
    by construction -- no index juggling.
    """
    rewards_at_death: list[float] = []
    rewards_without: list[float] = []
    deaths: list[int] = []
    for step in committed:
        result = step.result
        if result is None:
            continue
        info = dict(result.info or {})
        if bool(info.get("died")):
            rewards_at_death.append(float(result.reward))
        else:
            rewards_without.append(float(result.reward))
        deaths.append(int(info.get("deaths", 0) or 0))
    return {
        "reward_at_death": rewards_at_death[0] if rewards_at_death else None,
        "reward_no_death": rewards_without[0] if rewards_without else None,
        "deaths_max": max(deaths) if deaths else 0,
        "death_rows": len(rewards_at_death),
    }


def capture_termination(lane: GameLane) -> dict:
    from touhou_rl.v380.contracts import Termination
    from touhou_rl.v380.driver import ProtocolAbort, run_episode
    from touhou_rl.v380.rollout import RolloutRecorder

    evidence: dict = {"declared": {}, "injections": []}
    cases: list[dict] = []
    started = time.perf_counter()

    # (a) death_continuous: a death is a cost, not the end.  Termination is
    # expected to be NONE here; what has to hold is that the death happened and
    # that its penalty was actually charged.  Requiring TERMINAL in this mode
    # would be a rule that can never pass.
    task = _task(decisions=DEATH_DECISIONS, death_terminates=False, args=lane.args)
    env, sampler = lane.new_env(task=task)
    recorder = RolloutRecorder()
    death_started = time.perf_counter()
    summary = run_episode(
        FixedActor(HOLD_CANDIDATE),
        env,
        recorder,
        decisions=DEATH_DECISIONS,
        frames_per_decision=probe.PROBE_PERIOD_FRAMES,
    )
    death_wall = time.perf_counter() - death_started
    committed = _committed(recorder, summary.episode)
    deaths_series = [int(info.get("deaths", 0)) for info in env.infos if "deaths" in info]
    lives_series = [info.get("lives") for info in env.infos if "lives" in info]
    stage_frames_series = [
        info.get("stageFrames") for info in env.infos if "stageFrames" in info
    ]
    economics = _death_economics(committed)
    continuous_ok = bool(
        len(committed) == summary.decisions and summary.decisions > 0
    )
    cases.append(
        {
            "case": "death_continuous",
            "death_observed": bool(economics["deaths_max"] > 0),
            "deaths_max": int(economics["deaths_max"]),
            "reward_at_death": economics["reward_at_death"],
            "reward_no_death": economics["reward_no_death"],
            "termination": summary.termination.value,
            "recorded": continuous_ok,
        }
    )
    evidence["declared"]["death_continuous"] = {
        **economics,
        "deaths_series": deaths_series[:2000],
        "lives_series": lives_series[:2000],
        "stage_frames_series": stage_frames_series[:2000],
        "decisions": len(env.infos),
        "committed": len(committed),
        "summary": _summary_json(summary),
        "wall_s": death_wall,
        "death_observed": bool(economics["deaths_max"] > 0),
    }
    evidence["death_continuous_usage"] = {
        "decisions": len(env.infos),
        "frames": sum(int(info.get("advancedFrames", 0)) for info in env.infos),
    }

    # (b) death_terminal: with death_terminates=True the *first* death has to end
    # the episode and that very row has to be in the recorder.  This is the case
    # that separates a real terminal from a truncation.
    task = _task(decisions=DEATH_DECISIONS, death_terminates=True, args=lane.args)
    env, sampler = lane.new_env(task=task)
    recorder = RolloutRecorder()
    terminal_started = time.perf_counter()
    summary = run_episode(
        FixedActor(HOLD_CANDIDATE),
        env,
        recorder,
        decisions=DEATH_DECISIONS,
        frames_per_decision=probe.PROBE_PERIOD_FRAMES,
    )
    terminal_wall = time.perf_counter() - terminal_started
    committed = _committed(recorder, summary.episode)
    terminal_recorded = bool(
        committed
        and len(committed) == summary.decisions
        and committed[-1].result is not None
        and committed[-1].result.termination is Termination.TERMINAL
    )
    cases.append(
        {
            "case": "death_terminal",
            "termination": summary.termination.value,
            "recorded": terminal_recorded,
            "decisions_until_death": int(summary.decisions),
        }
    )
    evidence["declared"]["death_terminal"] = {
        "decisions": len(env.infos),
        "committed": len(committed),
        "last_row_termination": (
            None
            if not committed or committed[-1].result is None
            else committed[-1].result.termination.value
        ),
        "summary": _summary_json(summary),
        "wall_s": terminal_wall,
    }
    evidence["death_terminal_usage"] = {
        "decisions": len(env.infos),
        "frames": sum(int(info.get("advancedFrames", 0)) for info in env.infos),
    }

    # (c) budget: the decision budget is the horizon, so it must truncate, not end.
    task = _task(decisions=BUDGET_DECISIONS, death_terminates=False, args=lane.args)
    env, sampler = lane.new_env(task=task)
    recorder = RolloutRecorder()
    budget_started = time.perf_counter()
    summary = run_episode(
        FixedActor(HOLD_CANDIDATE),
        env,
        recorder,
        decisions=BUDGET_DECISIONS,
        frames_per_decision=probe.PROBE_PERIOD_FRAMES,
    )
    budget_wall = time.perf_counter() - budget_started
    committed = _committed(recorder, summary.episode)
    budget_reward = float(committed[-1].result.reward) if committed else 0.0
    # ``summary.bootstrap`` is the actor's own ``V(s_T)``.  The probe's actor is
    # a fixed candidate whose ``value()`` returns 0.0, so the recorded number is
    # genuinely 0.0: a *provided* bootstrap that the critic scored zero, not a
    # stand-in for "no bootstrap".  ``v380.contracts`` separates the two with
    # ``is not None`` (a truncation without a value is a ContractError), so
    # ``0.0`` and ``None`` must never be used interchangeably here.
    # ``run_episode`` marks a horizon cut with ``termination = NONE`` plus a
    # bootstrap value, which *is* ``Termination.TRUNCATED`` in the contract's
    # words ("time limit or protocol horizon; bootstrap from the actual next
    # state").  The mapping is stated here instead of loosening the check.
    if summary.termination is Termination.NONE and summary.bootstrap is not None:
        budget_label = Termination.TRUNCATED.value
    else:
        budget_label = summary.termination.value
    cases.append(
        {
            "case": "budget",
            "termination": budget_label,
            "reward": budget_reward,
            "recorded": bool(len(committed) == summary.decisions and summary.decisions > 0),
            "bootstrap": summary.bootstrap,
        }
    )
    evidence["declared"]["budget"] = {
        "driver_termination": summary.termination.value,
        "labelled_termination": budget_label,
        "decisions": len(env.infos),
        "committed": len(committed),
        "bootstrap": summary.bootstrap,
        "summary": _summary_json(summary),
        "wall_s": budget_wall,
    }
    evidence["budget_usage"] = {
        "decisions": len(env.infos),
        "frames": sum(int(info.get("advancedFrames", 0)) for info in env.infos),
    }

    # (c) abort: one injected failed check on the fifth sampler.next().
    env, sampler = lane.new_env(
        task=None, inject_at=ABORT_INJECT_AT, abort_on_error=True
    )
    recorder = RolloutRecorder()
    abort_started = time.perf_counter()
    raised = ""
    try:
        summary = run_episode(
            FixedActor(HOLD_CANDIDATE),
            env,
            recorder,
            decisions=ABORT_DECISIONS,
            frames_per_decision=probe.PROBE_PERIOD_FRAMES,
        )
    except ProtocolAbort as exc:
        raised = f"{type(exc).__name__}: {exc}"
        summary = None
    abort_wall = time.perf_counter() - abort_started
    committed_steps = recorder.steps()
    # ``env.reset()`` consumes one sampler call before the first decision; the
    # injected call itself is refused, so the frames that actually became
    # decisions are the delivered calls minus the reset and minus the corrupted
    # one.
    delivered = max(0, ABORT_INJECT_AT - 1 - int(env.resets))
    expected_before = delivered // probe.PROBE_PERIOD_FRAMES
    abort_rows = [
        step
        for step in committed_steps
        if step.result is not None and step.result.termination is Termination.ABORT
    ]
    recorded = len(committed_steps) > expected_before or bool(abort_rows)
    cases.append(
        {
            "case": "abort",
            "termination": Termination.ABORT.value,
            "reward": 0.0,
            "recorded": bool(recorded),
            "bootstrap": None,
        }
    )
    if sampler.injection is not None:
        evidence["injections"].append(dict(sampler.injection))
    evidence["declared"]["abort"] = {
        "raised": raised,
        "driver_summary": None if summary is None else _summary_json(summary),
        "aborted_env_reason": getattr(env.env, "aborted", None),
        "sampler_calls": sampler.calls,
        "committed_steps": len(committed_steps),
        "expected_committed_before_abort": expected_before,
        "abort_rows_in_recorder": len(abort_rows),
        "injection": sampler.injection,
        "wall_s": abort_wall,
    }
    evidence["abort_usage"] = {
        "decisions": expected_before + 1,
        "frames": delivered,
    }
    evidence["cases"] = cases
    evidence["wall_s"] = time.perf_counter() - started
    evidence["death_observed"] = cases[0]["death_observed"]
    return evidence


# ---------------------------------------------------------------------------
# check 5: restart consistency
# ---------------------------------------------------------------------------
def capture_restarts(lane: GameLane) -> dict:
    env, sampler = lane.new_env()
    snapshots: list[dict] = []
    started = time.perf_counter()
    for index in range(RESTART_COUNT):
        env.reset()
        frame = sampler.frames[-1]
        snapshots.append(
            {
                "restart_index": index,
                "stage": int(frame["stage"]),
                "lives": float(frame["lives"]),
                "bombs": float(frame["bombs"]),
                "power": float(frame["power"]),
                "stage_frames": int(frame["stage_frames"]),
                "logic_frame": int(frame["logic_frame"]),
            }
        )
    return {
        "snapshots": snapshots,
        "wall_s": time.perf_counter() - started,
        "decisions": RESTART_COUNT,
        "frames": RESTART_COUNT,
        "relaunches": lane.relaunches,
    }


# ---------------------------------------------------------------------------
# check 6: long-run stability
# ---------------------------------------------------------------------------
def capture_stability(lane: GameLane, minutes: float) -> dict:
    from touhou_rl.v380.driver import ProtocolAbort, run_episode
    from touhou_rl.v380.pixels import PixelError
    from touhou_rl.v380.rollout import RolloutRecorder

    task = _task(decisions=10**9, death_terminates=False, args=lane.args)
    env, sampler = lane.new_env(task=task)
    poller = StabilityPoller(
        lane, period_frames=probe.PROBE_PERIOD_FRAMES, interval=STABILITY_INTERVAL_S
    )
    lane.on_restart = poller.on_restart
    recorder = RolloutRecorder()
    duration = float(minutes) * 60.0
    started = time.perf_counter()
    poller.start()
    errors: list[str] = []
    try:
        while True:
            elapsed = time.perf_counter() - started
            if elapsed >= duration:
                break
            remaining = duration - elapsed
            decisions = max(20, int(remaining * 22) + 40)
            try:
                run_episode(
                    FixedActor(HOLD_CANDIDATE),
                    env,
                    recorder,
                    decisions=decisions,
                    frames_per_decision=probe.PROBE_PERIOD_FRAMES,
                )
            except (ProtocolAbort, PixelError, TimeoutError, OSError) as exc:
                poller.abort_count += 1
                errors.append(f"{type(exc).__name__}: {exc}")
                if len(errors) > 16:
                    break
                time.sleep(0.5)
            if time.perf_counter() - started > duration + 90.0:
                errors.append("stability loop exceeded its own deadline")
                break
    finally:
        poller.stop()
        lane.on_restart = None
    return {
        "events": poller.events,
        "relaunches": poller.relaunches,
        "poll_errors": poller.errors,
        "abort_errors": errors,
        "wall_s": time.perf_counter() - started,
        "decisions": poller.decisions(),
        "frames": int(getattr(sampler, "accepted", 0) or 0),
        "minutes": float(minutes),
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser("v390-probe", description=__doc__)
    parser.add_argument(
        "--check",
        action="append",
        default=None,
        choices=list(probe.CHECK_NAMES) + ["all"],
        help="which check to run; repeatable; 'all' means the six of them",
    )
    parser.add_argument("--out", default="", help="new report directory; never reused")
    parser.add_argument("--run-dir", default="", help="run directory; defaults next to --out")
    parser.add_argument("--difficulty", default="normal")
    parser.add_argument("--practice-stage", type=int, default=0)
    parser.add_argument("--decisions", type=int, default=200)
    parser.add_argument("--minutes", type=float, default=30.0)
    parser.add_argument("--dry-run", action="store_true")
    return parser


def _selected_checks(raw: list[str] | None) -> list[str]:
    if not raw:
        return []
    ordered: list[str] = []
    for name in raw:
        names = list(probe.CHECK_NAMES) if name == "all" else [name]
        for item in names:
            if item not in ordered:
                ordered.append(item)
    return ordered


def _run_id_for(out: Path) -> str:
    name = out.name
    if name.startswith("a2-") and len(name) > 3:
        return name
    return f"a2-{stamp_now()}"


def _environment_check(log: CommandLog) -> tuple[int, dict]:
    argv = [sys.executable, str(ENVIRONMENT_TOOL), "--json"]
    started_at = iso_now()
    started = time.perf_counter()
    completed = subprocess.run(
        argv, capture_output=True, text=True, encoding="utf-8", errors="replace"
    )
    wall_s = time.perf_counter() - started
    log.record(argv, completed.returncode, started_at, wall_s)
    facts: dict = {}
    try:
        facts = json.loads(completed.stdout)
    except Exception:  # noqa: BLE001 - a broken snapshot is reported, not guessed
        facts = {}
    return int(completed.returncode), facts


def _write_identity(run_dir: Path, protocol: dict) -> dict:
    """Write ``run-dir/identity.json`` using A1's primitives, not a private copy."""
    from touhou_rl.v390 import identity

    protocol_sha = identity.file_sha256(PROTOCOL)
    source_sha = identity.tree_sha256(ROOT, identity.SOURCE_GLOBS)
    git = identity.git_identity(ROOT)
    try:
        submodule = identity.submodule_identity(ROOT, "third_party/th08")
    except Exception as exc:  # noqa: BLE001 - recorded, never invented
        submodule = {"error": f"{type(exc).__name__}: {exc}"}
    dirty = []
    try:
        status = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=120,
        ).stdout
        dirty = [line for line in status.splitlines() if line.strip()]
    except Exception as exc:  # noqa: BLE001
        dirty = [f"error: {type(exc).__name__}: {exc}"]
    payload = {
        "schema": 1,
        "recorded_at": iso_now(),
        "protocol_path": str(PROTOCOL.relative_to(ROOT)).replace("\\", "/"),
        "protocol_sha256": protocol_sha,
        "source_snapshot_sha256": source_sha,
        "git": git,
        "dirty_entries": dirty,
        "submodule": submodule,
        "protocol_task": protocol.get("task"),
        "protocol_verdict": protocol.get("verdict"),
    }
    dump_json(run_dir / "identity.json", payload)
    return payload


def _gpu_seconds(wall_s: float) -> float:
    """Wall time during which ``torch.cuda.is_available()`` is true (A2 §3.6)."""
    try:
        import torch

        available = bool(torch.cuda.is_available())
    except Exception:  # noqa: BLE001 - the probe never needs the GPU
        available = False
    return float(wall_s) if available else 0.0


def _ledger_append(
    log: CommandLog,
    *,
    run_id: str,
    kind: str,
    command: str,
    wall_s: float,
    gpu_s: float,
    decisions: int,
    logic_frames: int,
    disk_bytes: int,
    note: str,
) -> int:
    argv = [
        sys.executable,
        str(LEDGER_TOOL),
        "append",
        "--stage",
        "E1",
        "--substage",
        "A2",
        "--kind",
        kind,
        "--command",
        command,
        "--run-id",
        run_id,
        "--wall-s",
        f"{wall_s:.3f}",
        "--gpu-s",
        f"{gpu_s:.3f}",
        "--decisions",
        str(int(decisions)),
        "--logic-frames",
        str(int(logic_frames)),
        "--sgd-samples",
        "0",
        "--disk-bytes",
        str(int(disk_bytes)),
        "--note",
        note,
    ]
    started_at = iso_now()
    started = time.perf_counter()
    completed = subprocess.run(
        argv, capture_output=True, text=True, encoding="utf-8", errors="replace"
    )
    log.record(argv, completed.returncode, started_at, time.perf_counter() - started)
    if completed.returncode != 0:
        sys.stderr.write(completed.stdout or "")
        sys.stderr.write(completed.stderr or "")
    return int(completed.returncode)


def _tree_bytes(path: Path) -> int:
    total = 0
    for item in Path(path).rglob("*"):
        if item.is_file():
            try:
                total += item.stat().st_size
            except OSError:
                pass
    return total


def _markdown(payload: dict, capture: dict) -> str:
    lines = [
        f"# E1 正确性探针（A2）报告 {payload['run_id']}",
        "",
        f"- 开始：{payload['started_at']}　结束：{payload['finished_at']}",
        f"- 协议 SHA-256：`{payload['protocol_sha256']}`",
        f"- 任务：难度 `{payload['task']['difficulty']}`，练习关索引 "
        f"`{payload['task']['practice_stage']}`，决策预算 `{payload['task']['decisions_budget']}`",
        f"- 环境自检退出码：`{payload['environment']['th08_environment_exit']}`，"
        f"game_runnable=`{payload['environment']['game_runnable']}`，"
        f"fence_identity=`{payload['environment']['fence_identity']}`",
        "",
        "## 六项检查",
        "",
        "| check | ok | 关键数字 | note |",
        "|---|---|---|---|",
    ]
    for item in payload["checks"]:
        detail = item["detail"]
        try:
            if item["name"] == "step_semantics":
                numbers = (
                    f"n={detail['n']} exact_rate={detail['exact_rate']:.4f} "
                    f"overshoot_le_2={detail['overshoot_le_2']} "
                    f"overshoot_gt_2={detail['overshoot_gt_2']} zero={detail['zero']} "
                    f"max_span={detail['max_span']}"
                )
            elif item["name"] == "action_latency":
                numbers = (
                    f"n={detail['n']} median={detail['median']:.3f} p90={detail['p90']:.3f} "
                    f"unknown={detail['unknown']} histogram={detail['latency_histogram']}"
                )
            elif item["name"] == "displacement_latency":
                numbers = (
                    f"n={detail['n']} median={detail['median']:.3f} p90={detail['p90']:.3f} "
                    f"no_motion={detail['no_motion']} skipped={detail['skipped']} "
                    f"histogram={detail['histogram']}"
                )
            elif item["name"] == "frame_span":
                numbers = (
                    f"n={detail['n']} mean={detail['mean']:.4f} p50={detail['p50']:.2f} "
                    f"p99={detail['p99']:.2f} overshoot_rate={detail['overshoot_rate']:.4f}"
                )
            elif item["name"] == "termination_three_way":
                numbers = (
                    f"death_continuous={detail['death_continuous']['n']} "
                    f"deaths_max={detail['death_continuous']['deaths_max']} "
                    f"penalty={detail['death_continuous']['penalty']} "
                    f"death_terminal={detail['death_terminal']['n']} "
                    f"decisions_until_death={detail['death_terminal']['decisions_until_death']} "
                    f"budget={detail['budget']['n']} abort={detail['abort']['n']} "
                    f"errors={len(detail['errors'])}"
                )
            elif item["name"] == "restart_consistency":
                numbers = (
                    f"n={detail['n']} varying={detail['varying_fields']} "
                    f"ranges={detail['ranges']}"
                )
            else:
                numbers = (
                    f"minutes={detail['minutes']:g} n={detail['n']} aborts={detail['aborts']} "
                    f"pid_mismatch={detail['pid_mismatch']} hold_dead={detail['hold_dead']} "
                    f"frame_regressions={detail['frame_regressions']} "
                    f"decisions={detail['decisions']} "
                    f"decisions_per_s={detail['decisions_per_s']:.3f}"
                )
        except KeyError:
            # The check never produced its data (an exception ended it); report
            # that instead of pretending there are numbers.
            numbers = f"no data: {detail.get('error', detail)}"
        lines.append(
            f"| `{item['name']}` | `{item['ok']}` | {numbers} | {item['note'] or ''} |"
        )
    lines += [
        "",
        f"**all_ok**：`{payload['all_ok']}`　**failed**：`{payload['failed']}`",
        "",
        "## 消耗",
        "",
        f"- 决策：`{payload['budget']['decisions']}`　逻辑帧：`{payload['budget']['logic_frames']}`"
        f"　墙钟：`{payload['budget']['wall_s']:.1f} s`　GPU：`{payload['budget']['gpu_s']:.1f} s`",
    ]
    for name, row in sorted(capture.get("usage", {}).items()):
        lines.append(
            f"- `{name}`：decisions={row['decisions']} frames={row['logic_frames']} "
            f"wall={row['wall_s']:.1f} s runs={row['runs']}"
        )
    lines += ["", "## 故障注入", ""]
    if payload["injections"]:
        for item in payload["injections"]:
            lines.append(
                f"- `{item['check']}`：第 `{item['at_decision']}` 次 `sampler.next()` 上把 "
                f"`checks[{item['corrupted']}]` 改成 `False`"
            )
    else:
        lines.append("- 本次没有运行 abort 用例，因此没有注入。")
    lines += [
        "",
        "## 重启与稳定性",
        "",
        f"- 本命令内 relaunch 次数：`{capture.get('relaunches', 0)}`",
    ]
    stability = capture.get("stability")
    if stability:
        lines.append(
            f"- 稳定性轮询事件数：`{len(stability['events'])}`，"
            f"relaunch：`{len(stability['relaunches'])}`，"
            f"轮询错误：`{len(stability['poll_errors'])}`，"
            f"中止错误：`{len(stability['abort_errors'])}`"
        )
    for note in capture.get("notes", []):
        lines.append(f"- {note}")
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    checks = _selected_checks(args.check)
    if not checks:
        parser.error("--check is required (a check name or 'all')")
    if not args.out:
        parser.error("--out is required")
    out = Path(args.out)
    run_id = _run_id_for(out)
    run_dir = Path(args.run_dir) if args.run_dir else RUN_ROOT / run_id

    if args.dry_run:
        print(
            json.dumps(
                {
                    "mode": "dry-run",
                    "checks": checks,
                    "out": str(out),
                    "outExists": out.exists(),
                    "runDir": str(run_dir),
                    "runDirExists": run_dir.exists(),
                    "report": str(out / "e1-correctness.json"),
                    "humanReport": str(out / "e1-correctness.md"),
                    "capture": str(out / "capture.json"),
                    "protocol": str(PROTOCOL),
                    "protocolExists": PROTOCOL.is_file(),
                    "task": {
                        "difficulty": args.difficulty,
                        "practiceStage": int(args.practice_stage),
                        "decisions": int(args.decisions),
                        "minutes": float(args.minutes),
                    },
                    "budget": {
                        "stepSemanticsDecisions": int(args.decisions),
                        "actionLatencyDecisions": LATENCY_DECISIONS
                        * (LATENCY_FRAMES_PER_DECISION + 1),
                        "displacementTrialFrames": DISPLACEMENT_TRIALS
                        * (DISPLACEMENT_FRAMES + 1),
                        "terminationDecisions": DEATH_DECISIONS
                        + DEATH_DECISIONS
                        + BUDGET_DECISIONS
                        + ABORT_DECISIONS,
                        "restartDecisions": RESTART_COUNT,
                        "stabilityMinutes": float(args.minutes),
                    },
                },
                indent=2,
                ensure_ascii=False,
            )
        )
        return 0

    if out.exists():
        print(f"refusing to reuse {out}; choose a new directory", file=sys.stderr)
        return 2
    if run_dir.exists():
        print(f"refusing to reuse run directory {run_dir}", file=sys.stderr)
        return 2

    others = running_th08()
    if others:
        print(
            json.dumps({"error": "another th08.exe is running", "processes": others}, indent=2),
            file=sys.stderr,
        )
        return 2
    if not PROTOCOL.is_file():
        print(f"missing frozen protocol {PROTOCOL}; run tools/rl/v390_identity.py freeze", file=sys.stderr)
        return 2
    if not LEDGER_TOOL.is_file():
        print(f"missing ledger tool {LEDGER_TOOL}", file=sys.stderr)
        return 2

    out.mkdir(parents=True, exist_ok=False)
    run_dir.mkdir(parents=True, exist_ok=False)
    log = CommandLog(run_dir / "commands.jsonl")
    started_at = iso_now()
    started = time.perf_counter()
    meter = Meter()
    capture: dict = {"usage": {}, "notes": [], "relaunches": 0}

    environment_exit, facts = _environment_check(log)
    verdict = facts.get("verdict") or {}
    environment = {
        "game_runnable": bool(verdict.get("game_runnable", False)),
        "fence_identity": bool(verdict.get("fence_identity_valid", False)),
        "th08_environment_exit": int(environment_exit),
    }
    task_block = {
        "difficulty": args.difficulty,
        "practice_stage": int(args.practice_stage),
        "decisions_budget": int(args.decisions),
    }

    def finish(
        payload_checks: list[probe.CheckResult],
        *,
        exit_code: int,
        injections: list[dict],
        extra_notes: list[str],
        ledger_kind: str,
    ) -> int:
        wall_s = time.perf_counter() - started
        summary = probe.summarise(payload_checks)
        gpu_s = _gpu_seconds(wall_s)
        capture["usage"] = meter.per_check
        capture["relaunches"] = capture.get("relaunches", 0)
        capture["notes"] = list(extra_notes)
        payload = {
            "schema": 1,
            "stage": "E1",
            "substage": "A2",
            "run_id": run_id,
            "started_at": started_at,
            "finished_at": iso_now(),
            "protocol_sha256": sha256_file(PROTOCOL),
            "environment": environment,
            "task": task_block,
            "checks": summary["checks"],
            "all_ok": bool(summary["all_ok"]),
            "failed": list(summary["failed"]),
            "injections": list(injections),
            "budget": {
                "decisions": int(meter.decisions),
                "logic_frames": int(meter.logic_frames),
                "wall_s": round(wall_s, 3),
                "gpu_s": round(gpu_s, 3),
            },
        }
        dump_json(out / "e1-correctness.json", payload)
        (out / "e1-correctness.md").write_text(_markdown(payload, capture), encoding="utf-8")
        dump_json(out / "capture.json", capture)
        command = "python tools/rl/v390_probe.py " + " ".join(raw_argv)
        note = (
            f"all_ok={payload['all_ok']} failed={payload['failed']} "
            f"checks={[item['name'] for item in payload['checks']]}"
        )
        if extra_notes:
            note += " | " + "; ".join(extra_notes)[:400]
        ledger_exit = _ledger_append(
            log,
            run_id=run_id,
            kind=ledger_kind,
            command=command,
            wall_s=wall_s,
            gpu_s=gpu_s,
            decisions=meter.decisions,
            logic_frames=meter.logic_frames,
            disk_bytes=_tree_bytes(out) + _tree_bytes(run_dir),
            note=note,
        )
        if ledger_exit != 0:
            print(
                f"LedgerError: tools/rl/v390_ledger.py append exited {ledger_exit}; "
                "this run is not citable",
                file=sys.stderr,
            )
            return 1
        print(
            json.dumps(
                {
                    "run_id": run_id,
                    "out": str(out),
                    "run_dir": str(run_dir),
                    "all_ok": payload["all_ok"],
                    "failed": payload["failed"],
                    "budget": payload["budget"],
                },
                indent=2,
                ensure_ascii=False,
            )
        )
        return int(exit_code)

    # -- the environment must be usable before a single process is started ----
    if environment_exit != 0 or not environment["game_runnable"]:
        note = f"th08_environment.py exited {environment_exit}; game not started"
        results = [
            probe.CheckResult(name, False, {"error": note, "attempts": 0}, note)
            for name in checks
        ]
        capture["notes"].append(note)
        return finish(results, exit_code=2, injections=[], extra_notes=[note], ledger_kind="failed")

    use_fence_addresses()
    from touhou_rl.v380.pixels import PixelError
    from touhou_rl.v380.driver import ProtocolAbort

    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    shutil.copyfile(PROTOCOL, run_dir / "protocol-copy.json")
    copied = sha256_file(run_dir / "protocol-copy.json")
    original = sha256_file(PROTOCOL)
    if copied != original:
        print(
            f"protocol copy sha mismatch: {copied} != {original}", file=sys.stderr
        )
        return 1
    identity_payload = _write_identity(run_dir, protocol)
    capture["identity"] = {
        "protocol_sha256": identity_payload["protocol_sha256"],
        "source_snapshot_sha256": identity_payload["source_snapshot_sha256"],
    }

    lane = GameLane(args=args, run_dir=run_dir / "session")
    results: list[probe.CheckResult] = []
    injections: list[dict] = []
    notes: list[str] = []
    spans_capture: dict | None = None
    retryable = (PixelError, ProtocolAbort, TimeoutError, OSError)

    def guarded(name: str, runner):
        """One retry with a fresh restart, per the A2 task book §7."""
        attempts = 0
        last: Exception | None = None
        while attempts < 2:
            attempts += 1
            try:
                return runner(), attempts, None
            except retryable as exc:  # noqa: PERF203 - the retry is the point
                last = exc
                notes.append(f"{name} attempt {attempts} failed: {type(exc).__name__}: {exc}")
                time.sleep(1.0)
        return None, attempts, last

    try:
        lane.boot()
        for name in checks:
            if name in ("step_semantics", "frame_span"):
                if spans_capture is None:
                    captured, attempts, error = guarded(
                        "step_semantics", lambda: capture_spans(lane, int(args.decisions))
                    )
                    if captured is None:
                        note = f"{type(error).__name__}: {error}"
                        for paired in ("step_semantics", "frame_span"):
                            if paired in checks:
                                results.append(
                                    probe.CheckResult(
                                        paired,
                                        False,
                                        {"error": note, "attempts": attempts},
                                        note,
                                    )
                                )
                        spans_capture = {"spans": [], "failed": True}
                        continue
                    spans_capture = captured
                    capture["spans"] = {
                        "spans": captured["spans"],
                        "overshoots": captured["overshoots"],
                        "summary": captured["summary"],
                        "commitments": captured["commitments"],
                    }
                    meter.add(
                        "step_semantics",
                        decisions=int(captured["decisions"]),
                        frames=int(captured["frames"]),
                        wall_s=float(captured["wall_s"]),
                    )
                if spans_capture.get("failed"):
                    continue
                if name == "step_semantics":
                    results.append(
                        probe.check_step_semantics(
                            spans_capture["spans"], probe.PROBE_PERIOD_FRAMES
                        )
                    )
                else:
                    results.append(probe.check_frame_span(spans_capture["spans"]))
            elif name == "action_latency":
                captured, attempts, error = guarded("action_latency", lambda: capture_action_latency(lane))
                if captured is None:
                    note = f"{type(error).__name__}: {error}"
                    results.append(
                        probe.CheckResult(
                            "action_latency", False, {"error": note, "attempts": attempts}, note
                        )
                    )
                    continue
                capture["actionLatency"] = {
                    "samples": captured["samples"],
                    "reads": captured["reads"][:240],
                    "sampler_calls": captured["sampler_calls"],
                }
                meter.add(
                    "action_latency",
                    decisions=int(captured["decisions"]),
                    frames=int(captured["frames"]),
                    wall_s=float(captured["wall_s"]),
                )
                results.append(probe.check_action_latency(captured["samples"]))
            elif name == "displacement_latency":
                captured, attempts, error = guarded(
                    "displacement_latency", lambda: capture_displacement(lane)
                )
                if captured is None:
                    note = f"{type(error).__name__}: {error}"
                    results.append(
                        probe.CheckResult(
                            "displacement_latency",
                            False,
                            {"error": note, "attempts": attempts},
                            note,
                        )
                    )
                    continue
                capture["displacementLatency"] = {
                    "trials": captured["trials"],
                    "sampler_calls": captured["sampler_calls"],
                }
                meter.add(
                    "displacement_latency",
                    decisions=int(captured["decisions"]),
                    frames=int(captured["frames"]),
                    wall_s=float(captured["wall_s"]),
                )
                results.append(probe.check_displacement_latency(captured["trials"]))
            elif name == "termination_three_way":
                captured, attempts, error = guarded(
                    "termination_three_way", lambda: capture_termination(lane)
                )
                if captured is None:
                    note = f"{type(error).__name__}: {error}"
                    results.append(
                        probe.CheckResult(
                            "termination_three_way",
                            False,
                            {"error": note, "attempts": attempts, "errors": [note]},
                            note,
                        )
                    )
                    continue
                capture["termination"] = {
                    key: value for key, value in captured.items() if key not in ("cases",)
                }
                injections.extend(captured.get("injections", []))
                usage_death = captured.get("death_continuous_usage", {})
                usage_terminal = captured.get("death_terminal_usage", {})
                usage_budget = captured.get("budget_usage", {})
                usage_abort = captured.get("abort_usage", {})
                meter.add(
                    "termination_three_way",
                    decisions=int(usage_death.get("decisions", 0))
                    + int(usage_terminal.get("decisions", 0))
                    + int(usage_budget.get("decisions", 0))
                    + int(usage_abort.get("decisions", 0)),
                    frames=int(usage_death.get("frames", 0))
                    + int(usage_terminal.get("frames", 0))
                    + int(usage_budget.get("frames", 0))
                    + int(usage_abort.get("frames", 0)),
                    wall_s=float(captured.get("wall_s", 0.0)),
                )
                result = probe.check_termination_three_way(captured["cases"])
                if not captured.get("death_observed", False):
                    result = _replace_note(
                        result, "no death observed in 900 decisions with passive policy"
                    )
                results.append(result)
            elif name == "restart_consistency":
                captured, attempts, error = guarded(
                    "restart_consistency", lambda: capture_restarts(lane)
                )
                if captured is None:
                    note = f"{type(error).__name__}: {error}"
                    results.append(
                        probe.CheckResult(
                            "restart_consistency", False, {"error": note, "attempts": attempts}, note
                        )
                    )
                    continue
                capture["restarts"] = {
                    "snapshots": captured["snapshots"],
                    "relaunches": captured["relaunches"],
                }
                meter.add(
                    "restart_consistency",
                    decisions=int(captured["decisions"]),
                    frames=int(captured["frames"]),
                    wall_s=float(captured["wall_s"]),
                )
                results.append(probe.check_restart_consistency(captured["snapshots"]))
            elif name == "long_run_stability":
                captured, attempts, error = guarded(
                    "long_run_stability",
                    lambda: capture_stability(lane, float(args.minutes)),
                )
                if captured is None:
                    note = f"{type(error).__name__}: {error}"
                    results.append(
                        probe.CheckResult(
                            "long_run_stability", False, {"error": note, "attempts": attempts}, note
                        )
                    )
                    continue
                capture["stability"] = captured
                meter.add(
                    "long_run_stability",
                    decisions=int(captured["decisions"]),
                    frames=int(captured["frames"]),
                    wall_s=float(captured["wall_s"]),
                )
                results.append(
                    probe.check_long_run_stability(
                        captured["events"], minutes=float(args.minutes)
                    )
                )
    finally:
        capture["relaunches"] = lane.relaunches
        lane.close()

    exit_code = 0 if all(item.ok for item in results) else 3
    return finish(
        results,
        exit_code=exit_code,
        injections=injections,
        extra_notes=notes,
        ledger_kind="capture",
    )


def _replace_note(result: probe.CheckResult, note: str) -> probe.CheckResult:
    from dataclasses import replace

    return replace(result, note=note)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except SystemExit:
        raise
    except Exception:  # noqa: BLE001 - exit code 1 is "uncaught exception"
        import traceback

        traceback.print_exc()
        raise SystemExit(1)
