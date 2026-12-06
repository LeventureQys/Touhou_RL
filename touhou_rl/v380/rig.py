"""Live game fixture: one TH08 process, one fence, one sampler.

This is the piece that took six failed launches to get right, so it lives in the
package instead of inside a single tool:

* the fence build shifts every image address, and ``touhou_rl.spec`` reads
  ``TH08_ADDRESS_FILE`` **at import time** -- without it the reader watches the
  play build's addresses inside the fence process and the boot times out with no
  other symptom;
* the fence only holds once the reader has acknowledged a ticket
  (``framefence.cpp``: ``ackTicket != 0`` is part of the hold condition), so a
  sampler created before an ``ack`` sees a game that never pauses;
* the stage-entry title card is drawn over the playfield for a few seconds, so
  the first samples have to be drained before anything is recorded.

Everything here is untested by the unit suite by construction: it needs the game.
It is exercised by ``tools/rl/v380_train.py`` and ``tools/rl/v380_eval.py``.
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FENCE_TEMPLATE = ROOT / "third_party/th08/build_fence"
FENCE_EXE = FENCE_TEMPLATE / "th08.exe"
FENCE_ADDRESSES = FENCE_TEMPLATE / "frame-fence-addresses.json"

DIFFICULTIES = ("easy", "normal", "hard", "lunatic", "extra")


def use_fence_addresses() -> None:
    """Point the state reader at the fence build's address table.

    Must run before ``touhou_rl.spec`` is imported: the table is read once, at
    module import, and the canonical constants are used when it is unset.
    """
    if FENCE_ADDRESSES.is_file():
        os.environ["TH08_ADDRESS_FILE"] = str(FENCE_ADDRESSES)


def difficulty_value(name: str) -> int:
    from touhou_rl import spec

    table = {
        "easy": spec.EASY,
        "normal": spec.NORMAL,
        "hard": spec.HARD,
        "lunatic": spec.LUNATIC,
        "extra": spec.EXTRA,
    }
    if name not in table:
        raise SystemExit(f"unknown difficulty {name!r}; choose from {sorted(table)}")
    return table[name]


class LiveFenceRig:
    """Owns the game process, the fence and the sampler; can restart the event.

    Restart is a relaunch, not a menu walk: after a death the game state is a
    continuation, and the event contract says a new episode starts from the same
    declared entry point.  The first ``restart`` after :meth:`boot` is free --
    the stage is already entered and waiting.
    """

    def __init__(
        self,
        *,
        run_dir,
        difficulty: str = "normal",
        practice_stage: int = 1,
        hold_max_us: int = 250_000,
        min_stage_frames: int = 400,
        wait_alive: float = 12.0,
    ) -> None:
        if difficulty not in DIFFICULTIES:
            raise SystemExit(f"unknown difficulty {difficulty!r}")
        self.run_dir = Path(run_dir)
        self.difficulty_name = difficulty
        self.difficulty = difficulty_value(difficulty)
        self.practice_stage = int(practice_stage)
        self.hold_max_us = int(hold_max_us)
        self.min_stage_frames = int(min_stage_frames)
        self.wait_alive = float(wait_alive)
        self.session = None
        self.fence = None
        self.sampler = None
        self.intro_skipped = None
        self.alive_at = None
        self._options = None
        self._booted = False

    # -- internals -------------------------------------------------------
    def _open_fence(self) -> None:
        from touhou_rl.framefence import FrameFence

        fence = FrameFence.open(timeout=20.0)
        header = fence.header()
        if int(header["pid"]) != int(self.session.pid):
            raise RuntimeError(
                f"stale fence section: pid {header['pid']} != game pid {self.session.pid}"
            )
        fence.configure(enable=True, hold_every=0, hold_max_us=self.hold_max_us)
        self.fence = fence

    def _enter_stage(self) -> None:
        from touhou_rl import menu

        menu.enter_game(
            self.session,
            difficulty=self.difficulty,
            practice_stage=self.practice_stage,
        )

    def _wait_alive(self):
        """Wait for the stage-entry invulnerability to end (``player_state == 0``)."""
        deadline = time.perf_counter() + self.wait_alive
        while time.perf_counter() < deadline:
            try:
                state = self.session.read_state(with_bullets=False)
            except Exception:  # noqa: BLE001 - a transient read failure is retried
                time.sleep(0.05)
                continue
            if int(state.player_state) == 0 and not bool(state.is_demo):
                return int(state.gameplay_frame)
            time.sleep(0.05)
        return None

    def _open_sampler(self) -> None:
        from touhou_rl.framefence import FenceFrameSampler

        # The fence refuses to hold until the reader has acknowledged once.
        self.fence.ack(self.fence.ticket)
        self.fence.configure(
            enable=True,
            pixels=True,
            hold_every=1,
            hold_min_us=0,
            hold_max_us=self.hold_max_us,
        )
        self.sampler = FenceFrameSampler(
            self.session,
            self.fence,
            with_pixels=True,
            with_enemies=True,
            accept_current=True,
        )

    def _skip_intro(self):
        """Run the stage-entry title card out before any decision is recorded.

        The card is drawn over the playfield for a few seconds.  It is skipped
        with the fence **not** holding: at 60 fps the card passes in ~7 s, while
        draining it one acknowledged frame at a time costs ~20 s per episode
        (measured at ~20 samples/s).  With twenty episodes per arm that
        difference is most of the experiment's wall clock.
        """
        if self.min_stage_frames <= 0:
            return None
        self.fence.configure(enable=True, hold_every=0, hold_max_us=self.hold_max_us)
        deadline = time.perf_counter() + 25.0
        while time.perf_counter() < deadline:
            try:
                state = self.session.read_state(with_bullets=False)
            except Exception:  # noqa: BLE001 - a transient read failure is retried
                time.sleep(0.05)
                continue
            reached = int(state.stage_frames)
            if reached >= self.min_stage_frames:
                return reached
            time.sleep(0.02)
        return None

    def _start_session(self):
        from touhou_rl.session import GameSession

        self.session = GameSession(self._options).start()
        self._open_fence()
        self._enter_stage()
        self.alive_at = self._wait_alive()
        # Order matters: the intro is skipped with hold disabled, then the sampler
        # is opened (ack + hold_every=1).  Opening it first would make the skip
        # wait for one ack per frame.
        self.intro_skipped = self._skip_intro()
        self._open_sampler()

    # -- lifecycle -------------------------------------------------------
    def boot(self) -> None:
        # The fence helper lives next to the other research tools, not inside the
        # submodule; the probe does the same three-path insert.
        for path in (ROOT, ROOT / "tools/rl", ROOT / "third_party/th08/scripts"):
            if str(path) not in sys.path:
                sys.path.insert(0, str(path))

        from frame_fence_round1 import prepare_fence_template

        from touhou_rl.session import SessionOptions, prepare_run_dir

        if not FENCE_EXE.is_file() or not FENCE_ADDRESSES.is_file():
            raise SystemExit(f"missing fence build under {FENCE_TEMPLATE}")
        template = prepare_fence_template()
        prepare_run_dir(
            self.run_dir,
            template,
            windowed=True,
            default_difficulty=self.difficulty,
            use_postmessage_input=False,
            force=True,
        )
        self._options = SessionOptions(
            run_dir=self.run_dir, windowed=True, boot_timeout_s=45.0
        )
        self._start_session()
        self._booted = False

    def restart(self):
        """Return ``(session, sampler)`` for a fresh episode of the same event."""
        if not self._booted:
            # The stage entered by boot() is the first episode's start.
            self._booted = True
            return self.session, self.sampler

        self._release_and_close()
        self._start_session()
        return self.session, self.sampler

    def _release_and_close(self) -> None:
        try:
            if self.session is not None and self.session.keyboard is not None:
                self.session.keyboard.release_all()
        except Exception:  # noqa: BLE001 - best effort before a relaunch
            pass
        try:
            if self.fence is not None and hasattr(self.fence, "close"):
                self.fence.close()
        except Exception:  # noqa: BLE001
            pass
        try:
            if self.session is not None:
                self.session.close()
        except Exception:  # noqa: BLE001
            pass

    def close(self) -> None:
        self._release_and_close()
