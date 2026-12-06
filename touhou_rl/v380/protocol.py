"""W1 live probe: the smallest real-game check, and its verdict rules.

The live part is thin on purpose (it launches the game, so it cannot be unit
tested here).  Everything that decides pass/fail is a pure function over the
records the run produced, so the judgement is testable *before* anyone starts the
game -- and can be re-run on the evidence afterwards.

The acceptance question is narrow: does one decision produce one observation, one
action and one game-reported frame span that agree with each other?
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

#: A decision may not claim more than this many logical frames in the probe;
#: anything larger means the game was not actually stepping with us.
MAX_FRAMES_PER_DECISION = 8

#: Below this the probe says nothing (one decision could be luck).
MIN_DECISIONS = 3


#: ``state.py``: Player.hpp playerState -- 0 alive, 1 spawning, 2 dying, 3 invulnerable.
#: Invulnerable is a normal state right after entering a stage; treating it as
#: "not alive" made the first real probe fail for no reason.
ALIVE_STATES = (0, 3)


@dataclass
class ProbeVerdict:
    passed: bool
    checks: dict[str, bool]
    notes: list[str]

    def as_dict(self) -> dict:
        return {"passed": self.passed, "checks": self.checks, "notes": self.notes}


def evaluate_probe(records: Sequence[Mapping[str, Any]]) -> ProbeVerdict:
    """Decide whether a probe run demonstrated the W1 transition contract.

    ``records`` is one dict per decision with at least: ``frame`` (the frame the
    observation claims), ``next_frame``, ``action``, ``frames_advanced``,
    ``termination``, ``player_state`` and ``logic_frame_before``.
    """
    checks: dict[str, bool] = {}
    notes: list[str] = []

    checks["has_enough_decisions"] = len(records) >= MIN_DECISIONS
    if len(records) < MIN_DECISIONS:
        notes.append(f"only {len(records)} decision(s); {MIN_DECISIONS} are required")

    checks["no_protocol_abort"] = all(
        record.get("termination") != "abort" for record in records
    )
    aborted = [r for r in records if r.get("termination") == "abort"]
    if aborted:
        notes.append(f"{len(aborted)} decision(s) ended in a protocol abort")

    positive = [r for r in records if int(r.get("frames_advanced", 0)) > 0]
    checks["frames_advanced_positive"] = bool(records) and len(positive) == len(records)
    if records and len(positive) != len(records):
        notes.append("at least one decision advanced zero game frames")

    bounded = [
        r for r in records if 0 < int(r.get("frames_advanced", 0)) <= MAX_FRAMES_PER_DECISION
    ]
    checks["frames_advanced_bounded"] = bool(records) and len(bounded) == len(records)
    if records and len(bounded) != len(records):
        too_big = [
            int(r.get("frames_advanced", 0))
            for r in records
            if int(r.get("frames_advanced", 0)) > MAX_FRAMES_PER_DECISION
        ]
        if too_big:
            notes.append(
                f"frame spans {too_big} exceed {MAX_FRAMES_PER_DECISION}: the game was "
                "probably not under our control"
            )

    contiguous = True
    for record in records:
        before = record.get("frame")
        after = record.get("next_frame")
        advanced = record.get("frames_advanced")
        if before is None or after is None or advanced is None:
            contiguous = False
            break
        if int(after) - int(before) != int(advanced):
            contiguous = False
            break
    checks["observation_matches_frame_span"] = contiguous
    if not contiguous and records:
        notes.append(
            "the recorded observation frame and the game's own frame delta disagree"
        )

    alive = [r for r in records if int(r.get("player_state", -1)) in ALIVE_STATES]
    checks["player_alive"] = bool(records) and len(alive) == len(records)
    if records and len(alive) != len(records):
        seen = sorted({int(r.get("player_state", -1)) for r in records})
        notes.append(f"player state(s) {seen} are not in the alive set {ALIVE_STATES}")

    # Invulnerable is legal but weaker evidence: the player cannot die there.
    vulnerable = [r for r in records if int(r.get("player_state", -1)) == 0]
    checks["reached_normal_play"] = bool(vulnerable)
    if records and not vulnerable:
        notes.append(
            "every recorded decision was invulnerable (player_state=3): the "
            "transition contract holds, but normal play was not sampled"
        )

    if len(records) >= 2:
        increasing = all(
            int(later["frame"]) >= int(earlier["frame"])
            for earlier, later in zip(records, records[1:])
        )
        checks["frames_monotonic"] = increasing
        if not increasing:
            notes.append("observation frames are not monotonic: clock went backwards")
    else:
        checks["frames_monotonic"] = False
        notes.append("not enough decisions to check monotonicity")

    passed = all(checks.values())
    if passed:
        notes.append(
            "one decision = one observation = one game-reported frame span; this is a "
            "transition-contract check, not a gameplay claim"
        )
    return ProbeVerdict(passed=passed, checks=checks, notes=notes)


def build_record(
    *,
    step,
    result,
    action: int,
    requested_frames: int,
    player_state: int,
    policy: str = "constant",
) -> dict:
    """One decision's evidence row, from the contract objects themselves."""
    if step.result is None:
        raise ValueError("cannot build a record for an unexecuted step")
    return {
        "index": int(step.frame),
        "policy": policy,
        "action": int(action),
        "frame": int(step.frame),
        "next_frame": int(result.next_frame),
        "frames_advanced": int(result.frames),
        "requested_frames": int(requested_frames),
        "reward": float(result.reward),
        "termination": result.termination.value,
        "player_state": int(player_state),
        "reason": str(result.info.get("termination_reason", "")),
    }
