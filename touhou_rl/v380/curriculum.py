"""Real-event curriculum contract for v3.8.0 (W3).

The v3.7.3 failure was not "the model could not learn"; it was that tasks were
admitted without anyone checking **what the player can see when the decision is
made**.  So an event is not a valid curriculum item until it records:

* where it comes from (replay identity, stage, exact frame range);
* what is visible at the decision frame (cues, not conclusions);
* what the contrasting behaviour is (the event must teach a *difference*);
* who reviewed it and whether the review is finished.

Grouping is by source (replay + stage), never by frame, so a window cannot leak
into two splits.  Nothing here claims an event is representative; that is what the
review status is for.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Mapping, Sequence

MECHANISMS = ("aimed_burst", "wide_wall", "narrow_gap", "crossing", "recovery", "rest")
REVIEW_STATES = ("draft", "reviewed", "rejected")

#: A window shorter than this cannot contain "before and after" a decision.
MIN_EVENT_FRAMES = 120


class CurriculumError(ValueError):
    """The event set is not a valid curriculum."""


@dataclass(frozen=True)
class EventRecord:
    """One real segment, with the evidence needed to accept or reject training on it."""

    event_id: str
    replay: str
    replay_sha256: str
    stage: int
    start_frame: int
    end_frame: int
    difficulty: str
    shot: str
    mechanism: str
    #: What the player can actually see at the decision frame, in plain words.
    visible_cues: str
    #: What "the better move" looks like, and what the counter-example looks like.
    should_move: str
    should_hold: str
    practice: bool = False
    review: str = "draft"
    reviewer: str = ""
    notes: str = ""

    @property
    def frames(self) -> int:
        return self.end_frame - self.start_frame

    @property
    def group(self) -> str:
        """Split unit: one recording's stage. Frames never cross groups.

        The full digest is used rather than a prefix: a truncated key would let
        two recordings share a group, and a shared group is a leaked split.
        """
        return f"{self.replay_sha256.lower()}:{self.stage}"

    def problems(self) -> list[str]:
        found: list[str] = []
        if not self.event_id or "/" in self.event_id:
            found.append("event_id must be a non-empty name without slashes")
        if not self.replay:
            found.append("missing replay name")
        if len(self.replay_sha256) != 64 or any(
            character not in "0123456789abcdefABCDEF" for character in self.replay_sha256
        ):
            found.append("replay_sha256 must be 64 hex characters")
        if self.stage < 0:
            found.append("stage must be >= 0")
        if self.start_frame < 0:
            found.append("start_frame must be >= 0")
        if self.end_frame <= self.start_frame:
            found.append("end_frame must be after start_frame")
        if self.frames < MIN_EVENT_FRAMES:
            found.append(f"window is {self.frames} frames; at least {MIN_EVENT_FRAMES} are required")
        if not self.difficulty:
            found.append("missing difficulty")
        if not self.shot:
            found.append("missing shot")
        if self.mechanism not in MECHANISMS:
            found.append(f"unknown mechanism {self.mechanism!r}")
        # The two rules that v3.7.3 lacked.
        if not self.visible_cues.strip():
            found.append(
                "missing visible_cues: an event without a statement of what is on screen "
                "at the decision frame cannot be admitted"
            )
        if not self.should_move.strip() or not self.should_hold.strip():
            found.append(
                "missing contrast: both should_move and should_hold must say what the "
                "behaviour looks like, otherwise the event teaches nothing"
            )
        if self.review not in REVIEW_STATES:
            found.append(f"unknown review state {self.review!r}")
        if self.review != "draft" and not self.reviewer.strip():
            found.append("a reviewed event needs a named reviewer")
        return found

    def as_dict(self) -> dict:
        return {
            "eventId": self.event_id,
            "replay": self.replay,
            "replaySha256": self.replay_sha256,
            "stage": self.stage,
            "startFrame": self.start_frame,
            "endFrame": self.end_frame,
            "frames": self.frames,
            "difficulty": self.difficulty,
            "shot": self.shot,
            "practice": self.practice,
            "mechanism": self.mechanism,
            "visibleCues": self.visible_cues,
            "shouldMove": self.should_move,
            "shouldHold": self.should_hold,
            "review": self.review,
            "reviewer": self.reviewer,
            "notes": self.notes,
            "group": self.group,
        }


def validate(events: Iterable[EventRecord]) -> list[str]:
    """All problems across the set, including cross-event conflicts."""
    events = list(events)
    problems: list[str] = []
    seen: dict[str, EventRecord] = {}
    for event in events:
        for item in event.problems():
            problems.append(f"{event.event_id}: {item}")
        if event.event_id in seen:
            problems.append(f"duplicate event_id {event.event_id}")
        seen[event.event_id] = event
    for index, first in enumerate(events):
        for second in events[index + 1 :]:
            if first.group != second.group:
                continue
            if first.start_frame < second.end_frame and second.start_frame < first.end_frame:
                problems.append(
                    f"{first.event_id} and {second.event_id} overlap in group {first.group}"
                )
    return problems


def require_valid(events: Iterable[EventRecord]) -> None:
    problems = validate(events)
    if problems:
        raise CurriculumError("invalid curriculum:\n" + "\n".join(problems))


def assign_splits(
    events: Sequence[EventRecord], *, fractions: tuple[float, float, float] = (0.6, 0.2, 0.2)
) -> dict[str, list[str]]:
    """Deterministic, group-disjoint split assignment.

    Groups are sorted by their key and dealt in order, so the same set always
    produces the same split.  A group is never split across two roles.
    """
    _check_fractions(fractions)
    require_valid(events)
    groups: dict[str, list[EventRecord]] = {}
    for event in events:
        groups.setdefault(event.group, []).append(event)
    if len(groups) < 3:
        raise CurriculumError(
            f"{len(groups)} group(s): at least 3 are required to form train/valid/test "
            "without leaking a group across roles"
        )
    keys = sorted(groups)
    total = len(events)
    targets = [max(1, round(total * share)) for share in fractions]
    roles = ("train", "valid", "test")
    assignment: dict[str, list[str]] = {role: [] for role in roles}
    counts = {role: 0 for role in roles}
    for key in keys:
        # Take whichever role is furthest below its target; ties go to the earlier
        # role, which keeps the assignment stable.
        shortfall = [targets[i] - counts[roles[i]] for i in range(3)]
        role = roles[max(range(3), key=lambda i: (shortfall[i], -i))]
        for event in sorted(groups[key], key=lambda item: item.event_id):
            assignment[role].append(event.event_id)
        counts[role] += len(groups[key])
    return assignment


def _check_fractions(fractions: Sequence[float]) -> None:
    if len(fractions) != 3:
        raise CurriculumError("three fractions are required")
    if any(value <= 0 for value in fractions):
        raise CurriculumError("every fraction must be positive")
    if abs(sum(fractions) - 1.0) > 1e-6:
        raise CurriculumError(f"fractions must sum to 1, got {sum(fractions)}")


@dataclass
class ReviewSheet:
    """What a human reviewer needs to accept or reject an event."""

    rows: list[dict] = field(default_factory=list)

    def as_markdown(self) -> str:
        lines = [
            "| event | replay | stage | frames | mechanism | review | what to check |",
            "|---|---|---|---|---|---|---|",
        ]
        for row in self.rows:
            lines.append(
                f"| {row['eventId']} | {row['replay']} | {row['stage']} | "
                f"{row['startFrame']}–{row['endFrame']} | {row['mechanism']} | "
                f"{row['review']} | cues: {row['visibleCues']} |"
            )
        return "\n".join(lines)


def review_sheet(events: Sequence[EventRecord]) -> ReviewSheet:
    """A table for a human to fill in; ordering is deterministic."""
    ordered = sorted(events, key=lambda item: (item.difficulty, item.replay, item.start_frame))
    return ReviewSheet(rows=[event.as_dict() for event in ordered])


def coverage(events: Sequence[EventRecord]) -> dict[str, object]:
    """What the set actually covers, so a gap is visible before training."""
    by_mechanism: dict[str, int] = {}
    by_difficulty: dict[str, int] = {}
    for event in events:
        by_mechanism[event.mechanism] = by_mechanism.get(event.mechanism, 0) + 1
        by_difficulty[event.difficulty] = by_difficulty.get(event.difficulty, 0) + 1
    reviewed = sum(1 for event in events if event.review == "reviewed")
    return {
        "events": len(events),
        "groups": len({event.group for event in events}),
        "frames": sum(event.frames for event in events),
        "reviewed": reviewed,
        "byMechanism": dict(sorted(by_mechanism.items())),
        "byDifficulty": dict(sorted(by_difficulty.items())),
        "missingMechanisms": [name for name in MECHANISMS if name not in by_mechanism],
    }
