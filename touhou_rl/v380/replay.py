"""Offline replay input analysis for v3.8.0 (W3 groundwork).

The record format is source-backed, not guessed: ``ReplayManager.hpp`` declares

```text
struct ReplayInputSync { u16 input; u16 eventFlags; u16 rngSeed; };  // sizeof == 0x6
```

so a stage's input stream is either 2-byte ``u16`` masks or 6-byte sync records.
This module decodes that stream and computes behaviour statistics a human can
review.  It answers "which recorded segments look like active dodging" -- it does
**not** identify aimed bullets, because inputs alone cannot show where bullets
went.

Every number here is about the *player's* inputs.  Nothing in this module may be
used as a claim about what was on screen.
"""

from __future__ import annotations

from dataclasses import dataclass
from bisect import bisect_left
from typing import Iterable, Sequence

#: ``spec.BTN_*`` uses bits 0..8; anything above means the record layout differs.
VALID_MASK_BITS = 0x1FF

#: Minimum logical frames a window must cover to be worth reviewing.
MIN_WINDOW_FRAMES = 120


class ReplayError(ValueError):
    """The payload cannot be decoded as a TH08 input stream."""


@dataclass(frozen=True)
class InputRecord:
    frame: int
    mask: int
    event_flags: int | None = None
    rng_seed: int | None = None


def decode_records(
    payload: bytes, *, extended: bool, allow_unknown_flags: bool = False
) -> list[InputRecord]:
    """Decode one stage's input stream into per-logical-frame records.

    ``allow_unknown_flags`` keeps bits above ``0x1FF`` instead of rejecting the
    file.  That is not a licence to ignore them: the bits are preserved in
    ``mask`` and must be reported through :func:`unknown_flag_frames`, so a reader
    can see how often a recording carried bits this decoder does not interpret.
    Movement analysis only ever looks at the low direction bits, which these flags
    do not touch.
    """
    stride = 6 if extended else 2
    size = len(payload)
    if size == 0:
        raise ReplayError("empty input stream")
    if size % stride:
        raise ReplayError(f"{size} bytes is not a multiple of the {stride}-byte stride")
    records: list[InputRecord] = []
    for index in range(size // stride):
        base = index * stride
        mask = int.from_bytes(payload[base : base + 2], "little")
        if mask & ~VALID_MASK_BITS and not allow_unknown_flags:
            raise ReplayError(
                f"frame {index} mask 0x{mask:04X} sets bits outside 0x1FF; the record "
                "layout is not what this decoder assumes (pass allow_unknown_flags=True "
                "only if the bits are reported as unknown)"
            )
        if extended:
            event_flags = int.from_bytes(payload[base + 2 : base + 4], "little")
            rng_seed = int.from_bytes(payload[base + 4 : base + 6], "little")
            records.append(InputRecord(index, mask, event_flags, rng_seed))
        else:
            records.append(InputRecord(index, mask))
    return records


def unknown_flag_frames(records: Sequence[InputRecord]) -> dict[str, int]:
    """How many frames carry each bit above ``0x1FF`` (hex key -> frame count)."""
    counts: dict[str, int] = {}
    for record in records:
        high = record.mask & ~VALID_MASK_BITS
        if high:
            counts[f"0x{high:04X}"] = counts.get(f"0x{high:04X}", 0) + 1
    return counts


@dataclass(frozen=True)
class HoldRun:
    mask: int
    start: int
    length: int

    @property
    def end(self) -> int:
        return self.start + self.length


def hold_runs(records: Sequence[InputRecord]) -> list[HoldRun]:
    """Runs of identical consecutive input masks (the player held a key set)."""
    runs: list[HoldRun] = []
    for record in records:
        if runs and runs[-1].mask == record.mask:
            last = runs[-1]
            runs[-1] = HoldRun(last.mask, last.start, last.length + 1)
        else:
            runs.append(HoldRun(record.mask, record.frame, 1))
    return runs


def horizontal_sign(mask: int, left_bit: int = 0x40, right_bit: int = 0x80) -> int:
    """-1 left, +1 right, 0 neutral; both at once counts as neutral (it cancels)."""
    left = bool(mask & left_bit)
    right = bool(mask & right_bit)
    if left == right:
        return 0
    return -1 if left else 1


def direction_switches(records: Sequence[InputRecord]) -> list[int]:
    """Frames where the horizontal direction reversed (ignoring neutral frames)."""
    switches: list[int] = []
    previous = 0
    for record in records:
        sign = horizontal_sign(record.mask)
        if sign == 0:
            continue
        if previous and sign != previous:
            switches.append(record.frame)
        previous = sign
    return switches


@dataclass(frozen=True)
class WindowStat:
    start: int
    length: int
    switches: int
    hold_ratio: float
    mean_run: float

    @property
    def switch_rate(self) -> float:
        return self.switches / self.length if self.length else 0.0

    def as_dict(self) -> dict:
        return {
            "start": self.start,
            "length": self.length,
            "switches": self.switches,
            "switchRate": round(self.switch_rate, 5),
            "holdRatio": round(self.hold_ratio, 4),
            "meanRunFrames": round(self.mean_run, 2),
        }


def window_stats(
    records: Sequence[InputRecord], *, window: int = 300, stride: int = 150
) -> list[WindowStat]:
    """Sliding-window statistics over the input stream."""
    if window < MIN_WINDOW_FRAMES:
        raise ReplayError(f"window must be >= {MIN_WINDOW_FRAMES} frames")
    if stride < 1:
        raise ReplayError("stride must be >= 1")
    if not records:
        return []
    runs = hold_runs(records)
    switches = direction_switches(records)  # sorted by construction
    stats: list[WindowStat] = []
    last_start = max(0, len(records) - window)
    for start in range(0, last_start + 1, stride):
        end = start + window
        inside = sum(
            1
            for frame in switches[bisect_left(switches, start) : bisect_left(switches, end)]
        )
        changed = sum(
            1
            for earlier, later in zip(records[start : end - 1], records[start + 1 : end])
            if earlier.mask != later.mask
        )
        hold_ratio = 1.0 - (changed / max(1, window - 1))
        overlapping = [run for run in runs if run.end > start and run.start < end]
        mean_run = (
            sum(run.length for run in overlapping) / len(overlapping) if overlapping else 0.0
        )
        stats.append(
            WindowStat(
                start=start,
                length=window,
                switches=inside,
                hold_ratio=hold_ratio,
                mean_run=mean_run,
            )
        )
    return stats


def rank_candidates(
    stats: Iterable[WindowStat], *, limit: int = 10, min_switches: int = 12
) -> list[WindowStat]:
    """Windows that look like active dodging, for a human to review.

    Deliberately *not* called "aimed shot detection": high switch rate is also
    what a player does while collecting items or repositioning.
    """
    if limit < 1:
        raise ReplayError("limit must be >= 1")
    eligible = [stat for stat in stats if stat.switches >= min_switches]
    eligible.sort(key=lambda stat: (stat.switch_rate, stat.switches), reverse=True)
    return eligible[:limit]


def align_masks(
    records: Sequence[InputRecord], *, start_frame: int, count: int
) -> list[int]:
    """Masks for ``[start_frame, start_frame + count)`` of a stage.

    Replay capture cannot read the injected input from the game -- the fence
    telemetry reports the *physical* keyboard, which is zero during playback -- so
    the label has to come from the recording itself, aligned by stage frame.
    Out-of-range frames are an error, not a zero: a missing label is not "hold".
    """
    if count < 0:
        raise ReplayError("count must be >= 0")
    start = int(start_frame)
    end = start + int(count)
    if start < 0 or end > len(records):
        raise ReplayError(
            f"frames [{start},{end}) lie outside the stage's {len(records)} records"
        )
    return [records[index].mask for index in range(start, end)]


def summarise(records: Sequence[InputRecord]) -> dict:
    if not records:
        return {"frames": 0}
    runs = hold_runs(records)
    return {
        "frames": len(records),
        "runs": len(runs),
        "meanRunFrames": round(len(records) / len(runs), 2),
        "longestRunFrames": max(run.length for run in runs),
        "neutralRatio": round(
            sum(1 for record in records if horizontal_sign(record.mask) == 0) / len(records), 4
        ),
        "switches": len(direction_switches(records)),
        "bombFrames": sum(1 for record in records if record.mask & 0x02),
        "focusRatio": round(
            sum(1 for record in records if record.mask & 0x04) / len(records), 4
        ),
    }
