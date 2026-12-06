"""Replay decoding tests for v3.8.0 (no game, no files).

The record layout is backed by ``ReplayManager.hpp`` (``C_ASSERT(sizeof(ReplayInputSync)
== 0x6)``), so the decoder is tested against constructed streams.  The statistics
are about the player's inputs only -- no test here claims anything about bullets.
"""

from __future__ import annotations

import pytest

from touhou_rl.v380.replay import (
    InputRecord,
    ReplayError,
    align_masks,
    decode_records,
    direction_switches,
    hold_runs,
    horizontal_sign,
    rank_candidates,
    summarise,
    unknown_flag_frames,
    window_stats,
)

LEFT = 0x40
RIGHT = 0x80
SHOOT = 0x01


def payload(masks, *, extended: bool = False) -> bytes:
    out = bytearray()
    for mask in masks:
        out += int(mask).to_bytes(2, "little")
        if extended:
            out += (0).to_bytes(2, "little") + (1234).to_bytes(2, "little")
    return bytes(out)


def records_from(masks) -> list[InputRecord]:
    return decode_records(payload(masks), extended=False)


def test_decodes_two_byte_records():
    records = decode_records(payload([0x00, LEFT, LEFT | SHOOT]), extended=False)
    assert [record.mask for record in records] == [0x00, LEFT, LEFT | SHOOT]
    assert [record.frame for record in records] == [0, 1, 2]
    assert all(record.event_flags is None for record in records)


def test_decodes_six_byte_extended_records():
    records = decode_records(payload([RIGHT, 0x02], extended=True), extended=True)
    assert [record.mask for record in records] == [RIGHT, 0x02]
    assert all(record.event_flags == 0 for record in records)
    assert all(record.rng_seed == 1234 for record in records)


def test_rejects_a_misaligned_stream():
    with pytest.raises(ReplayError, match="stride"):
        decode_records(b"\x01\x02\x03", extended=False)


def test_rejects_bits_outside_the_known_mask():
    with pytest.raises(ReplayError, match="outside 0x1FF"):
        decode_records(payload([0x4000]), extended=False)


def test_unknown_flags_can_be_kept_but_are_counted():
    records = decode_records(
        payload([0x40, 0x4040, 0x4080, 0x00]), extended=False, allow_unknown_flags=True
    )
    assert [record.mask for record in records] == [0x40, 0x4040, 0x4080, 0x00]
    assert unknown_flag_frames(records) == {"0x4000": 2}
    # The unknown flag does not disturb movement analysis.
    assert direction_switches(records) == [2]


def test_rejects_empty_stream():
    with pytest.raises(ReplayError, match="empty"):
        decode_records(b"", extended=False)


def test_hold_runs_merge_repeats():
    runs = hold_runs(records_from([0, 0, LEFT, LEFT, LEFT, 0]))
    assert [(run.mask, run.start, run.length) for run in runs] == [
        (0, 0, 2),
        (LEFT, 2, 3),
        (0, 5, 1),
    ]
    assert runs[1].end == 5


def test_horizontal_sign_treats_both_keys_as_neutral():
    assert horizontal_sign(LEFT) == -1
    assert horizontal_sign(RIGHT) == 1
    assert horizontal_sign(0) == 0
    assert horizontal_sign(LEFT | RIGHT) == 0  # cancelling input, not a switch


def test_direction_switches_count_reversals_only():
    masks = [LEFT, LEFT, 0, RIGHT, RIGHT, LEFT, 0, RIGHT]
    switches = direction_switches(records_from(masks))
    assert switches == [3, 5, 7]


def test_window_stats_measure_holding_and_switching():
    masks = [LEFT] * 100 + [RIGHT] * 100 + [0] * 100
    stats = window_stats(records_from(masks), window=200, stride=100)
    assert stats[0].switches == 1
    assert stats[0].hold_ratio > 0.98
    assert stats[0].mean_run > 90


def test_window_rejects_a_tiny_window():
    with pytest.raises(ReplayError, match="window must be"):
        window_stats(records_from([0] * 10), window=10)


def test_rank_candidates_prefers_frequent_switching():
    quiet = window_stats(records_from([LEFT] * 300 + [0] * 300), window=300, stride=300)
    busy_masks = []
    for _ in range(30):
        busy_masks += [LEFT] * 10 + [RIGHT] * 10
    busy = window_stats(records_from(busy_masks), window=300, stride=300)
    ranked = rank_candidates(list(quiet) + list(busy), limit=2, min_switches=5)
    assert ranked and ranked[0].switches >= ranked[-1].switches
    assert ranked[0].switches > quiet[0].switches


def test_rank_candidates_can_return_nothing():
    quiet = window_stats(records_from([LEFT] * 300), window=300, stride=300)
    assert rank_candidates(quiet, min_switches=5) == []


def test_summarise_reports_input_only_statistics():
    payload_masks = [0] * 60 + [LEFT | SHOOT] * 60 + [LEFT | 0x04] * 30 + [0x02] * 1
    stats = summarise(records_from(payload_masks))
    assert stats["frames"] == 151
    assert stats["bombFrames"] == 1
    assert 0.0 <= stats["focusRatio"] <= 1.0
    assert stats["longestRunFrames"] == 60


def test_align_masks_slices_by_stage_frame():
    records = records_from([0, 0, LEFT, LEFT | SHOOT, RIGHT])
    assert align_masks(records, start_frame=2, count=2) == [LEFT, LEFT | SHOOT]
    assert align_masks(records, start_frame=4, count=1) == [RIGHT]
    assert align_masks(records, start_frame=0, count=0) == []


def test_align_masks_refuses_a_window_outside_the_recording():
    records = records_from([0, 0, 0])
    with pytest.raises(ReplayError, match="outside the stage"):
        align_masks(records, start_frame=2, count=5)
    with pytest.raises(ReplayError, match="outside the stage"):
        align_masks(records, start_frame=-1, count=2)
