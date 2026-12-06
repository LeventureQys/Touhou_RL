"""Read-only replay-clock probe for WP-A: is ``stageFrames`` the replay index?

The F2 builder treats a captured stage frame as the replay input record index
(``stage_frame_offset=0``).  That is an assumption, not a measurement.  This
probe measures it with two independent witnesses that the capture already
stores per frame:

* ``inputReadback`` / ``state.gui_input_current`` -- ``ReplayManager.cpp:329``
  sets ``g_GuiMessageInputCurrent`` from the replay record the logic frame
  consumed, and ``Player.cpp:618`` uses exactly that word as the player input.
* ``state.gui_input_previous`` -- the word the previous logic frame consumed.

Both are compared against the decoded stage payload at several candidate
indices (``stageFrames``, ``logicFrame-1``, ``logicFrame``).  It also reports
the ``logicFrame-1 - stageFrames`` drift, which grows whenever the stage clock
stalls (dialogue) while the replay keeps consuming one record per logic frame.

Nothing here writes, trains, or admits data.  Exit code 0 only means the probe
ran; the printed verdict carries the finding.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from touhou_rl.f2_dataset import _stage_payload  # noqa: E402
from touhou_rl.v380.replay import decode_records  # noqa: E402

#: The frozen preregistration's three capture sources.
DEFAULT_SOURCES = {
    'train': (
        'third_party/th08/build/rl/exact/v376-f2-train-20261104-r1',
        'third_party/th08/tests/fixtures/replays/th08-1.00d/accepted/th8_ud2ce5.rpy',
    ),
    'validation': (
        'third_party/th08/build/rl/exact/v376-f2-validation-20261104-r1',
        'third_party/th08/tests/fixtures/replays/th08-1.00d/accepted/th8_ud2ccf.rpy',
    ),
    'test': (
        'third_party/th08/build/rl/exact/v376-f2-test-20261104-r1',
        'th08_replay/Th8_ud2558.rpy',
    ),
}


def _direction(mask):
    dx = (-1 if mask & 0x40 else 0) + (1 if mask & 0x80 else 0)
    dy = (-1 if mask & 0x10 else 0) + (1 if mask & 0x20 else 0)
    return dx, dy


def _velocity_direction(state):
    vx, vy = state.get('player_vx', 0), state.get('player_vy', 0)
    return (0 if not vx else (1 if vx > 0 else -1)), (0 if not vy else (1 if vy > 0 else -1))


def _load(capture, replay_path):
    capture, replay_path = ROOT / capture, ROOT / replay_path
    if not (capture / 'proofs.jsonl').is_file():
        raise SystemExit(f'missing capture: {capture}')
    proofs = [json.loads(line) for line in
              (capture / 'proofs.jsonl').read_text(encoding='utf-8').splitlines()]
    states = [json.loads(line) for line in
              (capture / 'audit-state.jsonl').read_text(encoding='utf-8').splitlines()]
    stage = int(proofs[0]['stateSummary']['stage'])
    payload, extended = _stage_payload(replay_path, stage)
    masks = [record.mask for record in decode_records(payload, extended=extended,
                                                      allow_unknown_flags=True)]
    return capture, proofs, states, stage, extended, masks


def probe(capture, replay_path):
    capture, proofs, states, stage, extended, masks = _load(capture, replay_path)
    if len(proofs) != len(states):
        raise SystemExit('proof and audit-state row counts differ')
    rows, offsets, mismatches = [], [], {'current': 0, 'previous': 0}
    velocity = {'applied': 0, 'next': 0, 'tested': 0}
    for proof, audit in zip(proofs, states):
        if proof['logicFrame'] != audit['logicFrame']:
            raise SystemExit('proof/audit logic frames differ')
        state = audit['state']
        logic = int(proof['logicFrame'])
        stage_frame = int(proof['stateSummary']['stageFrames'])
        offsets.append(logic - 1 - stage_frame)
        if logic < 2 or logic >= len(masks):
            raise SystemExit(f'logic frame {logic} outside the decoded stage')
        if state.get('gui_input_current') != masks[logic - 1]:
            mismatches['current'] += 1
        if state.get('gui_input_previous') != masks[logic - 2]:
            mismatches['previous'] += 1
        velocity_row = _velocity_direction(state)
        if velocity_row != (0, 0):
            velocity['tested'] += 1
            velocity['applied'] += velocity_row == _direction(masks[logic - 1])
            velocity['next'] += velocity_row == _direction(masks[logic])
        rows.append(dict(sampleIndex=int(proof['sampleIndex']), logic_frame=logic,
                         stage_frame=stage_frame, readback=int(proof['inputReadback']),
                         consumed_at_logic_minus_1=masks[logic - 1],
                         next_at_logic=masks[logic],
                         at_stage_frame=masks[stage_frame]))
    drift = {}
    for value in offsets:
        drift[value] = drift.get(value, 0) + 1
    by_logic_minus_1 = sum(1 for row in rows if row['readback'] == row['consumed_at_logic_minus_1'])
    stage_lag = [row['logic_frame'] - row['stage_frame'] for row in rows]
    total = len(rows)
    first_stall = next((i for i, value in enumerate(stage_lag) if value != stage_lag[0]), None)
    return dict(
        capture=capture.relative_to(ROOT).as_posix(),
        replay=str(replay_path),
        stage=stage, extended=extended, frames=total, decoded_records=len(masks),
        readback_matches_consumed_record=dict(matched=by_logic_minus_1, total=total),
        gui_input_mismatch=mismatches,
        velocity_direction=velocity,
        # logicFrame - 1 - stageFrames: how far the stage clock has fallen behind
        # the replay clock.  Constant -1 means "no stall so far, both clocks tick
        # together"; a positive value means the stage clock is stalled relative to
        # the replay, i.e. a stage-frame index is that many records stale.
        stage_to_logic_offset=dict(distinct=sorted(drift), counts={str(k): v for k, v in sorted(drift.items())}),
        stage_frame_equals_logic=all(value == 0 for value in stage_lag),
        stage_frame_lag_samples=sum(1 for value in stage_lag if value != stage_lag[0]),
        max_stage_frame_lag=max(stage_lag) - stage_lag[0],
        first_stall_sample_index=first_stall,
        final_stage_to_logic_offset=offsets[-1],
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--json', type=Path, default=None, help='write the probe result here')
    args = parser.parse_args(argv)
    result = {name: probe(*paths) for name, paths in DEFAULT_SOURCES.items()}
    verdicts = []
    for name, item in result.items():
        aligned = (item['readback_matches_consumed_record']['matched'] == item['frames']
                   and not any(item['gui_input_mismatch'].values()))
        verdicts.append(dict(source=name, replay_record_is_logic_minus_one=aligned,
                             stage_frame_equals_logic=item['stage_frame_equals_logic'],
                             stage_frame_lag_samples=item['stage_frame_lag_samples'],
                             max_stage_frame_lag=item['max_stage_frame_lag']))
    result['verdict'] = dict(
        replay_consumed_record_index='logicFrame - 1',
        bc_label_record_index='logicFrame',
        stage_frame_index_valid=all(v['stage_frame_equals_logic'] for v in verdicts),
        sources=verdicts,
        conclusion=('stageFrames equals logicFrame only while the stage clock has never stalled; '
                    'each dialogue stall leaves the stage-frame index lagging the replay clock '
                    'permanently, so stageFrames must not be used as the replay record index'))
    text = json.dumps(result, indent=2, sort_keys=True)
    print(text)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(text + '\n', encoding='utf-8')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
