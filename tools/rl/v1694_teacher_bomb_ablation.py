"""Measure the effect of Bomb in the 6B teacher's actual repair action set."""

import argparse
import os
from pathlib import Path
import shutil
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tools.rl.v904_logic_learning import save_json
from tools.rl.v1541_west8_trigger_endings import identity
from tools.rl.v1636_early_terminal_credit_fit import read
from tools.rl import v1693_low_stock_teacher_takeover as takeover
from touhou_rl.training_arena.logic import sha256


def main(reference_run, out):
    identity()
    assert sha256(takeover.teacher.BINARY) == takeover.FORK_SHA
    original = reference_run / 'takeover-7'
    plan = read(reference_run / 'plan.json')
    row = read(original / 'episode.json')
    proof = read(original / 'independent-audit' / 'verification.json')
    assert plan['training_only'] and plan['seed'] == row['seed'] == takeover.SEED
    assert row['normal_cleared'] and proof['all_per_frame_hashes_equal'] and proof['frames'] == row['frames']
    assert proof['native_final_status'] == row['final_native_status']
    assert sha256(original / 'trajectory.npz') == row['trajectory_sha256']
    src = Path(plan['source'])
    assert sha256(src / 'episode.json') == plan['source_episode_sha256']
    assert sha256(src / 'trajectory.npz') == plan['source_trajectory_sha256']
    with np.load(original / 'trajectory.npz', allow_pickle=False) as data:
        changed = data['teacher_corrected'].astype(bool) & ((data['action'] % 2) != 0)
        assert changed.any() and np.all(data['stage'][changed] == 7)
        original_bomb_frames = data['frame'][changed].tolist()

    out.mkdir(exist_ok=False)
    for path in (Path(__file__), Path(takeover.__file__)):
        shutil.copy2(path, out / path.name)
    save_json(out / 'plan.json', {'training_only': True, 'seed': takeover.SEED, 'source': str(src),
              'reference_episode_sha256': sha256(original / 'episode.json'), 'reference_replay_sha256':
              sha256(original / 'independent-audit' / 'verification.json'), 'reference_corrected_bomb_control_frames': original_bomb_frames,
              'reference_teacher_sha256': plan['teacher_implementation_sha256'], 'ablation_teacher_sha256': sha256(takeover.teacher.__file__),
              'SDL_AUDIODRIVER': 'dummy', 'scope': 'remove Bomb only from searched corrective actions; ordinary Phi continues to choose Bomb'})

    candidate = out / 'takeover-7'
    result = takeover.run(7, src, candidate, allow_repair_bomb=False)
    assert result['6B_entry_lives_Bomb'] == [1,2]
    assert read(candidate / 'plan.json')['teacher_alternatives_allow_bomb'] is False
    with np.load(original / 'trajectory.npz', allow_pickle=False) as full, np.load(candidate / 'trajectory.npz', allow_pickle=False) as reduced:
        end = min(len(full['mask']), len(reduced['mask']))
        start = np.flatnonzero(full['mask'][:end] != reduced['mask'][:end])
        assert len(start)
        first = int(start[0])
        assert np.array_equal(full['features'][first], reduced['features'][first])
        assert first >= result['matched_natural_controls']
        before = {'index': first, 'frame_after_action': int(full['frame'][first]),
                  'original_action': int(full['action'][first]), 'ablation_action': int(reduced['action'][first]),
                  'original_alternative_used_Bomb': bool(full['teacher_corrected'][first] and full['action'][first]%2)}
        ordinary_bomb_controls = int(((reduced['action'] % 2 != 0) & (reduced['stage'] == 7)).sum())
    report = {'training_only': True, 'gradient_updates': 0, 'reference_native_clear': True, 'movement_only': result,
              'first_control_difference': before, 'movement_only_actual_6B_Bomb_controls': ordinary_bomb_controls,
              'reference_corrected_bomb_control_frames': original_bomb_frames}
    save_json(out / 'verification.json', report)
    print('teacher Bomb ablation', report, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    os.environ['SDL_AUDIODRIVER'] = 'dummy'
    assert not args.out.exists()
    try:
        main(args.reference, args.out)
    except Exception as error:
        if args.out.is_dir():
            save_json(args.out / 'execution_failure.json', {'error': repr(error)})
        raise
