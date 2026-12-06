"""Verify native teacher forks against independent real-engine continuations."""

import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from tools.rl.v904_logic_learning import action_mask, save_json
from tools.rl.v906_logic_rescue import AttachedBranches
from tools.rl.v1063_terminal_teacher_training import RECIPE
from touhou_rl.training_arena.logic import sha256, require_muted
from touhou_rl.training_arena.phase_logic import PhaseLogicEnv
from touhou_rl.training_arena.fork_logic import ForkPhaseEnv

OUT = Path('.tmp_v1095_private_fork_probe_20261130')
BINARY = Path('/root/v1094_private_fork_20261130/build/th08-sim')
REFERENCE = Path('/root/v1004_native_phase_20261130/build/th08-sim')
GAME = Path('/root/v400-data/game')


def restore(env, row, arrays, index):
    reset = env.reset(row['seed'])
    assert reset == row['reset_state'] and env.reset_reply['hash'] == row['reset_hash']
    masks = np.repeat(arrays['mask'][:index], np.diff(np.r_[0, arrays['frame'][:index]])).astype(np.uint16)
    if len(masks) > 2:
        env.sequence(masks[:-2])
        cooldown = round(float(arrays['features'][index-1, 393])*32)
        env.observe(int(arrays['action'][index-2]), cooldown, RECIPE)
        env.fast_step(int(arrays['action'][index-1]), int(arrays['mask'][index-1]), cooldown, RECIPE, 2)
    else:
        env.sequence(masks)
    previous = int(arrays['action'][index-1])
    cooldown = round(float(arrays['features'][index, 393])*32)
    state, vector, _ = env.observe(previous, cooldown, RECIPE)
    assert np.array_equal(vector, arrays['features'][index])
    return state, vector, previous, cooldown


def main():
    OUT.mkdir(exist_ok=False)
    for relative in ('tools/rl/v1095_private_fork_probe.py', 'touhou_rl/training_arena/fork_logic.py',
                     'touhou_rl/training_arena/logic.py', 'touhou_rl/training_arena/phase_logic.py'):
        target = OUT/'sources'/relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT/relative, target)
    source = Path('.tmp_v1077_supported_student_cold_20261130/campaign-36404')
    row = json.loads((source/'episode.json').read_text())
    assert row['normal_cleared'] and sha256(source/'trajectory.npz') == row['trajectory_sha256']
    with np.load(source/'trajectory.npz', allow_pickle=False) as data:
        arrays = {key: data[key].copy() for key in ('features', 'action', 'mask', 'frame', 'stage')}
    index = int(np.flatnonzero(arrays['stage'] == 7)[0])+512
    with PhaseLogicEnv(BINARY, GAME, OUT/'parent') as parent, PhaseLogicEnv(REFERENCE, GAME, OUT/'independent') as reference:
        state, vector, previous, cooldown = restore(parent, row, arrays, index)
        other, comparison, _, _ = restore(reference, row, arrays, index)
        assert state == other and np.array_equal(vector, comparison)
        engine = AttachedBranches(parent)
        parent_hash, parent_state = engine.hash(), parent.state()
        template = engine.park()
        started = time.perf_counter()
        with ForkPhaseEnv(parent, template, OUT/'branch-a') as child, ForkPhaseEnv(parent, template, OUT/'branch-b') as isolated:
            creation_seconds = time.perf_counter()-started
            first, features, _ = child.observe(previous, cooldown, RECIPE)
            assert first == state and np.array_equal(features, vector)
            second, features2, _ = isolated.observe(previous, cooldown, RECIPE)
            assert second == state and np.array_equal(features2, vector)
            assert child.data != isolated.data and child.data != parent.data
            # A separate branch takes different real inputs; no parent changes.
            isolated.fast_step(30, action_mask(30), cooldown, RECIPE, 8)
            assert engine.hash() == parent_hash and parent.state() == parent_state
            assert child.state() == state
            matched = hazards = 0
            for j in range(index, len(arrays['action'])):
                action, mask = int(arrays['action'][j]), int(arrays['mask'][j])
                actual = child.fast_step(action, mask, cooldown, RECIPE, 2)
                expected = reference.fast_step(action, mask, cooldown, RECIPE, 2)
                assert actual[0] == expected[0] and np.array_equal(actual[1], expected[1]), (j, 'fork/state/features')
                assert actual[2:] == expected[2:], (j, 'cooldown/advance/status')
                if j+1 < len(arrays['features']):
                    assert np.array_equal(actual[1], arrays['features'][j+1]), (j, 'original online input')
                cooldown = actual[2]
                matched += 1
                if matched % 128 == 0:
                    assert child.hazards() == reference.hazards(), (j, 'hazard export')
                    hazards += 1
                if matched % 2048 == 0:
                    print('native fork exact decisions', matched, flush=True)
            assert actual[4]['cleared'] == 1 and actual[4]['supervisor'] == 9
            assert child.frames == row['frames'] and engine.hash() == parent_hash and parent.state() == parent_state
            case = {'seed': row['seed'], 'origin_frame': state['frame'], 'matched_online_decisions': matched,
                    'matched_full_hazard_exports': hazards, 'two_fork_creation_seconds': creation_seconds,
                    'private_data_directories': [str(parent.data), str(child.data), str(isolated.data)],
                    'parent_unchanged': True, 'original_online_all522_equal': True, 'native_final_status': actual[4]}
            save_json(OUT/'case.json', case)
        require_muted(parent.data)
        require_muted(child.data)
        require_muted(isolated.data)
    save_json(OUT/'verification.json', {'binary_sha256': sha256(BINARY), 'reference_sha256': sha256(REFERENCE),
              'case': case, 'scope': 'actual copied native state, private muted cfg/cwd, independent archive offsets; full suffix equals independent old engine and original successful inputs; no acceptance or universal physics claim'})


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--binary', type=Path, default=BINARY)
    parser.add_argument('--out', type=Path, default=OUT)
    args = parser.parse_args()
    BINARY = args.binary
    OUT = args.out
    main()
