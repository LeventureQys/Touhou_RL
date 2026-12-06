"""Audit the failed terminal-PPO screen and the earliest changed actual inputs."""
from concurrent.futures import ProcessPoolExecutor
import argparse
import json
import multiprocessing
from pathlib import Path
import shutil
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.rl.v904_logic_learning import save_json
from tools.rl.v990_fast_rollout_audit import audit
from touhou_rl.training_arena.logic import sha256

SOURCE = Path('.tmp_v1316_trainable_binary_ppo_20261201')
OLD = Path('.tmp_v1293_incremental_campaign_gate_20261201/candidate-1')
INITIAL = Path('.tmp_v1301_binary_campaign_ppo_20261201/initial.ts')


def audit_one(job):
    return audit(Path(job[0]), Path(job[1]), 0)


def divergence(seed, initial, trained):
    old_path = OLD / 'training' / f'campaign-{seed}'
    new_path = SOURCE / 'training' / f'campaign-{seed}'
    old_row = json.loads((old_path / 'episode.json').read_text())
    new_row = json.loads((new_path / 'episode.json').read_text())
    assert sha256(old_path / 'trajectory.npz') == old_row['trajectory_sha256']
    assert sha256(new_path / 'trajectory.npz') == new_row['trajectory_sha256']
    with np.load(old_path / 'trajectory.npz', allow_pickle=False) as data:
        old_x, old_a = data['features'].copy(), data['action'].copy()
    with np.load(new_path / 'trajectory.npz', allow_pickle=False) as data:
        new_x, new_a = data['features'].copy(), data['action'].copy()
        new_frames = data['frame'].copy()
    count = min(len(old_a), len(new_a))
    changed = np.flatnonzero(old_a[:count] != new_a[:count])
    assert len(changed)
    at = int(changed[0])
    observation_first = None
    for begin in range(0, at + 1, 256):
        end = min(at + 1, begin + 256)
        different = np.flatnonzero(np.any(old_x[begin:end] != new_x[begin:end], axis=-1))
        if len(different):
            observation_first = begin + int(different[0])
            break
    x = torch.from_numpy(new_x[at])
    with torch.inference_mode():
        before, _ = initial(x)
        after, _ = trained(x)
        p, q, relative, old_score = initial.components(x)
        _, _, _, new_score = trained.components(x)
    return {
        'seed': seed, 'old_record_sha256': sha256(old_path / 'episode.json'),
        'new_record_sha256': sha256(new_path / 'episode.json'),
        'old_cleared': old_row['normal_cleared'], 'new_cleared': new_row['normal_cleared'],
        'first_changed_action_index': at, 'first_changed_input_index': observation_first,
        'identical_actual_inputs_through_first_action_change': observation_first is None,
        'old_recorded_action': int(old_a[at]), 'new_recorded_action': int(new_a[at]),
        'cpu1_initial_action_on_same_input': int(before.argmax()),
        'cpu1_updated_action_on_same_input': int(after.argmax()),
        'cpu1_actions_match_both_recordings': int(before.argmax()) == int(old_a[at]) and int(after.argmax()) == int(new_a[at]),
        'actual_frame_before_action': int(new_frames[at]) - 2,
        'clipped_frame_feature_times24000': float(x[6] * 24000), 'bombs': float(x[3] * 8),
        'stage_onehot': x[160:168].tolist(), 'frozen_reference_action': int(p.argmax()),
        'frozen_proposed_action': int(q.argmax()), 'old_gate_logit': float(old_score),
        'updated_gate_logit': float(new_score), 'decision_cutoff': float(initial.gate_cutoff),
        'scope': 'earliest actual action divergence on matched natural-start inputs; explains local behavior, not a full-ending counterfactual proof',
    }


def main(args):
    args.out.mkdir(exist_ok=False)
    shutil.copy2(__file__, args.out / Path(__file__).name)
    torch.set_num_threads(1)
    checkpoint = SOURCE / 'policy.ts'
    result = json.loads((SOURCE / 'results.json').read_text())
    assert result['first16_gate_passed'] is False
    seeds = list(range(36500, 36516))
    jobs = [(str(SOURCE / 'training' / f'campaign-{seed}'), str(checkpoint)) for seed in seeds]
    with ProcessPoolExecutor(max_workers=2, mp_context=multiprocessing.get_context('spawn')) as pool:
        checks = list(pool.map(audit_one, jobs))
    assert sum(row['normal_cleared'] for row in checks) == result['training_summary']['normal_clears'] == 10
    initial = torch.jit.load(str(INITIAL)).eval()
    trained = torch.jit.load(str(checkpoint)).eval()
    regressions = []
    for row in checks:
        old = json.loads((OLD / 'training' / f'campaign-{row["seed"]}' / 'episode.json').read_text())
        if old['normal_cleared'] and not row['normal_cleared']:
            regressions.append(divergence(row['seed'], initial, trained))
    save_json(args.out / 'verification.json', {
        'checkpoint_sha256': sha256(checkpoint), 'initial_sha256': sha256(INITIAL),
        'episodes': checks, 'decisions': sum(row['decisions'] for row in checks),
        'complete_screen': {'campaigns': 16, 'normal_clears': 10, 'preupdate_clears': 13},
        'regressed_actual_winning_seeds': regressions,
        'scope': 'all actual cold16 CPU1 greedy actions/native flags/rewards checked; training-screen failure, no dev/final qualification',
    })
    print('terminal PPO screen independently audited 10/16, previous13/16; regressions', len(regressions), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    main(parser.parse_args())
