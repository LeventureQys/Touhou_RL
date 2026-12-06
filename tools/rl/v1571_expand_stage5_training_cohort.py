"""Collect and audit a new natural Phi cohort for training-side coverage."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
import os
from pathlib import Path
import shutil
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.rl.v904_logic_learning import save_json
from tools.rl.v1058_terminal_branch_teacher import BINARY, REFERENCE
from tools.rl.v1453_group_macro_campaigns import batch_campaigns
from tools.rl.v1454_group_macro_audit import audit
from tools.rl.v1539_retention_new_validation import PHI, PROTOCOL
from tools.rl.v1541_west8_trigger_endings import GAME_HASHES, identity
from touhou_rl.training_arena.logic import sha256

TRAINING_SEEDS = tuple(range(37400, 37432))


def rollout(job):
    out, seeds = job
    os.environ['SDL_AUDIODRIVER'] = 'dummy'
    torch.set_num_threads(1)
    return batch_campaigns(out, seeds, PHI, 'student', .2)


def check(job):
    source, out, replay = job
    torch.set_num_threads(1)
    proof = audit(source, PHI, out, replay=replay)
    assert proof['all_actual72_inputs_equal'] and proof['all_option_memory_equal'] and proof['native_events_and_terminal_reward_equal']
    episode = json.loads((source / 'episode.json').read_text())
    assert episode['seed'] in TRAINING_SEEDS and episode['normal_cleared'] == proof['normal_cleared']
    with np.load(source / 'trajectory.npz', allow_pickle=False) as z:
        assert not z['option'].any() and np.array_equal(z['action'], z['reference_action'])
        assert z['features'].shape == (episode['decisions'], 576)
    return {'seed': episode['seed'], 'source': str(source), 'normal_cleared': proof['normal_cleared'],
        'record_sha256': sha256(source / 'episode.json'), 'trajectory_sha256': episode['trajectory_sha256'],
        'all_action_audit_sha256': sha256(out / 'verification.json'), 'decisions': episode['decisions'],
        'full576_native_replay': replay, 'all_physical_actions_equal_reference': True}


def main(out, previous):
    identity()
    opts = json.loads(Path('configs/normal/stability_expanded_protocol.json').read_text())
    known = json.loads((previous / 'plan.json').read_text())
    held = set(opts['development_roots'] + known['excluded_all_heldout_roots'])
    held.update(known['training_roots'])
    held.update(json.loads((PROTOCOL / 'protocol.json').read_text())['new_validation_roots_never_gradient_or_model_selection'])
    registry = Path('.tmp_v955_acceptance_registry_20261130')
    old_registry = {r.name: sha256(r) for r in registry.glob('panel-*.json')}
    for panel in registry.glob('panel-*.json'):
        held.update(json.loads(panel.read_text())['seeds'])
    assert set(TRAINING_SEEDS).isdisjoint(held)
    frozen = torch.jit.load(str(PHI)).eval()
    real = torch.jit.load(str(REFERENCE)).eval()
    assert not frozen.enabled and all(torch.equal(v, frozen.reference.state_dict()[k]) for k, v in real.state_dict().items())
    out.mkdir(exist_ok=False)
    (out / 'audit').mkdir()
    shutil.copy2(__file__, out / Path(__file__).name)
    files = [str(Path(__file__).relative_to(ROOT).as_posix()), 'tools/rl/v1453_group_macro_campaigns.py',
        'tools/rl/v1454_group_macro_audit.py', 'tools/rl/v1254_campaign_fast_rollouts.py', 'tools/rl/v1058_terminal_branch_teacher.py',
        'touhou_rl/training_arena/campaign_logic.py', 'touhou_rl/training_arena/logic.py']
    closure = {f: sha256(f) for f in files}
    model_sha = sha256(PHI)
    save_json(out / 'plan.json', {'role': 'training data only, assigned before first rollout; never report as validation',
        'seeds': list(TRAINING_SEEDS), 'disjoint_from_development_validation_and_final': True,
        'known_seeds_excluded_from_allocation': sorted(held), 'binary_sha256': sha256(BINARY), 'game_sha256': GAME_HASHES,
        'checkpoint_sha256': model_sha, 'reference_sha256': sha256(REFERENCE), 'source_sha256': closure,
        'SDL_AUDIODRIVER': 'dummy', 'no_resource_injection': True, 'natural_cold_start': True})
    checked = []
    ctx = multiprocessing.get_context('spawn')
    with ProcessPoolExecutor(max_workers=2, mp_context=ctx) as runners, ProcessPoolExecutor(max_workers=3, mp_context=ctx) as auditors:
        for off in range(0, len(TRAINING_SEEDS), 8):
            assert all(sha256(k) == v for k, v in closure.items()) and sha256(PHI) == model_sha
            seeds = TRAINING_SEEDS[off:off+8]
            records = [r for results in runners.map(rollout, [(out / 'natural', list(seeds[:4])), (out / 'natural', list(seeds[4:]))]) for r in results]
            assert {r['seed'] for r in records} == set(seeds)
            pairs = [(out / 'natural' / f'campaign-{seed}', out / 'audit' / f'campaign-{seed}', seed in (TRAINING_SEEDS[0], TRAINING_SEEDS[-1])) for seed in seeds]
            checked.extend(auditors.map(check, pairs))
            save_json(out / 'progress.json', {'actual_audited_games': len(checked),
                'full_normal_clears': sum(r['normal_cleared'] for r in checked), 'actual_controls': sum(r['decisions'] for r in checked)})
    identity()
    assert [r['seed'] for r in checked] == list(TRAINING_SEEDS)
    assert {r.name: sha256(r) for r in registry.glob('panel-*.json')} == old_registry
    result = {'actual_audited_games': len(checked), 'complete_normal_clears': sum(r['normal_cleared'] for r in checked),
        'actual_controls': sum(r['decisions'] for r in checked), 'full576_native_replays': sum(r['full576_native_replay'] for r in checked),
        'rows': checked, 'all_actions_are_frozen_reference': True, 'new_supervised_steps': 0, 'new_PPO_steps': 0,
        'final_registry_unchanged': True, 'goal_complete': False}
    save_json(out / 'verification.json', result)
    print('new stage-five training cohort', {k: v for k, v in result.items() if k != 'rows'}, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--previous', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    os.environ['SDL_AUDIODRIVER'] = 'dummy'
    assert not args.out.exists()
    try:
        main(args.out, args.previous)
    except Exception as error:
        if args.out.is_dir():
            save_json(args.out / 'execution_failure.json', {'error': repr(error)})
        raise
