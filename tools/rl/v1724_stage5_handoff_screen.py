"""Screen two frozen stage-five students against Phi on paired natural starts."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import os
from pathlib import Path
import shutil
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tools.rl.v431_audio_cfg_audit import decode
from tools.rl.v904_logic_learning import save_json
from tools.rl.v1349_temporal_option_audit import audit
from tools.rl.v1541_west8_trigger_endings import BINARY, REFERENCE, identity
from tools.rl.v1562_stage5_formal_development import REGISTRY
from tools.rl.v1636_early_terminal_credit_fit import read
from tools.rl.v1652_repeated_early_option_cold_audit import PHI, roll
from tools.rl.v1660_repeat_audio_registry_audit import EXPECTED_PANEL, FIELDS
from tools.rl.v1723_stage5_handoff_fit import SCREEN, UPDATES
from touhou_rl.training_arena.logic import sha256
from touhou_rl.training_arena.stability import EXPOSED_NON_FINAL_SEEDS


def before_stage5(trace):
    stage5 = np.flatnonzero(trace['stage'] == 5)
    cutoff = int(stage5[0]) if len(stage5) else len(trace['stage'])
    return trace['features'][:cutoff+1, :522], trace['action'][:cutoff]


def compare(out, campaign_root, name, seed, policy, replay, *, phi_root=None):
    source = campaign_root/name/f'campaign-{seed}'
    reference = (phi_root or campaign_root)/'Phi'/f'campaign-{seed}'
    dest = out/'audit'/f'{name}-{seed}'
    result = audit(source, policy, dest, replay=replay)
    assert all(result[k] for k in ('all_actual72_inputs_equal', 'all_option_memory_equal',
                                   'native_events_and_terminal_reward_equal'))
    if replay:
        assert result['all_replayed576_equal'] and result['native_final_equal']
    episode = read(source/'episode.json')
    if episode.get('state3_history_steps'):
        assert result['all_stage5_progress_audited']
    with np.load(source/'trajectory.npz', allow_pickle=False) as q:
        stage = q['stage']
        changed = q['action'] != q['reference_action']
        active = q['option'] > 0
        features = q['features']
        assert not np.any((active | changed) & (stage != 5))
        assert not np.any(active & (q['option'] % 2 == 0))
        assert not np.any(changed & ~active)
        assert not (name == 'Phi' and active.any())
        starts = active & q['option_decision'].astype(bool)
        assert (features[starts, 3] == 0).all()
        if episode.get('stage5_state3_ages'):
            limit = episode.get('state3_max_commits',1)
            assert result['all_state3_clocks_audited'] and int(starts.sum())==result['state3_commits']<=limit
            assert (features[active,11]>.5).all() and (features[active,8]<.5).all()
            observed_ages = q['state3_age'][starts].tolist()
            assert set(observed_ages).issubset(episode['stage5_state3_ages'])
        else:
            assert (features[starts, 8] > .5).all()
            observed_ages = []
        prefix = before_stage5(q)
        stage6b_controls = int((stage == 7).sum())
    with np.load(reference/'trajectory.npz', allow_pickle=False) as baseline:
        assert all(np.array_equal(x, y) for x, y in zip(prefix, before_stage5(baseline)))
    original = read(reference/'episode.json')
    assert episode['reset_hash'] == original['reset_hash']
    entries = [e for e in episode['events'] if e['event'] == 'stage_enter' and e['native']['stage'] == 7]
    assert len(entries) <= 1 and bool(entries) == bool(stage6b_controls)
    entry = entries[0]['state'] if entries else None
    files = [source/'game/th08.cfg']
    if replay:
        files.append(out/'audit'/f'{name}-{seed}'/'engine/game/th08.cfg')
    for path in files:
        sound = decode(path) or {}
        assert all(sound.get(field) == 0 for field in FIELDS), path
    return {'seed': seed, 'policy': name, 'normal_cleared': result['normal_cleared'],
            'decisions': result['decisions'], 'native_replayed': replay,
            'option_starts': int(starts.sum()), 'actual_changed_controls': int(changed.sum()),
            'state3_commit_ages': observed_ages,'state3_queries':result.get('state3_queries',0),
            'proof_sha256': sha256(dest/'verification.json'),
            'source': str(source),
            '6B_entry_lives_Bomb': [entry[k] for k in ('lives_remaining','bombs_remaining')] if entry else None,
            'checked_6B_controls': stage6b_controls, 'early_Phi_observations_checked': len(prefix[0]),
            'native_final_status': episode['final_native_status'], 'private_audio_configs_muted': len(files),
            'episode_sha256': sha256(source/'episode.json'), 'trajectory_sha256': episode['trajectory_sha256']}


def registry():
    return {p.name: sha256(p) for p in REGISTRY.glob('panel-*.json')}


def main(fit, out, reuse_first_batch):
    identity()
    training = read(fit/'verification.json')
    plan = read(fit/'plan.json')
    assert training['training_only'] and training['frozen_Phi'] and training['actual_gradient_updates'] == UPDATES
    assert list(plan['locked_screen_seeds']) == list(SCREEN)
    assert set(SCREEN).issubset(set(plan['protected_never_gradient']) & EXPOSED_NON_FINAL_SEEDS)
    assert set(SCREEN).isdisjoint(plan['fitted_roots'])
    panel = registry()
    assert panel == plan['registered_final_panels'] == {'panel-000.json': EXPECTED_PANEL}
    policies = {'Phi': PHI, 'imitation': fit/'imitation.ts', 'handoff': fit/'handoff.ts'}
    hashes = {n: sha256(p) for n, p in policies.items()}
    assert all(hashes[n] == training['models'][n]['checkpoint_sha256'] for n in ('imitation', 'handoff'))
    assert plan['Phi_sha256'] == sha256(REFERENCE)
    if reuse_first_batch:
        old = read(reuse_first_batch/'plan.json')
        assert old['seeds'] == list(SCREEN) and old['checkpoint_sha256'] == hashes
        assert old['fit_proof_sha256'] == sha256(fit/'verification.json') and old['final_registry_snapshot'] == panel
        assert old['binary_sha256'] == sha256(BINARY) and old['Phi_sha256'] == sha256(REFERENCE)
        assert (reuse_first_batch/'execution_failure.json').is_file()
        for name in policies:
            assert {p.name for p in (reuse_first_batch/name).glob('campaign-*')} == {
                f'campaign-{seed}' for seed in SCREEN[:4]}
    out.mkdir(exist_ok=False)
    (out/'audit').mkdir()
    shutil.copy2(__file__, out/Path(__file__).name)
    save_json(out/'plan.json', {
        'role': 'preassigned candidate screen; permanently excluded from gradients and final allocation',
        'seeds': SCREEN, 'not_final_acceptance': True, 'scope': 'live stage five with zero Bomb only',
        'screen_pass': 'at least one Phi loss rescued and no original Phi win lost',
        'checkpoint_sha256': hashes, 'fit_proof_sha256': sha256(fit/'verification.json'),
        'source_sha256': sha256(__file__), 'adapter_sha256': sha256(ROOT/'tools/rl/v1352_temporal_option_campaigns.py'),
        'Phi_sha256': sha256(REFERENCE), 'binary_sha256': sha256(BINARY),
        'final_registry_snapshot': panel, 'SDL_AUDIODRIVER': 'dummy',
        'original_rollouts': str(reuse_first_batch) if reuse_first_batch else None,
        'reused_batch_seeds': list(SCREEN[:4]) if reuse_first_batch else [],
    })
    results = []
    ctx = multiprocessing.get_context('spawn')
    with ProcessPoolExecutor(max_workers=3, mp_context=ctx) as runners, ProcessPoolExecutor(max_workers=4, mp_context=ctx) as auditors:
        for begin in range(0, len(SCREEN), 4):
            batch = list(SCREEN[begin:begin+4])
            assert all(sha256(p) == hashes[n] for n, p in policies.items())
            campaign_root = reuse_first_batch if begin == 0 and reuse_first_batch else out
            if campaign_root == out:
                running = {n: runners.submit(roll, out/n, batch, p) for n, p in policies.items()}
                by_name = {n: {r['seed']: r['normal_cleared'] for r in f.result()} for n, f in running.items()}
            else:
                by_name = {}
                for n in policies:
                    original = [read(campaign_root/n/f'campaign-{s}'/'episode.json') for s in batch]
                    assert all(r['checkpoint_sha256'] == hashes[n] and r['binary_sha256'] == sha256(BINARY) for r in original)
                    by_name[n] = {r['seed']: r['normal_cleared'] for r in original}
            assert all(set(r) == set(batch) for r in by_name.values())
            jobs = []
            for name, policy in policies.items():
                for seed in batch:
                    different = by_name[name][seed] != by_name['Phi'][seed]
                    baseline_differs = name == 'Phi' and len({r[seed] for r in by_name.values()}) > 1
                    replay = seed == SCREEN[0] or different or baseline_differs
                    jobs.append(auditors.submit(compare, out, campaign_root, name, seed, policy, replay))
            results.extend(job.result() for job in jobs)
            save_json(out/'progress.json', {'actual_audited_games': len(results)})
    assert panel == registry()
    assert len(results) == len(SCREEN)*len(policies)
    phi = {r['seed']: r for r in results if r['policy'] == 'Phi'}
    models = {}
    for name in policies:
        rows = [r for r in results if r['policy'] == name]
        assert len(rows) == len(SCREEN)
        rescues = [r['seed'] for r in rows if r['normal_cleared'] and not phi[r['seed']]['normal_cleared']]
        losses = [r['seed'] for r in rows if not r['normal_cleared'] and phi[r['seed']]['normal_cleared']]
        models[name] = {
            'clears': sum(r['normal_cleared'] for r in rows),
            'starts': sum(r['option_starts'] for r in rows),
            'changed_controls': sum(r['actual_changed_controls'] for r in rows),
            'rescues': rescues, 'regressions': losses, 'qualified_for_formal_development': bool(rescues and not losses),
        }
    save_json(out/'verification.json', {
        'actual_audited_games': len(results), 'actual_controls': sum(r['decisions'] for r in results),
        'checked_6B_controls': sum(r['checked_6B_controls'] for r in results),
        'full_native_replays': sum(r['native_replayed'] for r in results),
        'private_audio_configs_muted': sum(r['private_audio_configs_muted'] for r in results),
        'models': models, 'rows': results, 'gradient_updates': 0,
        'not_final_acceptance': True, 'final_registry_unchanged': True,
    })
    print('stage-five handoff screen complete', models, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fit', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--reuse-first-batch', type=Path)
    args = parser.parse_args()
    os.environ['SDL_AUDIODRIVER'] = 'dummy'
    assert not args.out.exists()
    try:
        main(args.fit, args.out, args.reuse_first_batch)
    except Exception as error:
        if args.out.is_dir():
            save_json(args.out/'execution_failure.json', {'error': repr(error)})
        raise
