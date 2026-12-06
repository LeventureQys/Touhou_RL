"""Evaluate the eligible frozen stage-five handoff student on formal development."""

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
from tools.rl.v1562_stage5_formal_development import BASELINE, PROTOCOL
from tools.rl.v1636_early_terminal_credit_fit import read
from tools.rl.v1652_repeated_early_option_cold_audit import roll
from tools.rl.v1660_repeat_audio_registry_audit import EXPECTED_PANEL, FIELDS
from tools.rl.v1724_stage5_handoff_screen import registry
from touhou_rl.training_arena.logic import sha256
from touhou_rl.training_arena.stability import EXPOSED_NON_FINAL_SEEDS, FOLLOWUP_SCREENS


def verify(out, seed, checkpoint, phi):
    source = out/'campaigns'/f'campaign-{seed}'
    original = Path(phi['source'])
    episode = read(source/'episode.json')
    phi_episode = read(original/'episode.json')
    assert sha256(original/'episode.json') == phi['record_sha256']
    assert sha256(original/'trajectory.npz') == phi_episode['trajectory_sha256']
    assert episode['reset_state'] == phi_episode['reset_state'] and episode['reset_hash'] == phi_episode['reset_hash']
    assert episode['end'] != 'frame_cap'
    dest = out/'audit'/f'campaign-{seed}'
    checks = audit(source, checkpoint, dest, replay=True)
    assert all(checks[k] for k in ('all_actual72_inputs_equal', 'all_option_memory_equal', 'all_replayed576_equal',
                                   'native_final_equal', 'native_events_and_terminal_reward_equal'))
    if episode.get('state3_history_steps'):
        assert checks['all_stage5_progress_audited']
    with np.load(source/'trajectory.npz', allow_pickle=False) as q, np.load(original/'trajectory.npz', allow_pickle=False) as p:
        stage = q['stage']
        cutoff = int(np.flatnonzero(stage == 5)[0])
        assert list(dict.fromkeys(stage[:cutoff])) == [0,1,2,4]
        assert cutoff == int(np.flatnonzero(p['stage'] == 5)[0])
        for k in ('action', 'mask', 'frame', 'stage'):
            assert np.array_equal(q[k][:cutoff], p[k][:cutoff]), (seed, k)
        obs = q['features']
        assert np.array_equal(obs[:cutoff+1, :522], p['features'][:cutoff+1, :522])
        active = q['option'] > 0
        changed = q['action'] != q['reference_action']
        assert not ((active | changed) & (stage != 5)).any()
        assert not ((q['option'] % 2 == 0) & active).any()
        starts = active & q['option_decision'].astype(bool)
        assert (obs[starts,3] == 0).all()
        if episode.get('stage5_state3_ages'):
            limit = episode.get('state3_max_commits',1)
            assert checks['all_state3_clocks_audited'] and int(starts.sum())==checks['state3_commits']<=limit
            assert (obs[active,11]>.5).all() and (obs[active,8]<.5).all()
            commit_ages = q['state3_age'][starts].tolist()
        else:
            assert (obs[starts,8]>.5).all()
            commit_ages = []
        ending = np.flatnonzero(stage == 7)
        new_entry = (obs[ending[0],[2,3]] * [4,8]).astype(int).tolist() if len(ending) else None
        before = p['features'][np.flatnonzero(p['stage'] == 7)[0],[2,3]]
        old_entry = (before * [4,8]).astype(int).tolist()
    entries = [e['state'] for e in episode['events'] if e['event']=='stage_enter' and e['native']['stage']==7]
    assert len(entries) == int(new_entry is not None)
    if entries:
        assert [entries[0][k] for k in ('lives_remaining','bombs_remaining')] == new_entry
    for cfg in (source/'game/th08.cfg', dest/'engine/game/th08.cfg'):
        audio = decode(cfg) or {}
        assert all(audio.get(k) == 0 for k in FIELDS), cfg
    return {
        'seed': seed, 'normal_cleared': checks['normal_cleared'], 'Phi_clear': phi['normal_cleared'],
        'source': str(source), 'episode_sha256': sha256(source/'episode.json'), 'trajectory_sha256': episode['trajectory_sha256'],
        'audit_sha256': sha256(dest/'verification.json'), 'native_controls': checks['decisions'],
        'exact_Phi_controls_before_stage5': cutoff, 'exact_Phi_controls_in_6B': len(ending),
        'stage5_option_starts': int(starts.sum()), 'stage5_changed_controls': int(changed.sum()),
        'stage5_state3_commit_ages': commit_ages,
        'entry_lives_Bomb': new_entry, 'Phi_entry_lives_Bomb': old_entry,
        'native_final_status': episode['final_native_status'], 'private_audio_configs_muted': 2,
        'complete_independent_native_replay': True,
    }


def main(args):
    identity()
    plan = read(args.fit/'plan.json')
    fit = read(args.fit/'verification.json')
    screening = read(args.screen/'verification.json')
    screen_plan_path = args.screen/'comparison_plan.json'
    screen_plan = read(screen_plan_path if screen_plan_path.is_file() else args.screen/'plan.json')
    screen_seeds = screen_plan['seeds']
    assert fit['training_only'] and fit['frozen_Phi'] and fit['actual_gradient_updates']>0
    expected_arms = 2 if args.arm == 'followup' else 3
    assert screening['actual_audited_games'] == expected_arms * len(screen_seeds)
    if args.arm == 'followup':
        assert screening['actual_full_native_replays'] == screening['actual_audited_games']
    assert len(screen_seeds)==len(set(screen_seeds)) and set(screen_seeds).issubset(EXPOSED_NON_FINAL_SEEDS)
    assert screening['final_registry_unchanged']
    if screen_plan.get('fresh_followup_screen'):
        assert args.arm == 'followup' and tuple(screen_seeds) in FOLLOWUP_SCREENS
        assert screen_plan['permanently_no_gradient'] and screen_plan['not_final_acceptance']
    else:
        assert screen_seeds==plan['locked_screen_seeds'] and set(screen_seeds).issubset(plan['protected_never_gradient'])
    assert screen_plan['fit_proof_sha256'] == sha256(args.fit/'verification.json')
    for name,digest in screen_plan.get('runtime_sha256',{}).items():
        assert sha256(ROOT/name)==digest
    selected = screening['models'][args.arm]
    assert selected['qualified_for_formal_development'] and selected['rescues'] and not selected['regressions']
    checkpoint = args.fit/f'{args.arm}.ts'
    actor_hash = sha256(checkpoint)
    assert actor_hash == screen_plan['checkpoint_sha256'][args.arm] == fit['models'][args.arm]['checkpoint_sha256']
    panel = registry()
    assert panel == {'panel-000.json': EXPECTED_PANEL} == screen_plan['final_registry_snapshot'] == plan['registered_final_panels']
    roots = read(PROTOCOL)['development_roots']
    assert len(set(roots)) == len(roots) == 32 and set(roots).issubset(plan['protected_never_gradient'])
    assert set(roots).isdisjoint(set(plan['fitted_roots']) | set(screen_seeds))
    baseline = read(BASELINE)
    assert baseline['checkpoint_sha256'] == sha256(REFERENCE) == plan['Phi_sha256']
    phi = {row['seed']:row for row in baseline['episodes']}
    assert set(phi) == set(roots) and sum(row['normal_cleared'] for row in phi.values()) == 26
    assert all(row['native_flags_valid'] and row['reward_recomputed'] for row in phi.values())
    out = args.out
    out.mkdir(exist_ok=False)
    (out/'audit').mkdir()
    sources = [Path(__file__), ROOT/'tools/rl/v1349_temporal_option_audit.py', ROOT/'tools/rl/v1352_temporal_option_campaigns.py']
    for file in sources:
        shutil.copy2(file, out/file.name)
    save_json(out/'plan.json', {
        'seeds': roots, 'chosen_arm': args.arm, 'checkpoint': str(checkpoint), 'checkpoint_sha256': actor_hash,
        'Phi_sha256': sha256(REFERENCE), 'binary_sha256': sha256(BINARY), 'SDL_AUDIODRIVER': 'dummy',
        'fit_proof_sha256': sha256(args.fit/'verification.json'), 'screen_proof_sha256': sha256(args.screen/'verification.json'),
        'baseline_proof_sha256': sha256(BASELINE), 'protocol_sha256': sha256(PROTOCOL),
        'scope': 'frozen stage-five-only zero-Bomb choices; full natural Normal; exact dynamic Phi in all other stages',
        'source_sha256': {f.relative_to(ROOT).as_posix(): sha256(f) for f in sources},
        'registered_final_panels': panel, 'required_native_clears': 30,
    })
    rows = []
    ctx = multiprocessing.get_context('spawn')
    with ProcessPoolExecutor(max_workers=2, mp_context=ctx) as runners, ProcessPoolExecutor(max_workers=6, mp_context=ctx) as reviewers:
        for offset in range(0,len(roots),8):
            batch = roots[offset:offset+8]
            assert sha256(checkpoint) == actor_hash
            launched = [runners.submit(roll,out/'campaigns',batch[i:i+4],checkpoint) for i in (0,4)]
            assert {r['seed'] for future in launched for r in future.result()} == set(batch)
            checks = [reviewers.submit(verify,out,s,checkpoint,phi[s]) for s in batch]
            rows.extend(future.result() for future in checks)
            save_json(out/'progress.json', {'actual_full_native_replays': len(rows),
                'candidate_clears': sum(r['normal_cleared'] for r in rows),
                'Phi_clears': sum(r['Phi_clear'] for r in rows)})
    assert [r['seed'] for r in rows] == roots and registry() == panel
    wins = sum(r['normal_cleared'] for r in rows)
    result = {
        'actual_episodes': len(rows), 'candidate_clears': wins, 'Phi_clears': 26,
        'actual_native_full_replays': len(rows), 'checkpoint_sha256': actor_hash,
        'actual_controls': sum(r['native_controls'] for r in rows),
        'exact_Phi_controls_before_stage5': sum(r['exact_Phi_controls_before_stage5'] for r in rows),
        'exact_Phi_controls_in_6B': sum(r['exact_Phi_controls_in_6B'] for r in rows),
        'rescues': [r['seed'] for r in rows if r['normal_cleared'] and not r['Phi_clear']],
        'regressions': [r['seed'] for r in rows if r['Phi_clear'] and not r['normal_cleared']],
        'private_audio_configs_muted': sum(r['private_audio_configs_muted'] for r in rows),
        'development_qualification_passed': wins >= 30, 'final_seeds_allocated': False, 'goal_complete': False,
    }
    save_json(out/'verification.json', {**result,'rows': rows})
    print('stage-five handoff formal development', result, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('fit','screen','out'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--arm',choices=('handoff','terminal','retained','observed','timed','relative','resource_guard','followup'),default='handoff')
    args = parser.parse_args()
    os.environ['SDL_AUDIODRIVER'] = 'dummy'
    assert not args.out.exists()
    try:
        main(args)
    except Exception as error:
        if args.out.is_dir():
            save_json(args.out/'execution_failure.json', {'error': repr(error)})
        raise
