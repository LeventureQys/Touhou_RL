"""Run an eligible frozen 6B checkpoint on the complete formal development gate."""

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
from tools.rl.v1562_stage5_formal_development import BASELINE, PROTOCOL, REGISTRY
from tools.rl.v1636_early_terminal_credit_fit import read
from tools.rl.v1652_repeated_early_option_cold_audit import roll
from tools.rl.v1660_repeat_audio_registry_audit import FIELDS
from tools.rl.v1697_expanded_final_stage_teacher_fit import SCREEN, UPDATES
from touhou_rl.training_arena.logic import sha256


def verify(out, seed, checkpoint, reference):
    source = out / 'campaigns' / f'campaign-{seed}'
    original = Path(reference['source'])
    row = read(source / 'episode.json')
    old_row = read(original / 'episode.json')
    assert sha256(original / 'trajectory.npz') == old_row['trajectory_sha256']
    assert row['reset_state'] == old_row['reset_state'] and row['reset_hash'] == old_row['reset_hash']
    assert row['visited_stages'] == [0, 1, 2, 4, 5, 7] and row['end'] != 'frame_cap'
    dest = out / 'audit' / f'campaign-{seed}'
    result = audit(source, checkpoint, dest, replay=True)
    assert all(result[key] for key in ('all_actual72_inputs_equal', 'all_option_memory_equal', 'all_replayed576_equal',
              'native_final_equal', 'native_events_and_terminal_reward_equal'))
    with np.load(source / 'trajectory.npz', allow_pickle=False) as trace, np.load(original / 'trajectory.npz', allow_pickle=False) as phi:
        early = trace['stage'] != 7
        old_early = phi['stage'] != 7
        before = int(early.sum())
        assert before == old_early.sum() and before < len(early)
        for name in ('action', 'mask', 'frame', 'stage'):
            assert np.array_equal(trace[name][early], phi[name][old_early]), (seed, name)
        x = trace['features']
        assert np.array_equal(x[:before+1, :522], phi['features'][:before+1]), (seed, 'pre-6B obs/entry')
        chosen = trace['option']
        assert not (early & (chosen > 0)).any() and not ((chosen > 0) & (chosen % 2 == 0)).any()
        assert np.array_equal(trace['action'][early], trace['reference_action'][early])
        entry = {'lives': int(x[before, 2]*4), 'Bomb': int(x[before, 3]*8)}
    for cfg in (source / 'game/th08.cfg', dest / 'engine/game/th08.cfg'):
        audio = decode(cfg)
        assert all(audio.get(key) == 0 for key in FIELDS), cfg
    return {'seed': seed, 'native_clear': result['normal_cleared'], 'Phi_clear': reference['normal_cleared'],
            'audit_sha256': sha256(dest / 'verification.json'), 'controls': result['decisions'],
            'exact_controls_before_6B': before, 'entry_resources': entry, 'full_independent_native_replay': True,
            'source_record_sha256': sha256(source / 'episode.json'), 'baseline_record_sha256': reference['record_sha256']}


def main(args):
    identity()
    fit = read(args.fit / 'verification.json')
    plan = read(args.fit / 'plan.json')
    screen = read(args.screen / 'verification.json')
    screen_plan = read(args.screen / 'plan.json')
    assert fit['training_only'] and fit['frozen_Phi'] and fit['actual_gradient_updates'] == UPDATES
    assert screen['training_side_selection_only'] and screen['audited_games'] == 32 and screen['registry_unchanged']
    assert args.arm in screen['passed_screen'] and screen['models'][args.arm]['rescues'] and not screen['models'][args.arm]['regressions']
    assert screen_plan['seeds'] == plan['locked_screen_seeds'] == list(SCREEN) and screen_plan['permanently_no_gradient']
    assert screen_plan['fit_proof_sha256'] == sha256(args.fit / 'verification.json')
    path = args.fit / f'{args.arm}.ts'
    checkpoint = sha256(path)
    assert checkpoint == fit['models'][args.arm]['checkpoint_sha256'] == screen_plan['locked_checkpoints'][args.arm]
    registry = {p.name: sha256(p) for p in REGISTRY.glob('panel-*.json')}
    assert registry == screen_plan['registered_final_panels'] == plan['registered_final_panels']
    roots = read(PROTOCOL)['development_roots']
    assert len(roots) == len(set(roots)) == 32 and set(roots).issubset(plan['protected_never_gradient'])
    baseline = read(BASELINE)
    assert baseline['checkpoint_sha256'] == sha256(REFERENCE)
    old = {r['seed']: r for r in baseline['episodes']}
    assert set(roots) == set(old) and sum(r['normal_cleared'] for r in old.values()) == 26
    for row in old.values():
        assert row['native_flags_valid'] and row['reward_recomputed'] and sha256(Path(row['source'])/'episode.json') == row['record_sha256']
    assert set(roots).isdisjoint(plan['fitted_roots']) and set(roots).isdisjoint(SCREEN)

    out = args.out
    out.mkdir(exist_ok=False)
    (out / 'audit').mkdir()
    files = (Path(__file__), ROOT/'tools/rl/v1349_temporal_option_audit.py', ROOT/'tools/rl/v1352_temporal_option_campaigns.py')
    sources = {p.relative_to(ROOT).as_posix(): sha256(p) for p in files}
    for file in files:
        shutil.copy2(file, out / file.name)
    save_json(out / 'plan.json', {'chosen_arm': args.arm, 'seeds': roots, 'checkpoint_sha256': checkpoint, 'Phi_sha256': sha256(REFERENCE),
              'binary_sha256': sha256(BINARY), 'late_defer_frames': 8, 'SDL_AUDIODRIVER': 'dummy', 'source_sha256': sources,
              'selection_proof_sha256': sha256(args.screen / 'verification.json'), 'fit_proof_sha256': sha256(args.fit / 'verification.json'),
              'baseline_proof_sha256': sha256(BASELINE), 'protocol_sha256': sha256(PROTOCOL), 'registered_final_panels': registry,
              'qualification': 'complete natural 32 with >=30 native clears and all control/resource/replay checks'})

    rows = []
    ctx = multiprocessing.get_context('spawn')
    with ProcessPoolExecutor(max_workers=2, mp_context=ctx) as runners, ProcessPoolExecutor(max_workers=6, mp_context=ctx) as reviewers:
        for offset in range(0, len(roots), 8):
            batch = roots[offset:offset+8]
            assert sha256(path) == checkpoint and all(sha256(Path(p)) == h for p,h in sources.items())
            tasks = [runners.submit(roll, out/'campaigns', batch[i:i+4], path) for i in (0,4)]
            assert {r['seed'] for task in tasks for r in task.result()} == set(batch)
            tasks = [reviewers.submit(verify, out, seed, path, old[seed]) for seed in batch]
            rows.extend(task.result() for task in tasks)
            save_json(out / 'progress.json', {'audited_games': len(rows), 'candidate_clears': sum(r['native_clear'] for r in rows),
                      'Phi_clears': sum(r['Phi_clear'] for r in rows)})
    identity()
    assert registry == {p.name: sha256(p) for p in REGISTRY.glob('panel-*.json')}
    assert [r['seed'] for r in rows] == roots and all(r['full_independent_native_replay'] for r in rows)
    wins = sum(r['native_clear'] for r in rows)
    result = {'actual_cold_games': len(rows), 'candidate_clears': wins, 'Phi_clears': 26, 'checkpoint_sha256': checkpoint,
              'rescues': [r['seed'] for r in rows if r['native_clear'] and not r['Phi_clear']],
              'regressions': [r['seed'] for r in rows if r['Phi_clear'] and not r['native_clear']],
              'actual_controls': sum(r['controls'] for r in rows), 'actual_native_full_replays': len(rows),
              'exact_controls_before_6B': sum(r['exact_controls_before_6B'] for r in rows),
              'private_audio_configs_muted': 2 * len(rows), 'development_qualification_passed': wins >= 30,
              'all_actual_controls_and_terminal_results_audited': True, 'final_seeds_allocated': False, 'goal_complete': False}
    save_json(out/'verification.json', {**result, 'rows': rows})
    print('6B formal development', result, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('fit','screen','out'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--arm', choices=('imitation','local_risk'), required=True)
    args = parser.parse_args()
    os.environ['SDL_AUDIODRIVER'] = 'dummy'
    assert not args.out.exists()
    try:
        main(args)
    except Exception as error:
        if args.out.is_dir():
            save_json(args.out / 'execution_failure.json', {'error': repr(error)})
        raise
