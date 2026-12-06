"""Attribute two-action outcome changes without using screen seeds for fitting."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import os
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tools.rl.v904_logic_learning import save_json
from tools.rl.v1541_west8_trigger_endings import identity
from tools.rl.v1636_early_terminal_credit_fit import read
from tools.rl.v1652_repeated_early_option_cold_audit import roll
from tools.rl.v1724_stage5_handoff_screen import compare, registry
from tools.rl.v1804_state3_followup_comparison import compare_path
from touhou_rl.training_arena.logic import sha256
from touhou_rl.training_arena.stability import FOLLOWUP_SCREENS


def main(args):
    identity()
    panel = registry()
    spec = read(args.screen / 'comparison_plan.json')
    screen = read(args.screen / 'verification.json')
    seeds = tuple(spec['seeds'])
    assert seeds in FOLLOWUP_SCREENS and spec['fresh_followup_screen']
    assert spec['permanently_no_gradient'] and spec['final_registry_snapshot'] == panel
    assert screen['final_registry_unchanged'] and screen['not_final_acceptance']
    assert screen['actual_full_native_replays'] == screen['actual_audited_games'] == 2 * len(seeds)
    ref = read(args.phi / 'verification.json')
    assert sha256(args.phi / 'verification.json') == spec['baseline_rollout_sha256']
    assert ref['model_sha256'] == spec['checkpoint_sha256']['Phi']
    original = {row['seed']: row for row in screen['rows'] if row['policy'] == 'Phi'}
    candidate = {row['seed']: row for row in screen['rows'] if row['policy'] == 'followup'}
    assert set(original) == set(candidate) == set(seeds)
    changed = sorted(seed for seed in seeds if original[seed]['normal_cleared'] != candidate[seed]['normal_cleared'])
    selection = screen['models']['followup']
    assert set(changed) == set(selection['rescues'] + selection['regressions'])
    selected = []
    for seed in changed:
        a, b = original[seed], candidate[seed]
        assert ref['episode_sha256'][str(seed)] == a['episode_sha256'] == sha256(Path(a['source']) / 'episode.json')
        for row in (a, b):
            assert row['native_replayed'] and row['private_audio_configs_muted'] == 2
            proof = args.screen / 'audit' / f"{row['policy']}-{seed}" / 'verification.json'
            assert sha256(proof) == row['proof_sha256']
            trace = Path(row['source']) / 'trajectory.npz'
            assert sha256(trace) == row['trajectory_sha256']
        assert b['option_starts'] in (1, 2)
        if b['option_starts'] == 2:
            selected.append(seed)
    assert selected, 'no changed campaign with a second intervention'
    checkpoint = args.first / 'first_move.ts'
    actor = read(args.first / 'verification.json')
    assert actor['training_only'] and actor['frozen_Phi'] and actor['registered_final_panels'] == panel
    assert sha256(checkpoint) == actor['models']['first_move']['checkpoint_sha256']
    screen_proof = sha256(args.screen / 'verification.json')
    if args.observed_first:
        observed_plan = read(args.observed_first / 'plan.json')
        assert observed_plan['diagnostic_only'] and observed_plan['never_gradient']
        assert observed_plan['seeds'] == selected and observed_plan['registered_final_panels'] == panel
        assert observed_plan['first_checkpoint_sha256'] == sha256(checkpoint)
        assert observed_plan['screen_proof_sha256'] == screen_proof
        for seed in selected:
            episode = args.observed_first / 'first_move' / f'campaign-{seed}' / 'episode.json'
            record = read(episode)
            assert record['natural_start'] and record['seed'] == seed
            assert record['checkpoint_sha256'] == sha256(checkpoint) and record['end'] != 'frame_cap'
            assert sha256(episode.with_name('trajectory.npz')) == record['trajectory_sha256']
    args.out.mkdir(exist_ok=False)
    (args.out / 'audit').mkdir()
    shutil.copy2(__file__, args.out / Path(__file__).name)
    save_json(args.out / 'plan.json', {'diagnostic_only': True, 'never_gradient': True, 'seeds': selected,
              'screen_proof_sha256': screen_proof, 'first_checkpoint_sha256': sha256(checkpoint),
              'preexisting_first_rollouts': str(args.observed_first) if args.observed_first else None,
              'registered_final_panels': panel, 'SDL_AUDIODRIVER': 'dummy'})
    rows = {}
    context = multiprocessing.get_context('spawn')
    with ProcessPoolExecutor(max_workers=4, mp_context=context) as pool:
        for offset in range(0, len(selected), 4):
            batch = selected[offset:offset + 4]
            if not args.observed_first:
                observed = roll(args.out / 'first_move', batch, checkpoint)
                assert [row['seed'] for row in observed] == batch
            start = args.observed_first or args.out
            jobs = [pool.submit(compare, args.out, start, 'first_move', seed, checkpoint, True, phi_root=args.phi)
                    for seed in batch]
            for job in jobs:
                row = job.result()
                assert row['native_replayed'] and row['option_starts'] == 1 and row['private_audio_configs_muted'] == 2
                rows[row['seed']] = row
    assert registry() == panel
    results = []
    for seed in changed:
        a, b = original[seed], candidate[seed]
        control = rows.get(seed)
        prefix, second = compare_path(control, b) if control else (None, None)
        first = control['normal_cleared'] if control else b['normal_cleared']
        results.append({'seed': seed, 'Phi_clear': a['normal_cleared'], 'first_only_clear': first,
                        'candidate_clear': b['normal_cleared'], 'exact_same_prefix_controls': prefix,
                        'second_option': second, 'first_only_native_check': control})
    proof = {'diagnostic_only': True, 'never_gradient': True, 'actual_additional_native_replays': len(rows),
             'actual_controls': sum(row['decisions'] for row in rows.values()),
             'private_audio_configs_muted': sum(row['private_audio_configs_muted'] for row in rows.values()),
             'second_changed_outcome': [row['seed'] for row in results if row['first_only_clear'] != row['candidate_clear']]}
    save_json(args.out / 'verification.json', {**proof, 'rows': results})
    print('independent screen attribution', proof, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('screen', 'phi', 'first', 'out'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--observed-first', type=Path)
    os.environ['SDL_AUDIODRIVER'] = 'dummy'
    main(parser.parse_args())
