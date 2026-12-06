"""Measure legal fixed movements before an observed final-stage hit on training paths."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import os
from pathlib import Path
import shutil
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tools.rl.v431_audio_cfg_audit import decode
from tools.rl.v904_logic_learning import save_json
from tools.rl.v1508_early_stage_paired_endings import run_state
from tools.rl.v1509_early_stage_paired_audit import audit, reference, source_arrays
from tools.rl.v1541_west8_trigger_endings import BINARY, REFERENCE, identity
from tools.rl.v1636_early_terminal_credit_fit import read
from tools.rl.v1660_repeat_audio_registry_audit import FIELDS
from tools.rl.v1724_stage5_handoff_screen import registry
from touhou_rl.training_arena.logic import sha256
from touhou_rl.training_arena.stability import FOLLOWUP_SCREEN_SEEDS, REPLICATION_FOLLOWUP_TRAINING


def alive_to_hit(features, stage, final_player_state):
    alive = (features[:, 8] > .5) | (features[:, 11] > .5)
    hit = np.r_[features[1:, 10] > .5, final_player_state == 2]
    hits = np.flatnonzero((stage == 7) & alive & hit)
    return alive, hits


def origin(source, episode, hit_order, lead):
    data = source_arrays(str(source))
    features, stage = data['features'], data['stage']
    alive, hits = alive_to_hit(features, stage, episode['final_state']['player_state'])
    ordered = hits if hit_order == 'first' else reversed(hits)
    for hit_index in ordered:
        index = int(hit_index) - lead
        if index < 2:
            continue
        if (stage[index:index + 4] == 7).all() and alive[index:index + 4].all():
            return index, int(hit_index)
    raise AssertionError('no observed late-stage hit with a legal eight-frame movement window')


def checked(out, name):
    result = audit((out / name, out / f'audit-{name}', True))
    assert result['origin_stage'] == 7 and result['native_full576_replayed']
    assert result['full_final_state_status_equal'] and result['all_NN_actions_masks_memory_rewards_equal']
    for cfg in (out / name / 'game/th08.cfg', out / f'audit-{name}/engine/game/th08.cfg'):
        values = decode(cfg)
        assert all(values.get(k) == 0 for k in FIELDS), cfg
    return result


def main(args):
    identity()
    torch.set_num_threads(1)
    panel = registry()
    plan, proof = (read(args.cohort / f'{n}.json') for n in ('plan', 'verification'))
    assert plan['training_only'] and proof['training_only'] and plan['registered_final_panels'] == panel
    assert proof['all_actions_are_frozen_reference'] and proof['all_reached_6B']
    assert plan['seeds'] == list(REPLICATION_FOLLOWUP_TRAINING)
    assert plan['Phi_sha256'] == sha256(REFERENCE) and plan['simulator_sha256'] == sha256(BINARY)
    selected = sorted(set(args.seeds))
    assert len(selected) == len(args.seeds) and set(selected) <= set(plan['seeds'])
    assert set(selected).isdisjoint(FOLLOWUP_SCREEN_SEEDS)
    rows = {row['seed']: row for row in proof['rows'] if row['seed'] in selected}
    assert set(rows) == set(selected) and len({r['normal_cleared'] for r in rows.values()}) == 2
    cohort_proof = sha256(args.cohort / 'verification.json')
    forecast_origins, forecast_sha = {}, None
    if args.forecast_sampling:
        forecast_path = args.forecast_sampling / 'verification.json'
        forecast = read(forecast_path)
        assert forecast['training_only'] and forecast['source_cohort_sha256'] == cohort_proof
        assert forecast['registered_final_panels'] == panel
        thresholds = [entry for entry in forecast['fitted_training_thresholds']
                      if entry['threshold'] == args.forecast_threshold]
        assert len(thresholds) == 1
        forecast_origins = {r['seed']: r for r in thresholds[0]['fitted_origins']}
        assert set(selected) <= set(forecast_origins)
        forecast_sha = sha256(forecast_path)
    cases = []
    for seed, row in sorted(rows.items()):
        path = Path(row['source'])
        assert path == args.cohort / 'Phi' / f'campaign-{seed}'
        assert sha256(path / 'episode.json') == row['record_sha256']
        episode = read(path / 'episode.json')
        assert episode['natural_start'] and episode['warm_prefix'] is None and not episode['continues']
        assert sha256(path / 'trajectory.npz') == episode['trajectory_sha256'] == row['trajectory_sha256']
        assert episode['normal_cleared'] == row['normal_cleared']
        if forecast_origins:
            selected_origin = forecast_origins[seed]
            assert selected_origin['Phi_clear'] == row['normal_cleared']
            index, hit = selected_origin['absolute_origin_index'], selected_origin['first_observed_hit']
            data = source_arrays(str(path))
            stage, features = data['stage'][index:index + 4], data['features'][index:index + 4]
            assert index >= 2 and len(stage) == 4 and (stage == 7).all()
            assert ((features[:, 8] > .5) | (features[:, 11] > .5)).all()
        else:
            index, hit = origin(path, episode, args.hit_order, args.lead_decisions)
        cases.append((seed, path, episode, index, hit))
    args.out.mkdir(exist_ok=False)
    sources = (Path(__file__), ROOT / 'tools/rl/v1508_early_stage_paired_endings.py', ROOT / 'tools/rl/v1509_early_stage_paired_audit.py')
    for source in sources:
        shutil.copy2(source, args.out / source.name)
    save_json(args.out / 'plan.json', {'training_only': True, 'registered_final_panels': panel,
              'source_cohort_sha256': cohort_proof, 'Phi_sha256': sha256(REFERENCE),
              'binary_sha256': sha256(BINARY), 'SDL_AUDIODRIVER': 'dummy', 'stage': 7,
              'hit_order': None if forecast_origins else args.hit_order,
              'lead_decisions': None if forecast_origins else args.lead_decisions,
              'forecast_proof_sha256': forecast_sha, 'forecast_sampling_threshold': args.forecast_threshold,
              'origins': [{'seed': s, 'decision_index': i, 'observed_hit_index': hit, 'Phi_clear': e['normal_cleared']}
                          for s, _, e, i, hit in cases],
              'sources': {p.relative_to(ROOT).as_posix(): sha256(p) for p in sources}})
    native = []
    selection = (f'first frozen forecast score above {args.forecast_threshold}' if forecast_origins else
                 f'{args.lead_decisions} decisions before the {args.hit_order} observed legal hit window in 6B')
    with ProcessPoolExecutor(max_workers=4, mp_context=multiprocessing.get_context('spawn')) as pool:
        for seed, path, episode, index, _ in cases:
            data = source_arrays(str(path))
            switches = int(data['action'][index]) % 4
            choices = {'Phi': None, **{f'move-{j:02d}': 4 * j + switches for j in range(18)}}
            out = args.out / f'seed-{seed}-index-{index}'
            run_state(out, path, episode, data, index, reference(), arms=choices, selection=selection)
            results = [job.result() for job in [pool.submit(checked, out, name) for name in choices]]
            assert results[0]['baseline_exact_source_suffix'] and results[0]['normal_cleared'] == episode['normal_cleared']
            native.append({'seed': seed, 'source_index': index, 'Phi_clear': episode['normal_cleared'], 'arms': results})
            save_json(args.out / 'progress.json', {'actual_complete_origins': len(native)})
    assert registry() == panel
    branches = [(row, arm) for row in native for arm in row['arms']]
    report = {'training_only': True, 'actual_origins': len(native), 'actual_native_full_replays': len(branches),
              'actual_controls': sum(arm['decisions'] for _, arm in branches), 'private_audio_configs_muted': 2 * len(branches),
              'rescues': sum(arm['normal_cleared'] and not row['Phi_clear'] for row, arm in branches),
              'regressions': sum(row['Phi_clear'] and not arm['normal_cleared'] for row, arm in branches)}
    save_json(args.out / 'verification.json', {**report, 'rows': native})
    print('full 6B movement contrast', report, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cohort', type=Path, required=True)
    parser.add_argument('--seeds', type=int, nargs='+', required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--hit-order', choices=('first', 'last'), default='last')
    parser.add_argument('--lead-decisions', type=int, default=8)
    parser.add_argument('--forecast-sampling', type=Path)
    parser.add_argument('--forecast-threshold', type=float)
    args = parser.parse_args()
    if args.lead_decisions < 4:
        parser.error('lead must cover the four-decision movement window')
    if bool(args.forecast_sampling) != (args.forecast_threshold is not None):
        parser.error('forecast sampling requires its recorded threshold')
    os.environ['SDL_AUDIODRIVER'] = 'dummy'
    try:
        main(args)
    except Exception as error:
        if args.out.is_dir():
            save_json(args.out / 'execution_failure.json', {'error': repr(error)})
        raise
