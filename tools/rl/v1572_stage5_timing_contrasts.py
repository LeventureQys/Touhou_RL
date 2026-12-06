"""Compare current-geometry movement at two timings before a shared native hit."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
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
from tools.rl.v1058_terminal_branch_teacher import BINARY, RECIPE, REFERENCE
from tools.rl.v1509_early_stage_paired_audit import source_arrays
from tools.rl.v1541_west8_trigger_endings import identity
from tools.rl.v1557_stage5_first_trigger_endings import paired_endings
from tools.rl.v1567_stage5_coverage_endings import start, check
from touhou_rl.training_arena.logic import sha256

LEADS = (16, 4)
ARMS = ('hold8', 'geometry8')


def baseline(info):
    source = Path(info['source'])
    assert info['record_sha256'] == sha256(source / 'episode.json')
    assert info['trajectory_sha256'] == sha256(source / 'trajectory.npz')
    proof = Path(info['audit'])
    assert sha256(proof) == info['audit_sha256']
    verify = json.loads(proof.read_text())
    assert verify['source_record_sha256'] == info['record_sha256'] and verify['all_actual72_inputs_equal']
    assert verify['native_events_and_terminal_reward_equal']
    record = json.loads((source / 'episode.json').read_text())
    assert record['seed'] == info['seed'] and record['normal_cleared'] == info['normal_cleared']
    assert record['binary_sha256'] == sha256(BINARY) and record['recipe'] == asdict(RECIPE)
    assert record['natural_start'] and record['warm_prefix'] is None and not record['continues']
    data = source_arrays(str(source))
    return source, record, data


def origin(d, index, lead):
    obs = d['features'][index]
    ref = int(d['action'][index])
    candidate = ref // 4
    risk = obs[339:393].reshape(18, 3)
    utility = risk[:, 0] * 16 - RECIPE.aim * risk[:, 1] * 448 - .12 * risk[:, 2]
    same_focus = [j for j in range(candidate // 9 * 9, candidate // 9 * 9 + 9) if j != candidate]
    alternative = max(same_focus, key=lambda j: float(utility[j]))
    return {'lead_decisions': lead, 'source_index': index, 'frame': int(d['frame'][index-1]),
        'actions': {'hold8': ref, 'geometry8': alternative * 4 + ref % 4}, 'references_same_focus': True,
        'predicted_clearance_delta': float(risk[alternative, 0] - risk[candidate, 0]) * 16,
        'predicted_utility_delta': float(utility[alternative] - utility[candidate]),
        'source_lives': float(obs[2] * 4), 'source_Bomb': float(obs[3] * 8)}


def sample(info):
    _, row, data = baseline(info)
    x, stage = data['features'], data['stage']
    section = np.flatnonzero(stage == 5)
    if not len(section):
        return None
    hit = (stage == 5) & ((x[:, 8] > .5) | (x[:, 11] > .5))
    hit &= np.r_[x[1:, 10] > .5, row['final_state']['player_state'] == 2]
    for h in np.flatnonzero(hit):
        origins = [int(h) - n for n in LEADS]
        if not all(i > section[0] + 1 and i + 4 <= section[-1] and x[i, 8] > .5 for i in origins):
            continue
        return {**info, 'native_hit_index': int(h), 'timings': [origin(data, i, lead) for i, lead in zip(origins, LEADS)]}
    return None


def choose(cohort, old, previous):
    done = json.loads((cohort / 'progress.json').read_text())
    assert done['actual_audited_games'] >= 8
    mix = json.loads((previous / 'plan.json').read_text())
    exclude = set(mix['training_roots'] + mix['excluded_all_heldout_roots'])
    new_seeds = json.loads((cohort / 'plan.json').read_text())['seeds'][:8]
    new = []
    for seed in new_seeds:
        path = cohort / 'natural' / f'campaign-{seed}'
        proof = cohort / 'audit' / path.name / 'verification.json'
        row = json.loads((path / 'episode.json').read_text())
        if row['normal_cleared']:
            new.append({'source': str(path), 'seed': seed, 'normal_cleared': True, 'audit': str(proof),
                'audit_sha256': sha256(proof), 'record_sha256': sha256(path / 'episode.json'), 'trajectory_sha256': row['trajectory_sha256']})
    old_protocol = json.loads((old / 'protocol.json').read_text())
    survey = Path(old_protocol['survey']) / 'verification.json'
    assert sha256(survey) == old_protocol['survey_sha256']
    losses = [{**r, 'audit': f".tmp_v1422_phi_cohort_audit_20261201/campaign-{r['seed']}/verification.json"}
        for r in json.loads(survey.read_text())['rows'] if not r['normal_cleared'] and r['seed'] not in exclude]
    groups = []
    with ProcessPoolExecutor(max_workers=3, mp_context=multiprocessing.get_context('spawn')) as pool:
        for population in (new, losses):
            valid = [r for r in pool.map(sample, population) if r is not None]
            if len(valid) < 4:
                raise RuntimeError(f'insufficient eligible training roots for timing contrast: {len(valid)}')
            groups.append([valid[i] for i in np.linspace(0, len(valid) - 1, 4, dtype=int)])
    cases = [r for pair in zip(*groups) for r in pair]
    assert len({r['seed'] for r in cases}) == len(cases) == 8 and not ({r['seed'] for r in cases} & exclude)
    return cases


def execute(cohort, old, previous, out):
    identity()
    cases = choose(cohort, old, previous)
    out.mkdir(exist_ok=False)
    shutil.copy2(__file__, out / Path(__file__).name)
    closure = {f: sha256(f) for f in (Path(__file__).relative_to(ROOT).as_posix(), 'tools/rl/v1557_stage5_first_trigger_endings.py',
        'tools/rl/v1567_stage5_coverage_endings.py', 'tools/rl/v1509_early_stage_paired_audit.py',
        'tools/rl/v1508_early_stage_paired_endings.py', 'touhou_rl/training_arena/campaign_logic.py', 'touhou_rl/training_arena/logic.py')}
    save_json(out / 'plan.json', {'samples': cases, 'source_sha256': closure, 'binary_sha256': sha256(BINARY),
        'Phi_sha256': sha256(REFERENCE), 'hedge': 'training assigned only; no development or validation observations',
        'source_times': '4 and 16 two-frame decisions before same actual Phi native hit in stage5',
        'action_contrast': 'hold baseline first action vs best alternate native H16 current-geometry utility; same focus, Bomb, shot for 8 frames',
        'SDL_AUDIODRIVER': 'dummy', 'all_outcomes_measured_to_native_ending': True})
    actor = torch.jit.load(str(REFERENCE)).eval()
    checks = []
    with ProcessPoolExecutor(max_workers=3, mp_context=multiprocessing.get_context('spawn')) as audits:
        for start_offset in range(0, len(cases), 2):
            identity()
            assert all(sha256(k) == h for k, h in closure.items())
            jobs, directories = [], {}
            for case in cases[start_offset:start_offset+2]:
                source, row, data = baseline(case)
                for record in case['timings']:
                    i = record['source_index']
                    lead = record['lead_decisions']
                    assert origin(data, i, lead) == record
                    folder = out / f"seed-{row['seed']}-lead-{lead}"
                    folder.mkdir()
                    directories[row['seed'], i] = folder
                    jobs.extend((folder / arm, row, data, i, arm, record['actions'][arm], source) for arm in ARMS)
            real = paired_endings(jobs, actor, start)
            tasks = []
            for r in real:
                folder = directories[r['seed'], r['source_index']]
                duties = next(x for x in cases if x['seed'] == r['seed'])
                replay = r['normal_cleared'] != duties['normal_cleared'] or duties['seed'] == cases[start_offset]['seed']
                target = folder / f"audit-{r['arm']}"
                tasks.append((folder / r['arm'], target, replay))
            checks.extend(audits.map(check, tasks))
            save_json(out / 'progress.json', {'actual_audited_branches': len(checks), 'actual_suffix_controls': sum(r['decisions'] for r in checks)})
    assert len(checks) == 32 and all(r['all_NN_actions_masks_memory_rewards_equal'] for r in checks)
    assert all(r['native_full576_replayed'] for r in checks if r['normal_cleared'] != r['original_clear'])
    keyed = {(r['seed'], r['origin_state']['frame'], r['arm']): r for r in checks}
    result = []
    for case in cases:
        items = []
        for timing in case['timings']:
            hold, geometry = [keyed[case['seed'], timing['frame'], arm] for arm in ARMS]
            assert hold['origin_state'] == geometry['origin_state'] and hold['origin_native'] == geometry['origin_native']
            items.append({'lead_decisions': timing['lead_decisions'], 'hold_cleared': hold['normal_cleared'],
                'geometry_cleared': geometry['normal_cleared'], 'predicted_clearance_delta': timing['predicted_clearance_delta']})
        result.append({'seed': case['seed'], 'Phi_clear': case['normal_cleared'], 'timing_pairs': items})
    final = {'actual_seed_roots': len(result), 'actual_branches': len(checks), 'native_replays': sum(r['native_full576_replayed'] for r in checks),
        'timing_changes_geometry_ending_roots': [r['seed'] for r in result if r['timing_pairs'][0]['geometry_cleared'] != r['timing_pairs'][1]['geometry_cleared']],
        'actual_suffix_controls': sum(r['decisions'] for r in checks), 'result': result, 'audits': checks,
        'all_changed_endings_replayed': True, 'new_training_updates': 0, 'goal_complete': False}
    save_json(out / 'verification.json', final)
    print('stage5 true timing comparison complete', {k: v for k, v in final.items() if k != 'audits'}, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('cohort', 'old', 'previous', 'out'):
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    os.environ['SDL_AUDIODRIVER'] = 'dummy'
    assert not args.out.exists()
    try:
        execute(args.cohort, args.old, args.previous, args.out)
    except Exception as error:
        if args.out.is_dir():
            save_json(args.out / 'execution_failure.json', {'error': repr(error)})
        raise
