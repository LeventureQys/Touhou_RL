"""Expand verified short stage-five branches on training roots only."""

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
from tools.rl.v1103_fork_teacher import BINARY as FORK_BINARY
from tools.rl.v1541_west8_trigger_endings import identity
from tools.rl.v1572_stage5_timing_contrasts import baseline
from tools.rl.v1576_stage5_terminal_policy_screen import find_first
from tools.rl.v1588_stage5_native_hit_forecast import native_hit_distances
from tools.rl.v1591_stage5_action_hit_probe import FORK_SHA, HORIZON, collect
from touhou_rl.training_arena.logic import sha256

SEEDS = tuple(range(37400, 37432))


def read(path):
    return json.loads(path.read_text())


def choose(job):
    row, checkpoint, already = job
    torch.set_num_threads(1)
    _, _, d = baseline(row)
    x, stage, action = d['features'], d['stage'], d['action']
    distance, _ = native_hit_distances(x, stage)
    section = np.flatnonzero(stage == 5)
    indices = section[2:-4*HORIZON]
    eligible = indices[x[indices, 8] > .5]
    assert len(eligible)
    with torch.inference_mode():
        model = torch.jit.load(str(checkpoint)).eval()
        first, _ = find_first(model, d)
    selected = {}
    if first is not None and first['source_index'] in eligible and first['source_index'] not in already:
        selected[first['source_index']] = 'refit_first_proposal'
    move = action[eligible] // 4
    focus = (move // 9) * 9
    phi_clearance = x[eligible, 339 + move * 3]
    alternatives = np.minimum(x[eligible, 339 + (focus + 1)*3], x[eligible, 339 + (focus + 7)*3])
    keep = (distance[eligible] > 2*HORIZON) & (phi_clearance > 0.) & (alternatives < 0.)
    near = already | set(selected)
    for half in np.array_split(np.arange(len(eligible)), 2):
        usable = [i for i in half[keep[half]] if all(abs(int(eligible[i])-k) >= HORIZON for k in near)]
        if not usable:
            continue
        i = max(usable, key=lambda j: float(phi_clearance[j]-alternatives[j]))
        selected[int(eligible[i])] = 'alternative_clearance_disagreement'
        near.add(int(eligible[i]))
    if not selected:
        j = next(int(i) for i in eligible if all(abs(int(i)-k) >= HORIZON for k in near))
        selected[j] = 'ordinary_control'
    assert set(selected).isdisjoint(already)
    return {**row, 'selected_indices': sorted(selected),
        'first_proposal': first if first is not None else {'source_index': -1, 'arm': None},
        'sample_role': {str(k): v for k,v in selected.items()}}


def main(cohort, pilot, fit, out):
    identity()
    assert sha256(FORK_BINARY) == FORK_SHA
    recorded, allocation = (read(cohort / name) for name in ('verification.json', 'plan.json'))
    prior = read(pilot / 'verification.json')
    policy_plan, policy_proof = (read(fit / name) for name in ('plan.json', 'verification.json'))
    checkpoint = fit / 'policy.ts'
    assert sha256(checkpoint) == policy_proof['checkpoint_sha256'] and sha256(fit/'plan.json') == policy_proof['plan_sha256']
    assert prior['training_only'] and prior['true_native_origins'] == 24
    assert allocation['disjoint_from_development_validation_and_final'] and tuple(allocation['seeds']) == SEEDS
    assert tuple(r['seed'] for r in recorded['rows']) == SEEDS
    assert set(SEEDS).isdisjoint(allocation['known_seeds_excluded_from_allocation'] + policy_plan['heldout_roots'])
    already = {s: {r['index'] for r in prior['rows'] if r['seed']==s} for s in SEEDS}
    cases = [{**r, 'audit': str(cohort/'audit'/f"campaign-{r['seed']}"/'verification.json'),
        'audit_sha256': r['all_action_audit_sha256']} for r in recorded['rows']]
    context = multiprocessing.get_context('spawn')
    out.mkdir(exist_ok=False)
    shutil.copy2(__file__, out / Path(__file__).name)
    with ProcessPoolExecutor(max_workers=3, mp_context=context) as pool:
        selected = list(pool.map(choose, [(r, checkpoint, already[r['seed']]) for r in cases]))
    sources = (
        Path(__file__).relative_to(ROOT).as_posix(), 'tools/rl/v1591_stage5_action_hit_probe.py',
        'tools/rl/v1576_stage5_terminal_policy_screen.py', 'tools/rl/v1433_reused_parent_query_probe.py',
        'tools/rl/v1371_onpolicy_option_counterfactuals.py', 'tools/rl/v1508_early_stage_paired_endings.py',
        'touhou_rl/training_arena/campaign_logic.py', 'touhou_rl/training_arena/logic.py')
    locked = {p: sha256(p) for p in sources}
    save_json(out/'plan.json', {'cases': selected, 'training_only': True, 'Phi_sha256': sha256(REFERENCE),
        'ordinary_binary_sha256': sha256(BINARY), 'fork_binary_sha256': FORK_SHA, 'source_sha256': locked,
        'fit_checkpoint_sha256': sha256(checkpoint), 'stage5_training_source_sha256': sha256(cohort/'verification.json'),
        'prior_probe_sha256': sha256(pilot/'verification.json'), 'followup_frames': HORIZON*2,
        'SDL_AUDIODRIVER': 'dummy', 'plans_and_experiment_role_fixed_before_native_branch_labels': True,
        'sampling': 'refit first proposal plus one strong clearance disagreement in each half with no Phi hit in32f'})
    all_results = []
    by_seed = {r['seed']: r for r in selected}
    with ProcessPoolExecutor(max_workers=2, mp_context=context) as pool:
        jobs = [(r,out/f"seed-{r['seed']}") for r in selected]
        for partial in pool.map(collect, jobs):
            assert all(sha256(p) == h for p,h in locked.items())
            for item in partial:
                row = by_seed[item['seed']]
                assert item['index'] in row['selected_indices']
                all_results.append({**item, 'sample_role': row['sample_role'][str(item['index'])]})
            save_json(out/'progress.json', {'verified_origins':len(all_results), 'audited_roots':len({r['seed'] for r in all_results})})
    assert {(r['seed'],r['index']) for r in all_results} == {(r['seed'],i) for r in selected for i in r['selected_indices']}
    options = [a for r in all_results for a in r['native_branches']]
    introduced = [(r['seed'],r['index'],a['arm']) for r in all_results if r['native_branches'][0]['first_hit_frames'] is None
        for a in r['native_branches'][1:] if a['first_hit_frames'] is not None]
    report = {'training_only':True,'actual_source_roots':len(SEEDS),'actual_origins':len(all_results),
        'actual_native_branches':len(options),'ordinary_native_replays':sum(a['ordinary_replay_audio'] is not None for a in options),
        'actual_controls_excluding_replays':len(options)*HORIZON,'introduced_hit_arms':introduced,'rows':all_results}
    save_json(out/'verification.json',report)
    print('expanded action-hit branches verified', {k:v for k,v in report.items() if k not in ('rows','introduced_hit_arms')}, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('cohort','pilot','fit','out'):
        p.add_argument('--'+name,required=True,type=Path)
    a=p.parse_args()
    torch.set_num_threads(1)
    os.environ['SDL_AUDIODRIVER']='dummy'
    assert not a.out.exists()
    try:
        main(a.cohort,a.pilot,a.fit,a.out)
    except Exception as e:
        if a.out.is_dir():
            save_json(a.out/'execution_failure.json',{'error':repr(e)})
        raise
