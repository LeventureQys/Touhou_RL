"""Measure short stage-five corrections at new audited training origins."""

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
from tools.rl.v1058_terminal_branch_teacher import REFERENCE, RECIPE
from tools.rl.v1508_early_stage_paired_endings import ARM_NAMES, run_state
from tools.rl.v1509_early_stage_paired_audit import audit
from tools.rl.v1541_west8_trigger_endings import identity
from touhou_rl.training_arena.logic import sha256


def audited_source(info):
    source = Path(info['source'])
    row = json.loads((source / 'episode.json').read_text())
    assert info['record_sha256'] == sha256(source / 'episode.json')
    assert info['trajectory_sha256'] == sha256(source / 'trajectory.npz') == row['trajectory_sha256']
    assert row['recipe'] == asdict(RECIPE) and row['natural_start'] and row['warm_prefix'] is None
    with np.load(source / 'trajectory.npz', allow_pickle=False) as d:
        data = {k: d[k].copy() for k in ('features', 'action', 'mask', 'frame', 'stage')}
    x, stage = data['features'], data['stage']
    entries = np.flatnonzero(stage == 5)
    if not len(entries):
        return None
    at_hit = (stage == 5) & ((x[:, 8] > .5) | (x[:, 11] > .5))
    at_hit &= np.r_[x[1:, 10] > .5, row['final_state']['player_state'] == 2]
    candidates = np.flatnonzero(at_hit) - 8
    candidates = candidates[candidates > entries[0] + 1]
    if not len(candidates):
        return None
    first = int(candidates[0])
    if stage[first + 4] != 5 or x[first, 8] <= .5:
        return None
    return source, row, data, first


def main(args):
    identity()
    old = json.loads((args.fit / 'protocol.json').read_text())
    survey = Path(old['survey']) / 'verification.json'
    assert sha256(survey) == old['survey_sha256']
    rows = json.loads(survey.read_text())['rows']
    excluded = set(old['selection_roots_never_gradient'] + [37000, 37001, 37002, 37003])
    allowed = set(old['measured_gradient_allowed_roots']) - excluded
    choices = []
    for won in (True, False):
        candidates = sorted((r for r in rows if r['normal_cleared'] == won and r['seed'] in allowed), key=lambda r: r['seed'])
        assert len(candidates) >= 2
        # Both halves must contribute a separate seed. Ordering uses only Phi records.
        split = len(candidates) // 2
        for half in (candidates[:split], candidates[split:]):
            for info in half[len(half) // 2:] + half[:len(half) // 2]:
                ready = audited_source(info)
                if ready is not None:
                    choices.append(ready)
                    break
    assert len(choices) == 4
    args.out.mkdir(exist_ok=False)
    shutil.copy2(__file__, args.out / Path(__file__).name)
    plan = {'roots': [{'seed': row['seed'], 'original_clear': row['normal_cleared'], 'index': at,
        'frame': int(data['frame'][at - 1]), 'original_sha256': sha256(source / 'episode.json')}
        for source, row, data, at in choices], 'stage': 5, 'arms': list(ARM_NAMES),
        'filter': 'two Phi wins and two Phi losses, eight decisions before first alive-to-hit with a PS0 origin in the stage',
        'independent_from4B_correction': True, 'all_other_stages_frozen_Phi': True,
        'prospective_plan_no_stage5_branch_outcomes': True, 'source_sha256': sha256(__file__),
        'SDL_AUDIODRIVER': 'dummy', 'gradient_updates_planned': 0, 'goal_complete': False}
    save_json(args.out / 'plan.json', plan)
    print('stage5 fixed paired roots', [r['seed'] for r in plan['roots']], flush=True)
    frozen = torch.jit.load(str(REFERENCE)).eval()
    checks = []
    with ProcessPoolExecutor(max_workers=3, mp_context=multiprocessing.get_context('spawn')) as pool:
        for source, row, data, at in choices:
            folder = args.out / f"seed-{row['seed']}"
            result = run_state(folder, source, row, data, at, frozen)
            arms = result['arms']
            jobs = [(str(folder / name), str(args.out / f"audit-{row['seed']}-{name}"),
                name == 'Phi' or name == 'north8' or won != arms['Phi']) for name, won in arms.items()]
            group = list(pool.map(audit, jobs))
            assert len(group) == 6 and all(v['origin_state'] == group[0]['origin_state'] and
                v['origin_native'] == group[0]['origin_native'] for v in group)
            assert any(v['baseline_exact_source_suffix'] and v['native_full576_replayed'] for v in group)
            checks.extend(group)
            save_json(args.out / 'progress.json', {'audited_arms': len(checks), 'audited_states': len(checks) // 6,
                'actual_suffix_controls': sum(r['decisions'] for r in checks)})
    identity()
    assert len(checks) == 24 and all(v['all_NN_actions_masks_memory_rewards_equal'] for v in checks)
    totals = {}
    for name in ARM_NAMES:
        rows = [r for r in checks if r['arm'] == name]
        totals[name] = {'clears': sum(r['normal_cleared'] for r in rows), 'rescues': [r['seed'] for r in rows
            if r['normal_cleared'] and not r['original_clear']], 'regressions': [r['seed'] for r in rows
            if r['original_clear'] and not r['normal_cleared']]}
    save_json(args.out / 'verification.json', {'checks': checks, 'arms': totals, 'states': 4, 'arm_count': 24,
        'actual_suffix_controls': sum(r['decisions'] for r in checks),
        'full576_native_replays': sum(r['native_full576_replayed'] for r in checks),
        'new_training_updates': 0, 'goal_complete': False})
    print('stage5 paired pilot complete', totals, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fit', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    os.environ['SDL_AUDIODRIVER'] = 'dummy'
    torch.set_num_threads(1)
    assert not args.out.exists()
    try:
        main(args)
    except Exception as error:
        if args.out.is_dir():
            save_json(args.out / 'execution_failure.json', {'error': repr(error)})
        raise
