"""Find matched stage-five Bomb-on/Bomb-off training origins before actual hits."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path
import shutil
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.rl.v904_logic_learning import save_json
from touhou_rl.training_arena.logic import sha256

LEAD_STEPS = 4


def find(info):
    path = Path(info['source'])
    state_file = path / 'episode.json'
    trace = path / 'trajectory.npz'
    assert sha256(state_file) == info['record_sha256'] and sha256(trace) == info['trajectory_sha256']
    ep = json.loads(state_file.read_text())
    assert ep['natural_start'] and ep['warm_prefix'] is None and not ep['continues']
    assert ep['normal_cleared'] == info['normal_cleared']
    check_file = Path('.tmp_v1422_phi_cohort_audit_20261201') / path.name / 'verification.json'
    assert sha256(check_file) == info['audit_sha256']
    check = json.loads(check_file.read_text())
    assert check['all_actual72_inputs_equal'] and check['native_events_and_terminal_reward_equal']
    with np.load(trace, allow_pickle=False) as f:
        x, s, a, frame = f['features'], f['stage'], f['action'], f['frame']
        assert np.array_equal(a, f['reference_action']) and not f['option'].any()
    stages = np.flatnonzero(s == 5)
    if not len(stages):
        return None
    start = stages[0]
    hit = (s == 5) & ((x[:, 8] > .5) | (x[:, 11] > .5))
    hit &= np.r_[x[1:, 10] > .5, ep['final_state']['player_state'] == 2]
    origins = np.flatnonzero(hit) - LEAD_STEPS
    begins = []
    for i in origins:
        if i <= start + 1 or s[i] != 5 or s[i + 4] != 5:
            continue
        if x[i, 8] <= .5 or x[i, 3] * 8 < 1 or x[i, 393] != 0:
            continue
        if a[i] % 2 or a[i - 1] % 2:
            continue
        begins.append(i)
    if not begins:
        return None
    i = begins[0]
    return {'seed': ep['seed'], 'source': str(path), 'record_sha256': info['record_sha256'],
        'trajectory_sha256': info['trajectory_sha256'], 'baseline_proof_sha256': info['audit_sha256'],
        'Phi_clear': ep['normal_cleared'], 'source_index': int(i), 'native_frame': int(frame[i - 1]),
        'reference_action': int(a[i]), 'arms': {'hold8': int(a[i]), 'bomb8': int(a[i]) | 1},
        'actual_bomb_stock': int(round(float(x[i, 3]) * 8)), 'actual_live_player_observed': True,
        'eligible_origins_in_seed': len(begins), 'binary_sha256': ep['binary_sha256']}


def main(cohort, direction, timing, out):
    protocol = json.loads((cohort / 'protocol.json').read_text())
    source = Path(protocol['survey']) / 'verification.json'
    assert protocol['survey_sha256'] == sha256(source)
    d = json.loads((direction / 'plan.json').read_text())
    t = json.loads((timing / 'plan.json').read_text())
    excluded = set(d['selection_roots_never_gradient'] + d['fresh_validation_roots'] + t['timing_only_holdout_roots'])
    rows = [r for r in json.loads(source.read_text())['rows'] if r['seed'] not in excluded]
    assert all(37000 <= r['seed'] < 37112 for r in rows)
    out.mkdir(exist_ok=False)
    shutil.copy2(__file__, out / Path(__file__).name)
    save_json(out / 'plan.json', {'source_sha256': sha256(__file__), 'baseline_source_sha256': sha256(source),
        'protected_roots_never_loaded': sorted(excluded), 'scan_roots': [r['seed'] for r in rows],
        'fixed_lead_decisions_before_actual_hit': LEAD_STEPS, 'both_arms_identical_8frame_movement_focus_shot': True,
        'only_switch_difference_between_arms': 'Bomb off vs on', 'multiple_stage5_candidates_per_seed': False,
        'minimum_original_stock': 1, 'max_cases_each_original_fate': 8})
    with ProcessPoolExecutor(max_workers=4, mp_context=multiprocessing.get_context('spawn')) as pool:
        found = [r for r in pool.map(find, rows) if r is not None]
    selected = []
    for win in (True, False):
        cases = sorted((r for r in found if r['Phi_clear'] == win), key=lambda r: r['seed'])
        if cases:
            selected.extend(cases[i] for i in np.linspace(0, len(cases) - 1, min(len(cases), 8), dtype=int))
    plan_file = out / 'proposed_bomb_branches.json'
    save_json(plan_file, {'cases': selected, 'frozen_before_new_outcomes': True, 'no_resource_injection': True})
    result = {'source_roots': len(rows), 'eligible_roots': len(found), 'eligible_win_roots': sum(r['Phi_clear'] for r in found),
        'eligible_loss_roots': sum(not r['Phi_clear'] for r in found), 'planned_cases': len(selected),
        'observed_terminal_actions': 0, 'new_gradient_updates': 0, 'proposal_sha256': sha256(plan_file), 'all_eligible': found}
    save_json(out / 'verification.json', result)
    print('stage5 matched Bomb origin survey', {k: v for k, v in result.items() if k != 'all_eligible'}, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('cohort', 'direction', 'timing', 'out'):
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    main(args.cohort, args.direction, args.timing, args.out)
