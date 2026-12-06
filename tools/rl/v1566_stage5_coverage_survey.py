"""Find train-side whole games where the frozen mixed policy never proposes a macro."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path
import shutil
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.rl.v904_logic_learning import save_json
from touhou_rl.training_arena.logic import sha256


def enable(checkpoint):
    global model
    torch.set_num_threads(1)
    model = torch.jit.load(checkpoint).eval()


def survey(info):
    source = Path(info['source'])
    record_path = source / 'episode.json'
    trajectory = source / 'trajectory.npz'
    assert sha256(record_path) == info['record_sha256'] and sha256(trajectory) == info['trajectory_sha256']
    record = json.loads(record_path.read_text())
    assert record['normal_cleared'] == info['normal_cleared'] and record['natural_start'] and not record['continues']
    old_audit = Path('.tmp_v1422_phi_cohort_audit_20261201') / source.name / 'verification.json'
    assert sha256(old_audit) == info['audit_sha256']
    with np.load(trajectory, allow_pickle=False) as z:
        x, stage, action, frames = z['features'], z['stage'], z['action'], z['frame']
        assert not z['option'].any() and np.array_equal(action, z['reference_action'])
    section = np.flatnonzero(stage == 5)
    row = {'seed': info['seed'], 'source': info['source'], 'record_sha256': info['record_sha256'],
        'trajectory_sha256': info['trajectory_sha256'], 'source_audit_sha256': info['audit_sha256'],
        'Phi_clear': info['normal_cleared'], 'first_proposal': None, 'uncovered_origin': None, 'eligible_examined': 0}
    if not len(section):
        return row
    eligible = section[x[section, 8] > .5]
    if not len(eligible):
        return row
    previous = np.r_[2, action[:-1]]
    static = (x[:, 3] > 0) & (x[:, 393] == 0) & (action % 2 == 0) & (previous % 2 == 0)
    top = -float('inf')
    with torch.inference_mode():
        for ix in np.array_split(eligible, (len(eligible) + 255) // 256):
            obs = torch.from_numpy(x[ix])
            logits = torch.nn.functional.one_hot(torch.from_numpy(action[ix]), 72).float()
            before = torch.from_numpy(previous[ix])
            probabilities, dist, proposal = model.decide(obs, logits, before)
            available = torch.from_numpy(np.column_stack((np.ones((len(ix), 2), bool), static[ix], static[ix])))
            approximate = available & (probabilities[..., 2] >= .7499) & (probabilities[..., 0] <= .1001) & (dist <= .0751)
            for j in torch.nonzero((proposal > 0) | approximate.any(-1)).flatten().tolist():
                at = int(ix[j])
                prior = model.reference(obs[j, :522])[0]
                assert int(prior.argmax()) == int(action[at])
                choose = int(model.decide(obs[j], prior, before[j])[2])
                if choose:
                    row['first_proposal'] = {'index': at, 'option': choose}
                    row['eligible_examined'] += j + 1
                    return row
            row['eligible_examined'] += len(ix)
            stable_stage = (ix > section[0] + 1) & (ix + 4 <= section[-1])
            valid = available & torch.from_numpy(stable_stage[:, None])
            raw = (probabilities[..., 2] - 2. * probabilities[..., 0]).masked_fill(~valid, -float('inf'))
            score, pos = raw.flatten().max(0)
            if float(score) > top:
                j, arm = divmod(int(pos), 4)
                at = int(ix[j])
                top = float(score)
                row['uncovered_origin'] = {'index': at, 'native_frame': int(frames[at - 1]), 'baseline_action': int(action[at]),
                    'previous_action': int(previous[at]), 'proper_static_scope': bool(static[at]),
                    'suggested_option_ignoring_thresholds': arm + 1, 'utility_for_sampling_only': top,
                    'model_harm_rescue_probabilities': probabilities[j].tolist(), 'support_squared_distances': dist[j].tolist()}
    return row


def main(cohort, fit, out):
    previous = json.loads((cohort / 'protocol.json').read_text())
    survey_file = Path(previous['survey']) / 'verification.json'
    assert previous['survey_sha256'] == sha256(survey_file)
    plan = json.loads((fit / 'plan.json').read_text())
    trained = json.loads((fit / 'verification.json').read_text())
    assert trained['plan_sha256'] == sha256(fit / 'plan.json')
    candidate = fit / 'mixed/policy.ts'
    assert sha256(candidate) == trained['measured_origin_diagnostics']['mixed']['checkpoint_sha256']
    exclusion = set(plan['excluded_all_heldout_roots'])
    rows = [r for r in json.loads(survey_file.read_text())['rows'] if r['seed'] not in exclusion]
    assert all(37000 <= r['seed'] < 37112 for r in rows)
    out.mkdir(exist_ok=False)
    shutil.copy2(__file__, out / Path(__file__).name)
    save_json(out / 'plan.json', {'scope': 'training only, target games where no current mixed option was proposed under actual Phi prefix',
        'scan_roots': [r['seed'] for r in rows], 'heldouts_never_loaded': sorted(exclusion), 'checkpoint': str(candidate),
        'checkpoint_sha256': sha256(candidate), 'source_sha256': sha256(__file__),
        'sample_rule': 'up to 8 original losses and 4 wins, prefer new training roots, then spread by seed rank; actual origin chosen by model utility ignoring deployment thresholds'} )
    with ProcessPoolExecutor(max_workers=4, initializer=enable, initargs=(str(candidate),),
                             mp_context=multiprocessing.get_context('spawn')) as pool:
        result = list(pool.map(survey, rows))
    missed = [r for r in result if r['first_proposal'] is None and r['uncovered_origin'] is not None]
    used = set(plan['training_roots'])
    cases = []
    for won, limit in ((False, 8), (True, 4)):
        had = [r for r in missed if r['Phi_clear'] == won]
        new = sorted((r for r in had if r['seed'] not in used), key=lambda r: r['seed'])
        old = sorted((r for r in had if r['seed'] in used), key=lambda r: r['seed'])
        for group in (new, old):
            number = min(len(group), limit)
            if number:
                cases.extend(group[i] for i in np.linspace(0, len(group) - 1, number, dtype=int))
                limit -= number
    proposal = out / 'proposed_coverage_branches.json'
    save_json(proposal, {'cases': cases, 'source_plan_sha256': sha256(out / 'plan.json'), 'still_requires_actual_native_endings': True})
    proof = {'roots': len(rows), 'examined_eligible_observations': sum(r['eligible_examined'] for r in result),
        'untouched_Phi_losses': sum(not r['Phi_clear'] for r in missed), 'untouched_Phi_wins': sum(r['Phi_clear'] for r in missed),
        'proposal_sha256': sha256(proposal), 'selected_cases': len(cases), 'new_to_mixed_gradient': sum(r['seed'] not in used for r in cases),
        'new_native_labels': 0, 'new_gradient_steps': 0, 'full_scan': result, 'goal_complete': False}
    save_json(out / 'verification.json', proof)
    print('stage5 no-proposal coverage survey', {k: v for k, v in proof.items() if k != 'full_scan'}, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('cohort', 'fit', 'out'):
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    main(args.cohort, args.fit, args.out)
