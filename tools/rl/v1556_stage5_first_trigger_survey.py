"""Find the frozen stage-five learner's actual first opportunities on training worlds."""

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


def initialize(checkpoint):
    global model
    torch.set_num_threads(1)
    model = torch.jit.load(checkpoint).eval()


def survey(info):
    source = Path(info['source'])
    assert info['record_sha256'] == sha256(source / 'episode.json')
    assert info['trajectory_sha256'] == sha256(source / 'trajectory.npz')
    audit_file = Path('.tmp_v1422_phi_cohort_audit_20261201') / source.name / 'verification.json'
    assert info['audit_sha256'] == sha256(audit_file)
    episode = json.loads((source / 'episode.json').read_text())
    assert episode['normal_cleared'] == info['normal_cleared']
    with np.load(source / 'trajectory.npz', allow_pickle=False) as z:
        x, action, stage, frames = z['features'], z['action'], z['stage'], z['frame']
        assert not z['option'].any() and np.array_equal(action, z['reference_action'])
    eligible = np.flatnonzero((stage == 5) & (x[:, 8] > .5))
    if not len(eligible):
        return {'seed': info['seed'], 'eligible_states_scanned': 0, 'first_proposal': None}
    entry = int(np.flatnonzero(stage == 5)[0])
    trigger = None
    scanned = 0
    with torch.inference_mode():
        for chunk in np.array_split(eligible, (len(eligible) + 255) // 256):
            features = torch.from_numpy(x[chunk])
            prior = torch.nn.functional.one_hot(torch.from_numpy(action[chunk]), 72).float()
            probability, distance, choice = model.predict(features, prior)
            # A slightly open batch filter is followed by exact single-state
            # inference, matching the rollout despite tensor rounding.
            maybe = (probability[..., 2] >= .7499) & (probability[..., 0] <= .1001) & (distance <= .0751)
            for j in torch.nonzero((choice > 0) | maybe.any(-1)).flatten().tolist():
                at = int(chunk[j])
                single = model.reference(features[j, :522])[0]
                assert int(single.argmax()) == action[at]
                p, d, selected = model.predict(features[j], single)
                direction = int(selected)
                if direction:
                    valid = entry + 1 < at and at + 4 < len(stage) and stage[at + 4] == 5
                    trigger = {'source_index': at, 'frame': int(frames[at - 1]), 'stage_age_frames': 2 * (at - entry),
                        'direction': ('north8', 'west8')[direction - 1], 'all_probabilities': p.tolist(),
                        'support_distances': d.tolist(), 'baseline_action': int(action[at]), 'restorable_macro_origin': bool(valid)}
                    scanned += j + 1
                    break
            if trigger is not None:
                break
            scanned += len(chunk)
    return {'seed': info['seed'], 'source': info['source'], 'normal_cleared': info['normal_cleared'],
        'record_sha256': info['record_sha256'], 'trajectory_sha256': info['trajectory_sha256'],
        'eligible_states_scanned': scanned, 'first_proposal': trigger}


def main(cohort, direction, timing, out):
    protocol = json.loads((cohort / 'protocol.json').read_text())
    survey_path = Path(protocol['survey']) / 'verification.json'
    assert sha256(survey_path) == protocol['survey_sha256']
    d = json.loads((direction / 'plan.json').read_text())
    t = json.loads((timing / 'plan.json').read_text())
    freeze_file = direction / 'selected_candidate.json'
    selected = json.loads(freeze_file.read_text())['selected']
    checkpoint = direction / selected['arm'] / 'policy.ts'
    assert sha256(checkpoint) == selected['checkpoint_sha256']
    protected = set(d['selection_roots_never_gradient'] + d['fresh_validation_roots'] + t['timing_only_holdout_roots'])
    roots = [r for r in json.loads(survey_path.read_text())['rows'] if r['seed'] not in protected]
    assert all(37000 <= r['seed'] < 37112 for r in roots)
    out.mkdir(exist_ok=False)
    shutil.copy2(__file__, out / Path(__file__).name)
    save_json(out / 'plan.json', {'seeds': [r['seed'] for r in roots], 'excluded_all_holdouts': sorted(protected),
        'checkpoint_sha256': selected['checkpoint_sha256'], 'selection_sha256': sha256(freeze_file),
        'source_sha256': sha256(__file__), 'case_sampling': 'new direction roots with a restorable first proposal; up to8 each original win/loss',
        'scope': 'offline identical Phi prefix proposals only; no fresh/development/final trajectory reads'})
    with ProcessPoolExecutor(max_workers=4, initializer=initialize, initargs=(str(checkpoint),),
                             mp_context=multiprocessing.get_context('spawn')) as pool:
        observed = list(pool.map(survey, roots))
    cases = [r for r in observed if r['first_proposal'] is not None and r['first_proposal']['restorable_macro_origin']]
    plan = []
    for won in (True, False):
        unseen = sorted((r for r in cases if r['normal_cleared'] == won and r['seed'] not in d['gradient_roots']), key=lambda r: r['seed'])
        if unseen:
            plan.extend(unseen[i] for i in np.linspace(0, len(unseen) - 1, min(len(unseen), 8), dtype=int))
    save_json(out / 'proposed_branches.json', {'rows': plan, 'checkpoint_sha256': selected['checkpoint_sha256'],
        'all_origins_were_current_model_first_proposal': True, 'still_requires_actual_native_outcomes': True})
    report = {'roots_surveyed': len(observed), 'candidate_cases': len(plan),
        'original_winning_proposals': sum(r['normal_cleared'] for r in cases),
        'original_losing_proposals': sum(not r['normal_cleared'] for r in cases),
        'eligible_prefix_observations_examined': sum(r['eligible_states_scanned'] for r in observed),
        'proposed_branches_sha256': sha256(out / 'proposed_branches.json'), 'all': observed,
        'actual_new_native_branches': 0, 'actual_updates': 0, 'goal_complete': False}
    save_json(out / 'verification.json', report)
    print('stage-five frozen first-proposal survey', {k: v for k, v in report.items() if k != 'all'}, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('cohort', 'direction', 'timing', 'out'):
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    main(args.cohort, args.direction, args.timing, args.out)
