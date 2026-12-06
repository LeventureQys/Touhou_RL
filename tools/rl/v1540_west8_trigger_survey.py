"""Find first West8 opportunities on audited Phi training prefixes."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import json
import multiprocessing
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.rl.v904_logic_learning import save_json
from tools.rl.v1058_terminal_branch_teacher import BINARY, RECIPE, REFERENCE
from tools.rl.v1508_early_stage_paired_endings import NATURAL
from touhou_rl.training_arena.logic import sha256

PROTOCOL = Path('.tmp_v1530_diverse_refinement_protocol_20261202/protocol.json')
AUDIT = Path('.tmp_v1422_phi_cohort_audit_20261201')
MODELS = {
    'retention': Path('.tmp_v1537_retention_constrained_gate_20261202/policy.ts'),
    'phase': Path('.tmp_v1530_diverse_refinement_protocol_20261202/phase128/policy.ts'),
    'masked': Path('.tmp_v1530_diverse_refinement_protocol_20261202/masked128/policy.ts'),
}


def initialize():
    torch.set_num_threads(1)
    global models
    models = {name: torch.jit.load(str(path)).eval() for name, path in MODELS.items()}


def survey(seed):
    source = NATURAL / f'campaign-{seed}'
    proof_path = AUDIT / source.name / 'verification.json'
    row = json.loads((source / 'episode.json').read_text())
    proof = json.loads(proof_path.read_text())
    record_hash = sha256(source / 'episode.json')
    assert proof['source_record_sha256'] == record_hash
    assert proof['all_actual72_inputs_equal'] and proof['all_option_memory_equal']
    assert proof['native_events_and_terminal_reward_equal']
    assert proof['normal_cleared'] == row['normal_cleared']
    assert row['natural_start'] and row['warm_prefix'] is None and row['recipe'] == asdict(RECIPE)
    assert row['binary_sha256'] == sha256(BINARY)
    assert sha256(source / 'trajectory.npz') == row['trajectory_sha256']
    with np.load(source / 'trajectory.npz', allow_pickle=False) as data:
        features, actions = data['features'], data['action']
        assert not data['option'].any() and np.array_equal(actions, data['reference_action'])
        # Leave room for the complete macro inside 4B on the audited prefix.
        stage = data['stage']
        indices = np.flatnonzero((stage[:-4] == 4) & (stage[4:] == 4) & (features[:-4, 8] > .5))
        entry = int(np.flatnonzero(stage == 4)[0])
        indices = indices[indices > entry + 1]
        values = torch.from_numpy(features[indices])
        frames = data['frame'][indices - 1]
        priors = torch.nn.functional.one_hot(torch.from_numpy(actions[indices]), 72).float()
    assert len(indices) > 0
    first = {}
    with torch.inference_mode():
        for name, model in models.items():
            # Context uses the Phi action only through argmax. Confirm against
            # direct single-state NN calls at both ends of the eligible span.
            for i in (0, -1):
                logits = model.reference(values[i, :522])[0]
                assert torch.equal(model.context(values[i], logits), model.context(values[i], priors[i]))
            probability, distance, trigger = model.predict(values, priors)
            predicted = torch.nonzero(trigger).flatten().tolist()
            first[name] = None
            for i in predicted:
                p, d, fires = model.predict(values[i], model.reference(values[i, :522])[0])
                if bool(fires):
                    first[name] = {'index': int(indices[i]), 'frame': int(frames[i]),
                        'probabilities': p.tolist(), 'distance': float(d), 'potential_count': len(predicted)}
                    break
    return {'seed': seed, 'normal_cleared': row['normal_cleared'], 'eligible_rows': len(indices),
        'source': str(source), 'record_sha256': record_hash, 'trajectory_sha256': row['trajectory_sha256'],
        'audit_sha256': sha256(proof_path), 'first': first}


def main(out):
    out.mkdir(exist_ok=False)
    start = json.loads(PROTOCOL.read_text())
    excluded = start['old_selection_roots_never_gradient'] + start['new_selection_roots_never_gradient']
    old_gradient = set(start['old_gradient_roots'] + start['new_gradient_allowed_roots'])
    seeds = sorted(set(range(37000, 37112)) - set(excluded))
    save_json(out / 'plan.json', {'seed_roots': seeds, 'selection_roots_excluded': sorted(excluded),
        'protocol_sha256': sha256(PROTOCOL), 'binary_sha256': sha256(BINARY), 'Phi_sha256': sha256(REFERENCE),
        'model_sha256': {name: sha256(path) for name, path in MODELS.items()}, 'source_sha256': sha256(__file__),
        'cap': 'up to12 original wins and12 original losses, one state per root',
        'ranking_before_any_new_branch': 'prefer roots new to this correction, then seed ascending; choose first exact retention, phase, masked trigger in that order'})
    with ProcessPoolExecutor(max_workers=4, initializer=initialize, mp_context=multiprocessing.get_context('spawn')) as pool:
        rows = list(pool.map(survey, seeds))
    jobs = []
    for won in (True, False):
        candidates = [r for r in rows if r['normal_cleared'] == won and any(r['first'].values())]
        for r in sorted(candidates, key=lambda r: (r['seed'] in old_gradient, r['seed']))[:12]:
            head = next(h for h in MODELS if r['first'][h] is not None)
            jobs.append({'seed': r['seed'], 'normal_cleared': won, 'source': r['source'],
                'source_record_sha256': r['record_sha256'], 'source_trajectory_sha256': r['trajectory_sha256'],
                'head': head, **r['first'][head]})
    save_json(out / 'branch_plan.json', {'survey_plan_sha256': sha256(out / 'plan.json'), 'jobs': jobs})
    save_json(out / 'verification.json', {'rows': rows, 'surveyed_roots': len(rows),
        'eligible_observations': sum(r['eligible_rows'] for r in rows), 'jobs': len(jobs),
        'branch_plan_sha256': sha256(out / 'branch_plan.json'), 'new_game_runs': 0, 'new_updates': 0})
    print('survey', len(rows), 'roots;', len(jobs), 'branch jobs;', sum(j['normal_cleared'] for j in jobs), 'baseline wins', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    try:
        main(args.out)
    except Exception as error:
        if args.out.is_dir():
            save_json(args.out / 'execution_failure.json', {'error': repr(error)})
        raise
