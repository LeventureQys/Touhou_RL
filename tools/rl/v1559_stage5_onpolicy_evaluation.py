"""Run the natural evaluator with the shared-fit harm-veto experiment."""

import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.rl.v904_logic_learning import save_json
from tools.rl.v1552_stage5_natural_evaluation import main as evaluate, verify
from touhou_rl.training_arena.logic import sha256


def main(fit, arm, out):
    proof = json.loads((fit / 'verification.json').read_text())
    assert proof['same_all_model_tensors'] and proof['actual_paired_origins'] == 40
    assert sha256(Path('tools/rl/v1558_stage5_onpolicy_fit.py')) == json.loads((fit / 'plan.json').read_text())['source_sha256']
    model, policy, plan = verify(fit, arm)
    assert model.veto == (arm == 'near_harm_veto')
    assert sha256(policy) == proof['veto_sha256' if model.veto else 'onpolicy_sha256']
    base, enabled = [torch.jit.load(str(fit / name / 'policy.ts')).eval() for name in ('onpolicy', 'near_harm_veto')]
    assert not base.veto and enabled.veto
    assert all(torch.equal(t, enabled.state_dict()[k]) for k, t in base.state_dict().items())
    with np.load(fit / 'measured_pairs.npz', allow_pickle=False) as d:
        x, outcome = torch.from_numpy(d['features']), torch.from_numpy(d['delta'])
        assert not set(d['seed']) & set(plan['selection_roots_never_gradient'] + plan['fresh_validation_roots'])
    with torch.inference_mode():
        phi = torch.stack([model.reference(row[:522])[0] for row in x])
        normal = model.normalized(x, phi)
        for j in range(2):
            measured_harm = normal[outcome[:, j] == -1]
            assert torch.equal(measured_harm, model.harm_support[j, model.valid_harm[j]])
    before = sha256(policy)
    evaluate(fit, arm, out)
    assert sha256(policy) == before
    save_json(out / 'matched_training_proof.json', {'policy_sha256': before, 'only_decoder_variant': arm,
        'both_models_all_tensors_equal': True, 'verified_no_heldout_roots_in_support': True,
        'harm_support_reconstructed_from_actual_regressions': True, 'fit_verification_sha256': sha256(fit / 'verification.json'),
        'natural_panel_sha256': sha256(out / 'verification.json'), 'source_sha256': sha256(__file__),
        'new_supervised_updates': 0, 'goal_complete': False})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fit', type=Path, required=True)
    parser.add_argument('--arm', choices=('onpolicy', 'near_harm_veto'), required=True)
    parser.add_argument('--out', type=Path, required=True)
    os.environ['SDL_AUDIODRIVER'] = 'dummy'
    torch.set_num_threads(1)
    args = parser.parse_args()
    assert not args.out.exists()
    try:
        main(args.fit, args.arm, args.out)
    except Exception as error:
        if args.out.is_dir():
            save_json(args.out / 'execution_failure.json', {'error': repr(error)})
        raise
