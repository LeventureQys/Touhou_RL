"""Extend a fixed mixed-action fit with measured opportunities from untouched worlds."""

import argparse
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.rl.v904_logic_learning import save_json
from tools.rl.v1564_stage5_mixed_action_learning import MixedGate
from touhou_rl.training_arena.logic import sha256

ADDITIONAL_STEPS = 1000


def main(previous, base, coverage, out):
    torch.set_num_threads(1)
    torch.manual_seed(1564)
    p = json.loads((previous / 'plan.json').read_text())
    initial = json.loads((previous / 'verification.json').read_text())
    updated = json.loads((coverage / 'verification.json').read_text())
    assert initial['plan_sha256'] == sha256(previous / 'plan.json')
    assert updated['base_data_sha256'] == sha256(base / 'masked_action_targets.npz') == initial['data_sha256']
    archive = coverage / 'masked_action_targets.npz'
    assert updated['data_sha256'] == sha256(archive) and updated['training_only']
    with np.load(archive, allow_pickle=False) as features:
        x = torch.from_numpy(features['features'])
        actual, present = torch.from_numpy(features['clear_delta']), torch.from_numpy(features['measured_mask'])
        roots = features['seed'].tolist()
    assert torch.equal(present, torch.isfinite(actual))
    assert set(roots).isdisjoint(updated['excluded_all_heldout_roots']) and all(37000 <= s < 37112 for s in roots)
    assert roots[:56] == p['training_origin_seeds'] and int(present[:56].sum()) == 112
    assert len(x) == updated['origins'] > 56 and int(present.sum()) == updated['total_observed_actions']
    assert p['selection_roots_never_gradient'] == sorted(p['selection_roots_never_gradient'])
    checkpoint = previous / 'last.pt'
    assert sha256(checkpoint) == initial['training_state_sha256']
    state = torch.load(checkpoint, map_location='cpu', weights_only=False)
    original_steps = [int(v['step']) for v in state['optimizer_state']['state'].values()]
    assert original_steps == [2500] * 4
    actor = MixedGate().eval()
    actor.positive_support = torch.zeros_like(state['model_state']['positive_support'])
    actor.valid_support = torch.zeros_like(state['model_state']['valid_support'])
    actor.load_state_dict(state['model_state'])
    frozen = {k: v.clone() for k, v in actor.state_dict().items()
        if not k.startswith('head.') and k not in ('positive_support', 'valid_support')}
    with torch.no_grad():
        priors = torch.stack([actor.reference(row[:522])[0] for row in x])
        encoded = actor.normalized(x, priors)
        past_probabilities = actor.head(encoded[:56]).unflatten(-1, (4, 3))[present[:56]].softmax(-1)
        actor.positive_support = encoded.new_zeros((4, len(x), 211))
        actor.valid_support = torch.zeros((4, len(x)), dtype=torch.bool)
        for j in range(4):
            good = encoded[present[:, j] & (actual[:, j] == 1)]
            actor.positive_support[j, :len(good)] = good
            actor.valid_support[j, :len(good)] = True
    labels = actual[present].long() + 1
    weights = ((1. / present.sum(0).float()).expand_as(actual))[present] * torch.tensor([4., 1., 1.])[labels]
    source_weight = torch.ones_like(actual)
    source_weight[56:] = 1.5
    weights *= source_weight[present]
    paired = present[:, 2] & present[:, 3]
    differences = actual[paired, 3] - actual[paired, 2]
    optimizer = torch.optim.Adam(actor.head.parameters(), lr=.001, weight_decay=.001)
    optimizer.load_state_dict(state['optimizer_state'])
    out.mkdir(exist_ok=False)
    shutil.copy2(__file__, out / Path(__file__).name)
    plan = {'training_origin_seeds': roots, 'training_roots': sorted(set(roots)),
        'selection_roots_never_gradient': p['selection_roots_never_gradient'], 'excluded_all_heldout_roots': updated['excluded_all_heldout_roots'],
        'initial_training_state_sha256': sha256(checkpoint), 'initial_optimizer_steps': original_steps,
        'data_sha256': sha256(archive), 'dataset_proof_sha256': sha256(coverage / 'verification.json'),
        'actual_measurement_loss': 'observed action outcomes; coverage origins weighted 1.5; no unknown labels',
        'retention': '0.1 KL on measured old-arm logits only; old feature scale and Phi unchanged',
        'Bomb_contrast_weight': .5, 'source_sha256': sha256(__file__), 'additional_updates': ADDITIONAL_STEPS}
    save_json(out / 'plan.json', plan)
    samples = []
    for step in range(1, ADDITIONAL_STEPS + 1):
        optimizer.zero_grad(set_to_none=True)
        out_logits = actor.head(encoded).unflatten(-1, (4, 3))
        observed = nn.functional.cross_entropy(out_logits[present], labels, reduction='none')
        loss = (observed * weights).sum() / weights.sum()
        prob = out_logits[paired].softmax(-1)
        expectation = prob[..., 2] - prob[..., 0]
        pair_loss = nn.functional.smooth_l1_loss(expectation[:, 3] - expectation[:, 2], differences, beta=.5)
        retention = nn.functional.kl_div(out_logits[:56][present[:56]].log_softmax(-1), past_probabilities, reduction='batchmean')
        (loss + .5 * pair_loss + .1 * retention).backward()
        optimizer.step()
        if step % 250 == 0:
            samples.append({'new_update': step, 'measured_CE': float(loss.detach()), 'pair': float(pair_loss.detach()),
                'old_measured_retention': float(retention.detach())})
    assert all(torch.equal(v, actor.state_dict()[k]) for k, v in frozen.items())
    last = out / 'last.pt'
    torch.save({'model_state': actor.state_dict(), 'optimizer_state': optimizer.state_dict()}, last)
    new_steps = [int(v['step']) for v in torch.load(last, map_location='cpu', weights_only=False)['optimizer_state']['state'].values()]
    assert new_steps == [3500] * 4
    diag = {}
    for arm, on in (('mixed', True), ('motion_mask', False)):
        actor.include_static = on
        folder = out / arm
        folder.mkdir()
        export = folder / 'policy.ts'
        torch.jit.script(actor).save(str(export))
        replay = torch.jit.load(str(export)).eval()
        assert all(torch.equal(v, replay.state_dict()[k]) for k, v in actor.state_dict().items())
        with torch.inference_mode():
            previous_action = torch.full((len(x),), 2, dtype=torch.long)
            choice = replay.decide(x, priors, previous_action)[2]
            assert torch.equal(choice, actor.decide(x, priors, previous_action)[2])
            chosen_outcome = actual.gather(1, (choice-1).clamp_min(0)[:,None]).flatten()
        diag[arm] = {'checkpoint_sha256': sha256(export), 'new_origins_known_positive_choices': int(((choice[56:] > 0) &
            (chosen_outcome[56:] == 1)).sum()), 'new_origins_known_regressive_choices': int(((choice[56:] > 0) &
            (chosen_outcome[56:] == -1)).sum()), 'known_positive_choices_all_origins': int(((choice > 0) & (chosen_outcome == 1)).sum())}
    result = {'plan_sha256': sha256(out / 'plan.json'), 'number_outcomes_used': int(present.sum()),
        'unknown_outcomes_excluded': int((~present).sum()), 'shared_actual_supervised_updates': ADDITIONAL_STEPS,
        'all_Adam_steps': new_steps, 'equivalent_exported_model_weights': True, 'training_state_sha256': sha256(last),
        'measured_origin_diagnostics': diag, 'loss_samples': samples, 'new_PPO_updates': 0, 'goal_complete': False}
    save_json(out / 'verification.json', result)
    print('coverage refit complete', diag, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('previous', 'base', 'coverage', 'out'):
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    main(args.previous, args.base, args.coverage, args.out)
