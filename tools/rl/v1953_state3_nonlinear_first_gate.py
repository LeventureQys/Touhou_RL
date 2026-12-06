"""Train a first-commit gate from complete paired outcomes already replayed natively."""

import argparse
from pathlib import Path
import shutil
import sys

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tools.rl.v904_logic_learning import save_json
from tools.rl.v1541_west8_trigger_endings import identity
from tools.rl.v1636_early_terminal_credit_fit import read
from tools.rl.v1724_stage5_handoff_screen import registry
from tools.rl.v1743_stage5_state3_fit import canonical_prior
from tools.rl.v1811_state3_first_decision_fit import GuardedFirstPolicy, temporal_features
from touhou_rl.training_arena.logic import sha256
from touhou_rl.training_arena.stability import FOLLOWUP_SCREEN_SEEDS


STEPS = 650
MARGINS = (-2., -.75, -.4, -.2, -.1, 0., .05, .1, .2, .3, .5, .75, .9, .99, 1.)


class NonlinearFirstChoice(nn.Module):
    def __init__(self, features):
        super().__init__()
        self.register_buffer('center', features.mean(0))
        self.register_buffer('scale', features.std(0, unbiased=False).clamp(min=.1))
        self.network = nn.Sequential(nn.Linear(features.shape[1], 16), nn.SiLU(), nn.Linear(16, 3))

    def forward(self, features):
        return self.network(((features - self.center) / self.scale).clamp(-5., 5.))

    def benefit(self, features):
        probability = self(features).softmax(-1)
        return probability[..., 2] - 2. * probability[..., 0]


def fit(features, targets, balanced):
    torch.manual_seed(1953)
    network = NonlinearFirstChoice(features).eval()
    weights = None
    if balanced:
        counts = torch.bincount(targets, minlength=3).clamp(min=1)
        weights = (counts.sum() / counts).sqrt()
    optimizer = torch.optim.AdamW(network.parameters(), lr=.004, weight_decay=.2)
    for _ in range(STEPS):
        regularizer = sum(weight.square().sum() for name, weight in network.named_parameters() if name.endswith('weight'))
        loss = F.cross_entropy(network(features), targets, weight=weights) + .025 * regularizer
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    assert all(int(v['step']) == STEPS for v in optimizer.state.values())
    return network


def evaluate(scores, effect, margin):
    act = scores > margin
    return {'margin': margin, 'interventions': int(act.sum()), 'rescues': int((act & (effect > 0)).sum()),
            'regressions': int((act & (effect < 0)).sum())}


def main(args):
    identity()
    torch.set_num_threads(2)
    panel = registry()
    plan, base = (read(args.pairs / f'{name}.json') for name in ('plan', 'verification'))
    assert plan['training_only'] and base['training_only'] and base['frozen_Phi']
    assert plan['registered_final_panels'] == base['registered_final_panels'] == panel
    table = args.pairs / 'training_targets.npz'
    assert sha256(table) == base['training_targets_sha256']
    with np.load(table, allow_pickle=False) as f:
        data = dict(f)
    seeds, effect = data['seeds'], data['paired_native_effect']
    folds = plan['whole_seed_folds']
    assert len(seeds) == len(set(seeds)) == base['actual_natural_training_pairs']
    assert sorted(seeds) == plan['first_fit_roots'] == sorted(seed for fold in folds for seed in fold)
    assert set(seeds).isdisjoint(set(plan['protected_never_gradient']) | FOLLOWUP_SCREEN_SEEDS)
    assert set(effect) == {-1, 0, 1}
    comparator = base['models']['guarded_first']['out_of_fold_calibration']
    assert evaluate(data['out_of_fold_benefit'], effect, comparator['margin']) == comparator
    followup = args.later / 'followup.ts'
    assert sha256(followup) == plan['frozen_second_checkpoint_sha256']
    assert sha256(followup) == read(args.later / 'verification.json')['models']['followup']['checkpoint_sha256']
    later = torch.jit.load(str(followup), map_location='cpu').eval()
    observed, elapsed, prior, history = map(torch.from_numpy, (data['observed_state'], data['elapsed'],
                                     canonical_prior(later.reference, data['observed_state']), data['previous_observed_state']))
    features = temporal_features(observed, elapsed, history, prior)
    targets = torch.from_numpy(effect + 1).long()
    predicted = np.empty(len(seeds), np.float32)
    for fold in folds:
        held = np.isin(seeds, fold)
        model = fit(features[~held], targets[~held], args.balance)
        with torch.inference_mode():
            predicted[held] = model.benefit(features[held]).numpy()
    calibration = [evaluate(predicted, effect, margin) for margin in MARGINS]
    choice = max(calibration, key=lambda row: (row['rescues'] - 2 * row['regressions'], row['rescues'], row['margin']))
    fitted = fit(features, targets, args.balance)
    actor = GuardedFirstPolicy(fitted, later, choice['margin'], True).eval()
    args.out.mkdir(exist_ok=False)
    sources = (Path(__file__), ROOT / 'tools/rl/v1811_state3_first_decision_fit.py')
    for source in sources:
        shutil.copy2(source, args.out / source.name)
    checkpoint = args.out / 'guarded_first.ts'
    torch.jit.script(actor).save(str(checkpoint))
    loaded = torch.jit.load(str(checkpoint), map_location='cpu').eval()
    actual_scores = []
    with torch.inference_mode():
        for x, p, t, h in zip(observed, prior, elapsed, history):
            call = (x, p, 85, int(t), h)
            scores = loaded.state3_context_logits(*call)[0]
            assert torch.equal(scores, actor.state3_context_logits(*call)[0])
            actual_scores.append(float(scores[17]))
            for age in (105, 115):
                call = (x, p, age, int(t), h)
                assert torch.equal(loaded.state3_followup_logits(*call)[0], later.state3_followup_logits(*call)[0])
    exact = evaluate(np.asarray(actual_scores), effect, 0.)
    exact['margin'] = choice['margin']
    np.save(args.out / 'guarded_first_out_of_fold.npy', predicted)
    assert registry() == panel
    save_json(args.out / 'plan.json', {**plan, 'verified_pair_fit_proof_sha256': sha256(args.pairs / 'verification.json'),
              'first_decision_class_balance': args.balance, 'nonlinear_first_decision': True,
              'nonlinear_source_sha256': {p.relative_to(ROOT).as_posix(): sha256(p) for p in sources}})
    save_json(args.out / 'verification.json', {'training_only': True, 'frozen_Phi': True,
              'actual_gradient_updates': (len(folds) + 1) * STEPS, 'actual_natural_training_pairs': len(seeds),
              'training_targets_sha256': sha256(table), 'registered_final_panels': panel,
              'earlier_linear_out_of_fold': comparator, 'all_margins': calibration,
              'models': {'guarded_first': {'checkpoint_sha256': sha256(checkpoint), 'out_of_fold_calibration': choice,
                                         'exact_refitted_choices': exact}}})
    print('nonlinear first gate', choice, 'refit', exact, 'earlier linear', comparator, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('pairs', 'later', 'out'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--balance', action='store_true')
    main(parser.parse_args())
