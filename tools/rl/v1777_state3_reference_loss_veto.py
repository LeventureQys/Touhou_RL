"""Fit a distinct Phi-loss probability from only causal state-3 observations."""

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
from tools.rl.v1636_early_terminal_credit_fit import read
from tools.rl.v1724_stage5_handoff_screen import registry
from tools.rl.v1755_state3_context_fit import read_table
from tools.rl.v1760_state3_measured_first_choice_audit import first_choices, native_labels, summarize
from touhou_rl.training_arena.logic import sha256

STEPS = 400
THRESHOLDS = (0., .35, .45, .55, .65)


def observed_context(q):
    x, old = q['features'], q['previous']
    threats = x[:, 339:393].reshape(-1, 18, 3)
    prior = q['prior'].reshape(-1, 18, 4).max(-1)
    move = prior.argmax(-1)
    selected = threats[np.arange(len(x)), move]
    ordered = np.sort(prior, axis=-1)
    return np.column_stack((x[:, :8], (q['age_decisions'] - 105) / 20., q['elapsed'] / 12000.,
                            x[:, :2] - old[:, :2], selected, threats.mean(1), threats.max(1),
                            ordered[:, -1] - ordered[:, -2])).astype(np.float32)


def predict(train, target, weight, query):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(1777)
        classifier = nn.Sequential(nn.Linear(train.shape[-1], 12), nn.Tanh(), nn.Linear(12, 1))
    optimizer = torch.optim.AdamW(classifier.parameters(), lr=.007, weight_decay=.10)
    center, scale = train.mean(0), train.std(0).clip(min=.10)
    x = torch.from_numpy((train - center) / scale)
    y = torch.from_numpy(target.astype(np.float32))
    w = torch.from_numpy(weight.astype(np.float32))
    for _ in range(STEPS):
        loss = (F.binary_cross_entropy_with_logits(classifier(x)[:, 0], y, reduction='none') * w).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    assert all(int(v['step']) == STEPS for v in optimizer.state.values())
    with torch.inference_mode():
        return classifier(torch.from_numpy((query - center) / scale))[:, 0].sigmoid().numpy()


def main(args):
    torch.set_num_threads(2)
    panel = registry()
    proof, plan = (read(args.fit / f'{name}.json') for name in ('verification', 'plan'))
    assert proof['training_only'] and proof['frozen_Phi'] and plan['registered_final_panels'] == panel
    q = read_table(args.fit / 'clock_calibration.npz', proof['clock_calibration_sha256'])
    seed = q['seed']
    assert set(seed) == set(plan['fitted_roots']) and set(seed).isdisjoint(plan['protected_never_gradient'])
    assert set(seed) == set().union(*plan['whole_seed_folds']) and len(set(seed)) == sum(map(len, plan['whole_seed_folds']))
    x = observed_context(q)
    losses = 1 - q['outcomes'][:, 0]
    assert np.isin(losses, (0, 1)).all()
    _, index, counts = np.unique(seed, return_inverse=True, return_counts=True)
    weight = 1. / counts[index]
    out_of_fold = np.empty(len(seed), np.float32)
    for fold in plan['whole_seed_folds']:
        held = np.isin(seed, fold)
        out_of_fold[held] = predict(x[~held], losses[~held], weight[~held], x[held])
    exact = native_labels(args.native, panel)
    models = {}
    for name, arm in proof['models'].items():
        path = args.fit / f'{name}_out_of_fold.npy'
        assert sha256(path) == arm['out_of_fold_scores_sha256']
        scores = np.load(path, allow_pickle=False)
        results = {}
        for threshold in THRESHOLDS:
            masked = scores.copy()
            masked[out_of_fold < threshold, 1:] = -1.e4
            choices = first_choices(masked, q, arm['chosen_margin']['margin'], exact)
            results[str(threshold)] = {**summarize(choices), 'rows': choices}
        models[name] = results
        print(name, {k: {a: b for a, b in v.items() if a != 'rows'} for k, v in results.items()}, flush=True)
    assert registry() == panel
    args.out.mkdir(exist_ok=False)
    shutil.copy2(__file__, args.out / Path(__file__).name)
    table = args.out / 'out_of_fold_Phi_loss.npy'
    np.save(table, out_of_fold)
    save_json(args.out / 'verification.json', {'training_only': True, 'actual_gradient_updates': STEPS * len(plan['whole_seed_folds']),
              'fitted_seeds': sorted(set(map(int, seed))), 'observed_queries': len(seed), 'registered_final_panels': panel,
              'fit_proof_sha256': sha256(args.fit / 'verification.json'), 'source_sha256': sha256(__file__),
              'brier_score': float(np.average((out_of_fold - losses)**2, weights=weight)),
              'out_of_fold_probability_sha256': sha256(table), 'models': models,
              'native_proofs': {str(p): sha256(p / 'verification.json') for p in args.native}})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fit', type=Path, required=True)
    parser.add_argument('--native', type=Path, nargs='+', required=True)
    parser.add_argument('--out', type=Path, required=True)
    main(parser.parse_args())
