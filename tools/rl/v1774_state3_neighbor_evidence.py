"""Measure whether nearby actual move outcomes reduce held-seed first-choice errors."""

import argparse
from pathlib import Path
import shutil
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tools.rl.v904_logic_learning import save_json
from tools.rl.v1636_early_terminal_credit_fit import read
from tools.rl.v1724_stage5_handoff_screen import registry
from tools.rl.v1755_state3_context_fit import read_table
from tools.rl.v1760_state3_measured_first_choice_audit import first_choices, native_labels, summarize
from touhou_rl.training_arena.logic import sha256

MOVEMENTS = np.arange(1, 37, 2)
NEIGHBORS = 3


def features(table):
    x, past = table['features'], table['previous']
    geometry = x[:, 339:393].reshape(-1, 18, 3)
    previous = past[:, 339:393].reshape(-1, 18, 3)
    prior = table['prior']
    relative_prior = prior.reshape(-1, 18, 4).max(-1) - prior.max(-1, keepdims=True)
    common = np.column_stack((x[:, :8], (table['age_decisions']-105)/20., table['elapsed']/12000.,
                              x[:, :2] - past[:, :2]))
    moves = np.concatenate((geometry, np.clip(geometry - previous, -2., 2.),
                            np.clip(relative_prior, -8., 0.)[:, :, None] / 4.), axis=-1)
    return np.concatenate((np.broadcast_to(common[:, None, :], (*moves.shape[:2], common.shape[-1])), moves), axis=-1)


def nearest_outcomes(train, query, known, delta, seeds):
    scale = np.std(train, axis=0).clip(min=.05)
    support = np.zeros((len(query), len(MOVEMENTS), 2), np.int8)
    for column in range(len(MOVEMENTS)):
        ids = np.flatnonzero(known[:, column])
        if len(set(seeds[ids])) < NEIGHBORS:
            continue
        bank = train[ids, column]
        for i, point in enumerate(query[:, column]):
            distance = np.square((bank - point) / scale[column]).sum(-1)
            seen = set()
            for idx in ids[np.argsort(distance, kind='stable')]:
                seed = int(seeds[idx])
                if seed in seen:
                    continue
                seen.add(seed)
                direction = delta[idx, column]
                support[i, column, 0] += int(direction > 0)
                support[i, column, 1] += int(direction < 0)
                if len(seen) == NEIGHBORS:
                    break
    return support


def main(args):
    panel = registry()
    proof, plan = (read(args.fit / f'{name}.json') for name in ('verification', 'plan'))
    assert proof['training_only'] and proof['frozen_Phi'] and plan['registered_final_panels'] == panel
    data = read_table(args.fit / 'training_targets.npz', proof['training_targets_sha256'])
    queries = read_table(args.fit / 'clock_calibration.npz', proof['clock_calibration_sha256'])
    roots = set(plan['fitted_roots'])
    assert roots == set(data['seed']) == set(queries['seed']) and roots.isdisjoint(plan['protected_never_gradient'])
    assert roots == set().union(*plan['whole_seed_folds']) and sum(map(len, plan['whole_seed_folds'])) == len(roots)
    pure_native = native_labels(args.native, panel)
    observed = data['outcomes'][:, MOVEMENTS] >= 0
    delta = data['outcomes'][:, MOVEMENTS] - data['outcomes'][:, :1]
    bank, point = features(data), features(queries)
    support = np.empty((len(queries['seed']), len(MOVEMENTS), 2), np.int8)
    for fold in plan['whole_seed_folds']:
        train = ~np.isin(data['seed'], fold)
        held = np.isin(queries['seed'], fold)
        support[held] = nearest_outcomes(bank[train], point[held], observed[train], delta[train], data['seed'][train])
    models = {}
    for name, arm in proof['models'].items():
        path = args.fit / f'{name}_out_of_fold.npy'
        assert sha256(path) == arm['out_of_fold_scores_sha256']
        scores = np.load(path, allow_pickle=False)
        margin = arm['chosen_margin']['margin']
        result = {}
        for positive in (0, 1, 2):
            adjusted = scores.copy()
            if positive:
                accepted = (support[:, :, 0] >= positive) & (support[:, :, 1] == 0)
                adjusted[:, MOVEMENTS] = np.where(accepted, adjusted[:, MOVEMENTS], -1.e4)
            rows = first_choices(adjusted, queries, margin, pure_native)
            for row in rows:
                at = np.flatnonzero((queries['seed'] == row['seed']) & (queries['index'] == row['index']))
                assert len(at) == 1
                row['nearest_seed_rescues_and_regressions'] = support[at[0], (row['option']-1)//2].tolist()
            result[str(positive)] = {**summarize(rows), 'rows': rows}
        models[name] = result
        print(name, {k: {a: b for a, b in v.items() if a != 'rows'} for k, v in result.items()}, flush=True)
    assert registry() == panel
    args.out.mkdir(exist_ok=False)
    shutil.copy2(__file__, args.out / Path(__file__).name)
    np.save(args.out / 'out_of_fold_neighbor_counts.npy', support)
    save_json(args.out / 'verification.json', {'training_only': True, 'gradient_updates': 0, 'neighbors_by_distinct_seed': NEIGHBORS,
              'fit_proof_sha256': sha256(args.fit / 'verification.json'), 'protected_seeds_used': False,
              'counts_sha256': sha256(args.out / 'out_of_fold_neighbor_counts.npy'), 'registered_final_panels': panel,
              'source_sha256': sha256(__file__), 'models': models,
              'native_proofs': {str(p): sha256(p / 'verification.json') for p in args.native}})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fit', type=Path, required=True)
    parser.add_argument('--native', type=Path, nargs='+', required=True)
    parser.add_argument('--out', type=Path, required=True)
    main(parser.parse_args())
