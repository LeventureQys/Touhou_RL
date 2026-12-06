"""Compare sealed held-seed first choices after their actual native endings are measured."""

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
from tools.rl.v1738_stage5_state3_targets import outcome
from tools.rl.v1743_stage5_state3_fit import evaluate_first
from tools.rl.v1755_state3_context_fit import PROBE_MARGIN, read_table
from touhou_rl.training_arena.logic import sha256


def native_labels(paths, panel):
    labels = {}
    for folder in paths:
        plan = read(folder / 'plan.json')
        proof = read(folder / 'verification.json')
        assert plan['training_only'] and proof['training_only'] and plan['registered_final_panels'] == panel
        for group in proof['rows']:
            if not group['arms'] or not group.get('full_hold_in_deployable_scope', True):
                continue
            seed, index = group['seed'], group['source_index']
            phi = next(a for a in group['arms'] if a['arm'] == 'Phi')
            with np.load(Path(phi['source']) / 'trajectory.npz', allow_pickle=False) as q:
                prior = int(q['action'][0])
            assert phi['normal_cleared'] == group['Phi_clear']
            for arm in group['arms']:
                if arm['arm'] != 'Phi':
                    with np.load(Path(arm['source']) / 'trajectory.npz', allow_pickle=False) as q:
                        x = q['features'][:4]
                        assert len(x) == 4 and ((q['stage'][:4] == 5) & (x[:, 3] == 0)
                                               & (x[:, 8] < .5) & (x[:, 11] > .5)).all()
                option, win, audit = outcome(arm, seed, index, prior)
                key = seed, index, option
                if key in labels:
                    assert labels[key]['clear'] == int(win)
                labels[key] = {'clear': int(win), 'source': str(folder), 'native_audit_sha256': audit}
    return labels


def first_choices(scores, queries, margin, labels):
    adjusted = scores.copy()
    adjusted[:, 1:] -= margin
    options = adjusted.argmax(-1)
    first = {}
    for i in np.flatnonzero(options > 0):
        seed, index = int(queries['seed'][i]), int(queries['index'][i])
        if seed in first:
            continue
        option = int(options[i])
        observed = int(queries['outcomes'][i, option])
        measured = labels.get((seed, index, option))
        if measured and observed >= 0:
            assert measured['clear'] == observed
        first[seed] = {'seed': seed, 'index': index, 'age': int(queries['age_decisions'][i]), 'option': option,
                       'predicted_delta': float(scores[i, option]), 'Phi_clear': int(queries['outcomes'][i, 0]),
                       'known_before': observed, 'native_measurement': measured,
                       'clear': measured['clear'] if measured else observed}
    return list(first.values())


def summarize(rows):
    return {'interventions': len(rows), 'unmeasured': sum(r['clear'] < 0 for r in rows),
            'rescues': sum((r['Phi_clear'], r['clear']) == (0, 1) for r in rows),
            'regressions': sum((r['Phi_clear'], r['clear']) == (1, 0) for r in rows)}


def main(args):
    panel = registry()
    labels = native_labels(args.native, panel)
    models = {}
    for fit in args.fits:
        proof, plan = (read(fit / f'{name}.json') for name in ('verification', 'plan'))
        assert proof['training_only'] and proof['frozen_Phi'] and plan['registered_final_panels'] == panel
        roots = set(plan['fitted_roots'])
        assert roots.isdisjoint(plan['protected_never_gradient'])
        queries = read_table(fit / 'clock_calibration.npz', proof['clock_calibration_sha256'])
        assert set(queries['seed']) == roots
        arms = {}
        for name, arm in proof['models'].items():
            scores = fit / f'{name}_out_of_fold.npy'
            assert sha256(scores) == arm['out_of_fold_scores_sha256']
            assert sha256(fit / f'{name}.ts') == arm['checkpoint_sha256']
            scores = np.load(scores, allow_pickle=False)
            deployment = arm['chosen_margin']['margin']
            variants = {}
            for target, margin in (('probe', PROBE_MARGIN), ('deployment', deployment)):
                rows = first_choices(scores, queries, margin, labels)
                before, after = evaluate_first(scores, queries, margin), summarize(rows)
                if target == 'deployment':
                    assert before == arm['chosen_margin']
                assert after['interventions'] == before['interventions']
                variants[target] = {'margin': margin, 'before': before, 'after': after, 'rows': rows}
            verified = variants['deployment']['after']
            arms[name] = {'checkpoint_sha256': arm['checkpoint_sha256'], 'evaluation': variants,
                          'qualified_for_fresh_screen': verified['rescues'] > 0 and verified['regressions'] == 0
                          and verified['unmeasured'] <= 1}
        models[str(fit)] = arms
    assert registry() == panel
    args.out.mkdir(exist_ok=False)
    shutil.copy2(__file__, args.out / Path(__file__).name)
    report = {'training_only': True, 'gradient_updates': 0, 'fresh_panel_used': False, 'registered_final_panels': panel,
              'fit_proofs': {str(f): sha256(f / 'verification.json') for f in args.fits},
              'native_proofs': {str(f): sha256(f / 'verification.json') for f in args.native}, 'fits': models}
    save_json(args.out / 'verification.json', report)
    for fit, arms in models.items():
        print(fit, {n: r['evaluation']['deployment']['after'] for n, r in arms.items()}, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fits', type=Path, nargs=2, required=True)
    parser.add_argument('--native', type=Path, nargs='+', required=True)
    parser.add_argument('--out', type=Path, required=True)
    main(parser.parse_args())
