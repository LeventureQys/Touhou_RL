"""Compare second-move rankings in the order the live controller can use them."""

import argparse
from pathlib import Path
import shutil
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tools.rl.v904_logic_learning import save_json
from tools.rl.v1541_west8_trigger_endings import identity
from tools.rl.v1636_early_terminal_credit_fit import read
from tools.rl.v1724_stage5_handoff_screen import registry
from tools.rl.v1743_stage5_state3_fit import evaluate
from tools.rl.v1790_state3_followup_fit import model_inputs
from tools.rl.v1804_state3_followup_comparison import load_rows
from tools.rl.v1807_state3_on_policy_followup import second_clock
from touhou_rl.training_arena.logic import sha256
from touhou_rl.training_arena.stability import WIDE_FOLLOWUP_TRAINING


def audited_rows(args, data, panel, history):
    source, _ = load_rows([args.first], 'first_move')
    assert set(source) == set(WIDE_FOLLOWUP_TRAINING)
    first_proof = sha256(args.first / 'verification.json')
    paired = {}
    for is_later, path in ((False, args.early), (True, args.late)):
        plan, report = (read(path / f'{name}.json') for name in ('plan', 'verification'))
        assert plan['training_only'] and report['training_only'] and plan['registered_final_panels'] == panel
        assert plan['first_proof_sha256'] == first_proof
        assert plan['later_opportunity_after_declining_the_first'] == is_later
        by_seed = {row['seed']: row for row in report['rows']}
        assert len(by_seed) == len(report['rows']) == report['actual_second_origins']
        paired[is_later] = by_seed
    assert paired[True].keys() <= paired[False].keys()
    assert paired[True]
    groups = []
    for seed, later in sorted(paired[True].items()):
        earlier = paired[False][seed]
        first_index, first_age = earlier['first_index'], earlier['first_age']
        first_only_clear = source[seed]['normal_cleared']
        assert (first_index, first_age) == (later['first_index'], later['first_age'])
        assert earlier['first_path_clear'] == later['first_path_clear'] == first_only_clear
        with np.load(Path(source[seed]['source']) / 'trajectory.npz', allow_pickle=False) as trace:
            features, stage = trace['features'], trace['stage']
            entry = int(np.flatnonzero(stage == 5)[0])
            scope = (stage == 5) & (features[:, 11] > .5) & (features[:, 8] < .5) & (features[:, 3] == 0)
            starts = np.flatnonzero(trace['option_decision'] & (trace['option'] > 0))
            assert starts.tolist() == [first_index] and int(trace['option'][first_index]) == 17
            indices = []
            for is_later, row in ((False, earlier), (True, later)):
                index, age = row['second_index'], row['second_age']
                assert second_clock(scope, first_index, first_age, is_later) == (age, index)
                assert age == (115 if is_later else 105)
                matching = np.flatnonzero((data['seed'] == seed) & (data['index'] == index) &
                                          (data['age_decisions'] == age) & (data['elapsed'] == index - entry))
                precise = [int(j) for j in matching if np.array_equal(data['features'][j], features[index]) and
                           np.array_equal(data['previous'][j], features[max(entry, index - history)])]
                assert len(precise) == 1 and data['outcomes'][precise[0], 0] == first_only_clear
                indices.append(precise[0])
        groups.append((seed, first_only_clear, *indices))
    return groups


def evaluate_chronology(scores, data, groups, margin):
    ranked = scores.copy()
    ranked[:, 1:] -= margin
    choices = ranked.argmax(axis=1)
    chosen = []
    for seed, clear, early, late in groups:
        j = early if choices[early] else late
        choice = int(choices[j])
        outcome = int(data['outcomes'][j, choice])
        chosen.append({'seed': seed, 'first_only_clear': clear, 'option': choice, 'end': outcome,
                       'clock': int(data['age_decisions'][j]) if choice else None})
    result = {'margin': margin, 'interventions': sum(bool(row['option']) for row in chosen),
              'early': sum(row['clock'] == 105 for row in chosen), 'late': sum(row['clock'] == 115 for row in chosen),
              'unmeasured': sum(row['end'] < 0 for row in chosen),
              'rescues': sum(row['end'] == 1 and not row['first_only_clear'] for row in chosen),
              'regressions': sum(row['end'] == 0 and row['first_only_clear'] for row in chosen)}
    return result, chosen


def main(args):
    identity()
    torch.set_num_threads(2)
    panel = registry()
    results = {}
    table = args.fit[0] / 'training_targets.npz'
    table_sha = sha256(table)
    with np.load(table, allow_pickle=False) as f:
        data = dict(f)
    groups = None
    history_steps = read(args.fit[0] / 'plan.json')['state3_history_steps']
    for fit in args.fit:
        plan, report = (read(fit / f'{name}.json') for name in ('plan', 'verification'))
        assert plan['training_only'] and report['training_only'] and report['registered_final_panels'] == panel
        assert sha256(fit / table.name) == report['training_targets_sha256'] == table_sha
        assert plan['state3_history_steps'] == history_steps
        for source in (args.early, args.late):
            assert plan['paired_proofs'][str(source)] == sha256(source / 'verification.json')
        if groups is None:
            groups = audited_rows(args, data, panel, history_steps)
        scoring = report['models']['followup']
        score_file, artifact = fit / 'followup_out_of_fold.npy', fit / 'followup.ts'
        assert sha256(score_file) == scoring['out_of_fold_scores_sha256']
        assert sha256(artifact) == scoring['checkpoint_sha256']
        held = np.load(score_file, allow_pickle=False)
        assert evaluate(held, data['outcomes'], scoring['changed_path_calibration']['margin']) == scoring['changed_path_calibration']
        actor = torch.jit.load(str(artifact), map_location='cpu').eval()
        with torch.inference_mode():
            fitted = actor.followup.ranking(*model_inputs(data, np.ones(len(held), dtype=bool))).numpy()
        assert evaluate(fitted, data['outcomes'], scoring['exact_fitted_path_choices']['margin']) == scoring['exact_fitted_path_choices']
        margins = sorted(set(plan['calibration_margins']) | {.995, .999, .9999, .99999, .999999})
        held_table = [evaluate_chronology(held, data, groups, margin)[0] for margin in margins]
        best = max(held_table, key=lambda row: (row['rescues']-2*row['regressions']-.6*row['unmeasured'],
                                               row['rescues'], row['margin']))
        held_best, held_rows = evaluate_chronology(held, data, groups, best['margin'])
        fitted_best, fitted_rows = evaluate_chronology(fitted, data, groups, best['margin'])
        results[str(fit)] = {'checkpoint_sha256': scoring['checkpoint_sha256'], 'whole_seed_holdout': held_table,
                             'chosen_whole_seed_holdout': held_best, 'same_margin_fitted': fitted_best,
                             'held_rows': held_rows, 'fitted_rows': fitted_rows}
        print(fit, held_best, fitted_best, flush=True)
    assert registry() == panel
    args.out.mkdir(exist_ok=False)
    shutil.copy2(__file__, args.out / Path(__file__).name)
    save_json(args.out / 'verification.json', {'training_only': True, 'actual_gradient_updates': 0,
              'actual_paired_chronologies': len(groups), 'training_targets_sha256': table_sha,
              'matched_path_proofs': {str(p): sha256(p / 'verification.json') for p in (args.first, args.early, args.late)},
              'registered_final_panels': panel, 'results': results})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('first', 'early', 'late', 'out'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--fit', type=Path, nargs='+', required=True)
    main(parser.parse_args())
