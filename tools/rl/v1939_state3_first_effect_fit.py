"""Fit every first-intervention movement to matched native campaign outcomes."""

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
from tools.rl.v1743_stage5_state3_fit import evaluate_first
from tools.rl.v1755_state3_context_fit import STEPS, model_inputs
from tools.rl.v1761_state3_relative_resources_fit import read_table
from tools.rl.v1786_state3_two_clock_controller import TwoClockProbe
from tools.rl.v1790_state3_followup_fit import CONSERVATIVE_MARGINS, train_effects
from touhou_rl.training_arena.logic import sha256
from touhou_rl.training_arena.stability import FOLLOWUP_SCREEN_SEEDS


class FirstEffectPolicy(TwoClockProbe):
    def __init__(self, effects, ages, history_steps):
        super().__init__()
        self.stage5_state3_ages = ages
        self.state3_max_commits = 1
        self.state3_history_steps = history_steps
        self.effects = effects

    @torch.jit.export
    def state3_context_logits(self, x, prior, age: int, elapsed: int, previous):
        return self.effects.state3_context_logits(x, prior, age, elapsed, previous)


def main(args):
    identity()
    torch.set_num_threads(2)
    panel = registry()
    plan, proof = (read(args.base / f'{name}.json') for name in ('plan', 'verification'))
    assert plan['training_only'] and proof['training_only'] and proof['frozen_Phi']
    assert plan['registered_final_panels'] == panel
    data = read_table(args.base / 'training_targets.npz', proof['training_targets_sha256'])
    queries = read_table(args.base / 'clock_calibration.npz', proof['clock_calibration_sha256'])
    folds = plan['whole_seed_folds']
    roots = [seed for fold in folds for seed in fold]
    assert len(roots) == len(set(roots)) and sorted(roots) == plan['fitted_roots']
    assert set(roots) == set(data['seed']) == set(queries['seed'])
    assert set(roots).isdisjoint(set(plan['protected_never_gradient']) | FOLLOWUP_SCREEN_SEEDS)
    held_scores = np.empty_like(queries['outcomes'], dtype=np.float32)
    for fold in folds:
        model = train_effects(data, ~np.isin(data['seed'], fold), balanced=args.balance)
        held = np.isin(queries['seed'], fold)
        with torch.inference_mode():
            held_scores[held] = model.ranking(*model_inputs(queries, held)).numpy()
    margins = [evaluate_first(held_scores, queries, margin) for margin in CONSERVATIVE_MARGINS]
    selected = max(margins, key=lambda r: (r['rescues'] - 2*r['regressions'] - .6*r['unmeasured'], r['rescues'], r['margin']))
    model = train_effects(data, np.ones(len(data['seed']), dtype=bool), balanced=args.balance)
    model.margin = selected['margin']
    actor = FirstEffectPolicy(model, plan['state3_ages'], plan['history_steps']).eval()
    args.out.mkdir(exist_ok=False)
    sources = (Path(__file__), ROOT / 'tools/rl/v1790_state3_followup_fit.py', ROOT / 'tools/rl/v1755_state3_context_fit.py')
    for path in sources:
        shutil.copy2(path, args.out / path.name)
    output = args.out / 'first_effect.ts'
    torch.jit.script(actor).save(str(output))
    restored = torch.jit.load(str(output), map_location='cpu').eval()
    assert restored.state3_max_commits == 1 and restored.state3_history_steps == plan['history_steps']
    actual = np.empty_like(held_scores)
    with torch.inference_mode():
        for i in range(len(actual)):
            x, prior, age, elapsed, previous = model_inputs(queries, i)
            call = (x, prior, int(age), int(elapsed), previous)
            restored_scores = restored.state3_context_logits(*call)[0]
            assert torch.equal(restored_scores, actor.state3_context_logits(*call)[0])
            actual[i] = restored_scores.numpy()
    fitted = evaluate_first(actual, queries, 0.)
    fitted['margin'] = selected['margin']
    score_path = args.out / 'first_effect_out_of_fold.npy'
    np.save(score_path, held_scores)
    assert registry() == panel
    save_json(args.out / 'plan.json', {**plan, 'base_first_proof_sha256': sha256(args.base / 'verification.json'),
              'paired_effect_class_balance': args.balance, 'first_clock_calibration_margins': CONSERVATIVE_MARGINS,
              'source_sha256': {**plan['source_sha256'], **{p.relative_to(ROOT).as_posix(): sha256(p) for p in sources}}})
    save_json(args.out / 'verification.json', {'training_only': True, 'frozen_Phi': True,
              'actual_gradient_updates': STEPS * (len(folds) + 1), 'actual_origins': len(data['seed']),
              'actual_ending_labels': int((data['outcomes'] >= 0).sum()), 'actual_seed_roots': len(roots),
              'registered_final_panels': panel, 'training_targets_sha256': proof['training_targets_sha256'],
              'clock_calibration_sha256': proof['clock_calibration_sha256'],
              'models': {'first_effect': {'checkpoint_sha256': sha256(output), 'out_of_fold_scores_sha256': sha256(score_path),
                                         'chosen_margin': selected, 'exact_fitted_path_choices': fitted, 'all_margins': margins}}})
    print('first intervention chronological calibration', selected, fitted, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--balance', action='store_true')
    main(parser.parse_args())
