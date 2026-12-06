"""Train the early follow-up against executing a measured frozen later policy."""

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
from tools.rl.v1755_state3_context_fit import HISTORY, STEPS, model_inputs
from tools.rl.v1786_state3_two_clock_controller import TwoClockProbe
from tools.rl.v1790_state3_followup_fit import CONSERVATIVE_MARGINS, collect, train_shared_movement
from tools.rl.v1846_state3_late_only_policy import checked_selection
from touhou_rl.training_arena.logic import sha256
from touhou_rl.training_arena.stability import FOLLOWUP_SCREEN_SEEDS


class WaitValuePolicy(TwoClockProbe):
    def __init__(self, early, late):
        super().__init__()
        self.stage5_state3_ages = [85, 105, 115]
        self.state3_history_steps = HISTORY
        self.uses_state3_followup = True
        self.early = early
        self.late = late

    @torch.jit.export
    def state3_context_logits(self, x, prior, age: int, elapsed: int, previous):
        if age == 105:
            return self.option_logits(x, prior)
        return self.late.state3_context_logits(x, prior, age, elapsed, previous)

    @torch.jit.export
    def state3_followup_logits(self, x, prior, age: int, elapsed: int, previous):
        if age == 105:
            return self.early.state3_context_logits(x, prior, age, elapsed, previous)
        return self.late.state3_followup_logits(x, prior, age, elapsed, previous)


def late_values(early_path, late_path, panel, reference, protected):
    original, delayed = (read(p / 'plan.json') for p in (early_path, late_path))
    assert original['training_only'] and delayed['training_only']
    assert original['registered_final_panels'] == delayed['registered_final_panels'] == panel
    assert original['first_proof_sha256'] == delayed['first_proof_sha256']
    assert not original.get('later_opportunity_after_declining_the_first', False)
    assert delayed['later_opportunity_after_declining_the_first']
    early, late = (read(p / 'verification.json') for p in (early_path, late_path))
    assert early['training_only'] and late['training_only']
    timing = {r['seed']: r for r in early['rows'] if r['second_age'] == 105}
    paired = {}
    for row in late['rows']:
        seed = row['seed']
        assert seed not in protected and row['second_age'] == 115
        if seed not in timing:
            continue
        before = timing[seed]
        assert all(row[k] == before[k] for k in ('first_age', 'first_index', 'first_path_clear'))
        assert row['second_index'] > before['second_index']
        first_paths = [read(Path(next(arm for arm in r['arms'] if arm['arm'] == 'Phi')['source']) / 'episode.json')
                       for r in (before, row)]
        assert first_paths[0]['source'] == first_paths[1]['source']
        assert first_paths[0]['source_trajectory_sha256'] == first_paths[1]['source_trajectory_sha256']
        option, clear = checked_selection(row, reference)
        if clear is not None:
            paired[seed, before['second_index']] = (clear, row['first_path_clear'], option)
    return paired


def main(args):
    identity()
    torch.set_num_threads(2)
    panel = registry()
    parent = read(args.parent / 'plan.json')
    assert parent['training_only'] and parent['registered_final_panels'] == panel
    assert len(args.early) == len(args.late)
    late_plan = read(args.late_control / 'plan.json')
    proof = read(args.late_control / 'verification.json')
    assert late_plan['training_only'] and proof['training_only'] and proof['frozen_Phi']
    assert proof['source_gradient_updates'] > 0 and proof['measured_rescues'] and not proof['measured_regressions']
    late_file = args.late_control / 'followup.ts'
    assert sha256(late_file) == proof['models']['followup']['checkpoint_sha256']
    late_model = torch.jit.load(str(late_file)).eval()
    assert late_model.stage5_state3_ages == [85, 115] and late_model.state3_history_steps == HISTORY
    protected = set(parent['protected_never_gradient']) | FOLLOWUP_SCREEN_SEEDS
    waits = {}
    with torch.inference_mode():
        for earlier, later in zip(args.early, args.late):
            targets = late_values(earlier, later, panel, late_model, protected)
            assert waits.keys().isdisjoint(targets)
            waits.update(targets)
    data = collect(args.early, parent, panel)
    mask = np.array([(seed, index) in waits and age == 105
                     for seed, index, age in zip(data['seed'], data['index'], data['age_decisions'])])
    data = {field: values[mask] for field, values in data.items()}
    targets = [waits[int(seed), int(index)] for seed, index in zip(data['seed'], data['index'])]
    actual_wait, first_only, late_options = map(np.asarray, zip(*targets))
    assert len(targets) >= 12 and len(targets) == len(set(data['seed'])) and np.array_equal(data['outcomes'][:, 0], first_only)
    roots = sorted(set(data['seed'].tolist()))
    assert set(roots).issubset(parent['fitted_roots'])
    data['outcomes'][:, 0] = actual_wait
    predictions = np.empty_like(data['outcomes'], dtype=np.float32)
    folds = [roots[i::3] for i in range(3)]
    for fold in folds:
        held = np.isin(data['seed'], fold)
        model = train_shared_movement(data, ~held)
        with torch.inference_mode():
            predictions[held] = model.ranking(*model_inputs(data, held)).numpy()
    measures = [evaluate(predictions, data['outcomes'], threshold) for threshold in CONSERVATIVE_MARGINS]
    best = max(measures, key=lambda r: (r['rescues'] - 2*r['regressions'] - .6*r['unmeasured'], r['rescues'], r['margin']))
    early_model = train_shared_movement(data, np.ones(len(roots), dtype=bool))
    early_model.margin = best['margin']
    combined = WaitValuePolicy(early_model, late_model).eval()
    args.out.mkdir(exist_ok=False)
    sources = [Path(__file__), ROOT / 'tools/rl/v1790_state3_followup_fit.py', ROOT / 'tools/rl/v1846_state3_late_only_policy.py']
    for path in sources:
        shutil.copy2(path, args.out / path.name)
    output = args.out / 'followup.ts'
    torch.jit.script(combined).save(str(output))
    restored = torch.jit.load(str(output)).eval()
    with torch.inference_mode():
        for j in range(len(roots)):
            x, prior, _, elapsed, history = model_inputs(data, j)
            assert torch.equal(restored.state3_context_logits(x, prior, 105, int(elapsed), history)[0],
                               combined.option_logits(x, prior)[0])
            for age, policy in ((105, combined), (115, late_model)):
                call = (x, prior, age, int(elapsed), history)
                assert torch.equal(restored.state3_followup_logits(*call)[0], policy.state3_followup_logits(*call)[0])
    table = args.out / 'training_targets.npz'
    np.savez_compressed(table, **data, first_only_clear=first_only, late_option=late_options, out_of_fold_scores=predictions)
    assert registry() == panel
    all_fitted_roots = sorted(set(roots) | set(late_plan['fitted_roots']))
    save_json(args.out / 'plan.json', {**parent, 'fitted_roots': all_fitted_roots, 'early_fit_roots': roots, 'whole_seed_folds': folds,
              'frozen_late_checkpoint_sha256': sha256(late_file), 'late_fit_roots': late_plan['fitted_roots'],
              'paired_proofs': {str(p): sha256(p / 'verification.json') for p in [*args.early, *args.late]},
              'source_sha256': {p.relative_to(ROOT).as_posix(): sha256(p) for p in sources}})
    save_json(args.out / 'verification.json', {'training_only': True, 'frozen_Phi': True,
              'actual_gradient_updates': STEPS * (1 + len(folds)), 'actual_early_and_late_pairs': len(roots),
              'actual_measured_wait_rescues': int((actual_wait & ~first_only).sum()),
              'actual_measured_wait_regressions': int((~actual_wait & first_only).sum()),
              'training_targets_sha256': sha256(table), 'all_margins': measures,
              'models': {'followup': {'checkpoint_sha256': sha256(output), 'early_gate_out_of_fold': best}}})
    print('trained early gate against frozen later outcomes', best, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('parent', 'late-control', 'out'):
        parser.add_argument('--' + name, type=Path, required=True)
    for name in ('early', 'late'):
        parser.add_argument('--' + name, type=Path, nargs='+', required=True)
    main(parser.parse_args())
