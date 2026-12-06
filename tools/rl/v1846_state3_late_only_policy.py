"""Freeze a follow-up controller that defers the first eligible follow-up clock."""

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
from tools.rl.v1842_state3_followup_timing_audit import record
from touhou_rl.training_arena.logic import sha256
from touhou_rl.training_arena.stability import FOLLOWUP_SCREEN_SEEDS


def checked_selection(row, model):
    source, moves = record(row)
    i = row['second_index']
    with np.load(source / 'trajectory.npz', allow_pickle=False) as q:
        start = int(np.flatnonzero(q['stage'] == 5)[0])
        features = q['features']
        x = torch.from_numpy(features[i])
        past = torch.from_numpy(features[max(start, i - model.state3_history_steps)])
        reference = model.reference(x[:522])[0]
        action = int(q['action'][i])
        assert int(reference.argmax()) == action
        scores, _ = model.state3_followup_logits(x, reference, 115, i - start, past)
    option = int(scores.argmax())
    clear = moves.get(((option - 1) // 2) * 4 + action % 4) if option else row['first_path_clear']
    return option, clear


def main(args):
    identity()
    torch.set_num_threads(1)
    panel = registry()
    plan = read(args.fit / 'plan.json')
    fitted = read(args.fit / 'verification.json')
    timing_plan = read(args.late / 'plan.json')
    timing = read(args.late / 'verification.json')
    assert all(item['training_only'] for item in (plan, fitted, timing_plan, timing))
    assert fitted['frozen_Phi'] and fitted['actual_gradient_updates'] > 0
    assert plan['registered_final_panels'] == timing_plan['registered_final_panels'] == panel
    assert timing_plan['later_opportunity_after_declining_the_first']
    fit_proof_sha = sha256(args.fit / 'verification.json')
    recorded_models = timing_plan['candidate_proofs']
    assert recorded_models[str(args.fit)] == fit_proof_sha
    position = list(recorded_models).index(str(args.fit))
    artifact = args.fit / 'followup.ts'
    assert sha256(artifact) == fitted['models']['followup']['checkpoint_sha256']
    model = torch.jit.load(str(artifact), map_location='cpu').eval()
    assert model.stage5_state3_ages == [85, 105, 115] and model.uses_state3_followup
    assert model.state3_history_steps > 0 and model.state3_max_commits == 2
    protected = set(plan['protected_never_gradient']) | FOLLOWUP_SCREEN_SEEDS
    rows = []
    with torch.inference_mode():
        for row in timing['rows']:
            assert row['second_age'] == 115 and row['seed'] not in protected
            option, clear = checked_selection(row, model)
            assert option == row['candidate_selections'][position]
            rows.append({'seed': row['seed'], 'first_only_clear': row['first_path_clear'],
                         'late_option': option, 'late_clear': clear})
    assert len(rows) == timing['actual_second_origins'] and all(row['late_clear'] is not None for row in rows)
    rescues = [row['seed'] for row in rows if not row['first_only_clear'] and row['late_clear']]
    regressions = [row['seed'] for row in rows if row['first_only_clear'] and not row['late_clear']]
    assert rescues and not regressions
    args.out.mkdir(exist_ok=False)
    shutil.copy2(__file__, args.out / Path(__file__).name)
    model.stage5_state3_ages = [85, 115]
    output = args.out / 'followup.ts'
    model.save(str(output))
    restored = torch.jit.load(str(output)).eval()
    assert restored.stage5_state3_ages == [85, 115]
    with torch.inference_mode():
        for r, old in zip(timing['rows'], rows):
            assert checked_selection(r, restored) == (old['late_option'], old['late_clear'])
    assert registry() == panel
    save_json(args.out / 'plan.json', {**plan, 'policy_role': 'allow the second intervention only at clock 115',
              'parent_fit_proof_sha256': fit_proof_sha, 'audited_later_choices_sha256': sha256(args.late / 'verification.json'),
              'source_sha256': {**plan['source_sha256'], Path(__file__).relative_to(ROOT).as_posix(): sha256(__file__)}})
    save_json(args.out / 'verification.json', {'training_only': True, 'frozen_Phi': True, 'actual_gradient_updates': 0,
              'source_gradient_updates': fitted['actual_gradient_updates'], 'audited_later_origins': len(rows),
              'measured_rescues': rescues, 'measured_regressions': regressions, 'rows': rows,
              'models': {'followup': {'checkpoint_sha256': sha256(output)}}})
    print('frozen late-only policy', rescues, regressions, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('fit', 'late', 'out'):
        parser.add_argument('--' + name, type=Path, required=True)
    main(parser.parse_args())
