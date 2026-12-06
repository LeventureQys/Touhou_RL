"""Freeze the audited chronological threshold while retaining the fitted weights."""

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
from tools.rl.v1790_state3_followup_fit import model_inputs
from tools.rl.v1926_state3_chronological_followup_calibration import audited_rows, evaluate_chronology
from touhou_rl.training_arena.logic import sha256


def check_actor(actor, source, data, groups, expected):
    weights = actor.state_dict()
    assert weights.keys() == source.keys()
    assert all(torch.equal(weights[k], source[k]) for k in weights)
    assert actor.uses_state3_followup and actor.stage5_state3_ages == [85, 105, 115]
    scores = np.empty(data['outcomes'].shape, dtype=np.float32)
    with torch.inference_mode():
        for j in range(len(scores)):
            x, prior, age, elapsed, previous = model_inputs(data, j)
            call = (x, prior, int(age), int(elapsed), previous)
            assert int(actor.state3_context_logits(*call)[0].argmax()) == 17
            scores[j] = actor.state3_followup_logits(*call)[0].numpy()
    result, rows = evaluate_chronology(scores, data, groups, 0.)
    assert rows == expected
    result['margin'] = actor.followup.margin
    return result


def main(args):
    identity()
    torch.set_num_threads(2)
    panel = registry()
    plan, fit = (read(args.fit / f'{name}.json') for name in ('plan', 'verification'))
    audit = read(args.calibration / 'verification.json')
    assert plan['training_only'] and fit['training_only'] and audit['training_only']
    assert plan['registered_final_panels'] == audit['registered_final_panels'] == panel
    assert fit['frozen_Phi'] and fit['actual_gradient_updates'] > 0
    assert audit['matched_path_proofs'] == {str(p): sha256(p / 'verification.json') for p in (args.first, args.early, args.late)}
    artifact, table = args.fit / 'followup.ts', args.fit / 'training_targets.npz'
    measured = audit['results'][str(args.fit)]
    assert sha256(artifact) == fit['models']['followup']['checkpoint_sha256'] == measured['checkpoint_sha256']
    assert sha256(table) == fit['training_targets_sha256'] == audit['training_targets_sha256']
    held, trained = (measured[name] for name in ('chosen_whole_seed_holdout', 'same_margin_fitted'))
    for record in (held, trained):
        assert record['rescues'] >= 2 and record['regressions'] == record['unmeasured'] == 0
    margin = held['margin']
    assert margin == trained['margin'] and 0. < margin < 1.
    with np.load(table, allow_pickle=False) as npz:
        data = dict(npz)
    groups = audited_rows(args, data, panel, plan['state3_history_steps'])
    assert len(groups) == audit['actual_paired_chronologies']
    actor = torch.jit.load(str(artifact), map_location='cpu').eval()
    original = {name: tensor.detach().clone() for name, tensor in actor.state_dict().items()}
    assert actor.state3_history_steps == plan['state3_history_steps']
    previous = actor.followup.margin
    assert previous == fit['models']['followup']['changed_path_calibration']['margin']
    actor.followup.margin = margin
    check_actor(actor, original, data, groups, measured['fitted_rows'])
    args.out.mkdir(exist_ok=False)
    shutil.copy2(__file__, args.out / Path(__file__).name)
    output = args.out / 'followup.ts'
    actor.save(str(output))
    restored = torch.jit.load(str(output), map_location='cpu').eval()
    assert restored.followup.margin == margin and restored.state3_history_steps == actor.state3_history_steps
    deployed = check_actor(restored, original, data, groups, measured['fitted_rows'])
    assert registry() == panel
    save_json(args.out / 'plan.json', {**plan, 'parent_fit_proof_sha256': sha256(args.fit / 'verification.json'),
              'chronological_proof_sha256': sha256(args.calibration / 'verification.json'),
              'source_sha256': {**plan['source_sha256'], Path(__file__).relative_to(ROOT).as_posix(): sha256(__file__)}})
    save_json(args.out / 'verification.json', {'training_only': True, 'frozen_Phi': True, 'actual_gradient_updates': 0,
              'source_gradient_updates': fit['actual_gradient_updates'], 'all_weights_exactly_equal': True,
              'previous_margin': previous, 'frozen_margin': margin, 'verified_single_state_choices': len(data['seed']),
              'registered_final_panels': panel, 'held_chronology': held, 'measured_fitted_chronology': deployed,
              'models': {'followup': {'checkpoint_sha256': sha256(output)}}})
    print('frozen chronological threshold', margin, held, deployed, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('fit', 'calibration', 'first', 'early', 'late', 'out'):
        parser.add_argument('--' + name, type=Path, required=True)
    main(parser.parse_args())
