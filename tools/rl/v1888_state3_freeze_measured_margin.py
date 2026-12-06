"""Freeze a measured first-action threshold without updating model weights."""

import argparse
from pathlib import Path
import shutil
import sys

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tools.rl.v904_logic_learning import save_json
from tools.rl.v1541_west8_trigger_endings import identity
from tools.rl.v1636_early_terminal_credit_fit import read
from tools.rl.v1724_stage5_handoff_screen import registry
from tools.rl.v1755_state3_context_fit import model_inputs, read_table
from touhou_rl.training_arena.logic import sha256
from touhou_rl.training_arena.stability import FOLLOWUP_SCREEN_SEEDS


def main(args):
    identity()
    torch.set_num_threads(1)
    panel = registry()
    parent = read(args.fit / 'plan.json')
    training = read(args.fit / 'verification.json')
    calibration = read(args.calibration / 'verification.json')
    assert parent['training_only'] and training['training_only'] and calibration['training_only']
    assert training['frozen_Phi'] and parent['registered_final_panels'] == panel
    source_proof_sha = sha256(args.fit / 'verification.json')
    assert calibration['source_proof_sha256'] == source_proof_sha
    arm = 'resource_guard'
    reports = calibration['models'][arm]['margins']
    eligible = [r for r in reports if r['rescues'] and not r['regressions'] and not r['unknown']]
    selected = max(eligible, key=lambda r: (r['rescues'], r['margin']))
    source = args.fit / f'{arm}.ts'
    assert sha256(source) == training['models'][arm]['checkpoint_sha256']
    original = torch.jit.load(str(source)).eval()
    assert original.guard and original.state3_history_steps == 8
    assert original.margin == training['models'][arm]['chosen_margin']['margin']
    model = torch.jit.load(str(source)).eval()
    model.margin = float(selected['margin'])
    args.out.mkdir(exist_ok=False)
    shutil.copy2(__file__, args.out / Path(__file__).name)
    checkpoint = args.out / f'{arm}.ts'
    model.save(str(checkpoint))
    frozen = torch.jit.load(str(checkpoint)).eval()
    assert frozen.margin == selected['margin'] and frozen.guard
    assert original.state_dict().keys() == frozen.state_dict().keys()
    assert all(torch.equal(tensor, frozen.state_dict()[key]) for key, tensor in original.state_dict().items())
    inputs = read_table(args.fit / 'clock_calibration.npz', training['clock_calibration_sha256'])
    protected = set(parent['protected_never_gradient']) | FOLLOWUP_SCREEN_SEEDS
    chosen = {}
    with torch.inference_mode():
        for j, value in enumerate(inputs['seed']):
            seed = int(value)
            assert seed not in protected
            if seed in chosen:
                continue
            x, prior, age, elapsed, previous = model_inputs(inputs, j)
            scores, _ = frozen.state3_context_logits(x, prior, int(age), int(elapsed), previous)
            option = int(scores.argmax())
            if option:
                chosen[seed] = (int(inputs['index'][j]), option, int(inputs['outcomes'][j, option]))
    expected = {r['seed']: (r['index'], r['option'], r['label']) for r in selected['choices']}
    assert chosen == expected
    assert registry() == panel
    save_json(args.out / 'plan.json', {**parent, 'selected_frozen_margin': selected['margin'],
              'original_fit_proof_sha256': source_proof_sha,
              'calibration_proof_sha256': sha256(args.calibration / 'verification.json'),
              'frozen_source_model_sha256': sha256(source),
              'source_sha256': {**parent['source_sha256'], Path(__file__).relative_to(ROOT).as_posix(): sha256(__file__)}})
    save_json(args.out / 'verification.json', {'training_only': True, 'frozen_Phi': True,
              'actual_gradient_updates': 0, 'original_gradient_updates': training['actual_gradient_updates'],
              'complete_weight_identity': True, 'calibrated_in_sample_choices': selected,
              'models': {arm: {'checkpoint_sha256': sha256(checkpoint)}}})
    print('measured first-action threshold', selected['margin'], selected['rescues'], selected['regressions'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('fit', 'calibration', 'out'):
        parser.add_argument('--' + name, type=Path, required=True)
    main(parser.parse_args())
