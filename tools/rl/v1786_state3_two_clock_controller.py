"""Freeze fixed-movement controls for one- or two-commit training diagnostics."""

import argparse
from pathlib import Path
import shutil
import sys

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tools.rl.v904_logic_learning import save_json
from tools.rl.v1541_west8_trigger_endings import BINARY, REFERENCE, identity
from tools.rl.v1636_early_terminal_credit_fit import read
from tools.rl.v1724_stage5_handoff_screen import registry
from touhou_rl.training_arena.logic import sha256

PROBE_SEEDS = (39602, 39607, 39610, 39615)


class TwoClockProbe(nn.Module):
    def __init__(self):
        super().__init__()
        self.reference = torch.jit.load(str(REFERENCE), map_location='cpu').eval()
        self.input_features = 576
        self.option_count = 37
        self.commitment_steps = 4
        self.uses_custom_lasers = True
        self.motion_delay_frames = 1
        self.stage5_state3_ages = [85, 105]
        self.state3_max_commits = 2

    @torch.jit.export
    def state3_logits(self, x, prior, age: int):
        scores = prior.new_full((37,), -1.e4)
        scores[0] = 0.
        scores[17] = 1.
        return scores, scores[0]

    @torch.jit.export
    def option_logits(self, x, prior):
        defer = torch.zeros_like(prior[..., :1])
        return torch.cat((defer, torch.full_like(prior[..., 1:37], -1.e4)), dim=-1), defer.squeeze(-1)

    def forward(self, x):
        return self.option_logits(x, self.reference(x[..., :522])[0])


def main(args):
    identity()
    panel = registry()
    source = read(args.fit / 'plan.json')
    paired = read(args.paired / 'verification.json')
    assert source['training_only'] and paired['training_only'] and source['registered_final_panels'] == panel
    assert set(PROBE_SEEDS).isdisjoint(source['protected_never_gradient'])
    assert set(PROBE_SEEDS).issubset(source['fitted_roots'])
    assert paired['rescued_origins'] >= 1
    limit = 1 if args.first_only else 2
    name = 'first_move' if args.first_only else 'two_moves'
    args.out.mkdir(exist_ok=False)
    paths = [Path(__file__), ROOT / 'tools/rl/v1352_temporal_option_campaigns.py', ROOT / 'tools/rl/v1349_temporal_option_audit.py']
    for path in paths:
        shutil.copy2(path, args.out / path.name)
    save_json(args.out / 'plan.json', {**source, 'fitted_roots': [], 'diagnostic_training_seeds': PROBE_SEEDS,
              'source_fit_plan_sha256': sha256(args.fit / 'plan.json'), 'measured_second_paths_sha256': sha256(args.paired / 'verification.json'),
              'stage5_state3_ages': [85, 105], 'state3_max_commits': limit, 'fixed_movement_option': 17,
              'source_sha256': {path.relative_to(ROOT).as_posix(): sha256(path) for path in paths},
              'binary_sha256': sha256(BINARY), 'Phi_sha256': sha256(REFERENCE)})
    checkpoint = args.out / f'{name}.ts'
    probe = TwoClockProbe().eval()
    probe.state3_max_commits = limit
    torch.jit.script(probe).save(str(checkpoint))
    saved = torch.jit.load(str(checkpoint)).eval()
    assert saved.state3_max_commits == limit and saved.stage5_state3_ages == [85, 105]
    for age in saved.stage5_state3_ages:
        logits, _ = saved.state3_logits(torch.zeros(576), torch.zeros(72), age)
        assert int(logits.argmax()) == 17
    assert registry() == panel
    save_json(args.out / 'verification.json', {'training_only': True, 'frozen_Phi': True, 'actual_gradient_updates': 0,
              'models': {name: {'checkpoint_sha256': sha256(checkpoint)}}, 'registered_final_panels': panel})
    print('frozen movement diagnostic', name, sha256(checkpoint), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('fit', 'paired', 'out'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--first-only', action='store_true')
    main(parser.parse_args())
