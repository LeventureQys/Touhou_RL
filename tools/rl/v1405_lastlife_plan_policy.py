"""Sparse last-life control with the actual held32/Phi96 training semantics."""
import argparse
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.rl.v904_logic_learning import save_json
from touhou_rl.training_arena.logic import sha256


class LastLifePlans(nn.Module):
    input_features: int
    option_count: int
    commitment_steps: int
    baseline_steps: int
    uses_custom_lasers: bool
    motion_delay_frames: int
    enabled: bool
    risk_threshold: float
    margin: float

    def __init__(self, predictor, enabled=True, risk_threshold=.5, margin=.1):
        super().__init__()
        self.predictor = torch.jit.load(str(predictor), map_location='cpu').eval()
        self.reference = self.predictor.reference
        self.input_features = 576
        self.option_count = 37
        self.commitment_steps = 16
        self.baseline_steps = 1
        self.uses_custom_lasers = True
        self.motion_delay_frames = 1
        self.enabled = enabled
        self.risk_threshold = risk_threshold
        self.margin = margin
        for p in self.parameters():
            p.requires_grad_(False)

    @torch.jit.export
    def option_logits(self, features, prior):
        fallback = torch.zeros_like(prior[..., :37]) - 100.
        fallback[..., 0] = 0.
        value = torch.zeros_like(prior[..., 0])
        active = (features[..., 167] > .5) & (features[..., 2] <= 0) & (features[..., 3] == 0) & ((features[..., 8] > .5) | (features[..., 11] > .5))
        if not self.enabled or not bool(active.any()):
            return fallback, value
        heads, _ = self.predictor.predict_heads(features, prior)
        p8, p32, p96 = heads[..., 0].sigmoid(), heads[..., 1].sigmoid(), heads[..., 2].sigmoid()
        scores = p96 + .01 * p32 + .001 * p8 + .0001 * heads[..., 3].sigmoid() - .0001 * torch.nn.functional.softplus(heads[..., 4])
        gain = p96.amax(-1) - p96[..., 0]
        intervene = active & (p96[..., 0] < self.risk_threshold) & (gain > self.margin)
        return torch.where(intervene.unsqueeze(-1), scores, fallback), p96[..., 0]

    def forward(self, features):
        prior, _ = self.reference(features[..., :522])
        return self.option_logits(features, prior)


def main(args):
    args.out.mkdir(exist_ok=False)
    shutil.copy2(__file__, args.out / Path(__file__).name)
    torch.set_num_threads(1)
    source = Path('.tmp_v1347_temporal_option_training_20261201/policy.ts')
    original = torch.jit.load(str(source)).eval()
    model = LastLifePlans(source).eval()
    assert all(torch.equal(v, model.predictor.state_dict()[key]) for key, v in original.state_dict().items())
    disabled = LastLifePlans(source, enabled=False).eval()
    torch.jit.script(disabled).save(str(args.out / 'disabled.ts'))
    scripted = torch.jit.script(model)
    data = Path('.tmp_v1342_counterfactual_dataset_20261201')
    meta = json.loads((data / 'manifest.json').read_text())
    assert meta['counterfactual_forced_frames'] == 32
    assert sha256(data / 'counterfactuals.npz') == meta['counterfactuals_sha256']
    with np.load(data / 'counterfactuals.npz', allow_pickle=False) as d:
        x, prior = d['features'].copy(), d['frozen_reference_logits'].copy()
    with torch.inference_mode():
        for begin in range(0, len(x), 128):
            xx, pp = torch.from_numpy(x[begin:begin + 128]), torch.from_numpy(prior[begin:begin + 128])
            assert torch.equal(model.option_logits(xx, pp)[0], scripted.option_logits(xx, pp)[0])
    scripted.save(str(args.out / 'policy.ts'))
    save_json(args.out / 'verification.json', {'checkpoint_sha256': sha256(args.out / 'policy.ts'),
        'disabled_checkpoint_sha256': sha256(args.out / 'disabled.ts'), 'source_predictor_sha256': sha256(source),
        'actual_gradient_updates': 0, 'predictor_all_tensors_unchanged': True,
        'actual_inputs_python_jit_equal': len(x), 'baseline_frames': 2, 'constant_option_frames': 32,
        'scope': 'Phi normally; only6B last-life zeroBomb mobile risk interventions; current-state frozen neural predictions, no native future inference',
        'label_alignment': 'old actual37 outcomes hold32 thenPhi until96; fixed plans now really execute32 as16 unchanged2f native steps',
        'goal_complete': False})
    print('frozen lastlife held32 prototype', sha256(args.out / 'policy.ts'), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    main(p.parse_args())
