"""Soft full-return actor with trainable intervention strength and exact Phi initialization."""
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
from tools.rl.v1347_temporal_option_training import canonical_prior
from tools.rl.v904_logic_learning import save_json
from touhou_rl.training_arena.logic import sha256

RISK = Path('.tmp_v1425_expanded_lastlife_training_20261201/policy.ts')


class ResourceContext(nn.Module):
    risk_size: int

    def __init__(self, risk_context, size):
        super().__init__()
        self.risk_context = risk_context
        self.risk_size = size

    def forward(self, values):
        return torch.cat((self.risk_context(values[..., :self.risk_size]).clamp(-8., 8.) / 4., values[..., self.risk_size:]), -1)


class SoftRiskActor(nn.Module):
    input_features: int
    option_count: int
    commitment_steps: int
    baseline_steps: int
    uses_custom_lasers: bool
    motion_delay_frames: int
    enabled: bool

    def __init__(self, risk=RISK, enabled=True):
        super().__init__()
        self.risk = torch.jit.load(str(risk), map_location='cpu').eval()
        for p in self.risk.parameters():
            p.requires_grad_(False)
        self.reference = self.risk.reference
        self.context = ResourceContext(self.risk.context, self.risk.context_indices.numel())
        self.register_buffer('context_indices', torch.cat((self.risk.context_indices, torch.tensor([2, 5]))))
        self.risk_gain = nn.Parameter(torch.tensor(2.))
        self.phi_adjustment = nn.Parameter(torch.tensor(0.))
        self.actor = nn.Sequential(nn.Linear(76, 64), nn.Tanh(), nn.Linear(64, 1))
        self.critic = nn.Sequential(nn.Linear(66, 64), nn.SiLU(), nn.Linear(64, 1))
        nn.init.zeros_(self.actor[-1].weight); nn.init.zeros_(self.actor[-1].bias)
        nn.init.zeros_(self.critic[-1].weight); nn.init.zeros_(self.critic[-1].bias)
        self.input_features, self.option_count = 576, 37
        self.commitment_steps, self.baseline_steps = 16, 1
        self.uses_custom_lasers, self.motion_delay_frames = True, 1
        self.enabled = enabled

    @torch.jit.export
    def encode(self, features, prior):
        context = self.context(features.index_select(-1, self.context_indices).clamp(-16., 16.))
        heads, _ = self.risk.predict_heads(features, prior)
        top = prior.argmax(-1)
        moves = torch.cat(((top // 4).unsqueeze(-1), self.risk.fixed_moves + torch.zeros_like(top).unsqueeze(-1)), -1)
        bombs = torch.cat(((top % 2).unsqueeze(-1), self.risk.fixed_bombs.long() + torch.zeros_like(top).unsqueeze(-1)), -1)
        physical = moves * 4 + (top // 2 % 2).unsqueeze(-1) * 2 + bombs
        is_base = torch.cat((torch.ones_like(top).unsqueeze(-1), torch.zeros_like(moves[..., 1:])), -1).to(features.dtype)
        preference = ((prior - prior.amax(-1, keepdim=True)).clamp(-32., 0.) / 16.).gather(-1, physical)
        local = torch.cat((heads.clamp(-8., 8.) / 8., self.risk.directions[moves], is_base.unsqueeze(-1), preference.unsqueeze(-1)), -1)
        utility = (heads[..., 2].sigmoid() + .01 * heads[..., 1].sigmoid() + .001 * heads[..., 0].sigmoid()
            + .0001 * heads[..., 3].sigmoid() - .0001 * torch.nn.functional.softplus(heads[..., 4])).clamp(0., 1.)
        active = (features[..., 167] > .5) & (features[..., 3] == 0) & ((features[..., 8] > .5) | (features[..., 11] > .5))
        return context, local, utility, active

    @torch.jit.export
    def from_encoded(self, context, local, utility, active):
        shared = context.unsqueeze(-2) + torch.zeros_like(local[..., :1])
        residual = self.actor(torch.cat((shared, local), -1)).squeeze(-1)
        is_base = local[..., 8]
        # At initialization2*utility is in[0,2], while Phi is >=2.
        # Argmax breaks any equality toward option0. Exploration remains
        # differentiable at every eligible state, including before last life.
        logits = self.risk_gain * utility + residual + (2. + self.phi_adjustment) * is_base
        fallback = torch.zeros_like(logits) - 100.; fallback[..., 0] = 0.
        value = self.critic(context).squeeze(-1).sigmoid()
        if not self.enabled:
            return fallback, value
        return torch.where(active.unsqueeze(-1), logits, fallback), value

    @torch.jit.export
    def option_logits(self, features, prior):
        context, local, utility, active = self.encode(features, prior)
        return self.from_encoded(context, local, utility, active)

    def forward(self, features):
        prior, _ = self.reference(features[..., :522])
        return self.option_logits(features, prior)


def main(args):
    args.out.mkdir(exist_ok=False); shutil.copy2(__file__, args.out / Path(__file__).name)
    torch.set_num_threads(1); torch.manual_seed(1445)
    model = SoftRiskActor().eval()
    source = torch.jit.load(str(RISK)).eval()
    assert all(torch.equal(v, model.risk.state_dict()[k]) for k, v in source.state_dict().items())
    old = Path('.tmp_v1342_counterfactual_dataset_20261201')
    new = Path('.tmp_v1423_expanded_lastlife_cohort_20261201')
    observed = Path('.tmp_v1424_expanded_phi_risk_targets_20261201')
    with np.load(old / 'counterfactuals.npz', allow_pickle=False) as d:
        ox, op = d['features'].copy(), d['frozen_reference_logits'].copy()
    with np.load(new / 'counterfactuals.npz', allow_pickle=False) as d:
        nx = d['features'].copy()
    with np.load(observed / 'observed_targets.npz', allow_pickle=False) as d:
        bx, bp = d['features'].copy(), d['prior'].copy()
    x = np.concatenate((ox, nx, bx)); pp = np.concatenate((op, canonical_prior(model.reference, nx), bp))
    export = torch.jit.script(model)
    with torch.inference_mode():
        for begin in range(0, len(x), 128):
            xx, prior = torch.from_numpy(x[begin:begin + 128]), torch.from_numpy(pp[begin:begin + 128])
            a = model.option_logits(xx, prior)[0]; b = export.option_logits(xx, prior)[0]
            assert torch.equal(a, b) and not a.argmax(-1).any()
    export.save(str(args.out / 'initial.ts'))
    model.enabled = False; torch.jit.script(model).save(str(args.out / 'disabled.ts'))
    save_json(args.out / 'verification.json', {'checkpoint_sha256': sha256(args.out / 'initial.ts'),
        'disabled_checkpoint_sha256': sha256(args.out / 'disabled.ts'), 'frozen_risk_sha256': sha256(RISK),
        'all_frozen_risk_tensors_equal': True, 'actual_new_gradient_updates': 0,
        'actual_inputs_greedyPhi_and_python_jit_equal': len(x), 'scope': 'any-life6B zeroBomb mobile; differentiable proposal/gate, no native future inference',
        'macro': 'nonzero fixed32 thenPhi64; option0 dynamicPhi2f', 'goal_complete': False})
    print('Phi-exact soft actor prototype ready', sha256(args.out / 'initial.ts'), len(x), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--out', type=Path, required=True)
    main(p.parse_args())
