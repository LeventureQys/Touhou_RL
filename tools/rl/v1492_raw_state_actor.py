"""Add a zero-initialized trainable raw-state actor while preserving actual behavior logits."""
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

BASE = Path('.tmp_v1464_soft_actor_longrun_20261201/round-01/training/policy.ts')
DATA = Path('.tmp_v1486_group_return_training_loop_20261201/training')


class RawCritic(nn.Module):
    def __init__(self, base_critic):
        super().__init__()
        self.base = base_critic
        self.residual = nn.Sequential(nn.Linear(576, 64), nn.SiLU(), nn.Linear(64, 1))
        nn.init.zeros_(self.residual[-1].weight); nn.init.zeros_(self.residual[-1].bias)

    def forward(self, context):
        return self.base(context[..., :66]) + self.residual(context[..., 66:])


class RawStateActor(nn.Module):
    input_features: int
    option_count: int
    commitment_steps: int
    baseline_steps: int
    uses_custom_lasers: bool
    motion_delay_frames: int
    enabled: bool

    def __init__(self, base=BASE, enabled=True):
        super().__init__()
        self.base = torch.jit.load(str(base)).eval()
        for parameter in self.base.parameters(): parameter.requires_grad_(False)
        self.reference = self.base.reference
        self.actor = nn.Sequential(nn.Linear(586, 128), nn.SiLU(), nn.Linear(128, 64), nn.Tanh(), nn.Linear(64, 1))
        nn.init.zeros_(self.actor[-1].weight); nn.init.zeros_(self.actor[-1].bias)
        self.critic = RawCritic(self.base.critic)
        self.input_features, self.option_count = 576, 37
        self.commitment_steps, self.baseline_steps = 16, 1
        self.uses_custom_lasers, self.motion_delay_frames, self.enabled = True, 1, enabled

    @torch.jit.export
    def encode(self, features, prior):
        context, local, utility, active = self.base.encode(features, prior)
        raw = features.clamp(-16., 16.) / 4.
        return torch.cat((context, raw), -1), local, utility, active

    @torch.jit.export
    def from_encoded(self, context, local, utility, active):
        old, _ = self.base.from_encoded(context[..., :66], local, utility, active)
        raw = context[..., 66:].unsqueeze(-2) + torch.zeros_like(local[..., :1])
        residual = self.actor(torch.cat((raw, local), -1)).squeeze(-1)
        value = self.critic(context).squeeze(-1).sigmoid()
        if not self.enabled:
            fallback = torch.zeros_like(old) - 100.; fallback[..., 0] = 0.
            return fallback, value
        return old + torch.where(active.unsqueeze(-1), residual, torch.zeros_like(residual)), value

    @torch.jit.export
    def option_logits(self, features, prior):
        return self.from_encoded(*self.encode(features, prior))

    def forward(self, features):
        prior, _ = self.reference(features[..., :522])
        return self.option_logits(features, prior)


def main(args):
    args.out.mkdir(exist_ok=False); shutil.copy2(__file__, args.out / Path(__file__).name)
    torch.set_num_threads(1); torch.manual_seed(1492)
    meta = json.loads((DATA / 'manifest.json').read_text())
    assert sha256(DATA / 'behavior.npz') == meta['behavior_sha256']
    with np.load(DATA / 'behavior.npz', allow_pickle=False) as f:
        features, prior = f['features'].copy(), f['prior'].copy()
    assert set(np.unique(np.load(DATA / 'behavior.npz', allow_pickle=False)['seed']).tolist()) == {37000, 37001, 37003, 37016}
    model = RawStateActor(BASE).eval(); original = torch.jit.load(str(BASE)).eval(); exported = torch.jit.script(model)
    assert all(torch.equal(v, model.base.state_dict()[k]) for k, v in original.state_dict().items())
    maximum_value_error = 0.
    with torch.inference_mode():
        for begin in range(0, len(features), 128):
            x, p = torch.from_numpy(features[begin:begin + 128]), torch.from_numpy(prior[begin:begin + 128])
            old, oldvalue = original.option_logits(x, p)
            actual, value = model.option_logits(x, p)
            scripted, _ = exported.option_logits(x, p)
            assert torch.equal(old, actual) and torch.equal(actual, scripted)
            maximum_value_error = max(maximum_value_error, float((oldvalue - value).abs().max()))
    exported.save(str(args.out / 'initial.ts'))
    actor_parameters = sum(p.numel() for p in model.actor.parameters() if p.requires_grad)
    critic_parameters = sum(p.numel() for p in model.critic.parameters() if p.requires_grad)
    model.enabled = False; torch.jit.script(model).save(str(args.out / 'disabled.ts'))
    save_json(args.out / 'verification.json', {'checkpoint_sha256': sha256(args.out / 'initial.ts'),
        'disabled_checkpoint_sha256': sha256(args.out / 'disabled.ts'), 'behavior_base_sha256': sha256(BASE),
        'source_actual_behavior_sha256': sha256(DATA / 'behavior.npz'), 'actual_fit_inputs_checked': len(features),
        'initial_eager_jit_and_original_policy_logits_all_exact': True, 'maximum_initial_value_error': maximum_value_error,
        'all_base_tensors_equal': True, 'trainable_actor_parameters': actor_parameters,
        'trainable_critic_residual_parameters': critic_parameters, 'raw_features_available_to_trainable_actor': 576,
        'encoded_context_features': 642, 'previous_trainable_actor_parameters': 4993,
        'scope': 'same any-life6B zeroBomb policy scope and96f decoder; current raw state plus frozen local proposal features; no native future inference',
        'actual_new_gradient_updates': 0, 'new_native_games': 0, 'goal_complete': False})
    print('raw-state trainable actor initialization exactly matches actual behavior logits', len(features), actor_parameters, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--out', type=Path, required=True)
    main(p.parse_args())
