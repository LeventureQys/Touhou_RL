"""Shared geometric prediction of 37 eight-frame control options.

Native outcome labels belong to held32/Phi96 probes. Only their first8 prefix
is a causal label for the executed commitment. Longer heads are auxiliary.
"""
import numpy as np
import torch
from torch import nn

from tools.rl.v904_logic_learning import VELOCITY


class TemporalOptionPolicy(nn.Module):
    input_features: int
    option_count: int
    commitment_steps: int
    uses_custom_lasers: bool
    motion_delay_frames: int
    learned_enabled: bool

    def __init__(self, reference, enabled=True):
        super().__init__()
        self.reference = torch.jit.load(str(reference), map_location='cpu').eval()
        for parameter in self.reference.parameters():
            parameter.requires_grad_(False)
        self.input_features = 576
        self.option_count = 37
        self.commitment_steps = 4
        self.uses_custom_lasers = True
        self.motion_delay_frames = 1
        self.learned_enabled = enabled
        # Exclude global clocks, score, shot clock and ECL script identifiers.
        indices = list(range(6)) + list(range(8, 16)) + list(range(20, 169)) + list(range(171, 339)) + [393]
        self.register_buffer('context_indices', torch.tensor(indices))
        self.register_buffer('fixed_moves', torch.arange(18).repeat_interleave(2))
        self.register_buffer('fixed_bombs', torch.tensor([0., 1.] * 18))
        self.register_buffer('directions', torch.from_numpy(np.column_stack((VELOCITY / 4, [0.] * 9 + [1.] * 9)).astype(np.float32)))
        self.context = nn.Sequential(nn.Linear(len(indices), 128), nn.SiLU(), nn.Linear(128, 64), nn.SiLU())
        self.scorer = nn.Sequential(nn.Linear(80, 96), nn.SiLU(), nn.Linear(96, 64), nn.SiLU(), nn.Linear(64, 5))
        self.critic = nn.Sequential(nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 1))

    @torch.jit.export
    def active(self, features):
        early = (features[..., 164] > .5) | (features[..., 165] > .5)
        late = features[..., 167] > .5
        mobile = features[..., 8] > .5
        return (features[..., 3] == 0) & ((early & mobile) | (late & (mobile | (features[..., 11] > .5))))

    @torch.jit.export
    def predict_heads(self, features, prior):
        top = prior.argmax(-1)
        moves = torch.cat(((top // 4).unsqueeze(-1), self.fixed_moves + torch.zeros_like(top).unsqueeze(-1)), -1)
        bombs = torch.cat(((top % 2).to(features.dtype).unsqueeze(-1), self.fixed_bombs + torch.zeros_like(top).unsqueeze(-1)), -1)
        shoot = (top // 2) % 2
        physical = moves * 4 + shoot.unsqueeze(-1) * 2 + bombs.long()
        short = features[..., 339:393].unflatten(-1, (18, 3))
        long = features[..., 522:576].unflatten(-1, (18, 3))
        gather = torch.stack((moves, moves, moves), -1)
        risk = torch.cat((short.gather(-2, gather), long.gather(-2, gather)), -1).clamp(-16., 16.)
        directions = self.directions[moves]
        is_base = torch.cat((torch.ones_like(top).unsqueeze(-1), torch.zeros_like(moves[..., 1:])), -1).to(features.dtype)
        previous = torch.round(features[..., 12] * 71).long() // 4
        aligned = (moves == previous.unsqueeze(-1)).to(features.dtype)
        original = (moves == (top // 4).unsqueeze(-1)).to(features.dtype)
        prior_relative = (prior - prior.amax(-1, keepdim=True)).clamp(-32., 0.) / 16.
        preference = prior_relative.gather(-1, physical)
        # Position after a hypothetical8f hold is a geometric feature, not a
        # simulated future query. Walls are still enforced by native logic.
        endpoint = features[..., :2].unsqueeze(-2) + directions[..., :2] * torch.tensor([32. / 384., 32. / 448.], device=features.device)
        local = torch.cat((risk, directions, bombs.unsqueeze(-1), is_base.unsqueeze(-1), aligned.unsqueeze(-1), original.unsqueeze(-1), preference.unsqueeze(-1), endpoint), -1)
        context = self.context(features.index_select(-1, self.context_indices).clamp(-16., 16.))
        shared = context.unsqueeze(-2) + torch.zeros_like(local[..., :1])
        return self.scorer(torch.cat((shared, local), -1)), self.critic(context).squeeze(-1).sigmoid()

    @torch.jit.export
    def option_logits(self, features, prior):
        if not self.learned_enabled:
            logits = torch.zeros_like(prior[..., :37]) - 100.
            logits[..., 0] = 0.
            return logits, torch.zeros_like(prior[..., 0])
        heads, value = self.predict_heads(features, prior)
        # The immediate8f survival prediction dominates; held32/Phi96 heads
        # provide a declared, weaker training surrogate for continuation.
        utility = 4. * heads[..., 0].sigmoid() + heads[..., 1].sigmoid() + .25 * heads[..., 2].sigmoid() + .2 * heads[..., 3].sigmoid() - .1 * torch.nn.functional.softplus(heads[..., 4])
        bias = torch.zeros_like(utility)
        bias[..., 0] = .10
        utility = utility + bias
        inactive = torch.zeros_like(utility) - 100.
        inactive[..., 0] = 0.
        return torch.where(self.active(features).unsqueeze(-1), utility, inactive), value

    def forward(self, features):
        prior, _ = self.reference(features[..., :522])
        return self.option_logits(features, prior)
