"""Retain the phase actor, but predict terminal native full-clear probability."""

import torch
from torch import nn

from tools.rl.v1005_phase_policy import PhasePolicy


class ClearProbabilityPolicy(PhasePolicy):
    probability_value: bool

    def __init__(self, foundation, use_phase_features=False):
        super().__init__(foundation, use_phase_features)
        self.probability_value = True

    @torch.jit.export
    def estimate_value(self, features):
        return torch.sigmoid(self.critic(self.learning_features(features)).squeeze(-1))

    def forward(self, features):
        original, _ = self.base(features)
        learning = self.learning_features(features)
        candidates = features[..., 339:393].unflatten(-1, (18, 3))
        context = self.context(learning).unsqueeze(-2) + torch.zeros_like(candidates[..., :1])
        previous = (self.candidate_indices == (torch.round(features[..., 12] * 71).long() // 4).unsqueeze(-1)).to(features.dtype)
        directions = self.directions + torch.zeros_like(candidates)
        delta = 3 * torch.tanh(self.adjustment(torch.cat((context, candidates, directions, previous.unsqueeze(-1)), dim=-1)))
        active = features[..., 163:168].sum(-1, keepdim=True) * features[..., 8:9]
        delta = delta * active.unsqueeze(-1)
        logits = original.unflatten(-1, (18, 2, 2)) + delta[..., 0].unsqueeze(-1).unsqueeze(-1) + delta[..., 1:3].unsqueeze(-2)
        shooting = torch.stack((-delta[..., 3], delta[..., 3]), dim=-1).unsqueeze(-1)
        return (logits + shooting).flatten(-3), torch.sigmoid(self.critic(learning).squeeze(-1))

    def reset_probability_head(self):
        nn.init.zeros_(self.critic[-1].weight)
        nn.init.zeros_(self.critic[-1].bias)
