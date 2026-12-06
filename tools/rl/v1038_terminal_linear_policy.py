"""A bounded nine-parameter 6B correction to an immutable full-campaign actor."""

import torch
from torch import nn


class TerminalLinearPolicy(nn.Module):
    input_features: int
    uses_custom_lasers: bool
    motion_delay_frames: int
    probability_value: bool
    sample_from_stage: int
    residual_stage: int
    prefix_policy_sha256: str

    def __init__(self, checkpoint, identity):
        super().__init__()
        self.input_features = 522
        self.uses_custom_lasers = True
        self.motion_delay_frames = 1
        self.probability_value = True
        self.sample_from_stage = self.residual_stage = 7
        self.prefix_policy_sha256 = str(identity)
        self.base = torch.jit.load(str(checkpoint), map_location='cpu').eval()
        for parameter in self.base.parameters():
            parameter.requires_grad_(False)
        self.weights = nn.Parameter(torch.zeros(9))
        self.register_buffer('scales', torch.tensor([2., 2., 1., .5, .5, .5, 2., .5, .5]))
        self.register_buffer('directions', self.base.directions.detach().clone())
        self.register_buffer('candidate_indices', torch.arange(18))
        self.critic = nn.Sequential(nn.LayerNorm(522), nn.Linear(522, 128), nn.Tanh(), nn.Linear(128, 1))
        nn.init.zeros_(self.critic[-1].weight)
        nn.init.zeros_(self.critic[-1].bias)

    @torch.jit.export
    def estimate_value(self, features):
        x = features.clone()
        x[..., 7] *= .01
        x[..., 394:] = 0
        return torch.sigmoid(self.critic(x).squeeze(-1))

    def forward(self, features):
        original, _ = self.base(features)
        candidates = features[..., 339:393].unflatten(-1, (18, 3))
        previous = (self.candidate_indices == (torch.round(features[..., 12] * 71).long() // 4).unsqueeze(-1)).to(features.dtype)
        inputs = torch.cat((candidates, self.directions + torch.zeros_like(candidates), previous.unsqueeze(-1)), dim=-1)
        coefficients = torch.tanh(self.weights) * self.scales
        active = features[..., 167:168] * features[..., 8:9]
        motion = (inputs * coefficients[:7]).sum(-1) * active
        bomb = torch.stack((-coefficients[7], coefficients[7])) * active
        shoot = torch.stack((-coefficients[8], coefficients[8])) * active
        logits = original.unflatten(-1, (18, 2, 2)) + motion.unsqueeze(-1).unsqueeze(-1)
        logits = logits + bomb.unsqueeze(-2).unsqueeze(-2) + shoot.unsqueeze(-2).unsqueeze(-1)
        return logits.flatten(-3), self.estimate_value(features)
