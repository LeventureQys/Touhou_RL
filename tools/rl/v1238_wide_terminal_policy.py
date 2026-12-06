"""Use a wider normalized classifier over complete existing current-state inputs."""
import math
import torch
from torch import nn
from tools.rl.v1209_fullscope_terminal_policy import FullScopeTerminalPolicy


class WideTerminalPolicy(FullScopeTerminalPolicy):
    def __init__(self, checkpoint, identity, threshold=.5):
        super().__init__(checkpoint, identity, threshold)
        for parameter in self.gate.parameters():
            parameter.requires_grad_(False)
        for parameter in self.clock_projection.parameters():
            parameter.requires_grad_(False)
        self.gate.phase_embedding.weight.requires_grad_(True)
        self.classifier = nn.Sequential(nn.Linear(704, 512), nn.LayerNorm(512), nn.SiLU(),
            nn.Linear(512, 256), nn.LayerNorm(256), nn.SiLU(), nn.Linear(256, 1))

    def score(self, features, prior):
        x = features.clamp(-4, 4)
        embedding = self.gate.phase_embedding(self.phase(features))
        physical = torch.cat((x[..., :6], x[..., 8:18], torch.zeros_like(x[..., 18:20]),
            x[..., 20:339], x[..., 393:522], embedding, x[..., 522:576]), dim=-1)
        contexts = features[..., 394:490].unflatten(-1, (4, 24))
        clocks = torch.round(contexts[..., 5:8] * 3600).unsqueeze(-1)
        angles = clocks.remainder(self.clock_periods) * (2 * math.pi / self.clock_periods)
        wave = torch.cat((angles.sin(), angles.cos()), dim=-1)
        wave = wave * (contexts[..., 0] > .5).to(x.dtype).unsqueeze(-1).unsqueeze(-1)
        centered = (prior-prior.amax(-1, keepdim=True)).clamp(-16, 0) / 8
        return self.classifier(torch.cat((physical, wave.flatten(-3), centered), dim=-1)).squeeze(-1)
