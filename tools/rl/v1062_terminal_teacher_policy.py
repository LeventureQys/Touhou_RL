"""A current-state movement head learned from complete native outcomes."""

import torch
from torch import nn


class TerminalTeacherPolicy(nn.Module):
    input_features: int
    uses_custom_lasers: bool
    motion_delay_frames: int
    residual_stage: int
    prefix_policy_sha256: str
    phase_id: int

    def __init__(self, checkpoint, identity, phase_id=71):
        super().__init__()
        self.input_features = 522
        self.uses_custom_lasers = True
        self.motion_delay_frames = 1
        self.residual_stage = 7
        self.prefix_policy_sha256 = str(identity)
        self.phase_id = int(phase_id)
        self.base = torch.jit.load(str(checkpoint), map_location='cpu').eval()
        for parameter in self.base.parameters():
            parameter.requires_grad_(False)
        self.head = nn.Sequential(nn.Linear(522, 96), nn.Tanh(), nn.Linear(96, 18))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)
        self.register_buffer('gain', torch.tensor(1.))

    @torch.jit.export
    def active(self, features):
        contexts = features[..., 394:490].unflatten(-1, (4, 24))
        bosses = (contexts[..., 0] > .5) & (contexts[..., 1] > .5)
        slot = bosses.to(torch.long).argmax(-1)
        ids = torch.round(contexts[..., 8] * 512).long()
        selected = ids.gather(-1, slot.unsqueeze(-1)).squeeze(-1)
        return (features[..., 167] > .5) & (features[..., 8] > .5) & bosses.any(-1) & (selected == self.phase_id)

    @torch.jit.export
    def correction(self, features):
        x = features.clone()
        x[..., 7] *= .01
        # Saturating unbounded geometry cannot dominate the hidden context.
        x = x.clamp(-4, 4)
        return 12 * torch.tanh(self.head(x)) * self.active(features).to(x.dtype).unsqueeze(-1) * self.gain

    def forward(self, features):
        original, value = self.base(features)
        motion = self.correction(features)
        return (original.unflatten(-1, (18, 2, 2)) + motion.unsqueeze(-1).unsqueeze(-1)).flatten(-3), value
