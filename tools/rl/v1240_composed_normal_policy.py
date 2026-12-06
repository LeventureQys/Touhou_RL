"""Compose frozen resource and terminal neural policies by the observed current stage."""
import torch
from torch import nn


class ComposedNormalPolicy(nn.Module):
    input_features: int
    uses_custom_lasers: bool
    motion_delay_frames: int
    residual_stage: int
    prefix_policy_sha256: str

    def __init__(self, early, late):
        super().__init__()
        self.early = torch.jit.load(str(early), map_location='cpu').eval()
        self.late = torch.jit.load(str(late), map_location='cpu').eval()
        assert self.early.input_features == self.late.input_features == 576
        assert self.early.prefix_policy_sha256 == self.late.prefix_policy_sha256
        assert all(torch.equal(v, self.late.base.state_dict()[k]) for k, v in self.early.base.state_dict().items())
        for parameter in self.parameters():
            parameter.requires_grad_(False)
        self.input_features = 576
        self.uses_custom_lasers = True
        self.motion_delay_frames = 1
        self.residual_stage = min(int(self.early.residual_stage), int(self.late.residual_stage))
        self.prefix_policy_sha256 = str(self.early.prefix_policy_sha256)

    def forward(self, features):
        terminal = features[..., 167] > .5
        if bool(terminal.all()):
            return self.late(features)
        if not bool(terminal.any()):
            return self.early(features)
        early, early_value = self.early(features)
        late, late_value = self.late(features)
        return torch.where(terminal.unsqueeze(-1), late, early), torch.where(terminal, late_value, early_value)
