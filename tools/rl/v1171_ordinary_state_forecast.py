"""Ablate risk-head decisions during invulnerability, absent from macro supervision."""
import torch
from torch import nn


class OrdinaryStateForecast(nn.Module):
    input_features:int
    uses_custom_lasers:bool
    motion_delay_frames:int
    residual_stage:int
    prefix_policy_sha256:str

    def __init__(self,checkpoint,source_identity):
        super().__init__()
        self.inner=torch.jit.load(str(checkpoint),map_location='cpu').eval()
        self.base=self.inner.base
        self.input_features=int(self.inner.input_features);self.uses_custom_lasers=True
        self.motion_delay_frames=1;self.residual_stage=7
        self.prefix_policy_sha256=str(self.inner.prefix_policy_sha256)
        self.source_checkpoint_sha256=str(source_identity)
        for parameter in self.parameters():parameter.requires_grad_(False)

    def forward(self,features):
        prior,value=self.base(features[...,:522])
        if not bool((features[...,8]>.5).any()):return prior,value
        logits,_=self.inner(features)
        return torch.where((features[...,8]>.5).unsqueeze(-1),logits,prior),value
