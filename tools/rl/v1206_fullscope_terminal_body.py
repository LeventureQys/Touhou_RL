"""Retain the frozen prior and include ordinary enemies in6B action learning."""
import torch
from torch import nn


class FullScopeTerminalBody(nn.Module):
    input_features:int
    uses_custom_lasers:bool
    motion_delay_frames:int
    residual_stage:int
    prefix_policy_sha256:str

    def __init__(self,checkpoint):
        super().__init__();source=torch.jit.load(str(checkpoint),map_location='cpu').eval()
        self.base=source.base;self.head=source.head
        self.input_features=522;self.uses_custom_lasers=True;self.motion_delay_frames=1;self.residual_stage=7
        self.prefix_policy_sha256=str(source.prefix_policy_sha256)
        self.register_buffer('gain',torch.as_tensor(source.gain).detach().clone())
        for p in self.base.parameters():p.requires_grad_(False)
        for p in self.head.parameters():p.requires_grad_(True)

    def active(self,features):
        return (features[...,167]>.5)&((features[...,8]>.5)|(features[...,11]>.5))&(features[...,3]==0)

    def forward(self,features):
        prior,value=self.base(features);active=self.active(features)
        if not bool(active.any()):return prior,value
        normalized=features.clone();normalized[...,7]*=.01;normalized=normalized.clamp(-4,4)
        delta=16*self.head(normalized,prior).tanh()*active.to(features.dtype).unsqueeze(-1)*self.gain
        return prior+delta,value
