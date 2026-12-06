"""Diagnostic frozen neural prior with a current-geometry safety filter."""
import torch
from torch import nn


class GeometryFilterPolicy(nn.Module):
    input_features:int
    uses_custom_lasers:bool
    motion_delay_frames:int
    residual_stage:int
    prefix_policy_sha256:str
    actor_kind:str
    threshold:float

    def __init__(self,checkpoint,identity,threshold):
        super().__init__()
        self.input_features=576;self.uses_custom_lasers=True;self.motion_delay_frames=1;self.residual_stage=7
        self.prefix_policy_sha256=str(identity);self.threshold=float(threshold)
        self.actor_kind='frozen neural prior with current-geometry safety filter; not pure neural imitation'
        self.base=torch.jit.load(str(checkpoint),map_location='cpu').eval()
        for parameter in self.base.parameters():parameter.requires_grad_(False)

    def forward(self,features):
        prior,value=self.base(features[...,:522])
        margin=features[...,522:576].unflatten(-1,(18,3))[...,0]*16+4
        safe=margin>=self.threshold
        active=(features[...,167]>.5)&((features[...,8]>.5)|(features[...,11]>.5))&safe.any(-1)
        masked=prior.unflatten(-1,(18,4)).masked_fill(~safe.unsqueeze(-1),-1e6).flatten(-2)
        return torch.where(active.unsqueeze(-1),masked,prior),value
