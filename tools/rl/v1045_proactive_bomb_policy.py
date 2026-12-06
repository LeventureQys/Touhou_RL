"""An outcome-trainable current-risk Bomb threshold over a frozen state actor."""

import torch
from torch import nn


class ProactiveBombPolicy(nn.Module):
    input_features:int
    uses_custom_lasers:bool
    motion_delay_frames:int
    residual_stage:int
    prefix_policy_sha256:str
    enabled:bool

    def __init__(self,reference,identity,margin=0.,enabled=False):
        super().__init__()
        self.input_features=522;self.uses_custom_lasers=True;self.motion_delay_frames=1
        self.residual_stage=7;self.prefix_policy_sha256=str(identity);self.enabled=bool(enabled)
        self.base=torch.jit.load(str(reference),map_location='cpu').eval()
        for parameter in self.base.parameters():parameter.requires_grad_(False)
        self.margin=nn.Parameter(torch.tensor(float(margin)))

    def forward(self,features):
        logits,value=self.base(features)
        if not self.enabled:return logits,value
        risk=features[...,339:393].unflatten(-1,(18,3))
        # Native risk is (forecast clearance - fixed4px safety margin)/16.
        unsafe=risk[...,0].amax(-1)*16<self.margin
        ready=(features[...,167]>.5)&(features[...,8]>.5)&(features[...,3]>0)&(features[...,393]==0)
        trigger=unsafe&ready
        joint=logits.unflatten(-1,(18,2,2))
        replacement=torch.stack((joint[...,0],joint[...,0]+1),dim=-1)
        adjusted=torch.where(trigger.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1),replacement,joint)
        return adjusted.flatten(-3),value
