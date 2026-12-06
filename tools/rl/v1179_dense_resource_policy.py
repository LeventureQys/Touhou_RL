"""Dense real teacher behavior with a frozen neural reference and explicit data support."""
import torch
from torch import nn
from tools.rl.v1149_dual_collision_policy import DualCollisionHead,phase_ids


class DenseResourcePolicy(nn.Module):
    input_features:int
    uses_custom_lasers:bool
    motion_delay_frames:int
    residual_stage:int
    prefix_policy_sha256:str
    radius:float

    def __init__(self,checkpoint,identity,examples,radius=0.):
        super().__init__()
        self.input_features=576;self.uses_custom_lasers=True;self.motion_delay_frames=1;self.residual_stage=3
        self.prefix_policy_sha256=str(identity);self.radius=float(radius)
        self.base=torch.jit.load(str(checkpoint),map_location='cpu').eval()
        for p in self.base.parameters():p.requires_grad_(False)
        self.head=DualCollisionHead(self.base.directions.detach().clone())
        for p in self.head.adaptive.parameters():p.requires_grad_(False)
        self.register_buffer('centers',self.descriptor(examples))
        self.register_buffer('center_phases',phase_ids(examples))
        self.register_buffer('allowed_phases',torch.unique(phase_ids(examples)))
        self.register_buffer('scales',torch.tensor([16.,16.]+[12.]*18))

    def descriptor(self,features):
        xy=features[...,:2]*torch.tensor([384.,448.],device=features.device)
        risk=features[...,339:393].unflatten(-1,(18,3))[...,0]*16+4
        return torch.cat((xy,risk),dim=-1)

    def active(self,features):
        phase=phase_ids(features)
        gate=((features[...,164]>.5)|(features[...,165]>.5))&(features[...,8]>.5)&(features[...,3]==0)&(
                phase.unsqueeze(-1)==self.allowed_phases).any(-1)
        if self.radius>0:
            distance=((self.descriptor(features).unsqueeze(-2)-self.centers)/(self.scales*self.radius)).abs().amax(-1)
            gate=gate&((distance<=1)&(phase.unsqueeze(-1)==self.center_phases)).any(-1)
        return gate

    def forward(self,features):
        prior,value=self.base(features[...,:522]);gate=self.active(features)
        if not bool(gate.any()):return prior,value
        delta,_=self.head(features,prior)
        return prior+16*delta.tanh()*gate.to(features.dtype).unsqueeze(-1),value
