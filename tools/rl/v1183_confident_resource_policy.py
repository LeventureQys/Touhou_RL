"""Require a real learned score advantage before switching from the frozen prior."""
import torch
from torch import nn


class ConfidentResourcePolicy(nn.Module):
    input_features:int
    uses_custom_lasers:bool
    motion_delay_frames:int
    residual_stage:int
    prefix_policy_sha256:str
    minimum_advantage:float

    def __init__(self,checkpoint,identity,minimum_advantage=1.):
        super().__init__()
        self.inner=torch.jit.load(str(checkpoint),map_location='cpu').eval();self.base=self.inner.base
        self.input_features=576;self.uses_custom_lasers=True;self.motion_delay_frames=1;self.residual_stage=3
        self.prefix_policy_sha256=str(self.inner.prefix_policy_sha256);self.source_checkpoint_sha256=str(identity)
        self.minimum_advantage=float(minimum_advantage)
        for p in self.parameters():p.requires_grad_(False)

    def choose(self,prior,learned):
        selected=learned.argmax(-1);original=prior.argmax(-1)
        advantage=learned.gather(-1,selected.unsqueeze(-1)).squeeze(-1)-learned.gather(-1,original.unsqueeze(-1)).squeeze(-1)
        return torch.where((advantage>self.minimum_advantage).unsqueeze(-1),learned,prior),advantage

    def single(self,features):
        prior,value=self.base(features[...,:522]);learned,_=self.inner(features)
        logits,_=self.choose(prior,learned)
        return logits,value

    def forward(self,features):
        prior,value=self.base(features[...,:522]);learned,_=self.inner(features)
        logits,advantage=self.choose(prior,learned)
        if features.dim()==2:
            pg=prior.topk(2,dim=-1).values;lg=learned.topk(2,dim=-1).values
            boundary=(pg[:,0]-pg[:,1]<1e-4)|(lg[:,0]-lg[:,1]<1e-4)|((advantage-self.minimum_advantage).abs()<1e-4)
            for i in range(features.size(0)):
                if bool(boundary[i]):logits[i],value[i]=self.single(features[i])
        return logits,value
