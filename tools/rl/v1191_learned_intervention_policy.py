"""A frozen dense action student with a separately learned intervention decision."""
import torch
from torch import nn
from tools.rl.v1149_dual_collision_policy import DualCollisionHead


class LearnedInterventionPolicy(nn.Module):
    input_features:int
    uses_custom_lasers:bool
    motion_delay_frames:int
    residual_stage:int
    prefix_policy_sha256:str
    threshold:float

    def __init__(self,checkpoint,identity,threshold=.95):
        super().__init__()
        self.inner=torch.jit.load(str(checkpoint),map_location='cpu').eval();self.base=self.inner.base
        self.input_features=576;self.uses_custom_lasers=True;self.motion_delay_frames=1;self.residual_stage=3
        self.prefix_policy_sha256=str(self.inner.prefix_policy_sha256);self.body_sha256=str(identity);self.threshold=float(threshold)
        for p in self.inner.parameters():p.requires_grad_(False)
        self.gate=DualCollisionHead(self.base.directions.detach().clone());self.gate.load_state_dict(self.inner.head.state_dict())
        for p in self.gate.macro.parameters():p.requires_grad_(False)
        nn.init.zeros_(self.gate.adaptive[-1].weight);nn.init.zeros_(self.gate.adaptive[-1].bias)

    @torch.jit.export
    def gate_logits(self,features):
        prior,_=self.base(features[...,:522])
        _,score=self.gate(features,prior)
        return score

    def single(self,features):
        prior,value=self.base(features[...,:522])
        if not bool(self.inner.active(features)):return prior,value
        _,score=self.gate(features,prior)
        if bool(score.sigmoid()>self.threshold):return self.inner(features)[0],value
        return prior,value

    def forward(self,features):
        prior,value=self.base(features[...,:522]);active=self.inner.active(features)
        if not bool(active.any()):return prior,value
        _,score=self.gate(features,prior);probability=score.sigmoid();intervene=active&(probability>self.threshold)
        if bool(intervene.any()):
            learned,_=self.inner(features);logits=torch.where(intervene.unsqueeze(-1),learned,prior)
        else:logits=prior.clone()
        if features.dim()==2:
            top=prior.topk(2,dim=-1).values
            boundary=active&(((probability-self.threshold).abs()<1e-4)|(top[:,0]-top[:,1]<1e-4))
            for i in range(features.size(0)):
                if bool(boundary[i]):logits[i],value[i]=self.single(features[i])
        return logits,value
