"""Current-state6B intervention timing with observed script-clock periodic features."""
import math
import torch
from torch import nn
from tools.rl.v1149_dual_collision_policy import DualCollisionHead


class TerminalClockPolicy(nn.Module):
    input_features:int
    uses_custom_lasers:bool
    motion_delay_frames:int
    residual_stage:int
    prefix_policy_sha256:str
    threshold:float

    def __init__(self,checkpoint,identity,threshold=.5):
        super().__init__()
        self.inner=torch.jit.load(str(checkpoint),map_location='cpu').eval();assert self.inner.input_features==522
        self.base=self.inner.base;self.input_features=576;self.uses_custom_lasers=True;self.motion_delay_frames=1;self.residual_stage=7
        self.prefix_policy_sha256=str(self.inner.prefix_policy_sha256);self.body_sha256=str(identity);self.threshold=float(threshold)
        for p in self.inner.parameters():p.requires_grad_(False)
        self.gate=DualCollisionHead(self.base.directions.detach().clone())
        old=self.inner.head.state_dict()
        with torch.no_grad():
            self.gate.phase_embedding.weight.copy_(old['phase_embedding.weight'])
            self.gate.context[0].weight.zero_();self.gate.context[0].weight[:,:482].copy_(old['context.0.weight'])
            self.gate.context[0].bias.copy_(old['context.0.bias'])
        for p in self.gate.macro.parameters():p.requires_grad_(False)
        nn.init.zeros_(self.gate.adaptive[-1].weight);nn.init.zeros_(self.gate.adaptive[-1].bias)
        self.clock_projection=nn.Linear(96,128,bias=False);nn.init.zeros_(self.clock_projection.weight)
        self.register_buffer('clock_periods',torch.tensor([4.,16.,64.,256.]))

    def active(self,features):
        return self.inner.active(features[...,:522])&(features[...,3]==0)

    def score(self,features,prior):
        x=features.clamp(-4,4)
        # Same physical context as the verified dual head, explicitly omit raw
        # global time/score and add only currently observed interpreter timers.
        from_phase=self.gate.phase_embedding(self.phase(features))
        physical=torch.cat((x[...,:6],x[...,8:18],torch.zeros_like(x[...,18:20]),x[...,20:339],x[...,393:522],from_phase,x[...,522:576]),dim=-1)
        contexts=features[...,394:490].unflatten(-1,(4,24))
        clocks=torch.round(contexts[...,5:8]*3600).unsqueeze(-1)
        angles=clocks.remainder(self.clock_periods)*(2*math.pi/self.clock_periods)
        wave=torch.cat((angles.sin(),angles.cos()),dim=-1)*(contexts[...,0]>.5).to(x.dtype).unsqueeze(-1).unsqueeze(-1)
        context=self.gate.context(physical)+self.clock_projection(wave.flatten(-3)).tanh()
        centered=(prior-prior.amax(-1,keepdim=True)).clamp(-16,0)/8
        return self.gate.adaptive(torch.cat((context,centered),dim=-1)).squeeze(-1)

    def phase(self,features):
        contexts=features[...,394:490].unflatten(-1,(4,24));bosses=(contexts[...,0]>.5)&(contexts[...,1]>.5)
        slot=bosses.to(torch.long).argmax(-1);ids=torch.round(contexts[...,8]*512).long().gather(-1,slot.unsqueeze(-1)).squeeze(-1).clamp(0,1023)
        return torch.where(bosses.any(-1),ids,torch.zeros_like(ids))

    @torch.jit.export
    def gate_logits(self,features):
        prior,_=self.base(features[...,:522]);return self.score(features,prior)

    def single(self,features):
        prior,value=self.base(features[...,:522])
        if bool(self.active(features)) and bool(self.score(features,prior).sigmoid()>self.threshold):
            return self.inner(features[...,:522])[0],value
        return prior,value

    def forward(self,features):
        prior,value=self.base(features[...,:522]);active=self.active(features)
        if not bool(active.any()):return prior,value
        probability=self.score(features,prior).sigmoid();intervene=active&(probability>self.threshold)
        if bool(intervene.any()):
            learned,_=self.inner(features[...,:522]);logits=torch.where(intervene.unsqueeze(-1),learned,prior)
        else:logits=prior.clone()
        if features.dim()==2:
            top=prior.topk(2,dim=-1).values
            boundary=active&(((probability-self.threshold).abs()<1e-4)|(top[:,0]-top[:,1]<1e-4))
            for i in range(features.size(0)):
                if bool(boundary[i]):logits[i],value[i]=self.single(features[i])
        return logits,value
