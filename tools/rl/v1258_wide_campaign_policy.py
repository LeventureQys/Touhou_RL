"""State-only4B/5/6B residuals with both native current16/32 geometry horizons."""
import math
import torch
from torch import nn


class GeometryContext(nn.Module):
    def __init__(self):
        super().__init__()
        self.phase_embedding=nn.Embedding(1024,16)
        self.register_buffer('periods',torch.tensor([4.,16.,64.,256.]))

    def forward(self,features,prior):
        x=features.clamp(-4,4)
        contexts=features[...,394:490].unflatten(-1,(4,24))
        bosses=(contexts[...,0]>.5)&(contexts[...,1]>.5)
        slot=bosses.to(torch.long).argmax(-1)
        phase=torch.round(contexts[...,8]*512).long().gather(-1,slot.unsqueeze(-1)).squeeze(-1).clamp(0,1023)
        phase=torch.where((contexts[...,0]>.5).any(-1),phase,torch.zeros_like(phase))
        # Include both339:393 native16 risk and522:576 native32 risk. Global
        # frame/score and their two sine fields are omitted explicitly.
        physical=torch.cat((x[...,:6],x[...,8:18],x[...,20:576],self.phase_embedding(phase)),dim=-1)
        clocks=torch.round(contexts[...,5:8]*3600).unsqueeze(-1)
        angles=clocks.remainder(self.periods)*(2*math.pi/self.periods)
        wave=torch.cat((angles.sin(),angles.cos()),dim=-1)*(contexts[...,0]>.5).to(x.dtype).unsqueeze(-1).unsqueeze(-1)
        centered=(prior-prior.amax(-1,keepdim=True)).clamp(-16,0)/8
        return torch.cat((physical,wave.flatten(-3),centered),dim=-1)


class WideCampaignBody(nn.Module):
    input_features:int
    uses_custom_lasers:bool
    motion_delay_frames:int
    residual_stage:int
    prefix_policy_sha256:str

    def __init__(self,reference,identity):
        super().__init__()
        self.base=torch.jit.load(str(reference),map_location='cpu').eval()
        self.input_features=576;self.uses_custom_lasers=True;self.motion_delay_frames=1;self.residual_stage=3
        self.prefix_policy_sha256=str(identity)
        for p in self.base.parameters():p.requires_grad_(False)
        self.context=GeometryContext()
        self.head=nn.Sequential(nn.Linear(756,512),nn.LayerNorm(512),nn.SiLU(),
            nn.Linear(512,256),nn.LayerNorm(256),nn.SiLU(),nn.Linear(256,72))
        nn.init.zeros_(self.head[-1].weight);nn.init.zeros_(self.head[-1].bias)
        self.register_buffer('gain',torch.tensor(1.))

    @torch.jit.export
    def active(self,features):
        early=((features[...,164]>.5)|(features[...,165]>.5))&(features[...,8]>.5)
        late=(features[...,167]>.5)&((features[...,8]>.5)|(features[...,11]>.5))
        return (early|late)&(features[...,3]==0)

    @torch.jit.export
    def action_logits(self,features,prior):
        raw=self.head(self.context(features,prior))
        residual=raw-raw.mean(-1,keepdim=True)
        return prior+16*residual.tanh()*self.gain*self.active(features).to(features.dtype).unsqueeze(-1)

    def forward(self,features):
        prior,value=self.base(features[...,:522])
        if not bool(self.active(features).any()):return prior,value
        return self.action_logits(features,prior),value


class WideCampaignPolicy(nn.Module):
    input_features:int
    uses_custom_lasers:bool
    motion_delay_frames:int
    residual_stage:int
    prefix_policy_sha256:str
    threshold:float

    def __init__(self,body,identity,threshold=.5):
        super().__init__()
        self.inner=torch.jit.load(str(body),map_location='cpu').eval();self.base=self.inner.base
        assert self.inner.input_features==576 and self.inner.residual_stage==3
        self.input_features=576;self.uses_custom_lasers=True;self.motion_delay_frames=1;self.residual_stage=3
        self.prefix_policy_sha256=str(self.inner.prefix_policy_sha256);self.body_sha256=str(identity);self.threshold=float(threshold)
        for p in self.inner.parameters():p.requires_grad_(False)
        self.context=GeometryContext();self.context.load_state_dict(self.inner.context.state_dict())
        self.classifier=nn.Sequential(nn.Linear(756,512),nn.LayerNorm(512),nn.SiLU(),
            nn.Linear(512,256),nn.LayerNorm(256),nn.SiLU(),nn.Linear(256,1))

    @torch.jit.export
    def score(self,features,prior):
        return self.classifier(self.context(features,prior)).squeeze(-1)

    @torch.jit.export
    def gate_logits(self,features):
        prior,_=self.base(features[...,:522]);return self.score(features,prior)

    def single(self,features):
        prior,value=self.base(features[...,:522])
        if bool(self.inner.active(features)) and bool(self.score(features,prior).sigmoid()>self.threshold):
            return self.inner.action_logits(features,prior),value
        return prior,value

    def forward(self,features):
        prior,value=self.base(features[...,:522]);active=self.inner.active(features)
        if not bool(active.any()):return prior,value
        probability=self.score(features,prior).sigmoid();intervene=active&(probability>self.threshold)
        if bool(intervene.any()):
            corrected=self.inner.action_logits(features,prior)
            logits=torch.where(intervene.unsqueeze(-1),corrected,prior)
        else:logits=prior.clone()
        if features.dim()==2:
            top=prior.topk(2,dim=-1).values
            boundary=active&(((probability-self.threshold).abs()<1e-4)|(top[:,0]-top[:,1]<1e-4))
            for i in range(features.size(0)):
                if bool(boundary[i]):logits[i],value[i]=self.single(features[i])
        return logits,value
