"""Evaluate a frozen proposed action as well as the frozen reference action."""
import torch
from torch import nn
from tools.rl.v1258_wide_campaign_policy import GeometryContext,WideCampaignPolicy


def classifier():
    return nn.Sequential(nn.Linear(828,512),nn.LayerNorm(512),nn.SiLU(),
        nn.Linear(512,256),nn.LayerNorm(256),nn.SiLU(),nn.Linear(256,1))


class ExpertAwareCampaignPolicy(WideCampaignPolicy):
    def __init__(self,body,identity,threshold=.5):
        super().__init__(body,identity,threshold)
        self.classifier=classifier()

    @torch.jit.export
    def paired_score(self,features,prior,proposed):
        relative=(proposed-proposed.amax(-1,keepdim=True)).clamp(-16,0)/8
        return self.classifier(torch.cat((self.context(features,prior),relative),dim=-1)).squeeze(-1)

    def score(self,features,prior):
        return self.paired_score(features,prior,self.inner.action_logits(features,prior))


class ExpertAwareTerminalPolicy(nn.Module):
    input_features:int
    uses_custom_lasers:bool
    motion_delay_frames:int
    residual_stage:int
    prefix_policy_sha256:str
    threshold:float

    def __init__(self,body,identity,threshold=.5):
        super().__init__();self.inner=torch.jit.load(str(body),map_location='cpu').eval();self.base=self.inner.base
        assert self.inner.input_features==522 and self.inner.residual_stage==7
        assert self.inner.original_name=='CenteredTerminalBody'
        self.input_features=576;self.uses_custom_lasers=True;self.motion_delay_frames=1;self.residual_stage=7
        self.prefix_policy_sha256=str(self.inner.prefix_policy_sha256);self.body_sha256=str(identity);self.threshold=float(threshold)
        for p in self.inner.parameters():p.requires_grad_(False)
        self.context=GeometryContext()
        with torch.no_grad():self.context.phase_embedding.weight.copy_(self.inner.head.phase_embedding.weight)
        self.classifier=classifier()

    @torch.jit.export
    def active(self,features):
        return self.inner.active(features[...,:522])

    @torch.jit.export
    def proposed_logits(self,features,prior):
        normalized=features[...,:522].clone();normalized[...,7]*=.01;normalized=normalized.clamp(-4,4)
        raw=self.inner.head(normalized,prior);raw=raw-raw.mean(-1,keepdim=True)
        return prior+16*raw.tanh()*self.active(features).to(features.dtype).unsqueeze(-1)*self.inner.gain

    @torch.jit.export
    def paired_score(self,features,prior,proposed):
        relative=(proposed-proposed.amax(-1,keepdim=True)).clamp(-16,0)/8
        return self.classifier(torch.cat((self.context(features,prior),relative),dim=-1)).squeeze(-1)

    @torch.jit.export
    def gate_logits(self,features):
        prior,_=self.base(features[...,:522]);proposed=self.proposed_logits(features,prior)
        return self.paired_score(features,prior,proposed)

    def single(self,features):
        prior,value=self.base(features[...,:522])
        if not bool(self.active(features)):return prior,value
        proposed=self.proposed_logits(features,prior)
        if bool(self.paired_score(features,prior,proposed).sigmoid()>self.threshold):return proposed,value
        return prior,value

    def forward(self,features):
        prior,value=self.base(features[...,:522]);active=self.active(features)
        if not bool(active.any()):return prior,value
        proposed=self.proposed_logits(features,prior);probability=self.paired_score(features,prior,proposed).sigmoid()
        logits=torch.where((active&(probability>self.threshold)).unsqueeze(-1),proposed,prior)
        if features.dim()==2:
            top=prior.topk(2,dim=-1).values
            boundary=active&(((probability-self.threshold).abs()<1e-4)|(top[:,0]-top[:,1]<1e-4))
            for i in range(features.size(0)):
                if bool(boundary[i]):logits[i],value[i]=self.single(features[i])
        return logits,value
