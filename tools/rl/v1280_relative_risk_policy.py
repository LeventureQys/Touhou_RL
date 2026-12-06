"""Expose the two frozen experts' selected-move risks to their learned gate."""
import torch
from torch import nn
from tools.rl.v1263_expert_aware_policy import ExpertAwareTerminalPolicy,ExpertAwareCampaignPolicy


class ExpertRelations(nn.Module):
    def __init__(self,directions):
        super().__init__()
        xy=directions[...,:2].detach().clone()
        self.register_buffer('directions',xy/xy.abs().amax().clamp_min(1.))

    def pick(self,values,index):
        selected=index.unsqueeze(-1).unsqueeze(-1).expand_as(values[...,:1,:])
        return values.gather(-2,selected).squeeze(-2)

    def forward(self,features,prior,proposed):
        x=features.clamp(-4,4)
        a=prior.argmax(-1);b=proposed.argmax(-1);ac=torch.div(a,4,rounding_mode='floor');bc=torch.div(b,4,rounding_mode='floor')
        short=x[...,339:393].unflatten(-1,(18,3));long=x[...,522:576].unflatten(-1,(18,3))
        sa=self.pick(short,ac);sb=self.pick(short,bc);la=self.pick(long,ac);lb=self.pick(long,bc)
        directions=self.directions+torch.zeros_like(short[...,:2]);da=self.pick(directions,ac);db=self.pick(directions,bc)
        topa=prior.topk(2,dim=-1).values;topb=proposed.topk(2,dim=-1).values
        gaps=torch.stack(((prior.amax(-1)-prior.gather(-1,b.unsqueeze(-1)).squeeze(-1)).clamp(0,16)/8,
            (proposed.amax(-1)-proposed.gather(-1,a.unsqueeze(-1)).squeeze(-1)).clamp(0,16)/8,
            (topa[...,0]-topa[...,1]).clamp(0,16)/8,(topb[...,0]-topb[...,1]).clamp(0,16)/8,
            (ac==bc).to(x.dtype),(a==b).to(x.dtype),(a%2).to(x.dtype),(b%2).to(x.dtype)),dim=-1)
        return torch.cat((sa,sb,(sb-sa).clamp(-4,4),la,lb,(lb-la).clamp(-4,4),da,db,db-da,gaps),dim=-1)


def relation_classifier():
    return nn.Sequential(nn.Linear(860,512),nn.LayerNorm(512),nn.SiLU(),
        nn.Linear(512,256),nn.LayerNorm(256),nn.SiLU(),nn.Linear(256,1))


class RelationalTerminalPolicy(ExpertAwareTerminalPolicy):
    def __init__(self,body,identity,threshold=.5):
        super().__init__(body,identity,threshold)
        self.relations=ExpertRelations(self.base.directions)
        self.classifier=relation_classifier()

    @torch.jit.export
    def paired_score(self,features,prior,proposed):
        relative=(proposed-proposed.amax(-1,keepdim=True)).clamp(-16,0)/8
        return self.classifier(torch.cat((self.context(features,prior),relative,self.relations(features,prior,proposed)),dim=-1)).squeeze(-1)

    def forward(self,features):
        prior,value=self.base(features[...,:522]);active=self.active(features)
        if not bool(active.any()):return prior,value
        proposed=self.proposed_logits(features,prior);probability=self.paired_score(features,prior,proposed).sigmoid()
        logits=torch.where((active&(probability>self.threshold)).unsqueeze(-1),proposed,prior)
        if features.dim()==2:
            pa=prior.topk(2,dim=-1).values;pb=proposed.topk(2,dim=-1).values
            boundary=active&(((probability-self.threshold).abs()<1e-4)|(pa[:,0]-pa[:,1]<1e-4)|(pb[:,0]-pb[:,1]<1e-4))
            for i in range(features.size(0)):
                if bool(boundary[i]):logits[i],value[i]=self.single(features[i])
        return logits,value


class RelationalCampaignPolicy(ExpertAwareCampaignPolicy):
    def __init__(self,body,identity,threshold=.5):
        super().__init__(body,identity,threshold)
        self.relations=ExpertRelations(self.base.directions)
        self.classifier=relation_classifier()

    @torch.jit.export
    def paired_score(self,features,prior,proposed):
        relative=(proposed-proposed.amax(-1,keepdim=True)).clamp(-16,0)/8
        return self.classifier(torch.cat((self.context(features,prior),relative,self.relations(features,prior,proposed)),dim=-1)).squeeze(-1)

    def forward(self,features):
        prior,value=self.base(features[...,:522]);active=self.inner.active(features)
        if not bool(active.any()):return prior,value
        proposed=self.inner.action_logits(features,prior);probability=self.paired_score(features,prior,proposed).sigmoid()
        logits=torch.where((active&(probability>self.threshold)).unsqueeze(-1),proposed,prior)
        if features.dim()==2:
            pa=prior.topk(2,dim=-1).values;pb=proposed.topk(2,dim=-1).values
            boundary=active&(((probability-self.threshold).abs()<1e-4)|(pa[:,0]-pa[:,1]<1e-4)|(pb[:,0]-pb[:,1]<1e-4))
            for i in range(features.size(0)):
                if bool(boundary[i]):logits[i],value[i]=self.single(features[i])
        return logits,value
