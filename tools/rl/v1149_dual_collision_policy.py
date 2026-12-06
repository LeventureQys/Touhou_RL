"""Neural collision forecasts with unchanged522 plus native current-state risk32."""
import torch
from torch import nn


def phase_ids(features):
    contexts=features[...,394:490].unflatten(-1,(4,24))
    bosses=(contexts[...,0]>.5)&(contexts[...,1]>.5)
    slot=bosses.to(torch.long).argmax(-1)
    ids=torch.round(contexts[...,8]*512).long().gather(-1,slot.unsqueeze(-1)).squeeze(-1).clamp(0,1023)
    return torch.where(bosses.any(-1),ids,torch.zeros_like(ids))


class DualCollisionHead(nn.Module):
    def __init__(self,directions):
        super().__init__()
        self.phase_embedding=nn.Embedding(1024,16)
        self.context=nn.Sequential(nn.Linear(536,128),nn.Tanh())
        self.macro=nn.Sequential(nn.Linear(142,96),nn.Tanh(),nn.Linear(96,4))
        self.adaptive=nn.Sequential(nn.Linear(200,64),nn.Tanh(),nn.Linear(64,1))
        self.register_buffer('directions',directions)
        self.register_buffer('candidates',torch.arange(18))
        nn.init.zeros_(self.macro[-1].weight);nn.init.zeros_(self.macro[-1].bias)
        nn.init.zeros_(self.adaptive[-1].weight);nn.init.zeros_(self.adaptive[-1].bias)

    def forward(self,features,prior):
        x=features.clamp(-4,4)
        physical=torch.cat((x[...,:6],x[...,8:18],torch.zeros_like(x[...,18:20]),x[...,20:339],
                            x[...,393:522],self.phase_embedding(phase_ids(features)),x[...,522:576]),dim=-1)
        context=self.context(physical)
        centered=(prior-prior.amax(-1,keepdim=True)).clamp(-16,0)/8
        risk=x[...,339:393].unflatten(-1,(18,3))
        repeated=context.unsqueeze(-2)+torch.zeros_like(risk[...,:1])
        previous=self.candidates==(torch.round(features[...,12]*71).long()//4).unsqueeze(-1)
        inputs=torch.cat((repeated,risk,self.directions+torch.zeros_like(risk),
                          previous.to(x.dtype).unsqueeze(-1),centered.unflatten(-1,(18,4)),x[...,522:576].unflatten(-1,(18,3))),dim=-1)
        return self.macro(inputs).flatten(-2),self.adaptive(torch.cat((context,centered),dim=-1)).squeeze(-1)


class DualCollisionForecastPolicy(nn.Module):
    input_features:int
    uses_custom_lasers:bool
    motion_delay_frames:int
    residual_stage:int
    prefix_policy_sha256:str
    trigger:float
    safe:float

    def __init__(self,checkpoint,identity,phases,trigger=.8,safe=.3):
        super().__init__()
        self.input_features=576;self.uses_custom_lasers=True;self.motion_delay_frames=1;self.residual_stage=7
        self.prefix_policy_sha256=str(identity);self.trigger=float(trigger);self.safe=float(safe)
        self.base=torch.jit.load(str(checkpoint),map_location='cpu').eval()
        for parameter in self.base.parameters():parameter.requires_grad_(False)
        self.head=DualCollisionHead(self.base.directions.detach().clone())
        self.register_buffer('allowed_phases',torch.tensor(phases,dtype=torch.long))
        self.register_buffer('action_indices',torch.arange(72))

    def active(self,features):
        return (features[...,167]>.5)&((features[...,8]>.5)|(features[...,11]>.5))&(
                phase_ids(features).unsqueeze(-1)==self.allowed_phases).any(-1)

    @torch.jit.export
    def risk_predictions(self,features):
        prior,_=self.base(features[...,:522])
        return self.head(features,prior)

    def choose(self,features,prior,macro,adaptive):
        same_shoot=(self.action_indices//2%2)==(prior.argmax(-1)//2%2).unsqueeze(-1)
        safe=same_shoot&(macro.sigmoid()<self.safe)
        intervene=self.active(features)&(adaptive.sigmoid()>self.trigger)&safe.any(-1)
        masked=prior.masked_fill(~safe,-1e6)
        return torch.where(intervene.unsqueeze(-1),masked,prior)

    def single(self,features):
        prior,value=self.base(features[...,:522]);macro,adaptive=self.head(features,prior)
        return self.choose(features,prior,macro,adaptive),value

    def forward(self,features):
        prior,value=self.base(features[...,:522])
        if not bool(self.active(features).any()):return prior,value
        macro,adaptive=self.head(features,prior)
        logits=self.choose(features,prior,macro,adaptive)
        if features.dim()==2:
            # Thresholds and the prior's shooting bit are discrete gates. An
            # internal near-boundary check preserves single-row semantics even
            # when the final score gap itself is large after masking.
            top=prior.topk(2,dim=-1).values
            boundary=(top[:,0]-top[:,1]<1e-4)|((adaptive.sigmoid()-self.trigger).abs()<1e-4)|(
                        (macro.sigmoid()-self.safe).abs().amin(-1)<1e-4)
            for i in range(features.size(0)):
                if bool(boundary[i]):
                    row,scalar=self.single(features[i]);logits[i]=row;value[i]=scalar
        return logits,value
