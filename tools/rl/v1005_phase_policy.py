"""Phase-conditioned state policy initialized to an unchanged native394 actor."""

from pathlib import Path

import numpy as np
import torch
from torch import nn

from tools.rl.v904_logic_learning import VELOCITY


class PrefixPolicy(nn.Module):
    def __init__(self,source):
        super().__init__();self.inner=torch.jit.load(str(source),map_location='cpu').eval()
        for parameter in self.parameters():parameter.requires_grad_(False)

    def forward(self,features):return self.inner(features[...,:394].contiguous())


class PhaseContext(nn.Module):
    def __init__(self):
        super().__init__()
        self.phase_embedding=nn.Embedding(1024,16)
        self.layers=nn.Sequential(nn.Linear(531,128),nn.LayerNorm(128),nn.Tanh())

    def forward(self,features):
        phase=features[...,394:490].unflatten(-1,(4,24))
        indices=torch.round(phase[...,8]*512).long().clamp(0,1023)
        embedding=self.phase_embedding(indices)*phase[...,:1]
        inputs=torch.cat((features[...,:339],features[...,394:],embedding.flatten(-2)),dim=-1)
        return self.layers(inputs)


class PhasePolicy(nn.Module):
    input_features: int
    uses_custom_lasers: bool
    motion_delay_frames: int
    normalize_score: bool
    use_phase_features: bool

    def __init__(self,foundation,use_phase_features=True):
        super().__init__();self.input_features=522;self.uses_custom_lasers=True;self.motion_delay_frames=1;self.normalize_score=True
        self.use_phase_features=bool(use_phase_features)
        self.base=PrefixPolicy(foundation)
        self.context=PhaseContext()
        self.adjustment=nn.Sequential(nn.Linear(135,96),nn.Tanh(),nn.Linear(96,4))
        self.critic=nn.Sequential(nn.LayerNorm(522),nn.Linear(522,128),nn.Tanh(),nn.Linear(128,1))
        self.register_buffer('directions',torch.from_numpy(np.column_stack((VELOCITY/4,np.array([0.]*9+[1.]*9))).astype(np.float32)))
        self.register_buffer('candidate_indices',torch.arange(18))
        nn.init.zeros_(self.adjustment[-1].weight);nn.init.zeros_(self.adjustment[-1].bias)
        nn.init.zeros_(self.critic[-1].weight);nn.init.zeros_(self.critic[-1].bias)

    @torch.jit.export
    def learning_features(self,features):
        normalized=features.clone();normalized[...,7]=normalized[...,7]*.01
        if not self.use_phase_features:normalized[...,394:]=0
        return normalized

    @torch.jit.export
    def estimate_value(self,features):
        _,prior=self.base(features)
        return prior+self.critic(self.learning_features(features)).squeeze(-1)

    def forward(self,features):
        original,prior=self.base(features);learning=self.learning_features(features)
        candidates=features[...,339:393].unflatten(-1,(18,3))
        context=self.context(learning).unsqueeze(-2)+torch.zeros_like(candidates[...,:1])
        previous=(self.candidate_indices==(torch.round(features[...,12]*71).long()//4).unsqueeze(-1)).to(features.dtype)
        directions=self.directions+torch.zeros_like(candidates)
        delta=3*torch.tanh(self.adjustment(torch.cat((context,candidates,directions,previous.unsqueeze(-1)),dim=-1)))
        active=features[...,163:168].sum(-1,keepdim=True)*features[...,8:9]
        delta=delta*active.unsqueeze(-1)
        logits=original.unflatten(-1,(18,2,2))+delta[...,0].unsqueeze(-1).unsqueeze(-1)+delta[...,1:3].unsqueeze(-2)
        shooting=torch.stack((-delta[...,3],delta[...,3]),dim=-1).unsqueeze(-1)
        return (logits+shooting).flatten(-3),prior+self.critic(learning).squeeze(-1)


def export_phase(model,path):
    scripted=torch.jit.script(model.eval())
    with torch.no_grad():
        for shape in ((522,),(8,522)):
            x=torch.randn(shape)
            first=model(x);second=scripted(x)
            assert all(torch.allclose(a,b,atol=1e-5) for a,b in zip(first,second))
    scripted.save(str(path))
