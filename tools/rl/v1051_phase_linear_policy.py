"""Confine a learned correction to one currently observed6B script context."""

import torch

from tools.rl.v1038_terminal_linear_policy import TerminalLinearPolicy


class PhaseLinearPolicy(TerminalLinearPolicy):
    phase_id:int

    def __init__(self,checkpoint,identity,phase_id):
        super().__init__(checkpoint,identity)
        self.phase_id=int(phase_id)

    def forward(self,features):
        original,_=self.base(features)
        candidates=features[...,339:393].unflatten(-1,(18,3))
        previous=(self.candidate_indices==(torch.round(features[...,12]*71).long()//4).unsqueeze(-1)).to(features.dtype)
        inputs=torch.cat((candidates,self.directions+torch.zeros_like(candidates),previous.unsqueeze(-1)),dim=-1)
        coefficients=torch.tanh(self.weights)*self.scales
        contexts=features[...,394:490].unflatten(-1,(4,24))
        bosses=(contexts[...,0]>.5)&(contexts[...,1]>.5)
        slot=bosses.to(torch.long).argmax(-1)
        ids=torch.round(contexts[...,8]*512).long()
        selected=ids.gather(-1,slot.unsqueeze(-1)).squeeze(-1)
        phase=(bosses.any(-1)&(selected==self.phase_id)).to(features.dtype).unsqueeze(-1)
        active=features[...,167:168]*features[...,8:9]*phase
        motion=(inputs*coefficients[:7]).sum(-1)*active
        bomb=torch.stack((-coefficients[7],coefficients[7]))*active
        shoot=torch.stack((-coefficients[8],coefficients[8]))*active
        logits=original.unflatten(-1,(18,2,2))+motion.unsqueeze(-1).unsqueeze(-1)
        logits=logits+bomb.unsqueeze(-2).unsqueeze(-2)+shoot.unsqueeze(-2).unsqueeze(-1)
        return logits.flatten(-3),self.estimate_value(features)
