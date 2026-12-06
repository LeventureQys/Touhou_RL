"""A phase-local movement correction with current Boss-clock harmonics."""

import torch

from tools.rl.v1051_phase_linear_policy import PhaseLinearPolicy


class TemporalPhasePolicy(PhaseLinearPolicy):
    timescale_frames:float

    def __init__(self,checkpoint,identity,phase_id,timescale_frames):
        super().__init__(checkpoint,identity,phase_id)
        self.timescale_frames=float(timescale_frames)
        if self.timescale_frames<=0:raise ValueError('positive oscillator timescale required')

    def forward(self,features):
        original,_=self.base(features)
        candidates=features[...,339:393].unflatten(-1,(18,3))
        previous=(self.candidate_indices==(torch.round(features[...,12]*71).long()//4).unsqueeze(-1)).to(features.dtype)
        directions=self.directions+torch.zeros_like(candidates)
        inputs=torch.cat((candidates,directions,previous.unsqueeze(-1)),dim=-1)
        coefficients=torch.tanh(self.weights)*self.scales
        contexts=features[...,394:490].unflatten(-1,(4,24))
        bosses=(contexts[...,0]>.5)&(contexts[...,1]>.5)
        slot=bosses.to(torch.long).argmax(-1)
        ids=torch.round(contexts[...,8]*512).long()
        selected=ids.gather(-1,slot.unsqueeze(-1)).squeeze(-1)
        phase=(bosses.any(-1)&(selected==self.phase_id)).to(features.dtype).unsqueeze(-1)
        active=features[...,167:168]*features[...,8:9]*phase
        # bossTimer is a current owned field, not a future simulation or wall clock.
        clock=torch.round(contexts[...,5].gather(-1,slot.unsqueeze(-1)).squeeze(-1)*3600)
        angle=clock/self.timescale_frames
        lateral=coefficients[7]*torch.sin(angle)+coefficients[8]*torch.cos(angle)
        motion=((inputs*coefficients[:7]).sum(-1)+directions[...,0]*lateral.unsqueeze(-1))*active
        logits=original.unflatten(-1,(18,2,2))+motion.unsqueeze(-1).unsqueeze(-1)
        return logits.flatten(-3),self.estimate_value(features)
