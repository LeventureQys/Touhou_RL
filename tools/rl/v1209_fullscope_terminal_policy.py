"""Normalized timing for the complete6B action scope, including ordinary enemies."""
import torch
from tools.rl.v1204_normalized_terminal_policy import NormalizedTerminalPolicy


class FullScopeTerminalPolicy(NormalizedTerminalPolicy):
    def phase(self,features):
        contexts=features[...,394:490].unflatten(-1,(4,24));bosses=(contexts[...,0]>.5)&(contexts[...,1]>.5)
        slot=bosses.to(torch.long).argmax(-1)
        ids=torch.round(contexts[...,8]*512).long().gather(-1,slot.unsqueeze(-1)).squeeze(-1).clamp(0,1023)
        return torch.where((contexts[...,0]>.5).any(-1),ids,torch.zeros_like(ids))
