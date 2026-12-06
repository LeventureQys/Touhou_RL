"""Preserve binary-policy outputs while making canonicalization autograd-safe."""
import torch
from tools.rl.v1300_binary_campaign_policy import BinaryCampaignPolicy


class TrainableBinaryCampaignPolicy(BinaryCampaignPolicy):
    def forward(self,features):
        logits,value,prior,proposed,score=self.raw(features)
        if features.dim()==2:
            # Sigmoid backward needs its original output; write canonical rows
            # into copies rather than into saved outputs of differentiable ops.
            logits=logits.clone();value=value.clone()
            top=prior.topk(2,dim=-1).values;alternative=proposed.topk(2,dim=-1).values
            boundary=(top[:,0]-top[:,1]<1e-4)|(alternative[:,0]-alternative[:,1]<1e-4)|((score.sigmoid()-self.seed_threshold).abs()<1e-4)
            for i in range(features.size(0)):
                if bool(boundary[i]):
                    one,onevalue,_,_,_=self.raw(features[i])
                    logits[i],value[i]=one,onevalue
        return logits,value
