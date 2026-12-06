"""Use float64 gate arithmetic while retaining float32 experts and sampling."""
import torch
from tools.rl.v1300_binary_campaign_policy import BinaryCampaignPolicy


class StableBinaryCampaignPolicy(BinaryCampaignPolicy):
    def __init__(self,seed_policy,binary_temperature=2.):
        super().__init__(seed_policy,binary_temperature)
        self.context.double();self.classifier.double()
        self.value_context.double();self.critic.double()

    def components(self,features):
        prior,_=self.base(features[...,:522])
        proposed=self.inner.action_logits(features,prior)
        prior64,proposed64=prior.double(),proposed.double()
        relative=(proposed64-proposed64.amax(-1,keepdim=True)).clamp(-16,0)/8
        score=self.classifier(torch.cat((self.context(features.double(),prior64),relative),dim=-1)).squeeze(-1)
        return prior64,proposed64,relative,score

    @torch.jit.export
    def estimate_value(self,features):
        prior,proposed,relative,score=self.components(features)
        value=self.critic(torch.cat((self.value_context(features.double(),prior),relative),dim=-1)).squeeze(-1).sigmoid()
        return value.float()

    def forward(self,features):
        logits,value,prior,proposed,score=self.raw(features)
        if features.dim()==2:
            top=prior.topk(2,dim=-1).values;alternative=proposed.topk(2,dim=-1).values
            boundary=(top[:,0]-top[:,1]<1e-4)|(alternative[:,0]-alternative[:,1]<1e-4)|((score.sigmoid()-self.seed_threshold).abs()<1e-4)
            for i in range(features.size(0)):
                if bool(boundary[i]):
                    one,onevalue,_,_,_=self.raw(features[i])
                    logits[i],value[i]=one,onevalue
        # Preserve the original float32 multinomial generator/recording semantics.
        return logits.float(),value.float()
