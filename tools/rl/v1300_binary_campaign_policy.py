"""Differentiable binary NN choice between frozen Phi and a learned action body."""
import math
import torch
from torch import nn
from tools.rl.v1258_wide_campaign_policy import GeometryContext
from tools.rl.v1263_expert_aware_policy import classifier


class BinaryCampaignPolicy(nn.Module):
    input_features: int
    uses_custom_lasers: bool
    motion_delay_frames: int
    residual_stage: int
    prefix_policy_sha256: str
    probability_value: bool
    seed_threshold: float
    gate_cutoff: float
    binary_temperature: float

    def __init__(self, seed_policy, binary_temperature=2.):
        super().__init__()
        seed = torch.jit.load(str(seed_policy), map_location='cpu').eval()
        assert seed.input_features == 576 and seed.residual_stage == 3
        self.inner = seed.inner
        self.base = self.inner.base
        for parameter in self.inner.parameters():
            parameter.requires_grad_(False)
        self.input_features = 576
        self.uses_custom_lasers = True
        self.motion_delay_frames = 1
        self.residual_stage = 3
        self.prefix_policy_sha256 = str(seed.prefix_policy_sha256)
        self.probability_value = True
        self.seed_threshold = float(seed.threshold)
        self.gate_cutoff = math.log(self.seed_threshold / (1-self.seed_threshold))
        self.binary_temperature = float(binary_temperature)
        self.context = GeometryContext()
        self.context.load_state_dict(seed.context.state_dict())
        self.classifier = classifier()
        self.classifier.load_state_dict(seed.classifier.state_dict())
        self.value_context = GeometryContext()
        self.value_context.load_state_dict(seed.context.state_dict())
        self.critic = nn.Sequential(nn.Linear(828,256), nn.LayerNorm(256), nn.SiLU(), nn.Linear(256,1))
        nn.init.zeros_(self.critic[-1].weight)
        nn.init.zeros_(self.critic[-1].bias)

    def components(self, features):
        prior, _ = self.base(features[...,:522])
        proposed = self.inner.action_logits(features, prior)
        relative = (proposed-proposed.amax(-1,keepdim=True)).clamp(-16,0)/8
        score = self.classifier(torch.cat((self.context(features,prior),relative),dim=-1)).squeeze(-1)
        return prior, proposed, relative, score

    @torch.jit.export
    def estimate_value(self, features):
        prior, proposed, relative, score = self.components(features)
        return self.critic(torch.cat((self.value_context(features,prior),relative),dim=-1)).squeeze(-1).sigmoid()

    def raw(self, features):
        prior, proposed, relative, score = self.components(features)
        gate = (score-self.gate_cutoff)/self.binary_temperature
        # Resolve sigmoid/float rounding at the original strict threshold.
        direction = torch.where(score.sigmoid()>self.seed_threshold, torch.ones_like(gate), -torch.ones_like(gate))
        gate = torch.where(gate.abs()<1e-5, direction*1e-5, gate)
        reference_action = prior.argmax(-1,keepdim=True)
        proposed_action = proposed.argmax(-1,keepdim=True)
        reference = torch.full_like(prior,-1e9).scatter(-1,reference_action,torch.nn.functional.logsigmoid(-gate).unsqueeze(-1))
        correction = torch.full_like(prior,-1e9).scatter(-1,proposed_action,torch.nn.functional.logsigmoid(gate).unsqueeze(-1))
        mixed = torch.logaddexp(reference,correction)
        fixed = torch.full_like(prior,-1e9).scatter(-1,reference_action,torch.zeros_like(gate).unsqueeze(-1))
        logits = torch.where(self.inner.active(features).unsqueeze(-1),mixed,fixed)
        value = self.critic(torch.cat((self.value_context(features,prior),relative),dim=-1)).squeeze(-1).sigmoid()
        return logits, value, prior, proposed, score

    def forward(self, features):
        logits, value, prior, proposed, score = self.raw(features)
        if features.dim()==2:
            top = prior.topk(2,dim=-1).values
            alternative = proposed.topk(2,dim=-1).values
            boundary = (top[:,0]-top[:,1]<1e-4)|(alternative[:,0]-alternative[:,1]<1e-4)|((score.sigmoid()-self.seed_threshold).abs()<1e-4)
            for i in range(features.size(0)):
                if bool(boundary[i]):
                    one, onevalue, _, _, _ = self.raw(features[i])
                    logits[i], value[i] = one, onevalue
        return logits, value
