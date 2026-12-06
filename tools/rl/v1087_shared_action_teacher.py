"""Share full-input corrections across movement geometry and current phases."""

from pathlib import Path
import sys

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import tools.rl.v1085_full_input_teacher_training as training


class SharedActionHead(nn.Module):
    def __init__(self, directions):
        super().__init__()
        self.phase_embedding = nn.Embedding(1024, 16)
        self.context = nn.Sequential(nn.Linear(130, 96), nn.Tanh())
        self.action = nn.Sequential(nn.Linear(107, 64), nn.Tanh(), nn.Linear(64, 4))
        self.register_buffer('directions', directions)
        self.register_buffer('candidate_indices', torch.arange(18))
        nn.init.zeros_(self.action[-1].weight)
        nn.init.zeros_(self.action[-1].bias)

    def forward(self, features, prior):
        contexts = features[..., 394:490].unflatten(-1, (4, 24))
        bosses = (contexts[..., 0] > .5) & (contexts[..., 1] > .5)
        slot = bosses.to(torch.long).argmax(-1)
        selected = contexts.gather(-2, slot.unsqueeze(-1).unsqueeze(-1).expand_as(contexts[..., :1, :])).squeeze(-2)
        phase = torch.round(selected[..., 8]*512).long().clamp(0, 1023)
        embedded = self.phase_embedding(phase)
        # Omit absolute frame phase and score. Retain physical state, input
        # pulse, current threats, owned timing and candidate-specific geometry.
        inputs = torch.cat((features[..., :6], features[..., 12:18], features[..., 20:44],
                            features[..., 140:160], features[..., 169:171], selected,
                            features[..., 490:522], embedded), dim=-1)
        context = self.context(inputs)
        candidates = features[..., 339:393].unflatten(-1, (18, 3))
        previous = self.candidate_indices == (torch.round(features[..., 12]*71).long()//4).unsqueeze(-1)
        directions = self.directions+torch.zeros_like(candidates)
        conditional = ((prior-prior.amax(-1, keepdim=True)).unflatten(-1, (18, 4)).clamp(-16, 0))/8
        repeated = context.unsqueeze(-2)+torch.zeros_like(candidates[..., :1])
        per_action = torch.cat((repeated, candidates, directions, previous.to(features.dtype).unsqueeze(-1), conditional), dim=-1)
        return self.action(per_action).flatten(-2)


class SharedFullInputPolicy(training.FullInputTeacherPolicy):
    def __init__(self, checkpoint, identity, phase_ids, examples, radius, use_support):
        super().__init__(checkpoint, identity, phase_ids, examples, radius, use_support)
        self.head = SharedActionHead(self.base.directions.detach().clone())

    @torch.jit.export
    def delta(self, features, prior):
        active = self.active(features)
        if not bool(active.any()):
            return torch.zeros_like(prior)
        if self.use_support:
            active = active & self.supported(features)
        normalized = features.clone()
        normalized[..., 7] *= .01
        normalized = normalized.clamp(-4, 4)
        return 16*torch.tanh(self.head(normalized, prior))*active.to(features.dtype).unsqueeze(-1)*self.gain

    def correction(self, features):
        prior, _ = self.base(features)
        return self.delta(features, prior)

    def forward(self, features):
        prior, value = self.base(features)
        return prior+self.delta(features, prior), value


if __name__ == '__main__':
    training.OUT = Path('.tmp_v1087_shared_action_teacher_20261130')
    training.EXTRA_SOURCES = ('tools/rl/v1087_shared_action_teacher.py',)
    training.FullInputTeacherPolicy = SharedFullInputPolicy
    training.main()
