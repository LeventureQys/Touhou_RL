"""Fullending option values with a frozen continuation-policy fallback."""
import torch
from torch import nn

from tools.rl.v1373_telegraph_option_policy import TelegraphOptionPolicy


class FullReturnOptionPolicy(TelegraphOptionPolicy):
    terminal_advantage_margin: float
    uses_terminal_value: bool

    def __init__(self, reference, geometry_source, prior_source, margin=.1):
        super().__init__(reference)
        self.load_state_dict(torch.jit.load(str(geometry_source), map_location='cpu').state_dict())
        previous = self.scorer[-1]
        replacement = nn.Linear(64, 6)
        nn.init.zeros_(replacement.weight)
        nn.init.zeros_(replacement.bias)
        with torch.no_grad():
            replacement.weight[:5].copy_(previous.weight)
            replacement.bias[:5].copy_(previous.bias)
        self.scorer[-1] = replacement
        self.prior_policy = torch.jit.load(str(prior_source), map_location='cpu').eval()
        for p in self.prior_policy.parameters():
            p.requires_grad_(False)
        self.terminal_advantage_margin = margin
        self.uses_terminal_value = True

    @torch.jit.export
    def option_logits(self, features, prior):
        behavior, _ = self.prior_policy.option_logits(features, prior)
        heads, _ = self.predict_heads(features, prior)
        q_logits = heads[..., 5]
        q = q_logits.sigmoid()
        chosen = behavior.argmax(-1)
        baseline_value = q.gather(-1, chosen.unsqueeze(-1)).squeeze(-1)
        advantage = q.amax(-1) - baseline_value
        use_value = advantage > self.terminal_advantage_margin
        scored = torch.where(use_value.unsqueeze(-1), q_logits, behavior)
        # Preserve originalPhi before6B. This is part of the frozen policy,
        # not a resource edit, cached future or per-seed policy selection.
        active = (features[..., 167] > .5) & (features[..., 3] == 0) & ((features[..., 8] > .5) | (features[..., 11] > .5))
        fallback = torch.zeros_like(scored) - 100.
        fallback[..., 0] = 0.
        return torch.where(active.unsqueeze(-1), scored, fallback), baseline_value
