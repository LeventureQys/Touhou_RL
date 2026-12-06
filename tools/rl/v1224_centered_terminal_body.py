"""Remove the action-irrelevant common residual offset before bounded correction."""
import torch
from tools.rl.v1206_fullscope_terminal_body import FullScopeTerminalBody


class CenteredTerminalBody(FullScopeTerminalBody):
    def forward(self, features):
        prior, value = self.base(features)
        active = self.active(features)
        if not bool(active.any()):
            return prior, value
        normalized = features.clone()
        normalized[..., 7] *= .01
        normalized = normalized.clamp(-4, 4)
        residual = self.head(normalized, prior)
        residual = residual - residual.mean(-1, keepdim=True)
        delta = 16 * residual.tanh() * active.to(features.dtype).unsqueeze(-1) * self.gain
        return prior + delta, value
