"""Resource-neutral geometric/native risk predictor for held32 last-life control."""
import torch
from torch import nn

from tools.rl.v1373_telegraph_option_policy import TelegraphOptionPolicy


class CalibratedLastLifePolicy(TelegraphOptionPolicy):
    baseline_steps: int
    enabled: bool
    risk_threshold: float
    margin: float

    def __init__(self, reference, initial_geometry, enabled=True):
        super().__init__(reference, initial_geometry)
        # Safety labels concern collision, not the spare-life count. Remove
        # spare lives and cumulative deaths from risk context to prevent the
        # unobserved last-life count being an extrapolated safety shortcut.
        geometry_ids = self.context_indices[:-128]
        keep = (geometry_ids != 2) & (geometry_ids != 5)
        first = self.context.geometry[0]
        replacement = nn.Linear(int(keep.sum()), first.out_features)
        with torch.no_grad():
            replacement.weight.copy_(first.weight[:, keep])
            replacement.bias.copy_(first.bias)
        self.context.geometry[0] = replacement
        self.context.geometry_features = int(keep.sum())
        self.context_indices = torch.cat((geometry_ids[keep], self.context_indices[-128:]))
        self.commitment_steps = 16
        self.baseline_steps = 1
        self.enabled = enabled
        self.risk_threshold = .5
        self.margin = .1

    @torch.jit.export
    def active(self, features):
        return ((features[..., 167] > .5) & (features[..., 2] <= 0) & (features[..., 3] == 0)
            & ((features[..., 8] > .5) | (features[..., 11] > .5)))

    @torch.jit.export
    def option_logits(self, features, prior):
        fallback = torch.zeros_like(prior[..., :37]) - 100.
        fallback[..., 0] = 0.
        if not self.enabled:
            return fallback, torch.zeros_like(prior[..., 0])
        heads, value = self.predict_heads(features, prior)
        p8, p32, p96 = heads[..., 0].sigmoid(), heads[..., 1].sigmoid(), heads[..., 2].sigmoid()
        utility = p96 + .01 * p32 + .001 * p8 + .0001 * heads[..., 3].sigmoid() - .0001 * torch.nn.functional.softplus(heads[..., 4])
        intervene = self.active(features) & (p96[..., 0] < self.risk_threshold) & (p96.amax(-1) - p96[..., 0] > self.margin)
        return torch.where(intervene.unsqueeze(-1), utility, fallback), value
