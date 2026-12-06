"""Keep canonical single-row arithmetic with one batch boundary synchronization."""
import torch
from tools.rl.v1300_binary_campaign_policy import BinaryCampaignPolicy


class SparseBinaryCampaignPolicy(BinaryCampaignPolicy):
    def forward(self, features):
        logits, value, prior, proposed, score = self.raw(features)
        if features.dim() == 2:
            logits = logits.clone()
            value = value.clone()
            top = prior.topk(2, dim=-1).values
            alternative = proposed.topk(2, dim=-1).values
            boundary = ((top[:, 0] - top[:, 1] < 1e-4)
                        | (alternative[:, 0] - alternative[:, 1] < 1e-4)
                        | ((score.sigmoid() - self.seed_threshold).abs() < 1e-4))
            indices = torch.nonzero(boundary).flatten()
            for j in range(indices.size(0)):
                i = int(indices[j])
                one, onevalue, _, _, _ = self.raw(features[i])
                logits[i], value[i] = one, onevalue
        return logits, value
