"""Train CUDA heads using CPU canonical frozen-expert results at near ties."""
import torch
from tools.rl.v1320_sparse_binary_policy import SparseBinaryCampaignPolicy


class CPUCanonicalTrainingPolicy(SparseBinaryCampaignPolicy):
    def configure_cpu_experts(self, initial_path):
        cpu = torch.jit.load(str(initial_path), map_location='cpu').eval()
        for parameter in cpu.parameters():
            parameter.requires_grad_(False)
        # This fixed training executor is deliberately outside registered
        # modules, so .cuda() cannot move its frozen CPU arithmetic to CUDA.
        object.__setattr__(self, '_canonical_cpu_experts', cpu)

    def cached_raw(self, features, prior, proposed):
        relative = (proposed - proposed.amax(-1, keepdim=True)).clamp(-16, 0) / 8
        score = self.classifier(torch.cat((self.context(features, prior), relative), -1)).squeeze(-1)
        gate = (score - self.gate_cutoff) / self.binary_temperature
        direction = torch.where(score.sigmoid() > self.seed_threshold, torch.ones_like(gate), -torch.ones_like(gate))
        gate = torch.where(gate.abs() < 1e-5, direction * 1e-5, gate)
        a, b = prior.argmax(-1, keepdim=True), proposed.argmax(-1, keepdim=True)
        reference = torch.full_like(prior, -1e9).scatter(-1, a, torch.nn.functional.logsigmoid(-gate).unsqueeze(-1))
        correction = torch.full_like(prior, -1e9).scatter(-1, b, torch.nn.functional.logsigmoid(gate).unsqueeze(-1))
        mixed = torch.logaddexp(reference, correction)
        fixed = torch.full_like(prior, -1e9).scatter(-1, a, torch.zeros_like(gate).unsqueeze(-1))
        logits = torch.where(self.inner.active(features).unsqueeze(-1), mixed, fixed)
        value = self.critic(torch.cat((self.value_context(features, prior), relative), -1)).squeeze(-1).sigmoid()
        return logits, value, score

    def forward(self, features):
        if not features.is_cuda:
            return super().forward(features)
        single = features.dim() == 1
        values = features.unsqueeze(0) if single else features
        with torch.no_grad():
            prior = self.base(values[..., :522])[0]
            proposed = self.inner.action_logits(values, prior)
            pa, pb = prior.topk(2, dim=-1).values, proposed.topk(2, dim=-1).values
            expert_boundary = (pa[:, 0] - pa[:, 1] < 1e-4) | (pb[:, 0] - pb[:, 1] < 1e-4)
            prior, proposed = prior.clone(), proposed.clone()
            cpu = self._canonical_cpu_experts
            for i in torch.nonzero(expert_boundary).flatten().tolist():
                row = values[i].cpu()
                p = cpu.base(row[:522])[0]
                q = cpu.inner.action_logits(row, p)
                prior[i], proposed[i] = p.to(values.device), q.to(values.device)
        logits, value, score = self.cached_raw(values, prior, proposed)
        logits, value = logits.clone(), value.clone()
        boundary = expert_boundary | ((score.sigmoid() - self.seed_threshold).abs() < 1e-4)
        for i in torch.nonzero(boundary).flatten().tolist():
            one, onevalue, _ = self.cached_raw(values[i], prior[i], proposed[i])
            logits[i], value[i] = one, onevalue
        return (logits[0], value[0]) if single else (logits, value)
