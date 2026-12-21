"""Phase-scoped movement teachers and student for native Normal resource training."""

import torch
from torch import nn


def movement_window(features: torch.Tensor, include_lead: bool = False) -> torch.Tensor:
    """The currently owned 4B boss context and the player's movable state."""
    contexts = features[..., 394:490].unflatten(-1, (4, 24))
    bosses = (contexts[..., 0] > .5) & (contexts[..., 1] > .5)
    slot = bosses.long().argmax(-1, keepdim=True)
    phase = torch.round(contexts[..., 8].gather(-1, slot).squeeze(-1) * 512).long()
    in_phase = phase == 62
    if include_lead:
        in_phase = in_phase | (phase == 55)
    return (features[..., 164] > .5) & (features[..., 8] > .5) & bosses.any(-1) & in_phase


def movement_logits(logits: torch.Tensor) -> torch.Tensor:
    """Compare all movement choices with the current Phi shoot and Bomb bits."""
    buttons = (logits.argmax(-1) % 4).unsqueeze(-1).unsqueeze(-1)
    buttons = buttons.expand_as(logits.unflatten(-1, (18, 4))[..., :1])
    return logits.unflatten(-1, (18, 4)).gather(-1, buttons).squeeze(-1)


def apply_movement(logits: torch.Tensor, movement: torch.Tensor, active: torch.Tensor) -> torch.Tensor:
    original = logits.argmax(-1)
    action = movement * 4 + original % 4
    replace = (active & (action != original)).unsqueeze(-1)
    indices = action.unsqueeze(-1)
    forced = logits.scatter(-1, indices, logits.amax(-1, keepdim=True) + 1.)
    return torch.where(replace, forced, logits)


class PhaseMovementTeacher(nn.Module):
    input_features: int
    uses_custom_lasers: bool
    motion_delay_frames: int
    use_clearance: bool
    include_lead: bool

    def __init__(self, base, alternative, use_clearance=False, include_lead=False):
        super().__init__()
        self.input_features = 522
        self.uses_custom_lasers = True
        self.motion_delay_frames = 1
        self.base = base
        self.alternative = alternative
        self.use_clearance = use_clearance
        self.include_lead = include_lead

    def forward(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        logits, value = self.base(features)
        active = movement_window(features, self.include_lead)
        if not bool(active.any()):
            return logits, value
        if self.use_clearance:
            previous = (logits.argmax(-1) // 4).unsqueeze(-1)
            clearance = features[..., 339:393].unflatten(-1, (18, 3))[..., 0]
            original = clearance.gather(-1, previous)
            improvement = (clearance - original).clamp(0., 1.)
            active = active & (original.squeeze(-1) < .125)
            movement = (movement_logits(logits) + 4. * improvement).argmax(-1)
        else:
            alternatives, _ = self.alternative(features)
            movement = alternatives.argmax(-1) // 4
        return apply_movement(logits, movement, active), value


class PhaseMovementStudent(nn.Module):
    input_features: int
    uses_custom_lasers: bool
    motion_delay_frames: int
    include_lead: bool
    minimum_override_margin: float

    def __init__(self, base, include_lead=False, advisors=()):
        super().__init__()
        self.input_features = 522
        self.uses_custom_lasers = True
        self.motion_delay_frames = 1
        self.base = base
        self.include_lead = include_lead
        self.minimum_override_margin = 0.
        self.advisors = nn.ModuleList(advisors)
        self.head = nn.Sequential(nn.Linear(522, 128), nn.SiLU(), nn.Linear(128, 18))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def correction(self, features: torch.Tensor) -> torch.Tensor:
        # Exclude the score feature and bound extreme geometric features.
        local = features.clamp(-4., 4.)
        local = torch.cat((local[..., :7], torch.zeros_like(local[..., 7:8]), local[..., 8:]), -1)
        return 4. * torch.tanh(self.head(local))

    def supported_scores(self, features: torch.Tensor, original: torch.Tensor) -> torch.Tensor:
        scores = original + self.correction(features)
        if len(self.advisors) == 0:
            return scores
        allowed = torch.zeros_like(scores, dtype=torch.bool)
        allowed.scatter_(-1, original.argmax(-1, keepdim=True), True)
        for advisor in self.advisors:
            logits, _ = advisor(features)
            proposed = logits.argmax(-1, keepdim=True) // 4
            allowed.scatter_(-1, proposed, True)
        return scores.masked_fill(~allowed, -1.e9)

    def forward(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        logits, value = self.base(features)
        active = movement_window(features, self.include_lead)
        if not bool(active.any()):
            return logits, value
        original = movement_logits(logits)
        scores = self.supported_scores(features, original)
        current = original.argmax(-1, keepdim=True)
        preferred = scores.argmax(-1)
        gap = scores.amax(-1) - scores.gather(-1, current).squeeze(-1)
        return apply_movement(logits, preferred, active & (gap > self.minimum_override_margin)), value
