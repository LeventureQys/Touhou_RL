"""Actors for the 2026-12-09 Normal stability experiments (additive).

`PilotActor` (imported from the frozen NORM-L01 runtime) covers the Phi / fixed
option-17 / gate arms. `ShieldActor` adds a purely causal zero-Bomb defensive
override: at an eligible risk boundary it reads the observation's native 18x3
per-direction forecast block and holds a different direction for the normal
four-decision option window. It never queries native futures and never reads the
seed.
"""

from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tools.rl.v1541_west8_trigger_endings import REFERENCE


class ShieldActor(torch.nn.Module):
    """Deterministic per-direction risk shield inside the frozen 37-option decoder."""

    def __init__(self, threshold: float, gain: float, state3_option: int = 0):
        super().__init__()
        self.reference = torch.jit.load(str(REFERENCE), map_location="cpu").eval()
        self.input_features = 576
        self.option_count = 37
        self.commitment_steps = 4
        self.uses_custom_lasers = True
        self.motion_delay_frames = 1
        self.stage5_state3_ages = [85]
        self.state3_max_commits = 1
        self.threshold = float(threshold)
        self.gain = float(gain)
        self.state3_option = int(state3_option)

    @torch.jit.export
    def state3_logits(self, x: torch.Tensor, prior: torch.Tensor, age: int):
        scores = prior.new_full((37,), -1.0e4)
        scores[0] = 0.0
        if self.state3_option > 0 and age == 85:
            scores[self.state3_option] = 1.0
        return scores, scores[0]

    @torch.jit.export
    def option_logits(self, x: torch.Tensor, prior: torch.Tensor):
        scores = prior.new_full((37,), -1.0e4)
        scores[0] = 0.0
        margins = x[339:393].view(18, 3)[:, 0]
        candidate = int(prior.argmax()) // 4
        best = int(margins.argmax())
        own = margins[candidate]
        if own < self.threshold and margins[best] > own + self.gain:
            scores[1 + 2 * best] = 1.0
        return scores, scores[0]

    def forward(self, x: torch.Tensor):
        return self.option_logits(x, self.reference(x[..., :522])[0])


def build(path, arm, gate_scorer, shield=None):
    """Save one frozen actor; `shield=(threshold, gain)` selects the shield policy."""
    from tools.rl.normal_l01_runtime import PilotActor
    if shield is None:
        actor = PilotActor(arm, gate_scorer).eval()
    else:
        actor = ShieldActor(shield[0], shield[1], shield[2] if len(shield) > 2 else 0).eval()
    torch.jit.script(actor).save(str(path))
    return path
