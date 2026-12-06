"""Small current-native telegraph context on the shared geometric option NN."""
import torch
from torch import nn

from tools.rl.v1346_temporal_option_policy import TemporalOptionPolicy


class TelegraphContext(nn.Module):
    geometry_features: int

    def __init__(self, geometry, features):
        super().__init__()
        self.geometry_features = features
        self.geometry = geometry
        self.telegraph = nn.Sequential(nn.Linear(128, 32), nn.SiLU())
        self.fusion = nn.Linear(96, 64)
        # Initially exactly preserve the already trained geometry context.
        # Native current script/laser state can enter only through learning.
        nn.init.zeros_(self.fusion.weight)
        nn.init.zeros_(self.fusion.bias)
        with torch.no_grad():
            self.fusion.weight[:, :64].copy_(torch.eye(64))

    def forward(self, values):
        geometry = self.geometry(values[..., :self.geometry_features])
        native = self.telegraph(values[..., self.geometry_features:])
        return self.fusion(torch.cat((geometry, native), -1))


class TelegraphOptionPolicy(TemporalOptionPolicy):
    native_telegraph_features: int

    def __init__(self, reference, initial_geometry=None):
        super().__init__(reference)
        if initial_geometry is not None:
            self.load_state_dict(torch.jit.load(str(initial_geometry), map_location='cpu').state_dict())
        self.native_telegraph_features = 128
        size = self.context_indices.numel()
        self.context = TelegraphContext(self.context, size)
        self.context_indices = torch.cat((self.context_indices, torch.arange(394, 522)))
