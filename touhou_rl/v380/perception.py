"""Spatial perception for v3.8.0: keep small bullets and the player's neighbourhood.

The 2026-11 review's X4 says a readable pixel probe does not prove the *policy's*
features carry the relation.  So the encoder here is not a frozen backbone and
not a global-pool-only CNN: it keeps a feature map at 1/4 resolution (≈1 native
pixel per cell at 384×448) and exposes both that map and a pooled vector.  Small
bullets (3–6 px) survive the first two downsamples; the map is what the conv
recurrence runs on.

Nothing here is trained or claimed to work; the module is a shape-and-invariant
tested building block.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn


def _group_norm(channels: int) -> nn.GroupNorm:
    """Batch-independent norm: batch sizes of 1 are normal for this project."""
    groups = 8
    while channels % groups != 0 and groups > 1:
        groups //= 2
    return nn.GroupNorm(groups, channels)


class ResidualBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_channels, out_channels, 3, stride=stride, padding=1, bias=False
        )
        self.norm1 = _group_norm(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False)
        self.norm2 = _group_norm(out_channels)
        self.skip = (
            nn.Identity()
            if stride == 1 and in_channels == out_channels
            else nn.Conv2d(in_channels, out_channels, 1, stride=stride, bias=False)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.silu(self.norm1(self.conv1(x)))
        out = self.norm2(self.conv2(out))
        return F.silu(out + self.skip(x))


@dataclass(frozen=True)
class EncoderConfig:
    in_channels: int = 3
    width: int = 32
    #: Residual blocks *after* the two downsampling stages (the map stays at /4).
    depth: int = 3
    pooled_dim: int = 256

    def validate(self) -> None:
        if self.in_channels < 1 or self.width < 8:
            raise ValueError("in_channels >= 1 and width >= 8 are required")
        if self.depth not in (1, 2, 3, 4):
            raise ValueError("depth must be 1, 2, 3 or 4")


class SpatialEncoder(nn.Module):
    """Playfield image -> (feature map at /4, pooled vector).

    The first convolution strides by 2 immediately.  Keeping a 32-channel
    activation at full 448x384 resolution is what made BPTT exceed this GPU's
    memory in the v1 smoke test (16.9 GB peak for B=4,T=16); the /4 map that the
    conv recurrence runs on is unchanged by that decision, and a 3-px bullet is
    still ~1-2 cells wide there.
    """

    def __init__(self, config: EncoderConfig | None = None) -> None:
        super().__init__()
        self.config = config or EncoderConfig()
        self.config.validate()
        width = self.config.width
        self.stem = nn.Sequential(
            nn.Conv2d(self.config.in_channels, width // 2, 3, stride=2, padding=1, bias=False),
            _group_norm(width // 2),
            nn.SiLU(inplace=True),
        )
        blocks: list[nn.Module] = [ResidualBlock(width // 2, width, stride=2)]
        for _ in range(self.config.depth - 1):
            blocks.append(ResidualBlock(width, width, stride=1))
        self.trunk = nn.Sequential(*blocks)
        self.map_channels = width
        self.pool = nn.Sequential(
            nn.Conv2d(self.map_channels, self.config.pooled_dim, 1, bias=False),
            _group_norm(self.config.pooled_dim),
            nn.SiLU(inplace=True),
        )

    def forward(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """``images`` ``[B|B*T, C, H, W]`` in ``[0, 1]``."""
        if images.ndim != 4:
            raise ValueError(f"expected [N,C,H,W], got {tuple(images.shape)}")
        feature_map = self.trunk(self.stem(images))
        pooled = F.adaptive_avg_pool2d(self.pool(feature_map), 1).flatten(1)
        return feature_map, pooled


class ConvGRU(nn.Module):
    """Gated recurrent update on a feature map (spatial memory, no flattening)."""

    def __init__(self, channels: int, kernel_size: int = 3) -> None:
        super().__init__()
        if channels < 1:
            raise ValueError("channels must be >= 1")
        padding = kernel_size // 2
        self.channels = channels
        self.gates = nn.Conv2d(
            channels * 2, channels * 2, kernel_size, padding=padding
        )
        self.candidate = nn.Conv2d(
            channels * 2, channels, kernel_size, padding=padding
        )

    def initial(
        self, batch: int, size: tuple[int, int], *, device=None, dtype=None
    ) -> torch.Tensor:
        return torch.zeros(
            batch, self.channels, size[0], size[1], device=device, dtype=dtype
        )

    def forward(self, x: torch.Tensor, hidden: torch.Tensor) -> torch.Tensor:
        if x.shape != hidden.shape:
            raise ValueError(
                f"feature map {tuple(x.shape)} and hidden {tuple(hidden.shape)} differ"
            )
        reset, update = self.gates(torch.cat([x, hidden], dim=1)).chunk(2, dim=1)
        reset = torch.sigmoid(reset)
        update = torch.sigmoid(update)
        candidate = torch.tanh(self.candidate(torch.cat([x, reset * hidden], dim=1)))
        return (1.0 - update) * hidden + update * candidate

    def reset_rows(self, hidden: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Zero the hidden state where ``mask`` is true (episode/window start)."""
        if mask.ndim != 1 or mask.shape[0] != hidden.shape[0]:
            raise ValueError("mask must have one entry per batch row")
        keep = (1.0 - mask.to(hidden.dtype)).view(-1, 1, 1, 1)
        return hidden * keep
