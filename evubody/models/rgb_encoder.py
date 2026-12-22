"""Spatial RGB encoder."""

from __future__ import annotations

from torch import nn


def _groups(channels: int) -> int:
    for value in (8, 4, 2, 1):
        if channels % value == 0:
            return value
    return 1


class ConvBlock(nn.Sequential):
    def __init__(self, in_channels: int, out_channels: int, stride: int) -> None:
        super().__init__(
            nn.Conv2d(
                in_channels, out_channels, 3, stride=stride, padding=1, bias=False
            ),
            nn.GroupNorm(_groups(out_channels), out_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.GroupNorm(_groups(out_channels), out_channels),
            nn.SiLU(inplace=True),
        )


class RGBEncoder(nn.Module):
    """Stride-8 CNN shared by previous and current RGB frames."""

    def __init__(self, feature_dim: int = 128) -> None:
        super().__init__()
        quarter = max(feature_dim // 4, 16)
        half = max(feature_dim // 2, 32)
        self.encoder = nn.Sequential(
            ConvBlock(3, quarter, 2),
            ConvBlock(quarter, half, 2),
            ConvBlock(half, feature_dim, 2),
        )
