"""Anatomically guided spatial attention, shared by body and hand tokens."""

import torch
from torch import nn


class SpatialJointTokens(nn.Module):
    def __init__(self, channels, joints):
        super().__init__()
        self.heatmaps = nn.Conv2d(channels, joints, 1)

    def forward(self, features, locations):
        _, _, h, w = features.shape
        logits = self.heatmaps(features)
        with torch.autocast(features.device.type, enabled=False):
            y, x = torch.meshgrid(
                (torch.arange(h, device=features.device) + 0.5) / h,
                (torch.arange(w, device=features.device) + 0.5) / w,
                indexing="ij",
            )
            grid = torch.stack((x, y), -1).reshape(1, 1, h * w, 2)
            prior = -0.5 * (
                (grid - locations.float().clamp(-1, 2)[:, :, None]) / 0.20
            ).square().sum(-1)
            attention = (prior + logits.float().flatten(2)).softmax(-1)
            return attention @ features.float().flatten(2).transpose(1, 2)
