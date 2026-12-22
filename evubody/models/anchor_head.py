"""Spatial body anchor, supervised hand boxes and shared ROI hand decoder."""

import torch
import torch.nn.functional as F
from torch import nn

from .kinematic_merge import merge_body_hands


def roi_pool(feature, boxes, size=4):
    # Differentiable ROI sampling in normalized image coordinates (align_corners=False).
    t = (torch.arange(size, device=feature.device, dtype=feature.dtype) + 0.5) / size
    yy, xx = torch.meshgrid(t, t, indexing="ij")
    unit = torch.stack((xx, yy), -1)[None, None]
    grid = (
        boxes[:, :, :2, None, None].permute(0, 1, 3, 4, 2)
        + unit * (boxes[:, :, 2:] - boxes[:, :, :2])[:, :, None, None]
    )
    batch, sides = boxes.shape[:2]
    return F.grid_sample(
        feature[:, None]
        .expand(-1, sides, -1, -1, -1)
        .reshape(batch * sides, *feature.shape[1:]),
        grid.reshape(batch * sides, size, size, 2) * 2 - 1,
        align_corners=False,
    ).reshape(batch, sides, feature.shape[1], size, size)


class AnchorHead(nn.Module):
    def __init__(self, feature_dim=128, body_joints=15, hand_joints=21):
        super().__init__()
        self.body_joints = body_joints
        self.hand_joints = hand_joints
        hidden = feature_dim * 2
        self.spatial = nn.Sequential(
            nn.Flatten(), nn.Linear(feature_dim * 16, hidden), nn.SiLU()
        )
        self.body = nn.Linear(hidden, body_joints * 3)
        self.box = nn.Linear(hidden, 8)
        self.side_embedding = nn.Embedding(2, feature_dim // 4)
        self.hand = nn.Sequential(
            nn.Linear(feature_dim * 16 + feature_dim // 4, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hand_joints * 3),
        )
        nn.init.zeros_(self.body.bias)
        with torch.no_grad():
            self.body.bias.reshape(-1, 3)[:, 2] = 1.0

    def forward(self, feature):
        spatial = self.spatial(F.adaptive_avg_pool2d(feature, 4))
        body = self.body(spatial).reshape(-1, self.body_joints, 3)
        raw = self.box(spatial).reshape(-1, 2, 4)
        center = raw[:, :, :2].sigmoid()
        size = 0.1 + 0.7 * raw[:, :, 2:].sigmoid()
        boxes = torch.cat((center - size / 2, center + size / 2), -1)
        rois = roi_pool(feature, boxes)
        hands = []
        for side in range(2):
            emb = self.side_embedding(
                torch.full(
                    (len(feature),), side, device=feature.device, dtype=torch.long
                )
            )
            hands.append(
                self.hand(torch.cat((rois[:, side].flatten(1), emb), 1)).reshape(
                    -1, self.hand_joints, 3
                )
                * 0.1
            )
        pose, left, right = merge_body_hands(body, *hands)
        return pose, left, right, boxes
