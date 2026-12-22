"""Pretrained spatial RGB refinement with calibrated 2.5D geometry."""

import torch
import torch.nn.functional as F
from torch import nn

from .kinematic_merge import enforce_wrist_consistency
from .vit import ViT


def project(pose, K):
    uvw = pose @ K.transpose(-1, -2)
    return uvw[..., :2] / uvw[..., 2:].clamp_min(1e-5)


def unproject(uv, depth, K):
    y = (uv[..., 1] - K[:, None, 1, 2]) / K[:, None, 1, 1]
    x = (uv[..., 0] - K[:, None, 0, 2] - K[:, None, 0, 1] * y) / K[:, None, 0, 0]
    return torch.stack((x * depth, y * depth, depth), -1)


class SpatialRefinement(nn.Module):
    def __init__(self, rgb_microbatch=4):
        super().__init__()
        self.rgb_microbatch = rgb_microbatch
        self.backbone = ViT()
        self.vit_adapters = nn.ModuleList(
            [nn.Conv2d(1280, c, 1) for c in (128, 256, 512)]
        )
        self.lateral = nn.ModuleList([nn.Conv2d(c, 64, 1) for c in (128, 256, 512)])
        self.detail = nn.Sequential(
            nn.Conv2d(64, 64, 3, padding=1), nn.GroupNorm(8, 64), nn.SiLU()
        )
        self.heatmaps = nn.Conv2d(64, 57, 1)
        nn.init.zeros_(self.heatmaps.weight)
        nn.init.zeros_(self.heatmaps.bias)
        self.embedding = nn.Embedding(57, 32)
        self.offsets = nn.Sequential(
            nn.Linear(64 + 512 + 32, 128), nn.SiLU(), nn.Linear(128, 3)
        )
        nn.init.zeros_(self.offsets[-1].weight)
        nn.init.zeros_(self.offsets[-1].bias)
        self.register_buffer(
            "mean", torch.tensor([0.485, 0.456, 0.406])[None, :, None, None]
        )
        self.register_buffer(
            "std", torch.tensor([0.229, 0.224, 0.225])[None, :, None, None]
        )

    def forward(self, image, base, K):
        image = image * 0.5 + 0.5
        # Official SMPLest-X uses RGB [0,1], nearest resize, no ImageNet normalization.
        inputs = F.interpolate(image, size=(256, 192), mode="nearest")
        encoded = [self.backbone(x) for x in inputs.split(self.rgb_microbatch)]
        encoded = torch.cat(encoded)
        c2, c3, c4 = [
            F.interpolate(
                layer(encoded),
                size=(image.shape[-2] // stride, image.shape[-1] // stride),
                mode="bilinear",
                align_corners=False,
            )
            for layer, stride in zip(self.vit_adapters, (8, 16, 32))
        ]
        feature = self.detail(
            self.lateral[0](c2)
            + F.interpolate(
                self.lateral[1](c3),
                size=c2.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
            + F.interpolate(
                self.lateral[2](c4),
                size=c2.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
        )
        logits = self.heatmaps(feature)
        with torch.autocast(device_type=image.device.type, enabled=False):
            base = base.float()
            K = K.float()
            uv = project(base, K)
            height, width = feature.shape[-2:]
            yy, xx = torch.meshgrid(
                (torch.arange(height, device=image.device) + 0.5) / height,
                (torch.arange(width, device=image.device) + 0.5) / width,
                indexing="ij",
            )
            grid = torch.stack((xx, yy), -1).reshape(1, 1, height * width, 2)
            prior = -((grid - uv[:, :, None]) / 0.12).square().sum(-1) * 0.5
            reference = prior.softmax(-1)
            attention = (prior + logits.float().flatten(2)).softmax(-1)
            delta = ((attention - reference)[..., None] * grid).sum(-2)
            sampled = attention @ feature.float().flatten(2).transpose(1, 2)
            global_feature = c4.float().mean((-2, -1))[:, None].expand(-1, 57, -1)
            emb = self.embedding.weight[None].expand(len(image), -1, -1)
            correction = self.offsets(
                torch.cat((sampled, global_feature, emb), -1)
            ).tanh()
            uv = uv + delta + 0.15 * correction[..., :2]
            depth = (base[..., 2] + 0.25 * correction[..., 2]).clamp_min(0.1)
            pose = enforce_wrist_consistency(unproject(uv, depth, K), 15, 21)
            uv = project(pose, K)
            boxes = []
            for sl in (slice(15, 36), slice(36, 57)):
                lo = uv[:, sl].amin(1)
                hi = uv[:, sl].amax(1)
                center = (lo + hi) * 0.5
                size = ((hi - lo).amax(-1) * 1.6).clamp_min(0.12)
                boxes.append(
                    torch.cat(
                        (center - size[:, None] / 2, center + size[:, None] / 2), -1
                    ).clamp(-0.25, 1.25)
                )
        return pose, torch.stack(boxes, 1), feature, uv
