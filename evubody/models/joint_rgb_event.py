"""Single-stage visual fusion, native dynamic ROI and wrist-relative correction."""

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

from ..events import native_event_maps
from .anchor_head import AnchorHead
from .anchor_head import roi_pool as sample_roi
from .rgb_encoder import ConvBlock, RGBEncoder
from .spatial_refinement import SpatialRefinement, project
from .tokens import SpatialJointTokens


def roi_pool(feature, boxes, size):
    with torch.autocast(feature.device.type, enabled=False):
        return sample_roi(feature.float(), boxes.float(), size)


def expanded(boxes, factor):
    center = (boxes[..., :2] + boxes[..., 2:]) / 2
    size = (boxes[..., 2:] - boxes[..., :2]) * factor
    return torch.cat((center - size / 2, center + size / 2), -1)


class VisualFusion(nn.Module):
    def __init__(self, channels=128, radius=3):
        super().__init__()
        self.radius = radius
        self.match = nn.Conv2d(channels, 16, 1)
        self.offset = nn.Sequential(
            nn.Conv2d(channels * 2 + (2 * radius + 1) ** 2 + 12, 64, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(64, 2, 3, padding=1),
        )
        self.channel = nn.Sequential(
            nn.Linear(channels * 2 + 12, 64),
            nn.SiLU(),
            nn.Linear(64, channels * 2),
            nn.Sigmoid(),
        )
        self.spatial = nn.Sequential(
            nn.Conv2d(channels * 2, 2, 3, padding=1), nn.Sigmoid()
        )
        self.fuse = nn.Sequential(
            nn.Conv2d(channels * 2, channels, 1),
            nn.GroupNorm(8, channels),
            nn.SiLU(),
            nn.Conv2d(channels, channels, 3, padding=1),
        )
        nn.init.normal_(self.fuse[-1].weight, std=0.0001)
        nn.init.zeros_(self.fuse[-1].bias)

    def forward(self, rgb, event, quality):
        present = (event.detach().abs().sum((1, 2, 3)) > 0).to(rgb.dtype)
        n, _, h, w = rgb.shape
        a, b = (self.match(rgb), self.match(event))
        neighbors = F.unfold(a, 2 * self.radius + 1, padding=self.radius).reshape(
            n, 16, -1, h, w
        )
        cost = (neighbors * b[:, :, None]).sum(1) / 4
        q = quality[:, :, None, None].expand(-1, -1, h, w).to(rgb.dtype)
        offset = self.offset(torch.cat((rgb, event, cost, q), 1)).tanh() * (
            2 * self.radius / max(h, w)
        )
        y, x = torch.meshgrid(
            (torch.arange(h, device=rgb.device, dtype=rgb.dtype) + 0.5) / h,
            (torch.arange(w, device=rgb.device, dtype=rgb.dtype) + 0.5) / w,
            indexing="ij",
        )
        grid = torch.stack((x, y), -1)[None] * 2 - 1 + offset.permute(0, 2, 3, 1)
        with torch.autocast(rgb.device.type, enabled=False):
            aligned = F.grid_sample(rgb.float(), grid.float(), align_corners=False)
        channel = self.channel(
            torch.cat((rgb.mean((2, 3)), event.mean((2, 3)), quality), -1)
        ).to(rgb.dtype)
        aligned = aligned * channel[:, : rgb.shape[1], None, None]
        event = event * channel[:, rgb.shape[1] :, None, None]
        weights = self.spatial(torch.cat((aligned, event), 1))
        pair = torch.cat((aligned * weights[:, :1], event * weights[:, 1:]), 1)
        return rgb + present[:, None, None, None] * self.fuse(pair)


class JointRGBEvent(nn.Module):
    def __init__(self, time_chunk=4, rgb_microbatch=4):
        super().__init__()
        self.roi_size, self.time_chunk = (192, time_chunk)
        self.rgb_frame = RGBEncoder(128).encoder
        self.rgb_anchor = AnchorHead(128)
        self.rgb_detail = SpatialRefinement(rgb_microbatch)
        self.rgb_projection = nn.Conv2d(64, 128, 1)
        self.event_global = nn.Sequential(
            ConvBlock(12, 32, 2), ConvBlock(32, 64, 2), nn.Conv2d(64, 128, 1)
        )
        self.global_fusion = VisualFusion()
        self.event_hand = nn.Sequential(
            ConvBlock(12, 32, 2), ConvBlock(32, 64, 2), nn.Conv2d(64, 128, 1)
        )
        self.context_embedding = nn.Parameter(torch.zeros(1, 128, 1, 1))
        self.hand_fusion = VisualFusion()
        for branch in (self.event_global, self.event_hand):
            for module in branch.modules():
                if isinstance(module, nn.GroupNorm):
                    module.eps = 0.001
        locator_input = 128
        # The localization head supplies auxiliary supervision during training.
        self.locator = nn.Sequential(
            nn.Conv2d(locator_input, 64, 3, padding=1), nn.SiLU(), nn.Conv2d(64, 2, 1)
        )
        self.box_params = nn.Sequential(
            nn.Linear(locator_input + 2, 64), nn.SiLU(), nn.Linear(64, 6)
        )
        self.body_tokens = SpatialJointTokens(128, 15)
        self.hand_tokens = SpatialJointTokens(128, 21)
        self.embedding = nn.Embedding(57, 32)
        self.token_projection = nn.Linear(128 + 32 + 8, 128)
        self.spatial_attention = nn.TransformerEncoderLayer(
            128, 4, 256, dropout=0.0, batch_first=True, norm_first=True
        )
        self.temporal_attention = nn.TransformerEncoderLayer(
            128, 4, 256, dropout=0.0, batch_first=True, norm_first=True
        )
        self.body_head = nn.Sequential(nn.Linear(128, 64), nn.SiLU(), nn.Linear(64, 3))
        self.hand_head = nn.Sequential(nn.Linear(128, 64), nn.SiLU(), nn.Linear(64, 3))
        self.hand_geometry = nn.Linear(3, 128)
        self.hand_refiner = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                128, 4, 256, dropout=0.0, batch_first=True, norm_first=True
            ),
            2,
            enable_nested_tensor=False,
        )
        self.hand_correction = nn.Linear(128, 3)
        with torch.no_grad():
            for head in (self.body_head[-1], self.hand_head[-1], self.hand_correction):
                head.weight.mul_(0.001)
                head.bias.zero_()

    def rgb(self, images, K):
        low = self.rgb_frame(F.avg_pool2d(images * 2 - 1, 3))
        with torch.autocast(images.device.type, enabled=False):
            prior, _, _, _ = self.rgb_anchor(low.float())
        pose, _, detail, _ = self.rgb_detail(images * 2 - 1, prior, K)
        return (pose, self.rgb_projection(detail))

    def chunk(self, features, cur, K, native, age, period, image_quality, rgb_image):
        n = len(cur)
        uv = project(cur.float(), K.float())
        boxes = []
        for sl in (slice(15, 36), slice(36, 57)):
            lo, hi = (uv[:, sl].amin(1), uv[:, sl].amax(1))
            center = (lo + hi) / 2
            size = ((hi - lo).amax(-1, keepdim=True) * 1.5).clamp(0.1, 0.9)
            boxes.append(torch.cat((center - size / 2, center + size / 2), -1))
        rgb_boxes = torch.stack(boxes, 1)
        rgb_global = F.adaptive_avg_pool2d(features, (32, 32))
        present = (native.abs().sum((1, 2, 3)) > 0).float()
        eg = (
            self.event_global(F.interpolate(native, (128, 128), mode="area"))
            * present[:, None, None, None]
        )
        locator_features = rgb_global
        timing = torch.stack((age, period), -1)
        params = (
            self.box_params(torch.cat((locator_features.mean((2, 3)), timing), -1))
            .float()
            .reshape(n, 2, 3)
        )
        confidence = params[..., 2].sigmoid()
        event_boxes = rgb_boxes
        context_boxes = expanded(event_boxes, 1.75)
        quality = torch.cat(
            (
                image_quality,
                age[:, None],
                present[:, None],
                confidence.mean(-1, keepdim=True),
                cur.new_zeros(n, 6),
            ),
            -1,
        )
        global_fused = self.global_fusion(rgb_global, eg, quality)
        roi_feature_size = self.roi_size // 4
        rgb_hands = roi_pool(features, rgb_boxes, roi_feature_size).flatten(0, 1)
        raw_main = roi_pool(native, event_boxes, self.roi_size).flatten(0, 1)
        raw_context = roi_pool(native, context_boxes, 96).flatten(0, 1)
        main_present = (raw_main.abs().sum((1, 2, 3)) > 0).float()
        context_present = (raw_context.abs().sum((1, 2, 3)) > 0).float()
        eh = self.event_hand(raw_main) * main_present[:, None, None, None]
        ec = (self.event_hand(raw_context) + self.context_embedding) * context_present[
            :, None, None, None
        ]
        valid_region = roi_pool(
            native.new_ones(n, 1, *native.shape[-2:]), event_boxes, eh.shape[-1]
        ).flatten(0, 1)
        eh = (
            eh + F.interpolate(ec, eh.shape[-2:], mode="bilinear", align_corners=False)
        ) * valid_region
        pixels = roi_pool(rgb_image, rgb_boxes, 16).flatten(0, 1)
        local_quality = torch.stack(
            (
                pixels.mean((1, 2, 3)),
                (pixels < 0.03).float().mean((1, 2, 3)),
                (pixels > 0.97).float().mean((1, 2, 3)),
            ),
            -1,
        )
        delta_center = (
            event_boxes[..., :2]
            + event_boxes[..., 2:]
            - (rgb_boxes[..., :2] + rgb_boxes[..., 2:])
        ) / 2
        log_scale = (
            (
                (event_boxes[..., 2:] - event_boxes[..., :2])
                / (rgb_boxes[..., 2:] - rgb_boxes[..., :2]).clamp_min(0.01)
            )
            .clamp_min(0.01)
            .log()
        )
        counts = torch.stack(
            (raw_main[:, :4].mean((1, 2, 3)), raw_main[:, 6:10].mean((1, 2, 3))), -1
        )
        hand_quality = torch.cat(
            (
                local_quality,
                age[:, None].expand(-1, 2).reshape(-1, 1),
                torch.maximum(main_present, context_present)[:, None],
                confidence.reshape(-1, 1),
                delta_center.flatten(0, 1),
                log_scale.flatten(0, 1),
                counts,
            ),
            -1,
        )
        hand_fused = self.hand_fusion(rgb_hands, eh, hand_quality)
        hand_uv = torch.stack((uv[:, 15:36], uv[:, 36:57]), 1)
        local_uv = (hand_uv - event_boxes[:, :, None, :2]) / (
            event_boxes[:, :, None, 2:] - event_boxes[:, :, None, :2]
        ).clamp_min(0.01)
        body = self.body_tokens(global_fused, uv[:, :15])
        hand = self.hand_tokens(hand_fused, local_uv.flatten(0, 1)).reshape(n, 42, 128)
        visual = torch.cat((body, hand), 1)
        if not self.training:
            return visual
        logits = self.locator(locator_features).float()
        size = logits.shape[-1]
        axis = (torch.arange(size, device=cur.device) + 0.5) / size
        y, x = torch.meshgrid(axis, axis, indexing="ij")
        grid = torch.stack((x, y), -1)[None, None]
        ref = (rgb_boxes[..., :2] + rgb_boxes[..., 2:]) / 2
        prior = ((grid - ref[:, :, None, None]) / 0.25).square().sum(-1) / 2
        heat = (logits - prior).flatten(2).softmax(-1)
        center = (heat[..., None] * grid.reshape(1, 1, -1, 2)).sum(-2)
        return visual, event_boxes, confidence, center, heat.reshape_as(logits)

    def forward(self, batch):
        images, Kunique = (batch["images"], batch["K_unique"])
        rgb_pose, rgb_features = self.rgb(images, Kunique)
        lookup = batch["rgb_lookup"]
        prev, cur = (rgb_pose[lookup[:, 0]], rgb_pose[lookup[:, 1]])
        features, K = (rgb_features[lookup[:, 1]], Kunique[lookup[:, 1]])
        q = torch.stack(
            (
                images.mean((1, 2, 3)),
                (images < 0.03).float().mean((1, 2, 3)),
                (images > 0.97).float().mean((1, 2, 3)),
            ),
            -1,
        )[lookup[:, 1]]
        outputs = []
        for start in range(0, len(cur), self.time_chunk):
            end = min(start + self.time_chunk, len(cur))
            native = native_event_maps(batch, start, end)
            args = (
                features[start:end],
                cur[start:end],
                K[start:end],
                native,
                batch["age"][start:end],
                batch["period"][start:end],
                q[start:end],
                images[lookup[start:end, 1]],
            )
            if self.training:
                outputs.append(checkpoint(self.chunk, *args, use_reentrant=False))
            else:
                outputs.append(self.chunk(*args))
        if self.training:
            visual, boxes, confidence, centers, heatmaps = (
                torch.cat(parts) for parts in zip(*outputs)
            )
        else:
            visual = torch.cat(outputs)
        velocity = ((cur - prev) / batch["period"][:, None, None]).clamp(-0.1, 0.1)
        time = torch.stack((batch["age"], batch["period"]), -1)[:, None].expand(
            -1, 57, -1
        )
        embedding = self.embedding.weight[None].expand(len(cur), -1, -1)
        tokens = self.token_projection(
            torch.cat((visual, embedding, cur.float(), velocity.float(), time), -1)
        )
        tokens = self.spatial_attention(tokens)
        ids = torch.arange(len(cur), device=cur.device)
        mask = (
            (ids[None] > ids[:, None])
            | (ids[:, None] - ids[None] > 32)
            | ~batch["time_valid"][None]
        )
        mask.fill_diagonal_(False)
        tokens = self.temporal_attention(
            tokens.transpose(0, 1), src_mask=mask
        ).transpose(0, 1)
        body = cur[:, :15].float() + self.body_head(tokens[:, :15]).float()
        body = torch.cat((body[..., :2], body[..., 2:].clamp_min(0.05)), -1)
        hands = cur[:, 15:].reshape(-1, 2, 21, 3).float()
        hands = hands - hands[:, :, :1]
        coarse = hands + self.hand_head(tokens[:, 15:]).float().reshape(-1, 2, 21, 3)
        coarse = coarse - coarse[:, :, :1]
        ht = self.hand_refiner(
            tokens[:, 15:].reshape(-1, 21, 128)
            + self.hand_geometry(coarse.reshape(-1, 21, 3))
        )
        correction = self.hand_correction(ht).float().reshape(-1, 2, 21, 3)
        hands = coarse + correction - correction[:, :, :1]
        hands = hands + body[:, [7, 10], None]
        body = body.clone()
        body[:, 11] = hands[:, 0, [5, 9, 13, 17]].mean(1)
        body[:, 12] = hands[:, 1, [5, 9, 13, 17]].mean(1)
        pose = torch.cat((body, hands[:, 0], hands[:, 1]), 1)
        if self.training:
            return {
                "pose": pose,
                "coarse_hand": coarse,
                "rgb_pose": rgb_pose,
                "boxes": boxes,
                "confidence": confidence,
                "centers": centers,
                "heatmaps": heatmaps,
                "K": K,
            }
        return pose
