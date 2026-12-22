"""Original-frame spatial/hand supervision and displacement (not Hz-derived velocity)."""

import torch
import torch.nn.functional as F

from .models.spatial_refinement import project


def hand_local(pose):
    hands = pose[..., 15:, :].reshape(*pose.shape[:-2], 2, 21, 3)
    return hands - hands[..., :1, :]


def projected_boxes(target, valid, K):
    uv = project(target.float(), K.float())[:, 15:].reshape(-1, 2, 21, 2)
    mask = valid[:, 15:].reshape(-1, 2, 21) & torch.isfinite(uv).all(-1)
    lo = uv.masked_fill(~mask[..., None], float("inf")).amin(2)
    hi = uv.masked_fill(~mask[..., None], -float("inf")).amax(2)
    good = mask.any(-1)
    box = torch.cat((lo, hi), -1)
    box = torch.where(good[..., None], box, torch.zeros_like(box))
    return box, good, uv, mask


def box_iou(a, b):
    area = box_area
    size = (
        torch.minimum(a[..., 2:], b[..., 2:]) - torch.maximum(a[..., :2], b[..., :2])
    ).clamp_min(0)
    intersect = size[..., 0] * size[..., 1]
    return intersect / (area(a) + area(b) - intersect).clamp_min(1e-8)


def box_area(box):
    size = (box[..., 2:] - box[..., :2]).clamp_min(0)
    return size[..., 0] * size[..., 1]


def interval_error(output, batch):
    p, q = output["pose"], batch["target"]
    anchor_time = torch.as_tensor(
        batch["rgb_ids"], device=p.device, dtype=torch.float64
    )[batch["rgb_lookup"][:, 1]]
    real = batch["time_valid"].nonzero().flatten()
    slots = torch.searchsorted(batch["timestamps"][real], anchor_time).clamp_max(
        len(real) - 1
    )
    indices = real[slots]
    available = (batch["timestamps"][indices] - anchor_time).abs() < 1e-9
    mask = (
        batch["valid"]
        & batch["valid"][indices]
        & batch["owned"][:, None]
        & available[:, None]
        & ~batch["rgb_aligned"][:, None]
    )
    error = ((p - p[indices]) - (q - q[indices])).norm(dim=-1)
    return error, mask


def increment_error(output, batch):
    dt = (batch["timestamps"][1:] - batch["timestamps"][:-1]).float()
    good = dt == 1
    mask = (
        batch["valid"][1:]
        & batch["valid"][:-1]
        & batch["owned"][1:, None]
        & batch["time_valid"][:-1, None]
        & good[:, None]
    )
    error = (
        (output["pose"][1:] - output["pose"][:-1])
        - (batch["target"][1:] - batch["target"][:-1])
    ).norm(dim=-1)
    return error, mask


def joint_loss(output, batch):
    def masked_mean(value, mask):
        # Per-time valid-joint mean, normalized by owned targets, including short tails.
        value, mask = value.flatten(1), mask.flatten(1)
        per_time = value.masked_fill(~mask, 0).sum(1) / mask.sum(1).clamp_min(1)
        return per_time.sum() / batch["owned"].sum().clamp_min(1)

    pred, target = output["pose"].float(), batch["target"].float()
    mask = batch["valid"] & batch["owned"][:, None]
    local_mask = mask[:, 15:].reshape(-1, 2, 21)
    local_mask = local_mask & local_mask[:, :, :1]
    local = hand_local(target)
    terms = {
        "absolute": masked_mean((pred - target).norm(dim=-1) / 0.05, mask),
        "hand": masked_mean((hand_local(pred) - local).norm(dim=-1) / 0.02, local_mask),
        "coarse": masked_mean(
            (output["coarse_hand"] - local).norm(dim=-1) / 0.02, local_mask
        ),
    }
    rm = batch["rgb_valid"] & batch["rgb_owned"][:, None]
    rhm = rm[:, 15:].reshape(-1, 2, 21)
    rhm = rhm & rhm[:, :, :1]
    terms["rgb"] = masked_mean(
        (output["rgb_pose"] - batch["rgb_target"]).norm(dim=-1) / 0.05, rm
    )
    terms["rgb"] = terms["rgb"] + masked_mean(
        (hand_local(output["rgb_pose"]) - hand_local(batch["rgb_target"])).norm(dim=-1)
        / 0.02,
        rhm,
    )
    err, valid = interval_error(output, batch)
    terms["interval"] = masked_mean(err / 0.01, valid)
    err, valid = increment_error(output, batch)
    terms["increment"] = masked_mean(err / 0.01, valid)
    parent = torch.tensor(
        [0, 1, 2, 3, 0, 5, 6, 7, 0, 9, 10, 11, 0, 13, 14, 15, 0, 17, 18, 19],
        device=pred.device,
    )
    hp, hq = hand_local(pred), local
    bone_err = (
        (hp[:, :, 1:] - hp[:, :, parent]).norm(dim=-1)
        - (hq[:, :, 1:] - hq[:, :, parent]).norm(dim=-1)
    ).abs()
    terms["bone"] = masked_mean(
        bone_err / 0.01, local_mask[:, :, 1:] & local_mask[:, :, parent]
    )
    gtbox, good, _, _ = projected_boxes(target, batch["valid"], output["K"])
    good = good & batch["owned"][:, None]
    target_center = (gtbox[..., :2] + gtbox[..., 2:]) / 2
    centers = (output["centers"] - target_center).abs().sum(-1)
    boxes = (output["boxes"] - gtbox).abs().mean(-1)
    heat = output["heatmaps"].float()
    h, w = heat.shape[-2:]
    y, x = torch.meshgrid(
        (torch.arange(h, device=pred.device) + 0.5) / h,
        (torch.arange(w, device=pred.device) + 0.5) / w,
        indexing="ij",
    )
    grid = torch.stack((x, y), -1)[None, None]
    sigma = ((gtbox[..., 2:] - gtbox[..., :2]) * 0.5).clamp(0.04, 0.4)
    target_heat = (
        -0.5
        * ((grid - target_center[:, :, None, None]) / sigma[:, :, None, None])
        .square()
        .sum(-1)
    ).exp()
    target_heat = target_heat / target_heat.sum((-2, -1), keepdim=True).clamp_min(1e-12)
    heat_kl = (
        target_heat * (target_heat.clamp_min(1e-8).log() - heat.clamp_min(1e-8).log())
    ).sum((-2, -1))
    with torch.autocast(pred.device.type, enabled=False):
        confidence = F.binary_cross_entropy(
            output["confidence"].float().clamp(1e-5, 1 - 1e-5),
            box_iou(output["boxes"].detach(), gtbox).detach().float(),
            reduction="none",
        )
    terms["roi"] = masked_mean(centers + boxes + 0.1 * confidence + 0.1 * heat_kl, good)
    weights = {
        "absolute": 1.0,
        "hand": 1.0,
        "coarse": 0.2,
        "rgb": 0.5,
        "interval": 0.5,
        "increment": 0.2,
        "bone": 0.05,
        "roi": 0.1,
    }
    total = sum(terms[k] * weight for k, weight in weights.items())
    return total, terms
