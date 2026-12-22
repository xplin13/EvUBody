"""Body-guided local hand coordinate frames and wrist-consistent merge."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def _safe_normalize(value: torch.Tensor, fallback: torch.Tensor) -> torch.Tensor:
    norm = torch.linalg.vector_norm(value, dim=-1, keepdim=True)
    normalized = value / norm.clamp_min(1e-6)
    fallback = fallback.to(device=value.device, dtype=value.dtype).expand_as(value)
    return torch.where(norm > 1e-6, normalized, fallback)


def hand_frame(
    shoulder: torch.Tensor, elbow: torch.Tensor, wrist: torch.Tensor
) -> torch.Tensor:
    z_axis = _safe_normalize(wrist - elbow, torch.tensor([0.0, 0.0, 1.0]))
    reference = shoulder - elbow
    reference = reference - (reference * z_axis).sum(dim=-1, keepdim=True) * z_axis
    # Select the Cartesian axis least parallel to the forearm, then orthogonalize.
    fallback = F.one_hot(z_axis.abs().argmin(-1), 3).to(z_axis.dtype)
    fallback = fallback - (fallback * z_axis).sum(-1, keepdim=True) * z_axis
    fallback = F.normalize(fallback, dim=-1)
    x_axis = _safe_normalize(reference, fallback)
    y_axis = F.normalize(torch.cross(z_axis, x_axis, dim=-1), dim=-1)
    x_axis = F.normalize(torch.cross(y_axis, z_axis, dim=-1), dim=-1)
    return torch.stack((x_axis, y_axis, z_axis), dim=-1)


def local_to_global(
    local: torch.Tensor, frame: torch.Tensor, wrist: torch.Tensor
) -> torch.Tensor:
    return torch.einsum("bij,bkj->bki", frame, local) + wrist[:, None, :]


def merge_body_hands(
    body: torch.Tensor,
    left_local: torch.Tensor,
    right_local: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    left_frame = hand_frame(body[:, 5], body[:, 6], body[:, 7])
    right_frame = hand_frame(body[:, 8], body[:, 9], body[:, 10])
    left_local = left_local - left_local[:, :1]
    right_local = right_local - right_local[:, :1]
    left_global = local_to_global(left_local, left_frame, body[:, 7])
    right_global = local_to_global(right_local, right_frame, body[:, 10])
    return torch.cat((body, left_global, right_global), dim=1), left_local, right_local


def enforce_wrist_consistency(
    pose: torch.Tensor, body_joints: int, hand_joints: int
) -> torch.Tensor:
    body = pose[:, :body_joints]
    left = pose[:, body_joints : body_joints + hand_joints]
    right = pose[:, body_joints + hand_joints : body_joints + 2 * hand_joints]
    left = torch.cat((body[:, 7:8], left[:, 1:]), dim=1)
    right = torch.cat((body[:, 10:11], right[:, 1:]), dim=1)
    return torch.cat((body, left, right), dim=1)
