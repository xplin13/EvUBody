"""Run the RGB + events model on EvUBody."""

import argparse
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import load_file

from .data import clips, select
from .models.joint_rgb_event import JointRGBEvent


def load_model(checkpoint, subset, device):
    with safe_open(checkpoint, framework="pt", device="cpu") as weights:
        meta = weights.metadata() or {}
        if meta.get("subset") != subset.lower() or meta.get("model") != "EvUBody":
            raise ValueError(f"Expected the EvUBody {subset} checkpoint")
    with torch.device("meta"):
        model = JointRGBEvent()
    model.load_state_dict(load_file(checkpoint), strict=True, assign=True)
    return model.eval().requires_grad_(False).to(device)


@torch.inference_mode()
def predict(model, root, subset, row, device, clip_size, limit, bf16):
    poses, times = [], []
    for batch, count, pts in clips(root, subset, row, device, clip_size, limit):
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16):
            y = model(batch)[-count:].float().cpu().numpy()
        if y.shape != (count, 57, 3) or not np.isfinite(y).all():
            raise ValueError("Expected finite 57-joint poses")
        poses.append(y)
        times.append(pts)
    return np.concatenate(poses), np.concatenate(times)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data", type=Path, required=True, help="Dataset root containing metadata.json"
    )
    parser.add_argument("--subset", choices=["Interact", "OakInk2"], required=True)
    parser.add_argument(
        "--weights",
        type=Path,
        default=Path("checkpoints"),
        help="Root containing interact/ or oakink2/",
    )
    parser.add_argument("--output", type=Path, default=Path("outputs"))
    parser.add_argument("--sequence", help="Sequence ID from the subset manifest")
    parser.add_argument(
        "--frames", type=int, help="Limit a single run to the first N frames"
    )
    parser.add_argument("--clip-size", type=int, default=96)
    parser.add_argument(
        "--device",
        choices=["cuda", "cpu"],
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    parser.add_argument(
        "--bf16", action="store_true", help="Use BF16 autocast on a supported CUDA GPU"
    )
    args = parser.parse_args()
    if args.clip_size < 1 or (args.frames is not None and args.frames < 1):
        parser.error("Use positive sizes")
    if args.bf16 and (args.device != "cuda" or not torch.cuda.is_bf16_supported()):
        parser.error("--bf16 requires a CUDA device with BF16 support")
    row = select(args.data, args.subset, args.sequence)
    checkpoint = args.weights / args.subset.lower() / "model.safetensors"
    if not checkpoint.is_file():
        parser.error(f"Missing {checkpoint}. See the checkpoint setup in the README.")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error(
            "CUDA is unavailable. Use --device cpu or install a CUDA build of PyTorch."
        )
    device = torch.device(args.device)
    model = load_model(checkpoint, args.subset, device)
    out = args.output / args.subset
    out.mkdir(parents=True, exist_ok=True)
    name = row["sequence_id"]
    if not name or Path(name).name != name:
        raise ValueError("Invalid sequence name")
    pred, pts = predict(
        model,
        args.data,
        args.subset,
        row,
        device,
        args.clip_size,
        args.frames,
        args.bf16,
    )
    indices = np.arange(len(pred))
    path = out / (name + ".npz")
    np.savez_compressed(
        path,
        joints3d=pred,
        frame_index=indices,
        rgb_pts_us=pts,
        rgb_retained=indices % 3 == 0,
    )
    print(f"{path} ({len(pred)} frames)")


if __name__ == "__main__":
    main()
