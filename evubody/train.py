"""Train the joint RGB + events model on a public EvUBody train split."""

import argparse
import hashlib
import math
import random
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors.torch import load_file, save_file
from torch import nn

from .data import clips, manifest
from .loss import joint_loss
from .models.joint_rgb_event import JointRGBEvent


def initialize(args):
    if args.init:
        with torch.device("meta"):
            model = JointRGBEvent()
        model.load_state_dict(load_file(args.init), strict=True, assign=True)
    else:
        model = JointRGBEvent()
        if args.encoder:
            if args.encoder.suffix == ".safetensors":
                state = load_file(args.encoder)
            else:
                state = torch.load(
                    args.encoder, map_location="cpu", weights_only=True, mmap=True
                )
                for key in ("encoder", "network", "model", "state_dict"):
                    if key in state:
                        state = state[key]
                        break
            backbone = model.rgb_detail.backbone
            expected = backbone.state_dict()
            encoder = {}
            for key, value in state.items():
                key = key.removeprefix("module.")
                for prefix in ("encoder.", "backbone.", "rgb_detail.backbone."):
                    if key.startswith(prefix):
                        key = key[len(prefix) :]
                        break
                if key in expected:
                    encoder[key] = value
            backbone.load_state_dict(encoder, strict=True)
    model.to(args.device).train()
    if args.freeze_encoder:
        model.rgb_detail.backbone.requires_grad_(False).eval()
    return model


def optimizer_for(model):
    backbone, other = [], []
    for name, param in model.named_parameters():
        if param.requires_grad:
            (backbone if name.startswith("rgb_detail.backbone.") else other).append(
                param
            )
    return torch.optim.AdamW(
        [
            {"params": backbone, "lr": 1e-5, "initial_lr": 1e-5},
            {"params": other, "lr": 1e-4, "initial_lr": 1e-4},
        ],
        weight_decay=1e-4,
        foreach=False,
    )


def lr_factor(step, steps_per_epoch):
    warmup = steps_per_epoch * 2
    if step < warmup:
        return (step + 1) / warmup
    progress = min(1.0, (step - warmup) / (steps_per_epoch * 38))
    return 0.1 + 0.9 * (1 + math.cos(math.pi * progress)) / 2


def expose(image, ev):
    if ev == 0:
        return image
    linear = torch.where(
        image <= 0.04045, image / 12.92, ((image + 0.055) / 1.055).pow(2.4)
    )
    signal = linear * (2**ev)
    noisy = (
        signal
        + (0.0001 * signal).sqrt() * torch.randn_like(signal)
        + 0.003 * torch.randn_like(signal)
    )
    y = noisy.clamp(0, 1)
    return torch.where(
        y <= 0.0031308, 12.92 * y, 1.055 * y.clamp_min(1e-12).pow(1 / 2.4) - 0.055
    )


def training_rows(root, subset, sequence):
    rows = [
        r
        for r in manifest(root, subset)
        if r["split"] == "train" and (sequence is None or r["sequence_id"] == sequence)
    ]
    if not rows or (sequence is not None and len(rows) != 1):
        raise ValueError("Expected a sequence in the train split")
    return rows


def batches(args, rows, epoch, rng):
    order = rows.copy()
    rng.shuffle(order)
    for row in order:
        digest = hashlib.sha256(row["sequence_id"].encode()).digest()
        phase = (epoch + int.from_bytes(digest[:8], "little")) % 3
        for batch, count, _ in clips(
            args.data,
            args.subset,
            row,
            args.device,
            args.clip_size,
            None,
            training=True,
            phase=phase,
        ):
            if batch["valid"][-count:].any():
                yield batch, count


def accumulate(model, batch, count, args, rng):
    # Keep all three exposures of a clip in the same optimizer update.
    exposures = (0,) if args.clean_rgb else (0, rng.uniform(-3, -1), rng.uniform(1, 3))
    loss_sum = 0.0
    for ev in exposures:
        sample = {**batch, "images": expose(batch["images"], ev)}
        with torch.autocast(args.device.type, dtype=torch.bfloat16, enabled=args.bf16):
            output = model(sample)
            loss, _ = joint_loss(output, sample)
        (loss * (count / len(exposures))).backward()
        loss_sum += float(loss.detach()) * count / len(exposures)
        del output, loss
    return loss_sum


def save_weights(model, path, subset):
    metadata = {
        "format": "pt",
        "model": "EvUBody",
        "subset": subset.lower(),
        "inputs": "rgb+events",
        "stride": "3",
        "joints": "57",
        "version": "1",
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as temp:
        staged = Path(temp) / path.name
        save_file(model.state_dict(), staged, metadata=metadata)
        staged.replace(path)


def train(args):
    rows = training_rows(args.data, args.subset, args.sequence)
    path = args.output / args.subset.lower() / "model.safetensors"
    if path.exists():
        raise FileExistsError(
            f"{path} already exists. Choose another --output directory."
        )
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    model = initialize(args)
    optimizer = optimizer_for(model)
    num_clips = sum(math.ceil(row["num_frames"] / args.clip_size) for row in rows)
    steps_per_epoch = math.ceil(num_clips / args.batch_size)
    step = 0
    for epoch in range(args.epochs):
        iterator = batches(args, rows, epoch, rng)
        epoch_start = step
        while True:
            optimizer.zero_grad(set_to_none=True)
            frames = 0
            total = 0.0
            for batch, count in islice(iterator, args.batch_size):
                total += accumulate(model, batch, count, args, rng)
                frames += count
            if not frames:
                break
            for p in model.parameters():
                if p.grad is not None:
                    p.grad.div_(frames)
            norm = nn.utils.clip_grad_norm_(
                model.parameters(), 1.0, error_if_nonfinite=True
            )
            for group in optimizer.param_groups:
                group["lr"] = group["initial_lr"] * lr_factor(step, steps_per_epoch)
            optimizer.step()
            step += 1
            print(
                f"epoch {epoch + 1} step {step} frames {frames} loss {total / frames:.6f} grad_norm {norm:.5f}",
                flush=True,
            )
            if step == args.max_steps:
                iterator.close()
                break
        if step == epoch_start:
            raise ValueError("No valid training labels in this split")
        optimizer.zero_grad(set_to_none=True)
        save_weights(model, path, args.subset)
        print(f"Saved {path}", flush=True)
        if step == args.max_steps:
            break


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--subset", choices=("Interact", "OakInk2"), required=True)
    parser.add_argument("--output", type=Path, default=Path("outputs/training"))
    parser.add_argument("--sequence", help="Restrict training to one training sequence")
    start = parser.add_mutually_exclusive_group()
    start.add_argument("--init", type=Path, help="Full EvUBody safetensors file")
    start.add_argument(
        "--encoder", type=Path, help="SMPLest-X ViT-H encoder or checkpoint"
    )
    parser.add_argument(
        "--freeze-encoder",
        action="store_true",
        help="Keep the initialized ViT-H encoder fixed",
    )
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument(
        "--batch-size", type=int, default=1, help="Clips accumulated per optimizer step"
    )
    parser.add_argument("--clip-size", type=int, default=16, help="New frames per clip")
    parser.add_argument(
        "--max-steps", type=int, help="Stop and save after this many optimizer updates"
    )
    parser.add_argument(
        "--clean-rgb", action="store_true", help="Use only the original RGB exposure"
    )
    parser.add_argument(
        "--device",
        choices=("cuda", "cpu"),
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.clip_size) < 1 or (
        args.max_steps is not None and args.max_steps < 1
    ):
        parser.error("Epochs, batch size, clip size and step count must be positive")
    if args.freeze_encoder and not (args.init or args.encoder):
        parser.error("Supply --init or --encoder when freezing the encoder")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable")
    if args.bf16 and (args.device != "cuda" or not torch.cuda.is_bf16_supported()):
        parser.error("--bf16 requires a CUDA device with BF16 support")
    args.device = torch.device(args.device)
    train(args)


if __name__ == "__main__":
    main()
