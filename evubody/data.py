"""Read the EvUBody release directly, without precomputed RGB caches."""

import json

import av
import cv2
import h5py
import numpy as np
import torch

from .events import EventStream, event_lut


def manifest(root, subset):
    path = root / subset / "index" / "manifest.json"
    return json.loads(path.read_text(encoding="utf-8"))["sequences"]


def select(root, subset, sequence):
    rows = manifest(root, subset)
    if sequence is None:
        if not rows:
            raise ValueError("The sequence manifest is empty")
        if subset == "Interact":
            return next((r for r in rows if r["split"] == "test"), rows[0])
        return rows[0]
    selected = [r for r in rows if r["sequence_id"] == sequence]
    if len(selected) != 1:
        raise ValueError(f"Unknown or ambiguous sequence: {sequence}")
    return selected[0]


def asset(base, path):
    file = (base / path).resolve()
    if not file.is_relative_to(base.resolve()):
        raise ValueError("Invalid manifest path")
    return file


def schedule(rows, phase=0):
    current = np.maximum((rows - phase) // 3 * 3 + phase, 0)
    previous = np.maximum(current - 3, 0)
    unique, inverse = np.unique(np.stack([previous, current], 1), return_inverse=True)
    return (
        unique,
        inverse.reshape(-1, 2),
        rows - current,
        np.maximum(current - previous, 1),
    )


def clips(root, subset, row, device, clip_size, limit, *, training=False, phase=0):
    base = root / subset
    spec = json.loads((root / "metadata.json").read_text(encoding="utf-8"))["subsets"][
        subset
    ]
    with np.load(asset(base, row["skeleton"]), allow_pickle=False) as z:
        K = z["K_rgb_px"].astype(np.float32)
        cutoff = z["event_cutoff_us"]
        pts = z["rgb_pts_us"]
        if training:
            target = z["joints3d"].astype(np.float32)
            valid = z["joint_valid"].astype(bool) & np.isfinite(target).all(axis=-1)
            target[~valid] = 0
            if target.shape != (len(pts), 57, 3) or valid.shape != (len(pts), 57):
                raise ValueError("Invalid training labels")
    n = row["num_frames"]
    if (
        n < 1
        or pts.shape != (n,)
        or not np.isfinite(pts).all()
        or K.shape != (n, 3, 3)
        or not np.isfinite(K).all()
        or cutoff.shape != (n,)
        or not np.isfinite(cutoff).all()
        or (np.diff(cutoff) <= 0).any()
    ):
        raise ValueError("Invalid calibration or event timestamps")
    lut = distortion = None
    size = spec["rgb_size_wh"]
    if subset == "Interact":
        cal = spec["calibrations"][row["calibration_id"]]
        lut = event_lut(cal, K[0], size)
        distortion = np.asarray(cal["aps_calibration"]["distortion_coeffs"])
    K[:, :2, :] /= np.array(size, dtype=np.float32)[None, :, None]
    total = min(n, limit or n)
    with (
        h5py.File(asset(base, row["event"]), "r") as h5,
        av.open(str(asset(base, row["rgb"]))) as video,
    ):
        events = EventStream(h5, cutoff, lut)
        video.streams.video[0].codec_context.thread_count = 2
        frames = iter(video.decode(video=0))
        rgb = {}
        last = -1
        for first in range(0, total, clip_size):
            stop = min(total, first + clip_size)
            rows = np.arange(max(first - (35 if training else 32), 0), stop)
            unique, lookup, age, period = schedule(rows, phase)
            rgb = {i: im for i, im in rgb.items() if i >= unique[0]}
            for i in range(last + 1, int(unique[-1]) + 1):
                frame = next(frames, None)
                if frame is None:
                    raise ValueError(f"Video ended before frame {i}")
                if i and i % 3 != phase:
                    continue
                image = frame.reformat(
                    width=384, height=384, format="rgb24", interpolation="BICUBIC"
                ).to_ndarray()
                if distortion is not None:
                    cam = K[i].astype(np.float64)
                    cam[:2] *= 384
                    image = cv2.undistort(image, cam, distortion)
                rgb[i] = image.transpose(2, 0, 1)
            last = int(unique[-1])
            batch = {
                "images": torch.as_tensor(
                    np.stack([rgb[i] for i in unique]), device=device
                ).float()
                / 255,
                "K_unique": torch.as_tensor(K[unique], device=device),
                "rgb_lookup": torch.as_tensor(lookup, dtype=torch.long, device=device),
                "age": torch.as_tensor(age, dtype=torch.float32, device=device),
                "period": torch.as_tensor(period, dtype=torch.float32, device=device),
                "time_valid": torch.ones(len(rows), dtype=torch.bool, device=device),
                "stream": events,
                "rows": rows,
                "gap": np.where(age == 0, unique[lookup[:, 0]], unique[lookup[:, 1]]),
            }
            if training:
                batch.update(
                    target=torch.as_tensor(target[rows], device=device),
                    valid=torch.as_tensor(valid[rows], device=device),
                    owned=torch.as_tensor(rows >= first, device=device),
                    rgb_target=torch.as_tensor(target[unique], device=device),
                    rgb_valid=torch.as_tensor(valid[unique], device=device),
                    rgb_owned=torch.as_tensor(unique >= first, device=device),
                    rgb_ids=unique,
                    timestamps=torch.as_tensor(
                        rows, device=device, dtype=torch.float64
                    ),
                    rgb_aligned=torch.as_tensor(age == 0, device=device),
                )
            yield batch, stop - first, pts[first:stop]
