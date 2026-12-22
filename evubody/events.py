"""Causal event maps on the native grid of each sensor."""

from functools import lru_cache

import cv2
import numpy as np
import torch


def event_lut(calibration, K, rgb_size):
    """Project event pixels through the factory affine and the RGB lens model."""
    affine = calibration["device_geometry"]["0"]["affine_matrix"]["1"]["data"]
    y, x = np.mgrid[:720, :1280]
    distorted = (
        np.stack([x, y, np.ones_like(x)], -1).reshape(-1, 3)
        @ np.asarray(affine).reshape(2, 3).T
    )
    camera = K.astype(np.float64)
    distortion = np.asarray(calibration["aps_calibration"]["distortion_coeffs"])
    xy = cv2.undistortPoints(
        distorted.reshape(-1, 1, 2).astype(np.float64), camera, distortion, P=camera
    )
    return np.rint(
        xy.reshape(720, 1280, 2) * ([1280, 720] / np.asarray(rgb_size))
    ).astype(np.int32)


class EventStream:
    def __init__(self, handle, cutoffs, lut):
        self.events = handle["events"]
        self.cutoffs = np.asarray(cutoffs, dtype=np.float64)
        self.lut = lut
        self.ms = handle["ms_to_idx"][:] if lut is not None else None
        self.h, self.w = (720, 1280) if lut is not None else (480, 640)
        self.block_size = 131072
        self.block = lru_cache(maxsize=6)(self._read_block)
        self.offset = lru_cache(maxsize=256)(self._offset)
        self.next_block = 0

    def _read_block(self, i):
        return self.events[i * self.block_size : (i + 1) * self.block_size]

    def _offset(self, i):
        """Locate an OakInk2 cutoff while reading the stream in time order."""
        if i == 0:
            return 0
        t = self.cutoffs[i]
        n = len(self.events)
        # A clip may revisit a few previous windows for temporal context.
        while self.next_block and (
            self.next_block * self.block_size >= n
            or self.block(self.next_block)[0, 0] >= t
        ):
            self.next_block -= 1
        while self.next_block * self.block_size < n:
            times = self.block(self.next_block)[:, 0]
            j = np.searchsorted(times, t, side="left")
            if j < len(times):
                return self.next_block * self.block_size + int(j)
            self.next_block += 1
        return n

    def read(self, lo, hi):
        if lo == hi:
            return
        left, right = self.cutoffs[[lo, hi]]
        if self.ms is not None:
            start, stop = self.ms[
                np.clip(
                    [int(np.floor(left / 1000)), int(np.ceil(right / 1000))],
                    0,
                    len(self.ms) - 1,
                )
            ]
            for i in range(int(start), int(stop), self.block_size):
                sl = slice(i, min(i + self.block_size, int(stop)))
                t, x, y, p = (self.events[k][sl] for k in "txyp")
                ok = (t >= left) & (t < right) & (x < self.w) & (y < self.h)
                xy = self.lut[y[ok], x[ok]]
                yield t[ok], xy[:, 0], xy[:, 1], p[ok]
        else:
            start, stop = self.offset(lo), self.offset(hi)
            while start < stop:
                block, offset = divmod(start, self.block_size)
                raw = self.block(block)[offset : offset + stop - start]
                yield tuple(raw.T)
                start += len(raw)


def native_event_maps(batch, start, end):
    """Each window has four polarity/time counts and two latest-event surfaces."""
    src = batch["stream"]
    device = batch["images"].device
    h, w = src.h, src.w
    pixels = h * w
    out = torch.zeros(end - start, 12, pixels, device=device)
    for j, hi in enumerate(batch["rows"][start:end]):
        if hi == 0:
            continue
        # At a retained frame the long window starts at the previous RGB frame.
        gap = batch["gap"][start + j]
        for t, x, y, p in src.read(gap, hi):
            ok = (x >= 0) & (x < w) & (y >= 0) & (y < h) & (p <= 1)
            t, x, y, p = t[ok], x[ok], y[ok], p[ok]
            positions = np.interp(
                t.astype(np.float64), src.cutoffs[gap : hi + 1], np.arange(gap, hi + 1)
            )
            pixel = y.astype(np.int64) * w + x
            for base, lo in [(0, hi - 1), (6, gap)]:
                mask = t >= src.cutoffs[lo]
                if not mask.any():
                    continue
                age = torch.as_tensor(
                    (positions[mask] - lo) / (hi - lo),
                    dtype=torch.float32,
                    device=device,
                ).clamp(0, 1 - 1e-7)
                idx = torch.as_tensor(pixel[mask], device=device)
                pol = torch.as_tensor(p[mask] == 0, device=device, dtype=torch.long)
                counts = out[j, base : base + 4].view(-1)
                counts.scatter_add_(
                    0, (pol * 2 + (age * 2).long()) * pixels + idx, torch.ones_like(age)
                )
                surface = out[j, base + 4 : base + 6].view(-1)
                surface.scatter_reduce_(
                    0, pol * pixels + idx, age, reduce="amax", include_self=True
                )
    for base in (0, 6):
        out[:, base : base + 4].log1p_().div_(float(np.log(256)))
    return out.view(end - start, 12, h, w)
