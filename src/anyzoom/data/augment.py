"""Display-like intensity augmentation: what the viewer does to raw intensity, plus instrument nuisances.

The viewer shows a window (lo, hi) and a gamma on top of raw intensity, often after a log transform and with 8-bit
display. Per crop, in order: optional log; a percentile window; gamma; polarity inversion or a random monotone map
for X-ray, CT and MRI; a smooth multiplicative bias field; 8-bit quantisation; multiplicative noise in log units;
a missing chunk set to zero. The output is in [0, 1].
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F


def _logu(rng: np.random.Generator, lo: float, hi: float) -> float:
    return float(math.exp(rng.uniform(math.log(lo), math.log(hi))))


def augment(x: torch.Tensor, modality: str, cfg: dict, rng: np.random.Generator) -> torch.Tensor:
    """x: float32 (D, H, W) raw intensities. Returns float32 (D, H, W) in [0, 1]."""
    x = x.float()
    x = x - x.min()
    if rng.random() < cfg.get("log_prob", 0.5):
        x = torch.log1p(x)
    flat = x.flatten()
    if flat.numel() > 65536:
        flat = flat[torch.from_numpy(rng.integers(0, flat.numel(), 65536))]
    lo_q = rng.uniform(*cfg.get("window_lo", [0.5, 5.0])) / 100
    hi_q = rng.uniform(*cfg.get("window_hi", [95.0, 99.9])) / 100
    lo, hi = torch.quantile(flat, torch.tensor([lo_q, hi_q])).tolist()
    x = ((x - lo) / max(hi - lo, 1e-6)).clamp(0, 1)
    g = _logu(rng, *cfg.get("gamma", [0.5, 2.0]))
    x = x.pow(g)
    if modality in cfg.get("invert_modalities", []):
        if rng.random() < cfg.get("invert_prob", 0.5):
            x = 1 - x
        if rng.random() < cfg.get("monotone_prob", 0.3):
            knots = np.sort(rng.uniform(0, 1, 6))
            xs = torch.linspace(0, 1, 8)
            ys = torch.tensor(np.concatenate([[0.0], knots, [1.0]]), dtype=torch.float32)
            idx = (x * 7).clamp(0, 6.999)
            i0 = idx.floor().long()
            w = idx - i0
            x = ys[i0] * (1 - w) + ys[i0 + 1] * w
            del xs
    if rng.random() < cfg.get("bias_prob", 0.3):
        d, h, w_ = x.shape
        coarse = torch.from_numpy(rng.normal(0, cfg.get("bias_sigma", 0.2), (1, 1, max(d // 8, 2), 4, 4))).float()
        field = F.interpolate(coarse, size=(max(d, 2), h, w_), mode="trilinear", align_corners=True)[0, 0, :d]
        x = (x * field.exp()).clamp(0, 1)
    if rng.random() < cfg.get("quantize8_prob", 0.3):
        x = torch.round(x * 255) / 255
    sigma = _logu(rng, *cfg.get("noise_sigma", [0.01, 0.4]))
    x = (x * torch.exp(sigma * torch.from_numpy(rng.standard_normal(x.shape)).float())).clamp(0, 1)
    if rng.random() < cfg.get("missing_prob", 0.05):
        d, h, w_ = x.shape
        sz = [max(1, s // 4) for s in (d, h, w_)]
        o = [int(rng.integers(0, s - z + 1)) for s, z in zip((d, h, w_), sz)]
        x[o[0]:o[0] + sz[0], o[1]:o[1] + sz[1], o[2]:o[2] + sz[2]] = 0
    return x
