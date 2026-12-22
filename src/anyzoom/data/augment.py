"""Display-like intensity augmentation: what the viewer does to raw intensity, plus instrument nuisances.

Per crop, in this order:

* instrument, on raw intensity: noise, a smooth bias field, and for light-sheet a strip seam, all multiplicative, so
  their strengths are in log units;
* display: either a percentile window (often after a log transform) with a gamma, as in the viewer, or, with
  `data.normalization: acquisition`, log intensity relative to the tissue median and scale of the slab or scan;
* appearance: polarity inversion or a random monotone map for X-ray, CT and MRI, 8-bit quantisation, a missing chunk.

The output is in [0, 1]. Voxels without data (raw 0) stay 0 and take no part in percentiles.

Noise follows the zoom survey of allineate (docs/survey/ZOOM-SURVEY.md), which measured 0.06 to 0.40 log units at level 0
of DANDI:000108, 0.012 to 0.08 at level 3 and 0.011 to 0.05 at level 6: it falls by about 1.7 per level down to a floor,
and dark voxels are noisier, as for photon counts. Those values are for light-sheet. X-ray and MRI scans have less
contrast (a robust scale of 0.08 log units in HiP-CT), and noise of that strength would hide the tissue, so the added
noise is never more than `noise_contrast` times the contrast of the crop itself. The bias field has such a limit too.
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F


def _logu(rng: np.random.Generator, lo: float, hi: float) -> float:
    return float(math.exp(rng.uniform(math.log(lo), math.log(hi))))


def noise_sigma(rng: np.random.Generator, cfg: dict, level: float) -> float:
    """Noise in log units at a (fractional) pyramid level, the number of doublings from the asset's finest voxel."""
    s = _logu(rng, *cfg.get("noise_sigma", [0.06, 0.4])) / cfg.get("noise_per_level", 1.7) ** max(level, 0.0)
    return max(s, cfg.get("noise_floor", 0.011))


def _some(x: torch.Tensor, n: int, rng: np.random.Generator) -> torch.Tensor:
    return x if x.numel() <= n else x[torch.from_numpy(rng.integers(0, x.numel(), n))]


def log_contrast(x: torch.Tensor, valid: torch.Tensor, rng: np.random.Generator) -> float:
    """Half the distance between the 16th and 84th percentile of the log intensity of the crop."""
    lo, hi = torch.quantile(torch.log1p(_some(x[valid], 8192, rng)), torch.tensor([0.16, 0.84])).tolist()
    return (hi - lo) / 2


def add_noise(x: torch.Tensor, valid: torch.Tensor, sigma: float, median: float, rng: np.random.Generator,
              most: float = math.inf) -> torch.Tensor:
    """Multiplicative noise on raw intensity, at most `most` log units, and up to four times stronger in voxels darker
    than the tissue median."""
    s = (sigma * torch.exp(-0.5 * (torch.log1p(x) - median)).clamp(0.5, 4.0)).clamp_max(most)
    return torch.where(valid, x * torch.exp(s * torch.from_numpy(rng.standard_normal(x.shape, dtype=np.float32))), x)


def bias_field(shape, sigma: float, rng: np.random.Generator) -> torch.Tensor:
    d, h, w = shape
    coarse = torch.from_numpy(rng.normal(0, sigma, (1, 1, max(d // 8, 2), 4, 4))).float()
    return F.interpolate(coarse, size=(max(d, 2), h, w), mode="trilinear", align_corners=True)[0, 0, :d]


def seam_field(shape, step: float, rng: np.random.Generator) -> torch.Tensor:
    """A smooth step of `step` log units across a line parallel to one in-plane axis (y or x of the crop)."""
    ax = 1 + int(rng.integers(2))
    n = shape[ax]
    at, width = rng.uniform(0, n), _logu(rng, 0.5, max(n / 16, 1.0))
    ramp = torch.sigmoid((torch.arange(n, dtype=torch.float32) - at) / width) - 0.5
    return step * ramp.reshape([n if i == ax else 1 for i in range(3)]).expand(shape)


def monotone_map(x: torch.Tensor, rng: np.random.Generator) -> torch.Tensor:
    """A random increasing curve through (0, 0) and (1, 1)."""
    ys = torch.tensor(np.concatenate([[0.0], np.sort(rng.uniform(0, 1, 6)), [1.0]]), dtype=torch.float32)
    at = (x * 7).clamp(0, 6.999)
    i = at.floor().long()
    w = at - i
    return ys[i] * (1 - w) + ys[i + 1] * w


def window(x: torch.Tensor, valid: torch.Tensor, cfg: dict, rng: np.random.Generator) -> torch.Tensor:
    """The viewer's display: optional log, a percentile window over voxels with data, gamma."""
    x = (x - x[valid].min()).clamp_min(0)  # voxels without data are below the minimum
    if rng.random() < cfg.get("log_prob", 0.5):
        x = torch.log1p(x)
    flat = _some(x[valid], 65536, rng)
    q = [rng.uniform(*cfg.get("window_lo", [0.5, 5.0])) / 100, rng.uniform(*cfg.get("window_hi", [95.0, 99.9])) / 100]
    lo, hi = torch.quantile(flat, torch.tensor(q)).tolist()
    return ((x - lo) / max(hi - lo, 1e-6)).clamp(0, 1).pow(_logu(rng, *cfg.get("gamma", [0.5, 2.0])))


def acquisition(x: torch.Tensor, stats: tuple[float, float]) -> torch.Tensor:
    """Log intensity relative to the acquisition's tissue median (0.5), in units of its robust scale. The ends are
    compressed and not cut, because parts of a slab lie five or more units below its median."""
    median, scale = stats
    return 0.5 + 0.5 * torch.tanh((torch.log1p(x) - median) / max(scale, 1e-3) / 3)


def augment(x: torch.Tensor, modality: str, cfg: dict, rng: np.random.Generator, level: float = 0.0,
            stats: tuple[float, float] | None = None, normalization: str = "window") -> torch.Tensor:
    """x: float32 (D, H, W) raw intensities, 0 for no data. Returns float32 (D, H, W) in [0, 1].

    `level` is the pyramid level plus log2 of the magnification. `stats` are the median and robust scale of log1p
    intensity over the tissue of the acquisition; without them the crop's own median and the window are used.
    """
    x = x.float().clamp_min(0)
    valid = x > 0
    if not valid.any():
        return x
    median = stats[0] if stats else float(torch.log1p(x[valid]).median())
    contrast = log_contrast(x, valid, rng)
    if rng.random() < cfg.get("noise_prob", 0.7):
        x = add_noise(x, valid, noise_sigma(rng, cfg, level), median, rng, cfg.get("noise_contrast", 0.7) * contrast)
    if rng.random() < cfg.get("bias_prob", 0.3):
        x = x * bias_field(x.shape, min(cfg.get("bias_sigma", 0.2), cfg.get("bias_contrast", 1.5) * contrast), rng).exp()
    if modality == "lightsheet" and rng.random() < cfg.get("seam_prob", 0.15):
        x = x * seam_field(x.shape, rng.uniform(-1, 1) * cfg.get("seam_step", 0.5), rng).exp()

    x = acquisition(x, stats) if normalization == "acquisition" and stats else window(x, valid, cfg, rng)

    if modality in cfg.get("invert_modalities", []):
        if rng.random() < cfg.get("invert_prob", 0.5):
            x = 1 - x
        if rng.random() < cfg.get("monotone_prob", 0.3):
            x = monotone_map(x, rng)
    if rng.random() < cfg.get("quantize8_prob", 0.3):
        x = torch.round(x * 255) / 255
    x = torch.where(valid, x, torch.zeros_like(x))
    if rng.random() < cfg.get("missing_prob", 0.05):
        size = [max(1, s // 4) for s in x.shape]
        at = [int(rng.integers(0, s - z + 1)) for s, z in zip(x.shape, size)]
        x[tuple(slice(o, o + z) for o, z in zip(at, size))] = 0
    return x
