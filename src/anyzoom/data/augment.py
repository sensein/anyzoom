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

The work is split so that the loader stays fast. A worker draws the random numbers of a crop and measures its percentiles
on a sample of voxels (`draw`); the result is a vector of `N_PARAMS` numbers. The trainer applies the vectors of a whole
batch on its device (`render`), voxel by voxel, without a loop over samples. The noise comes from a fixed bank of normal
numbers, read from a position that the worker draws, so a sample is the same on every device and in every split of a batch.
"""

from __future__ import annotations

import functools
import math

import numpy as np
import torch

WAVES = 4  # cosine waves in the bias field
KNOTS = 8  # points of the monotone map
POINTS = 8192  # voxels a worker looks at to find the percentiles of a crop
BANK = 2**22  # normal numbers in the noise bank
CHUNK = 2**25  # voxels rendered at once

_LAYOUT = {"median": 1, "sigma": 1, "most": 1, "offset": 1, "wave_a": WAVES, "wave_z": WAVES, "wave_y": WAVES, "wave_x": WAVES,
           "wave_phase": WAVES, "seam_z": 1, "seam_y": 1, "seam_x": 1, "seam_at": 1, "seam_width": 1, "seam_step": 1,
           "acquisition": 1, "scale": 1, "black": 1, "log": 1, "lo": 1, "hi": 1, "gamma": 1, "invert": 1, "map": 1,
           "knots": KNOTS, "quantize": 1, "hole": 6, "base": 1}
_AT = dict(zip(_LAYOUT, np.cumsum([0, *_LAYOUT.values()])[:-1].tolist()))
N_PARAMS = sum(_LAYOUT.values())


def _logu(rng: np.random.Generator, lo: float, hi: float) -> float:
    return float(math.exp(rng.uniform(math.log(lo), math.log(hi))))


def noise_sigma(rng: np.random.Generator, cfg: dict, level: float) -> float:
    """Noise in log units at a (fractional) pyramid level, the number of doublings from the asset's finest voxel."""
    s = _logu(rng, *cfg.get("noise_sigma", [0.06, 0.4])) / cfg.get("noise_per_level", 1.7) ** max(level, 0.0)
    return max(s, cfg.get("noise_floor", 0.011))


@functools.lru_cache(maxsize=2)
def noise_bank(device: str = "cpu") -> torch.Tensor:
    return torch.randn(BANK, generator=torch.Generator().manual_seed(20261221)).to(device)


class Params:
    """Named access to the parameter vectors of a batch, shaped to broadcast over `ndim` dimensions on `device`."""

    def __init__(self, p: torch.Tensor, ndim: int, device=None):
        self.host, self.p, self.ones = p, p.to(device or p.device), [1] * (ndim - 1)

    def __call__(self, name: str, i: int = 0) -> torch.Tensor:
        return self.p[:, _AT[name] + i].reshape([-1, *self.ones])

    def all(self, name: str) -> torch.Tensor:
        """Every value of a parameter, (B, number)."""
        return self.p[:, _AT[name]: _AT[name] + _LAYOUT[name]]

    def any(self, name: str) -> bool:
        return bool((self.host[:, _AT[name]: _AT[name] + _LAYOUT[name]] != 0).any())


def plain(base: float = 0.0) -> np.ndarray:
    """The vector of a crop that is not augmented."""
    p = np.zeros(N_PARAMS, np.float32)
    p[_AT["base"]] = base
    return p


def raw(x: torch.Tensor, params: torch.Tensor) -> torch.Tensor:
    """The intensities of crops as the loader sends them, (B, D, H, W): with `base` added to voxels with data, where it was
    subtracted (`data.crop_offset`). 0 is no data before and after."""
    base = params[:, _AT["base"]]
    if not base.any():
        return x
    x = x.float()
    # at least 1, because a dark voxel far below `base` may be rounded to it
    return torch.where(x != 0, (x + base.to(x.device).reshape(-1, 1, 1, 1)).clamp_min(1), x)


def _instrument(x: torch.Tensor, valid: torch.Tensor, g: Params, eps: torch.Tensor, u) -> torch.Tensor:
    """Noise, bias field and seam. `u` holds the z, y and x position of every voxel, as a share of the crop."""
    # up to four times stronger in voxels darker than the tissue median, and at most `most` log units
    shot = torch.exp(-0.5 * (torch.log1p(x) - g("median"))).clamp(0.5, 4.0)
    gain = torch.minimum(g("sigma") * shot, g("most")) * eps
    if g.any("wave_a") and x.ndim == 4:  # cos(a + b + c) is the real part of a product of one factor per axis
        z, y, x_ = (torch.exp(1j * g.all(f"wave_{ax}")[..., None] * p.reshape(1, 1, -1)) for ax, p in zip("zyx", u))
        first = g.all("wave_a") * torch.exp(1j * g.all("wave_phase"))
        gain = gain + torch.einsum("bwz,bwy,bwx->bzyx", first[..., None] * z, y, x_).real
    elif g.any("wave_a"):
        for i in range(WAVES):
            phase = g("wave_z", i) * u[0] + g("wave_y", i) * u[1] + g("wave_x", i) * u[2] + g("wave_phase", i)
            gain = gain + g("wave_a", i) * torch.cos(phase)
    if g.any("seam_step"):
        along = g("seam_y") * u[1] + g("seam_x") * u[2]
        if g.any("seam_z"):
            along = along + g("seam_z") * u[0]
        gain = gain + g("seam_step") * (torch.sigmoid((along - g("seam_at")) / g("seam_width")) - 0.5)
    return torch.where(valid, x * torch.exp(gain), x)


def _instrument_at(x: np.ndarray, p: np.ndarray, eps: np.ndarray, u: list[np.ndarray]) -> np.ndarray:
    """`_instrument` for a list of voxels of one crop, all with data, at the positions `u`. NumPy, because the loader does this
    for every sample and torch is several times slower on a few thousand numbers."""
    def g(name: str, i: int = 0) -> np.float32:
        return p[_AT[name] + i]
    gain = np.zeros_like(x)
    if g("sigma"):
        shot = np.clip(np.exp(-0.5 * (np.log(1 + x) - g("median"))), 0.5, 4.0)
        gain += np.minimum(g("sigma") * shot, g("most")) * eps
    for i in range(WAVES if p[_AT["wave_a"]:_AT["wave_a"] + WAVES].any() else 0):
        at = g("wave_z", i) * u[0] + g("wave_y", i) * u[1] + g("wave_x", i) * u[2]
        gain += g("wave_a", i) * np.cos(at + g("wave_phase", i))
    if g("seam_step"):
        along = g("seam_y") * u[1] + g("seam_x") * u[2]
        if g("seam_z"):
            along = along + g("seam_z") * u[0]
        gain += g("seam_step") * (1 / (1 + np.exp(np.minimum(-(along - g("seam_at")) / g("seam_width"), 80))) - 0.5)
    return x * np.exp(gain) if gain.any() else x


def _quantiles(x: np.ndarray, q) -> list[float]:
    """As `torch.quantile`, linear between neighbors."""
    x = np.sort(x)
    at = np.asarray(q) * (len(x) - 1)
    i = np.floor(at).astype(int)
    a, b = x[i].astype(float), x[np.minimum(i + 1, len(x) - 1)].astype(float)
    return (a + (b - a) * (at - i)).tolist()


def _shown(x: torch.Tensor, g: Params) -> torch.Tensor:
    """Intensity before the window: the darkest voxel subtracted, then the optional log."""
    y = (x - g("black")).clamp_min(0)
    return torch.where(g("log") > 0, torch.log1p(y), y)


def _display(x: torch.Tensor, valid: torch.Tensor, g: Params, u) -> torch.Tensor:
    y = ((_shown(x, g) - g("lo")) / (g("hi") - g("lo"))).clamp(0, 1).pow(g("gamma"))
    if g.any("acquisition"):
        # relative to the tissue median (0.5), in units of the robust scale. The ends are compressed and not cut, because
        # parts of a slab lie five or more units below its median.
        z = 0.5 + 0.5 * torch.tanh((torch.log1p(x) - g("median")) / g("scale") / 3)
        y = torch.where(g("acquisition") > 0, z, y)
    y = torch.where(g("invert") > 0, 1 - y, y)
    if g.any("map"):
        at = (y * (KNOTS - 1)).clamp(0, KNOTS - 1 - 1e-3)
        i = at.floor()
        k = i.long().flatten(1) + _AT["knots"]
        a, b = g.p.gather(1, k).reshape(y.shape), g.p.gather(1, k + 1).reshape(y.shape)
        y = torch.where(g("map") > 0, a + (b - a) * (at - i), y)
    y = torch.where(g("quantize") > 0, torch.round(y * 255) / 255, y)
    if g.any("hole"):
        inside = torch.ones((), dtype=torch.bool, device=y.device)
        for ax in range(3):
            inside = inside & (u[ax] >= g("hole", 2 * ax)) & (u[ax] < g("hole", 2 * ax + 1))
        y = y.masked_fill(inside, 0.0)
    return torch.where(valid, y, torch.zeros_like(y))


def positions(shape, device=None) -> list[torch.Tensor]:
    """The centre of every voxel along z, y and x as a share of the crop, shaped to broadcast over (B, D, H, W)."""
    out = []
    for ax, n in enumerate(shape):
        u = (torch.arange(n, dtype=torch.float32, device=device) + 0.5) / n
        out.append(u.reshape([1] + [n if i == ax else 1 for i in range(3)]))
    return out


@torch.no_grad()
def render(x: torch.Tensor, params: torch.Tensor) -> torch.Tensor:
    """Raw crops (B, D, H, W), 0 for no data, and the vectors from `draw` (B, N_PARAMS) -> images in [0, 1]."""
    n = x[0].numel()
    if len(x) > 1 and x.numel() > CHUNK:  # in parts, because each step below needs memory for the whole batch
        k = max(1, CHUNK // n)
        return torch.cat([render(a, b) for a, b in zip(x.split(k), params.split(k))])
    x = x.float().clamp_min(0)
    valid = x > 0
    g = Params(params, 4, x.device)
    bank = noise_bank(str(x.device))
    eps = torch.stack([bank[o:o + n] for o in params[:, _AT["offset"]].long().tolist()]).reshape(x.shape)
    u = positions(x.shape[1:], x.device)
    return _display(_instrument(x, valid, g, eps, u), valid, g, u)


def draw(x: torch.Tensor | np.ndarray, modality: str, cfg: dict, rng: np.random.Generator, level: float = 0.0,
         stats: tuple[float, float] | None = None, normalization: str = "window", base: float = 0.0,
         seam: tuple[float, ...] | None = None) -> np.ndarray:
    """The parameters of one crop (D, H, W) of raw intensities, 0 for no data. `base` was subtracted from them (`raw`). `seam`
    is where the crop has a shifted strip joint (`distort.Field.seam`); the step in brightness is then there, and only there.

    `level` is the pyramid level plus log2 of the magnification. `stats` are the median and robust scale of log1p
    intensity over the tissue of the acquisition; without them the crop's own median and the window are used.
    """
    p = np.zeros(N_PARAMS, np.float32)

    def put(name: str, *v: float) -> None:
        p[_AT[name]:_AT[name] + len(v)] = v

    put("hi", 1.0)  # neutral values of the parameters that divide or are exponents
    put("gamma", 1.0)
    put("scale", 1.0)
    put("seam_width", 1.0)
    x = x.numpy() if torch.is_tensor(x) else x
    n = x.size
    if n > BANK:
        raise ValueError(f"crop {tuple(x.shape)} is larger than the noise bank")
    put("offset", int(rng.integers(0, BANK - n + 1)))
    idx = np.arange(n) if n <= POINTS else rng.integers(0, n, POINTS)
    pts = x.reshape(-1)[idx].astype(np.float32)
    if base:
        put("base", base)
        pts = np.where(pts != 0, np.maximum(pts + np.float32(base), 1), pts)
    has = pts > 0
    if not has.any():
        return p
    pts, idx = pts[has], idx[has]
    q16, q50, q84 = _quantiles(np.log(1 + pts), [0.16, 0.5, 0.84])
    contrast = (q84 - q16) / 2
    put("median", stats[0] if stats else q50)
    if rng.random() < cfg.get("noise_prob", 0.7):
        put("sigma", noise_sigma(rng, cfg, level))
        put("most", cfg.get("noise_contrast", 0.7) * contrast)
    if rng.random() < cfg.get("bias_prob", 0.3):
        s = min(cfg.get("bias_sigma", 0.2), cfg.get("bias_contrast", 1.5) * contrast)
        put("wave_a", *rng.normal(0, s * math.sqrt(2 / WAVES), WAVES))
        for ax in "zyx":
            put(f"wave_{ax}", *rng.uniform(-1, 1, WAVES) * 2 * math.pi)
        put("wave_phase", *rng.uniform(0, 2 * math.pi, WAVES))
    if modality == "lightsheet" and rng.random() < cfg.get("seam_prob", 0.15):
        ax = 1 + int(rng.integers(2))
        put("seam_" + "zyx"[ax], 1.0)
        put("seam_at", rng.uniform(0, 1))
        put("seam_width", _logu(rng, 0.5, max(x.shape[ax] / 16, 1.0)) / x.shape[ax])
        put("seam_step", rng.uniform(-1, 1) * cfg.get("seam_step", 0.5))
    if seam:
        *way, at, width, step = seam
        for ax, w in zip("zyx", way):
            put(f"seam_{ax}", w)
        put("seam_at", at)
        put("seam_width", width)
        # by a number of its own, so that the others stay the same; none for crops shown as they are (seam_prob 0)
        put("seam_step", (np.random.default_rng(int(p[_AT["offset"]])).uniform(-1, 1) * step)
            if cfg.get("seam_prob", 0.15) else 0.0)
    if normalization == "acquisition" and stats:
        put("acquisition", 1.0)
        put("scale", max(stats[1], 1e-3))
    else:  # the viewer's display: optional log, a percentile window over the voxels with data, gamma
        put("log", float(rng.random() < cfg.get("log_prob", 0.5)))
        lo, hi = rng.uniform(*cfg.get("window_lo", [0.5, 5.0])), rng.uniform(*cfg.get("window_hi", [95.0, 99.9]))
        u = [((c + 0.5) / k).astype(np.float32) for c, k in zip(np.unravel_index(idx, x.shape), x.shape)]
        y = _instrument_at(pts, p, rng.standard_normal(len(idx), dtype=np.float32), u)  # percentiles of what is shown
        put("black", float(y.min()))
        y = np.maximum(y - p[_AT["black"]], 0)
        a, b = _quantiles(np.log(1 + y) if p[_AT["log"]] else y, [lo / 100, hi / 100])
        put("lo", a)
        put("hi", max(b, a + 1e-6 * max(1.0, abs(a))))
        put("gamma", _logu(rng, *cfg.get("gamma", [0.5, 2.0])))
    if modality in cfg.get("invert_modalities", []):
        put("invert", float(rng.random() < cfg.get("invert_prob", 0.5)))
        if rng.random() < cfg.get("monotone_prob", 0.3):
            put("map", 1.0)
            put("knots", 0.0, *np.sort(rng.uniform(0, 1, KNOTS - 2)), 1.0)
    put("quantize", float(rng.random() < cfg.get("quantize8_prob", 0.3)))
    if rng.random() < cfg.get("missing_prob", 0.05):
        size = [max(1, s // 4) for s in x.shape]
        at = [int(rng.integers(0, s - z + 1)) for s, z in zip(x.shape, size)]
        put("hole", *[v / s for a, z, s in zip(at, size, x.shape) for v in (a, a + z)])
    return p


def augment(x: torch.Tensor, *args, **kw) -> torch.Tensor:
    """One crop (D, H, W), drawn and rendered. Takes the arguments of `draw`."""
    return render(x[None], torch.from_numpy(draw(x, *args, **kw))[None])[0]
