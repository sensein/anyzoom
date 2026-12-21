"""Plain 3-D vision transformer (Primus-style encoder) for crops of any voxel size and pyramid level.

* Patches: per-axis patch sizes (1 x 8 x 8 for planes, 4 x 8 x 8 for slabs, 8 x 8 x 8 for cubes); one linear patch
  embedding per patch shape, so 2-D and 3-D crops share every other weight.
* Position: rotary encoding (RoPE) on each token's physical centre in micrometres. Each axis gets a third of the
  rotary pairs, with wavelengths log-spaced from `rope_min_um` to `rope_max_um`, so attention sees physical
  distances at every level without resampling. The range has to suit all voxel sizes at once; `check_rope` reports
  where it leaves fewer than three usable wavelengths.
* Conditioning: per-axis log2 voxel size, level and an instrument embedding (dropped to "unknown" with probability
  `modality_dropout` in training) feed an MLP whose output sets adaptive layer-norm shift, scale and gate in every
  block. One modulation layer is shared by all blocks, each adding its own learned offset (adaLN-single), so the
  conditioning adds 3 to 6 % parameters instead of the 50 % of per-block adaLN. It is zero-initialised, so
  training starts from a plain ViT. `conditioning: false` is the ablation.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

SIZES = {"vit_t": (192, 12, 3), "vit_s": (384, 12, 6), "vit_b": (768, 12, 12), "vit_l": (1024, 24, 16)}


def patch_key(patch) -> str:
    return "x".join(str(int(p)) for p in patch)


def patchify(x: torch.Tensor, patch) -> tuple[torch.Tensor, tuple[int, int, int]]:
    """x (B, C, D, H, W) -> tokens (B, N, C*pz*py*px), grid (gz, gy, gx). D, H, W must be multiples of the patch."""
    b, c, d, h, w = x.shape
    pz, py, px = (int(p) for p in patch)
    if d % pz or h % py or w % px:
        raise ValueError(f"crop {tuple(x.shape[2:])} is not a multiple of patch {tuple(patch)}")
    gz, gy, gx = d // pz, h // py, w // px
    t = x.reshape(b, c, gz, pz, gy, py, gx, px).permute(0, 2, 4, 6, 1, 3, 5, 7)
    return t.reshape(b, gz * gy * gx, c * pz * py * px), (gz, gy, gx)


def token_centres_um(grid, patch, spacing_um: torch.Tensor) -> torch.Tensor:
    """(B, N, 3) physical centre of each token, z y x, in micrometres. spacing_um: (B, 3)."""
    dev = spacing_um.device
    axes = [(torch.arange(g, device=dev, dtype=torch.float32) + 0.5) * float(p) for g, p in zip(grid, patch)]
    zz, yy, xx = torch.meshgrid(*axes, indexing="ij")
    idx = torch.stack([zz, yy, xx], -1).reshape(-1, 3)  # voxel units
    return idx[None] * spacing_um[:, None, :]


def usable_wavelengths(wavelengths: torch.Tensor, voxel_um: float, patch: int, crop: int) -> int:
    """How many wavelengths lie between two token spacings (shorter ones alias) and four crop extents (longer ones
    barely change across the crop)."""
    lo, hi = 2 * patch * voxel_um, 4 * crop * voxel_um
    return int(((wavelengths >= lo * (1 - 1e-6)) & (wavelengths <= hi * (1 + 1e-6))).sum())


def check_rope(rope: PhysicalRoPE, geometries: list, voxel_range_um, max_level_voxel_um: float | None = None,
               need: int = 3) -> list[str]:
    """Problems with a wavelength range for the given crops and voxel sizes; an empty list if there are none.

    The thin axis of planes and slabs is left out: it holds one to four tokens, too few for three wavelengths.
    """
    lo, hi = (float(v) for v in voxel_range_um)
    out = []
    if max_level_voxel_um is not None and max_level_voxel_um > hi * (1 + 1e-6):
        out.append(f"levels up to {max_level_voxel_um:g} um are sampled, above the design range of {hi:g} um")
    extent = max(max(g.crop) for g in geometries) * hi
    longest = max(float(rope.wavelengths(i)[-1]) for i in range(3))
    if longest < extent * (1 - 1e-6):
        out.append(f"the longest wavelength, {longest / 1e3:.0f} mm, is shorter than the largest crop, {extent / 1e3:.0f} mm")
    voxels = torch.logspace(math.log10(lo), math.log10(hi), 200, dtype=torch.float64).tolist()
    for g in geometries:
        axes = (1, 2) if g.crop[0] < min(g.crop[1:]) else (0, 1, 2)
        for ax in axes:
            n = [usable_wavelengths(rope.wavelengths(ax), v, g.patch[ax], g.crop[ax]) for v in voxels]
            if min(n) < need:
                short = 100 * sum(c < need for c in n) / len(n)
                out.append(f"{g.name} crops have {min(n)} usable wavelengths on axis {'zyx'[ax]} at "
                           f"{voxels[n.index(min(n))]:.3g} um per voxel, and fewer than {need} at {short:.0f} % of voxel "
                           "sizes")
    return out


class PhysicalRoPE(nn.Module):
    """Rotary encoding with wavelengths from `min_um` to `max_um`, log-spaced, on each of three axes."""

    def __init__(self, head_dim: int, min_um: float, max_um: float):
        super().__init__()
        pairs = head_dim // 2
        # pairs that do not divide by three go to the last two axes, which are in-plane in every crop
        split = [pairs // 3 + (1 if i >= 3 - pairs % 3 else 0) for i in range(3)]
        freqs = []
        for n in split:
            wl = torch.logspace(math.log10(min_um), math.log10(max_um), max(n, 1))[:n]
            freqs.append(2 * math.pi / wl)
        self.split = split
        for i, f in enumerate(freqs):
            self.register_buffer(f"freq{i}", f, persistent=False)
        self.rot_dim = 2 * sum(split)

    def wavelengths(self, axis: int) -> torch.Tensor:
        return 2 * math.pi / getattr(self, f"freq{axis}")

    def angles(self, pos_um: torch.Tensor) -> torch.Tensor:
        """pos_um (B, N, 3) -> angles (B, N, pairs)."""
        parts = [pos_um[..., i:i + 1] * getattr(self, f"freq{i}") for i in range(3) if self.split[i]]
        return torch.cat(parts, -1)

    def rotate(self, x: torch.Tensor, ang: torch.Tensor) -> torch.Tensor:
        """x (B, H, N, hd); ang (B, N, pairs)."""
        cos, sin = ang.cos()[:, None].to(x.dtype), ang.sin()[:, None].to(x.dtype)
        r = self.rot_dim
        x1, x2 = x[..., :r:2], x[..., 1:r:2]
        rot = torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], -1).flatten(-2)
        return torch.cat([rot, x[..., r:]], -1)


class Attention(nn.Module):
    def __init__(self, dim: int, heads: int, rope: PhysicalRoPE):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        self.rope = rope

    def forward(self, x: torch.Tensor, ang: torch.Tensor) -> torch.Tensor:
        b, n, d = x.shape
        q, k, v = self.qkv(x).reshape(b, n, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        q, k = self.rope.rotate(q, ang), self.rope.rotate(k, ang)
        out = F.scaled_dot_product_attention(q, k, v)
        return self.proj(out.transpose(1, 2).reshape(b, n, d))


class Block(nn.Module):
    def __init__(self, dim: int, heads: int, rope: PhysicalRoPE, conditioned: bool, mlp_ratio: float = 4.0):
        super().__init__()
        self.conditioned = conditioned
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=not conditioned, eps=1e-6)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=not conditioned, eps=1e-6)
        self.attn = Attention(dim, heads, rope)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim))
        if conditioned:  # per-block offset to the shared modulation (adaLN-single, as in PixArt-alpha)
            self.ada_bias = nn.Parameter(torch.zeros(6 * dim))

    def forward(self, x: torch.Tensor, ang: torch.Tensor, mod: torch.Tensor | None) -> torch.Tensor:
        """mod: (B, 6 * dim) shared modulation from the conditioning vector, or None."""
        if not self.conditioned:
            x = x + self.attn(self.norm1(x), ang)
            return x + self.mlp(self.norm2(x))
        s1, c1, g1, s2, c2, g2 = (mod + self.ada_bias)[:, None].chunk(6, -1)
        x = x + (1 + g1) * self.attn(self.norm1(x) * (1 + c1) + s1, ang)
        return x + (1 + g2) * self.mlp(self.norm2(x) * (1 + c2) + s2)


class Conditioning(nn.Module):
    """log2 voxel size (3), level and instrument -> a conditioning vector."""

    def __init__(self, dim: int, n_modalities: int, dropout: float):
        super().__init__()
        self.modality = nn.Embedding(n_modalities, dim)
        self.mlp = nn.Sequential(nn.Linear(4, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.out = nn.Sequential(nn.SiLU(), nn.Linear(dim, dim))
        self.dropout = dropout

    def forward(self, spacing_um: torch.Tensor, level: torch.Tensor, modality: torch.Tensor) -> torch.Tensor:
        if self.training and self.dropout > 0:
            modality = torch.where(torch.rand_like(modality, dtype=torch.float32) < self.dropout,
                                   torch.zeros_like(modality), modality)
        feats = torch.cat([torch.log2(spacing_um.clamp_min(1e-3)) / 10, level[:, None] / 8], -1)
        return self.out(self.mlp(feats) + self.modality(modality))


class ViTEncoder(nn.Module):
    def __init__(self, dim: int, depth: int, heads: int, patches: list, n_modalities: int = 8,
                 conditioning: bool = True, modality_dropout: float = 0.3, rope_min_um: float = 16.0,
                 rope_max_um: float = 410000.0, in_chans: int = 1):
        super().__init__()
        self.dim = dim
        self.conditioning = conditioning
        self.rope_min_um, self.rope_max_um = rope_min_um, rope_max_um
        self.embed = nn.ModuleDict({patch_key(p): nn.Linear(in_chans * int(math.prod(p)), dim) for p in patches})
        self.rope = PhysicalRoPE(dim // heads, rope_min_um, rope_max_um)
        self.cond = Conditioning(dim, n_modalities, modality_dropout) if conditioning else None
        self.blocks = nn.ModuleList([Block(dim, heads, self.rope, conditioning) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.apply(self._init)
        if conditioning:
            # one modulation layer shared by all blocks, zero-initialised so training starts from a plain ViT
            self.ada = nn.Linear(dim, 6 * dim)
            nn.init.zeros_(self.ada.weight)
            nn.init.zeros_(self.ada.bias)

    @staticmethod
    def _init(m: nn.Module) -> None:
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)

    def condition(self, spacing_um, level, modality):
        """(B, 6 * dim) modulation shared by every block, or None without conditioning."""
        if self.cond is None:
            return None
        return self.ada(F.silu(self.cond(spacing_um, level, modality)))

    def forward_tokens(self, tokens: torch.Tensor, pos_um: torch.Tensor, mod: torch.Tensor | None) -> torch.Tensor:
        ang = self.rope.angles(pos_um)
        for blk in self.blocks:
            tokens = blk(tokens, ang, mod)
        return self.norm(tokens)

    def forward(self, x: torch.Tensor, spacing_um: torch.Tensor, level: torch.Tensor, modality: torch.Tensor,
                patch) -> tuple[torch.Tensor, tuple[int, int, int]]:
        """Encode a whole crop. Returns tokens (B, N, dim) and the token grid."""
        raw, grid = patchify(x, patch)
        tokens = self.embed[patch_key(patch)](raw)
        pos = token_centres_um(grid, patch, spacing_um)
        return self.forward_tokens(tokens, pos, self.condition(spacing_um, level, modality)), grid


def build_encoder(model_cfg, patches: list) -> ViTEncoder:
    dim, depth, heads = SIZES[model_cfg.size]
    dim = model_cfg.dim or dim
    depth = model_cfg.depth or depth
    heads = model_cfg.heads or heads
    return ViTEncoder(dim, depth, heads, patches, n_modalities=len(model_cfg.modalities),
                      conditioning=model_cfg.conditioning, modality_dropout=model_cfg.modality_dropout,
                      rope_min_um=model_cfg.rope_min_um, rope_max_um=model_cfg.rope_max_um)
