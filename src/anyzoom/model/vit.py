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
* Options against a modulation that grows without bound, all off by default: `cond_norm` gives the vector that enters the
  modulation layer a fixed length, `mod_limit` bounds shift, scale and gate of every block (`Block.modulation`), and `qk_norm`
  normalizes the queries and keys of every head.
"""

from __future__ import annotations

import functools
import math

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

# Root mean square of the conditioning vector with `cond_norm`: about its value in a new model without the norm, at any width.
# The usual 1 would make the shared modulation layer learn three times as fast.
COND_RMS = 0.3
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


BASE = 8  # voxels along each axis of the shared patch kernel


class SharedPatch(nn.Module):
    """One kernel of 8 x 8 x 8 voxels for every patch shape of 1, 2, 4 or 8 voxels per axis.

    A patch of fewer voxels is treated as if each voxel were repeated until there are eight. For an axis with twice the
    voxel size and half the patch this is the same piece of tissue, so shapes share what they learn, and a shape that is
    rare in training still has a trained kernel. A small vector per axis and size, which starts at zero, tells the shapes
    apart: a plane repeated eight times is not a cube.
    """

    def __init__(self, dim: int, reverse: bool = False):
        super().__init__()
        self.reverse = reverse  # tokens to voxels
        self.linear = nn.Linear(dim, BASE**3) if reverse else nn.Linear(BASE**3, dim)
        self.size = None if reverse else nn.Parameter(torch.zeros(3, int(math.log2(BASE)) + 1, dim))

    def forward(self, x: torch.Tensor, patch) -> torch.Tensor:
        p = [int(v) for v in patch]
        if any(v < 1 or BASE % v for v in p):
            raise ValueError(f"patch {tuple(p)}: every side must be 1, 2, 4 or 8 voxels")
        blocks = [p[0], BASE // p[0], p[1], BASE // p[1], p[2], BASE // p[2]]
        w, b = self.linear.weight, self.linear.bias
        if self.reverse:  # the mean over the repeats of a voxel
            w = w.reshape(*blocks, -1).mean((1, 3, 5)).flatten(0, 2)
            return F.linear(x, w, b.reshape(blocks).mean((1, 3, 5)).flatten())
        w = w.reshape(-1, *blocks).sum((2, 4, 6)).flatten(1)
        return F.linear(x, w, b + sum(self.size[ax, int(math.log2(v))] for ax, v in enumerate(p)))


class PatchLayers(nn.ModuleDict):
    """One linear layer per patch shape."""

    def __init__(self, dim: int, patches: list, reverse: bool = False):
        sizes = {patch_key(p): int(math.prod(p)) for p in patches}
        super().__init__({k: nn.Linear(dim, n) if reverse else nn.Linear(n, dim) for k, n in sizes.items()})

    def forward(self, x: torch.Tensor, patch) -> torch.Tensor:
        return self[patch_key(patch)](x)


def patch_layer(kind: str, dim: int, patches: list, reverse: bool = False) -> nn.Module:
    if kind == "shared":
        return SharedPatch(dim, reverse)
    return PatchLayers(dim, patches, reverse)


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

    def angles(self, pos_um: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Cosines and sines (..., pairs) of the angles at the positions (..., 3)."""
        parts = [pos_um[..., i:i + 1] * getattr(self, f"freq{i}") for i in range(3) if self.split[i]]
        ang = torch.cat(parts, -1)
        return ang.cos(), ang.sin()

    def rotate(self, x: torch.Tensor, ang: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        """x (B, H, N, hd) with angles (B, N, pairs), or x (N, H, hd) with angles (N, pairs)."""
        cos, sin = (a[:, None].to(x.dtype) for a in ang)
        r = self.rot_dim
        x1, x2 = x[..., :r:2], x[..., 1:r:2]
        rot = torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], -1).flatten(-2)
        return torch.cat([rot, x[..., r:]], -1)


def attend(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, runs: list[tuple[int, int]]) -> torch.Tensor:
    """Attention within each sample for flat (N, heads, head dim) that hold, for each run (b, n), b samples of n tokens."""
    sizes = [b * n for b, n in runs]
    return torch.cat([F.scaled_dot_product_attention(*(t.reshape(b, n, *t.shape[1:]).transpose(1, 2) for t in part))
                      .transpose(1, 2).reshape(b * n, -1)
                      for (b, n), *part in zip(runs, q.split(sizes), k.split(sizes), v.split(sizes))])


class Attention(nn.Module):
    def __init__(self, dim: int, heads: int, rope: PhysicalRoPE, qk_norm: bool = False):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        self.rope = rope
        self.q_norm, self.k_norm = (nn.RMSNorm(dim // heads, eps=1e-6) if qk_norm else nn.Identity() for _ in range(2))

    def turned(self, q: torch.Tensor, k: torch.Tensor, ang: tuple) -> tuple[torch.Tensor, torch.Tensor]:
        """Queries and keys as attention compares them. The rotation keeps their length, so the norms come before it."""
        return self.rope.rotate(self.q_norm(q), ang), self.rope.rotate(self.k_norm(k), ang)

    def heads_of(self, x: torch.Tensor, ang: tuple) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Rotated queries, rotated keys and values (N, heads, head dim) of flat tokens (N, dim)."""
        q, k, v = self.qkv(x).reshape(x.shape[0], 3, self.heads, -1).unbind(1)
        return *self.turned(q, k, ang), v

    def forward(self, x: torch.Tensor, ang: tuple, mask: torch.Tensor | None = None,
                runs: list[tuple[int, int]] | None = None) -> torch.Tensor:
        """x (B, N, dim), or with `runs` a flat (N, dim) that holds, for each run (b, n), b samples of n tokens."""
        if runs is not None:
            return self.proj(attend(*self.heads_of(x, ang), runs))
        b, n, d = x.shape
        q, k, v = self.qkv(x).reshape(b, n, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        q, k = self.turned(q, k, ang)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return self.proj(out.transpose(1, 2).reshape(b, n, d))


class Block(nn.Module):
    compiled = False  # `compile_blocks`
    recompute = False  # `recompute_blocks`

    def __init__(self, dim: int, heads: int, rope: PhysicalRoPE, conditioned: bool, mlp_ratio: float = 4.0,
                 mod_limit: float = 0.0, qk_norm: bool = False):
        super().__init__()
        self.conditioned, self.mod_limit = conditioned, mod_limit
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=not conditioned, eps=1e-6)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=not conditioned, eps=1e-6)
        self.attn = Attention(dim, heads, rope, qk_norm)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim))
        if conditioned:  # per-block offset to the shared modulation (adaLN-single, as in PixArt-alpha)
            self.ada_bias = nn.Parameter(torch.zeros(6 * dim))

    def modulation(self, mod: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """Shift, scale - 1 and gate - 1 of the attention branch, then of the feed-forward branch: the shared modulation
        with the offset of this block. With a limit L each value x becomes L tanh(x / L): almost x for small values, and
        never beyond L."""
        m = mod + self.ada_bias
        if self.mod_limit:
            m = self.mod_limit * torch.tanh(m / self.mod_limit)
        return m.chunk(6, -1)

    def forward(self, x: torch.Tensor, ang: tuple, mod: torch.Tensor | None, mask: torch.Tensor | None = None,
                runs: list[tuple[int, int]] | None = None) -> torch.Tensor:
        """mod: the shared modulation from the conditioning vector, or None: (B, 1, 6 * dim) for samples, or one row per
        token. In packed sequences `mask` gives which tokens attend to each other. For `runs` see `Attention`."""
        if runs is not None and self.compiled:
            before, after = _compiled()
            q, k, v = before(self, x, *ang, mod)
            return after(self, x, attend(q, k, v, runs), mod)
        if not self.conditioned:
            x = x + self.attn(self.norm1(x), ang, mask, runs)
            return x + self.mlp(self.norm2(x))
        s1, c1, g1, s2, c2, g2 = self.modulation(mod)
        x = x + (1 + g1) * self.attn(self.norm1(x) * (1 + c1) + s1, ang, mask, runs)
        return x + (1 + g2) * self.mlp(self.norm2(x) * (1 + c2) + s2)


def _before(blk: Block, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, mod: torch.Tensor | None):
    """A block on flat tokens up to its attention."""
    if mod is None:
        return blk.attn.heads_of(blk.norm1(x), (cos, sin))
    s1, c1, *_ = blk.modulation(mod)
    return blk.attn.heads_of(blk.norm1(x) * (1 + c1) + s1, (cos, sin))


def _after(blk: Block, x: torch.Tensor, attended: torch.Tensor, mod: torch.Tensor | None) -> torch.Tensor:
    """The rest of the block."""
    if mod is None:
        x = x + blk.attn.proj(attended)
        return x + blk.mlp(blk.norm2(x))
    _, _, g1, s2, c2, g2 = blk.modulation(mod)
    x = x + (1 + g1) * blk.attn.proj(attended)
    return x + (1 + g2) * blk.mlp(blk.norm2(x) * (1 + c2) + s2)


def compiled(f):
    """`f` compiled for inputs of changing size.

    The vectorized code that PyTorch 2.16 generates for CPUs reads and writes outside its arrays: gradients and outputs of a
    block were NaN with AVX2, and memory was corrupted with AVX-512 (#112). One value at a time is right on both. This setting
    is for CPUs only; code for GPUs comes from another generator.
    """
    import torch._inductor.config as config
    config.cpp.simdlen = 1
    return torch.compile(f, dynamic=True)


@functools.cache
def _compiled():
    return compiled(_before), compiled(_after)


def compile_blocks(model: nn.Module) -> nn.Module:
    """Compile the two parts of every ViT block around its attention, for batches with several token counts.

    The compiler cannot trace the split into token counts, whose number and sizes change with every batch. Both parts work
    on a list of all tokens, so one compiled version serves all batches and all blocks of one width.
    """
    for m in model.modules():
        if isinstance(m, Block):
            m.compiled = True
    return model


def recompute_blocks(model: nn.Module) -> nn.Module:
    """Compute the activations of every ViT block again in the backward pass instead of keeping them."""
    for m in model.modules():
        if isinstance(m, Block):
            m.recompute = True
    return model


def _through(blk: Block, x: torch.Tensor, *args) -> torch.Tensor:
    if blk.recompute and torch.is_grad_enabled():
        return checkpoint(blk, x, *args, use_reentrant=False)
    return blk(x, *args)


def token_rows(b: int, n: int, n_context: int, device) -> torch.Tensor:
    """Row of the modulation for each token of samples with n tokens of the crop, then n_context of its context."""
    r = torch.arange(b, device=device)[:, None]
    return torch.cat([r.expand(b, n), (r + b).expand(b, n_context)], 1)


def pack(counts: list[int], length: int) -> list[list[int]]:
    """Put sequences of the given lengths into rows of at most `length` tokens (or the longest), longest first."""
    length = max(length, *counts)
    rows, room = [], []
    for i in sorted(range(len(counts)), key=lambda i: -counts[i]):
        for r, left in enumerate(room):
            if counts[i] <= left:
                rows[r].append(i)
                room[r] -= counts[i]
                break
        else:
            rows.append([i])
            room.append(length - counts[i])
    return rows


def run_blocks(blocks, rope: PhysicalRoPE, tokens: list[torch.Tensor], pos: list[torch.Tensor],
               mods: list[torch.Tensor] | None, attention: str = "groups", length: int = 1024,
               rows: list[torch.Tensor | None] | None = None) -> list[torch.Tensor]:
    """Transformer blocks over samples with different token counts. Attention stays within a sample.

    `tokens`, `pos` and `mods` hold (b, n, ...) for each group of samples with the same count. All ways give the same
    result. With `groups`, the tokens of all samples form one list, and only the attention itself runs once per token
    count: with 10 counts in a batch, a pass for each of them through the whole block costs a GPU more time to start than
    to compute. With `mask`, all samples are packed into rows of about `length` tokens, and a block-diagonal mask
    separates them. `rows` gives, for groups whose samples hold tokens of two crops, the row of the group's `mods` that
    belongs to each token (b, n); for the others, row i belongs to sample i.
    """
    shapes = [t.shape[:2] for t in tokens]
    rows = rows if rows is not None and mods is not None else [None] * len(tokens)

    if len(tokens) == 1 and not (attention == "groups" and blocks[0].compiled):
        x, ang = tokens[0], rope.angles(pos[0])
        mod = mods[0][:, None] if mods is not None and rows[0] is None else mods[0][rows[0]] if mods is not None else None
        for blk in blocks:
            x = _through(blk, x, ang, mod)
        return [x]

    def row_of_tokens(groups) -> torch.Tensor:
        """The row in the concatenated `mods` of all groups for every token of these groups, one after another."""
        out, first = [None] * len(tokens), 0
        for i, (b, n) in enumerate(shapes):
            r = rows[i] if rows[i] is not None else torch.arange(b, device=tokens[i].device)[:, None].expand(b, n)
            out[i] = r.flatten() + first
            first += len(mods[i])
        return torch.cat([out[i] for i in groups])

    if attention == "groups":
        order = sorted(range(len(tokens)), key=lambda i: shapes[i][1])
        runs: list = []
        for i in order:
            b, n = shapes[i]
            if runs and runs[-1][1] == n:
                runs[-1] = (runs[-1][0] + b, n)
            else:
                runs.append((b, n))
        x = torch.cat([tokens[i].flatten(0, 1) for i in order])
        ang = rope.angles(torch.cat([pos[i].flatten(0, 1) for i in order]))
        mod = torch.cat(mods).index_select(0, row_of_tokens(order)) if mods is not None else None
        for blk in blocks:
            x = _through(blk, x, ang, mod, None, runs)
        out: list = [None] * len(tokens)
        for i, part in zip(order, x.split([shapes[i][0] * shapes[i][1] for i in order])):
            out[i] = part.reshape(*shapes[i], -1)
        return out
    counts = [n for b, n in shapes for _ in range(b)]
    start = [0]
    for n in counts:
        start.append(start[-1] + n)
    lines = pack(counts, length)
    width = max(sum(counts[i] for i in row) for row in lines)
    take = torch.full((len(lines), width), start[-1])  # where each place of a row comes from; the last index is padding
    sample = torch.full((len(lines), width), -1)
    for r, row in enumerate(lines):
        at = 0
        for i in row:
            take[r, at:at + counts[i]] = torch.arange(start[i], start[i + 1])
            sample[r, at:at + counts[i]] = i
            at += counts[i]
    back = torch.empty(start[-1] + 1, dtype=torch.long)
    back[take.flatten()] = torch.arange(take.numel())
    dev = tokens[0].device
    take, sample, back = (t.to(dev, non_blocking=True) for t in (take, sample, back[:-1]))
    flat = torch.cat([t.flatten(0, 1) for t in tokens])
    places = torch.cat([p.flatten(0, 1) for p in pos])
    x = torch.cat([flat, flat.new_zeros(1, flat.shape[1])])[take]
    ang = rope.angles(torch.cat([places, places.new_zeros(1, 3)])[take])
    mask = (sample[:, :, None] == sample[:, None, :])[:, None]
    mod = None
    if mods is not None:
        mod = torch.cat(mods)[torch.cat([row_of_tokens(range(len(tokens))), sample.new_zeros(1)])[take]]
    for blk in blocks:
        x = _through(blk, x, ang, mod, mask)
    x = x.flatten(0, 1)[back]
    return [part.reshape(b, n, -1) for part, (b, n) in zip(x.split([b * n for b, n in shapes]), shapes)]


class Conditioning(nn.Module):
    """log2 voxel size (3), level and instrument -> a conditioning vector."""

    def __init__(self, dim: int, n_modalities: int, dropout: float):
        super().__init__()
        self.modality = nn.Embedding(n_modalities, dim)
        self.mlp = nn.Sequential(nn.Linear(4, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.out = nn.Sequential(nn.SiLU(), nn.Linear(dim, dim))
        self.dropout = dropout

    def drop(self, modality: torch.Tensor) -> torch.Tensor:
        """In training, the instrument of some samples replaced by 0, unknown."""
        if not self.training or self.dropout <= 0:
            return modality
        return torch.where(torch.rand_like(modality, dtype=torch.float32) < self.dropout, torch.zeros_like(modality), modality)

    def forward(self, spacing_um: torch.Tensor, level: torch.Tensor, modality: torch.Tensor) -> torch.Tensor:
        feats = torch.cat([torch.log2(spacing_um.clamp_min(1e-3)) / 10, level[:, None] / 8], -1)
        return self.out(self.mlp(feats) + self.modality(modality))


class Markers(nn.Module):
    """A vector per stain or map, added to the tokens of a channel. The first, for unknown, is always zero, and the others start
    at zero. Checkpoints from before markers existed have none, and load as if all were zero."""

    def __init__(self, n: int, dim: int):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(n + 1, dim))

    def forward(self, marker: torch.Tensor | None) -> torch.Tensor | float:
        """(b, 1, dim) for markers (b,)."""
        return 0.0 if marker is None else (self.weight[marker] * (marker > 0)[:, None])[:, None]

    def _load_from_state_dict(self, state_dict, prefix, *args):
        state_dict.setdefault(prefix + "weight", torch.zeros_like(self.weight))
        super()._load_from_state_dict(state_dict, prefix, *args)


class ViTEncoder(nn.Module):
    def __init__(self, dim: int, depth: int, heads: int, patches: list, n_modalities: int = 8,
                 conditioning: bool = True, modality_dropout: float = 0.3, rope_min_um: float = 16.0,
                 rope_max_um: float = 410000.0, patch_embed: str = "per_shape", attention: str = "groups",
                 pack_tokens: int = 1024, n_markers: int = 0, cond_norm: bool = False, mod_limit: float = 0.0,
                 qk_norm: bool = False):
        super().__init__()
        self.dim = dim
        self.marker_dropout = modality_dropout
        self.patch_embed, self.attention, self.pack_tokens = patch_embed, attention, pack_tokens
        self.conditioning, self.cond_norm = conditioning, cond_norm
        self.rope_min_um, self.rope_max_um = rope_min_um, rope_max_um
        self.embed = patch_layer(patch_embed, dim, patches)
        self.rope = PhysicalRoPE(dim // heads, rope_min_um, rope_max_um)
        self.cond = Conditioning(dim, n_modalities, modality_dropout) if conditioning else None
        self.blocks = nn.ModuleList([Block(dim, heads, self.rope, conditioning, mod_limit=mod_limit, qk_norm=qk_norm)
                                     for _ in range(depth)])
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.context_mark = nn.Parameter(torch.zeros(dim))  # added to the tokens of a context crop
        self.apply(self._init)
        self.marker = Markers(n_markers, dim)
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

    def shown_markers(self, g: dict) -> list[torch.Tensor | None]:
        """The marker (b,) of each channel of a group, some of them replaced by 0, unknown, in training."""
        channels = [g.get("marker"), *(c.get("marker") for c in g.get("channels", ()))]
        if not self.training or self.marker_dropout <= 0 or len(self.marker.weight) == 1:
            return channels
        return [None if m is None else torch.where(torch.rand(m.shape, device=m.device) < self.marker_dropout, 0, m)
                for m in channels]

    def places(self, pos_um: torch.Tensor, spacing_um: torch.Tensor) -> torch.Tensor:
        """The positions (b, n, 3) that the rotary encoding takes, from micrometres and the voxel size of the crop (b, 3)."""
        return pos_um

    def standing(self, grid) -> torch.Tensor | None:
        """An embedding of the place in the crop (1, n, dim) that is added to the tokens of a grid, if the encoder has one."""
        return None

    def conditions(self, groups: list[dict]) -> list[torch.Tensor] | None:
        """(b, 6 * dim) modulation for each group, shared by every block, or None without conditioning. A group with a
        context has b more rows for the tokens of the context: the same instrument at another voxel size and level."""
        if self.cond is None:
            return None
        mod = self.shared_modulation(groups)[1]
        return list(mod.split([len(g["level"]) * (2 if g.get("context") else 1) for g in groups]))

    def shared_modulation(self, groups: list[dict], drop: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
        """The conditioning vectors (rows, dim) of all groups before `cond_norm`, and the modulation made from them. Without
        `drop` no instrument is hidden."""
        spacing, level, modality = [], [], []
        for g in groups:
            m = self.cond.drop(g["modality"]) if drop else g["modality"]
            for crop in (g, g["context"]) if g.get("context") else (g,):
                spacing.append(crop["spacing_um"])
                level.append(crop["level"])
                modality.append(m)
        c = F.silu(self.cond(torch.cat(spacing), torch.cat(level), torch.cat(modality)))
        return c, self.ada(COND_RMS * F.layer_norm(c, c.shape[-1:]) if self.cond_norm else c)

    @torch.no_grad()
    def modulation_sizes(self, groups: list[dict]) -> dict[str, torch.Tensor]:
        """For the log: the largest absolute shift, scale and gate over samples and blocks, before `mod_limit` so that growth
        still shows, and the mean length of the conditioning vectors, before `cond_norm`."""
        c, mod = self.shared_modulation(groups, drop=False)
        ends = torch.stack([mod.amax(0), mod.amin(0)])[:, None] + torch.stack([b.ada_bias for b in self.blocks])
        shift, scale, gate = ends.abs().reshape(-1, 3, self.dim).amax((0, 2))
        return {"mod_shift": shift, "mod_scale": scale, "mod_gate": gate, "cond_length": c.norm(dim=-1).mean()}

    def forward_tokens(self, tokens: list[torch.Tensor], pos_um: list[torch.Tensor],
                       mods: list[torch.Tensor] | None, rows: list | None = None) -> list[torch.Tensor]:
        """Tokens (b, n, dim) of each group of equal shape, through all blocks."""
        return [self.norm(t) for t in run_blocks(self.blocks, self.rope, tokens, pos_um, mods, self.attention,
                                                 self.pack_tokens, rows)]

    def forward(self, x: torch.Tensor, spacing_um: torch.Tensor, level: torch.Tensor, modality: torch.Tensor,
                patch, context: dict | None = None, marker: torch.Tensor | None = None,
                channels=()) -> tuple[torch.Tensor, tuple[int, int, int]]:
        """Encode a whole crop. Returns tokens (B, N, dim) and the token grid.

        `marker` (B,) says what the image shows, 1 + its place in `model.markers` or 0 for unknown. `channels` are further
        images of the same place, each with `image` and `marker`. Each channel has tokens of its own, and the result is
        their mean, so it does not depend on the order of the channels.

        `context` is a second, coarser crop of the same place: `image`, `spacing_um`, `level`, `patch`, and `offset_um`, its
        first corner from that of the crop. Its tokens take part in attention and are left out of the result.
        """
        raw, grid = patchify(x, patch)
        conds = self.conditions([{"spacing_um": spacing_um, "level": level, "modality": modality, "context": context}])
        tokens, pos, rows = self.embed(raw, patch), token_centres_um(grid, patch, spacing_um), None
        if (at := self.standing(grid)) is not None:
            tokens = tokens + at
        if channels:
            more = [self.embed(patchify(c["image"], patch)[0], patch) + (0 if at is None else at) + self.marker(c.get("marker"))
                    for c in channels]
            tokens, pos = torch.cat([tokens + self.marker(marker), *more], 1), pos.repeat(1, 1 + len(channels), 1)
        else:
            tokens = tokens + self.marker(marker)
        n = tokens.shape[1]
        if context is not None:
            c_raw, c_grid = patchify(context["image"], context["patch"])
            at = self.standing(c_grid)
            for raw, m in ((c_raw, marker), *((patchify(c["image"], context["patch"])[0], f.get("marker"))
                                              for c, f in zip(context.get("channels", ()), channels))):
                around = self.embed(raw, context["patch"]) + self.context_mark + self.marker(m)
                tokens = torch.cat([tokens, around if at is None else around + at], 1)
                pos = torch.cat([pos, token_centres_um(c_grid, context["patch"], context["spacing_um"])
                                 + context["offset_um"][:, None]], 1)
            rows = [token_rows(len(x), n, tokens.shape[1] - n, x.device)]
        out = self.forward_tokens([tokens], [self.places(pos, spacing_um)], conds, rows)[0]
        return self.over_channels(out[:, :n], 1 + len(channels)), grid

    @staticmethod
    def over_channels(x: torch.Tensor, channels: int) -> torch.Tensor:
        """Mean over the channels of tokens (b, channels * n, dim), one channel after another."""
        return x if channels == 1 else x.reshape(len(x), channels, -1, x.shape[-1]).mean(1)

    def features(self, g: dict, taps: list[int] | None = None) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """The tokens of a group as feature maps (b, dim, gz, gy, gx) with their voxel size in um (b, 3): after each of the
        blocks `taps`, counted from 1, or after the last."""
        kept: dict[int, torch.Tensor] = {}
        hooks = [self.blocks[i - 1].register_forward_hook(lambda m, a, out, i=i: kept.__setitem__(i, out))
                 for i in taps or []]
        try:
            x, grid = self(g["image"], g["spacing_um"], g["level"], g["modality"], g["patch"], g.get("context"),
                           g.get("marker"), g.get("channels", ()))
        finally:
            for h in hooks:
                h.remove()
        spacing = g["spacing_um"] * g["spacing_um"].new_tensor(g["patch"])
        k = 1 + len(g.get("channels", ()))
        maps = [self.over_channels(self.norm(kept[i])[:, :k * x.shape[1]], k) for i in taps] if taps else [x]
        return [(m.transpose(1, 2).reshape(len(m), -1, *grid), spacing) for m in maps]


def build_encoder(model_cfg, patches: list) -> ViTEncoder:
    dim, depth, heads = SIZES[model_cfg.size]
    dim = model_cfg.dim or dim
    depth = model_cfg.depth or depth
    heads = model_cfg.heads or heads
    return ViTEncoder(dim, depth, heads, patches, n_modalities=len(model_cfg.modalities),
                      conditioning=model_cfg.conditioning, modality_dropout=model_cfg.modality_dropout,
                      rope_min_um=model_cfg.rope_min_um, rope_max_um=model_cfg.rope_max_um,
                      patch_embed=model_cfg.patch_embed, attention=model_cfg.attention, pack_tokens=model_cfg.pack_tokens,
                      n_markers=len(model_cfg.markers), cond_norm=model_cfg.cond_norm, mod_limit=model_cfg.mod_limit,
                      qk_norm=model_cfg.qk_norm)
