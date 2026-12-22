"""Small hierarchical transformer that can run in a browser without distillation.

The structure follows the hand-programmed network of sensein/allineate (docs/hierarchical/SPEC.md) and SegFormer (Xie et
al., NeurIPS 2021); it is written from the papers. No code or weights of either are used.

* Five stages with overlapped patch merging. As in the residual U-Net, a stage halves an axis only while its voxels are not
  much larger than those of the finest axis (`resenc.stage_strides`).
* Positions in micrometers. The queries of a stage and its keys lie on different grids, and rotary angles from physical
  positions relate them. The keys are the mean of the tokens on the grid of the last stage, which keeps attention cheap at
  the fine stages.
* A global token holds voxel size, level and instrument. Attention can read it as one more key, and every feed-forward
  block adds a projection of it.
* Feed-forward blocks with a depthwise convolution, for detail between neighbours.
* All convolutions are 2-D (in plane, then along z), because browsers support these best.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from .resenc import stage_strides
from .vit import Conditioning, PhysicalRoPE, token_centres_um

CHANNELS = (48, 96, 160, 256, 320)
BLOCKS = (2, 2, 3, 3, 2)


def conv_zyx(x: torch.Tensor, plane: nn.Conv2d, depth: nn.Conv2d, stride=(1, 1, 1)) -> torch.Tensor:
    """x (b, c, D, H, W): a 3 x 3 convolution in each plane, then one of 3 along z."""
    b, c, d, h, w = x.shape
    x = F.conv2d(x.transpose(1, 2).reshape(b * d, c, h, w), plane.weight, plane.bias, tuple(stride[1:]), 1, 1, plane.groups)
    c, h, w = x.shape[1:]
    x = x.reshape(b, d, c, h, w).transpose(1, 2).reshape(b, c, d, h * w)
    x = F.conv2d(x, depth.weight, depth.bias, (stride[0], 1), (1, 0), 1, depth.groups)
    return x.reshape(b, c, -1, h, w)


def to_map(x: torch.Tensor, grid) -> torch.Tensor:
    """Tokens (b, n, c) as (b, c, D, H, W)."""
    return x.transpose(1, 2).reshape(x.shape[0], x.shape[2], *grid)


def to_tokens(x: torch.Tensor) -> torch.Tensor:
    return x.flatten(2).transpose(1, 2)


def pooled(x: torch.Tensor, by) -> torch.Tensor:
    """Means over blocks of `by` voxels per axis, one axis at a time."""
    for ax, r in enumerate(by, 2):
        if r > 1:
            x = x.reshape(*x.shape[:ax], x.shape[ax] // r, r, *x.shape[ax + 1:]).mean(ax + 1)
    return x


def rank(x: torch.Tensor, visible: torch.Tensor | None = None, keys: int = 4096) -> torch.Tensor:
    """Each voxel's place in the intensity distribution of its crop, 0 to 1, from at most `keys` evenly spaced voxels.
    Any increasing change of the intensities leaves it as it is. Hidden voxels do not count."""
    v = x.flatten(1).float()
    step = -(-v.shape[1] // keys)
    k = v[:, ::step]
    n = k.shape[1]
    if visible is not None:
        seen = visible.flatten(1)[:, ::step] > 0
        k, n = torch.where(seen, k, torch.inf), seen.sum(1, keepdim=True).clamp_min(1)
    k = k.sort(1).values.contiguous()
    return ((torch.searchsorted(k, v) + torch.searchsorted(k, v, right=True)) / (2 * n)).reshape(x.shape)


class HierBlock(nn.Module):
    def __init__(self, dim: int, heads: int, rope: PhysicalRoPE, ratio: int = 4):
        super().__init__()
        self.heads, self.rope = heads, rope
        self.norm1, self.norm_k, self.norm2 = (nn.LayerNorm(dim, eps=1e-6) for _ in range(3))
        self.q, self.kv, self.proj = nn.Linear(dim, dim), nn.Linear(dim, 2 * dim), nn.Linear(dim, dim)
        hidden = ratio * dim
        self.up, self.read, self.down = nn.Linear(dim, hidden), nn.Linear(dim, hidden), nn.Linear(hidden, dim)
        self.plane = nn.Conv2d(hidden, hidden, 3, padding=1, groups=hidden)
        self.depth = nn.Conv2d(hidden, hidden, (3, 1), padding=(1, 0), groups=hidden)

    def forward(self, x: torch.Tensor, grid, token: torch.Tensor, by, ang: tuple, key_ang: tuple) -> torch.Tensor:
        """x (b, n, dim) on `grid`, the global token (b, 1, dim), and how many tokens per axis make one key."""
        b, n, d = x.shape
        y = self.norm1(x)
        keys = self.norm_k(torch.cat([token, to_tokens(pooled(to_map(y, grid), by))], 1))
        q = self.q(y).reshape(b, n, self.heads, -1).transpose(1, 2)
        k, v = self.kv(keys).reshape(b, keys.shape[1], 2, self.heads, -1).permute(2, 0, 3, 1, 4)
        q = self.rope.rotate(q, ang)
        k = torch.cat([k[:, :, :1], self.rope.rotate(k[:, :, 1:], key_ang)], 2)  # the global token has no place
        x = x + self.proj(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, n, d))
        y = self.up(self.norm2(x)) + self.read(token)
        y = y + to_tokens(conv_zyx(to_map(y, grid), self.plane, self.depth))
        return x + self.down(F.gelu(y))


class HierEncoder(nn.Module):
    def __init__(self, channels=CHANNELS, blocks=BLOCKS, n_modalities: int = 8, conditioning: bool = True,
                 modality_dropout: float = 0.3, rope_min_um: float = 16.0, rope_max_um: float = 410000.0,
                 rank_input: bool = False):
        super().__init__()
        self.channels, self.rank_input = tuple(channels), rank_input
        before = (1, *channels)
        self.merge = nn.ModuleList([nn.Conv2d(a, b, 3, padding=1) for a, b in zip(before, channels)])
        self.merge_z = nn.ModuleList([nn.Conv2d(c, c, (3, 1), padding=(1, 0), groups=c) for c in channels])
        self.merge_norm = nn.ModuleList([nn.LayerNorm(c, eps=1e-6) for c in channels])
        self.stages, self.ropes = nn.ModuleList(), nn.ModuleList()
        for c, n in zip(channels, blocks):
            heads = max(1, c // 64)
            self.ropes.append(PhysicalRoPE(c // heads, rope_min_um, rope_max_um))
            self.stages.append(nn.ModuleList([HierBlock(c, heads, self.ropes[-1]) for _ in range(n)]))
        self.norms = nn.ModuleList([nn.LayerNorm(c, eps=1e-6) for c in channels])
        self.cond = Conditioning(256, n_modalities, modality_dropout) if conditioning else None
        self.token = nn.Parameter(torch.zeros(256))
        self.read = nn.ModuleList([nn.Linear(256, c) for c in channels])
        self.hidden = nn.Parameter(torch.zeros(channels[0]))  # takes the place of hidden tokens in the first stage
        self.apply(self._init)

    @staticmethod
    def _init(m: nn.Module) -> None:
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            nn.init.zeros_(m.bias)

    def strides(self, g: dict) -> list[tuple[int, int, int]]:
        """Of each stage; the first stage already works on merged voxels."""
        return stage_strides(g["image"].shape[2:], g["patch"], len(self.channels) + 1)[1:]

    def tables(self, crop, strides, spacing: torch.Tensor, level: torch.Tensor, modality: torch.Tensor) -> list[torch.Tensor]:
        """All that depends on the voxel size and not on the image: for each stage the global token, and the cosines and sines
        of the positions of its tokens and of the keys."""
        token = self.token.expand(len(spacing), -1)
        if self.cond is not None:
            token = token + self.cond(spacing, level, self.cond.drop(modality))
        whole = [math.prod(s[ax] for s in strides) for ax in range(3)]
        key_um = token_centres_um([n // w for n, w in zip(crop, whole)], whole, spacing)
        out, done = [], [1, 1, 1]
        for rope, read, stride in zip(self.ropes, self.read, strides):
            done = [a * b for a, b in zip(done, stride)]
            own_um = token_centres_um([n // d for n, d in zip(crop, done)], done, spacing)
            out += [read(token)[:, None], *rope.angles(own_um), *rope.angles(key_um)]
        return out

    def forward(self, g: dict, visible: torch.Tensor | None = None) -> list[torch.Tensor]:
        """The output of every stage, finest first, for a group of samples (`MAE.forward`)."""
        x, strides = g["image"], self.strides(g)
        if self.rank_input:
            x = rank(x, visible)
        if visible is not None:
            x = x * visible
        return self.compute(x, strides, self.tables(x.shape[2:], strides, g["spacing_um"], g["level"], g["modality"]), visible)

    def compute(self, x: torch.Tensor, strides, tables: list[torch.Tensor],
                visible: torch.Tensor | None = None) -> list[torch.Tensor]:
        """`forward` for an image that is ranked and masked already, with the result of `tables`."""
        whole = [math.prod(s[ax] for s in strides) for ax in range(3)]
        out, done = [], [1, 1, 1]
        for i, stride in enumerate(strides):
            x = conv_zyx(x, self.merge[i], self.merge_z[i], stride)
            grid, done = x.shape[2:], [a * b for a, b in zip(done, stride)]
            t = self.merge_norm[i](to_tokens(x))
            if i == 0 and visible is not None:  # patches are larger than these tokens, so each is hidden or visible as a whole
                shown = to_tokens(visible[:, :, ::stride[0], ::stride[1], ::stride[2]])
                t = t * shown + self.hidden * (1 - shown)
            token, cos, sin, key_cos, key_sin = tables[5 * i:5 * i + 5]
            for block in self.stages[i]:
                t = block(t, grid, token, [w // d for w, d in zip(whole, done)], (cos, sin), (key_cos, key_sin))
            x = to_map(self.norms[i](t), grid)
            out.append(x)
        return out

    def features(self, g: dict, taps: list[int] | None = None) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """Feature maps (b, channels, D, H, W), finest first, each with its voxel size in um (b, 3): of the stages `taps`,
        counted from 1, or of all."""
        out, spacing = [], g["spacing_um"]
        for x, s in zip(self(g), self.strides(g)):
            spacing = spacing * spacing.new_tensor(s)
            out.append((x, spacing))
        return [out[i - 1] for i in taps] if taps else out


class HierDecoder(nn.Module):
    """Every stage projected to `dim` channels, brought to the grid of the first stage and added; then voxels."""

    def __init__(self, channels=CHANNELS, dim: int = 128, outputs: int = 1):
        super().__init__()
        self.proj = nn.ModuleList([nn.Conv3d(c, dim, 1) for c in channels])
        self.mix = nn.Sequential(nn.GELU(), nn.Conv3d(dim, dim, 1), nn.GELU())
        self.voxels = nn.ConvTranspose3d(dim, outputs, 2, 2)

    def forward(self, maps: list[torch.Tensor], g: dict, visible: torch.Tensor | None = None) -> torch.Tensor:
        size, total = maps[0].shape[2:], 0
        for m, x in zip(self.proj, maps):
            x = m(x)
            for ax in range(2, 5):
                x = x.repeat_interleave(size[ax - 2] // x.shape[ax], ax)
            total = total + x
        stride = [n // k for n, k in zip(g["image"].shape[2:], size)]
        w = self.voxels.weight
        for ax, s in enumerate(stride, 2):
            if s == 1:
                w = w.mean(ax, keepdim=True)
        return F.conv_transpose3d(self.mix(total), w, self.voxels.bias, stride)
