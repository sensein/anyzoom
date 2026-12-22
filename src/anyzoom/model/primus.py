"""Primus-M (arXiv 2503.01835) with the conditioning of this package, to start from published weights (`init.py`).

The blocks are those of EVA-02 as the checkpoint has them: attention with a layer norm on its output before the last projection, a
gated feed-forward layer (SwiGLU) with a layer norm, and a learned scale on both branches. The scale and the weights of the
norms before each branch are part of the per-block offset of the modulation (`Block.ada_bias`), which has the same six terms.
With a modulation of zero the network is therefore exactly the published one.

Positions. The checkpoint was trained with positions counted in tokens of 8 x 8 x 8 voxels of 1 mm. Here a position is a
place in micrometers divided by eight voxels of the crop, whatever the patch shape and voxel size are. At 8 x 8 x 8 this is
the counting of the checkpoint. Two tokens that are eight voxels apart are treated alike at 1 um and at 1 mm, as in the
original, and the size of the voxels reaches the network through the conditioning. The learned absolute embedding of the
20 x 20 x 20 tokens of a training crop is stretched over the crop by linear interpolation.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from .vit import Attention, Block, PhysicalRoPE, ViTEncoder

DIM, DEPTH, HEADS, GRID, SCALE = 864, 16, 12, 20, 0.1
UNIT = 8  # voxels
TEMPERATURE = 10000.0
EPS = 1e-5  # of every layer norm in the reference


class IndexRoPE(PhysicalRoPE):
    """Rotary encoding with the frequencies 10000^(-i/n) of each axis, for positions in units of eight voxels."""

    def __init__(self, head_dim: int):
        super().__init__(head_dim, 1.0, 2.0)
        for i, n in enumerate(self.split):
            setattr(self, f"freq{i}", TEMPERATURE ** (-torch.arange(n) / n))


class NormedAttention(Attention):
    def __init__(self, dim: int, heads: int, rope: PhysicalRoPE, qk_norm: bool = False):
        super().__init__(dim, heads, rope, qk_norm)
        self.proj = nn.Sequential(nn.LayerNorm(dim, eps=EPS), nn.Linear(dim, dim))


class SwiGLU(nn.Module):
    def __init__(self, dim: int, hidden: int):
        super().__init__()
        self.gate, self.value = nn.Linear(dim, hidden), nn.Linear(dim, hidden)
        self.norm, self.out = nn.LayerNorm(hidden, eps=EPS), nn.Linear(hidden, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.out(self.norm(F.silu(self.gate(x)) * self.value(x)))


class PrimusEncoder(ViTEncoder):
    def __init__(self, dim: int, depth: int, heads: int, patches: list, grid: int = GRID, **kw):
        kw["conditioning"] = True  # the block offsets are part of the published network
        super().__init__(dim, depth, heads, patches, **kw)
        if dim % heads or (dim // heads) % 6:
            raise ValueError(f"a width of {dim} with {heads} heads leaves no equal share of the rotary pairs per axis")
        self.rope = IndexRoPE(dim // heads)
        hidden = int(dim * 4 * 2 / 3)
        for i, blk in enumerate(self.blocks):
            blk.attn, blk.mlp = NormedAttention(dim, heads, self.rope, kw.get("qk_norm", False)), SwiGLU(dim, hidden)
            blk.attn.apply(self._init)
            blk.mlp.apply(self._init)
            with torch.no_grad():  # as the reference: residual branches start small, and smaller with depth
                offset(blk)[2].fill_(SCALE - 1)
                offset(blk)[5].fill_(SCALE - 1)
                blk.attn.proj[1].weight.div_((2.0 * (i + 1)) ** 0.5)
                blk.mlp.out.weight.div_((2.0 * (i + 1)) ** 0.5)
        for m in self.modules():
            if isinstance(m, nn.LayerNorm):
                m.eps = EPS
        self.absolute = nn.Parameter(torch.zeros(1, dim, grid, grid, grid))
        nn.init.trunc_normal_(self.absolute, std=0.02)

    @staticmethod
    def _init(m: nn.Module) -> None:
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)

    def places(self, pos_um: torch.Tensor, spacing_um: torch.Tensor) -> torch.Tensor:
        return pos_um / (UNIT * spacing_um[:, None])

    def standing(self, grid) -> torch.Tensor:
        same = tuple(grid) == tuple(self.absolute.shape[2:])
        x = self.absolute if same else F.interpolate(self.absolute, tuple(grid), mode="trilinear", align_corners=False)
        return x.flatten(2).transpose(1, 2)


def offset(blk: Block) -> tuple[torch.Tensor, ...]:
    """Shift, scale - 1 and gate - 1 of the attention branch, then of the feed-forward branch, as views of the offset."""
    return blk.ada_bias.chunk(6)
