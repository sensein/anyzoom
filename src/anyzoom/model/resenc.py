"""Residual encoder U-Net in the configuration ResEnc-L of nnU-Net (Isensee et al., MICCAI 2024), for crops of any voxel size.

Written from the published description: six stages of 1, 3, 4, 6, 6 and 6 residual blocks with 32, 64, 128, 256, 320 and 320
channels, a decoder with one convolution per stage, 3 x 3 x 3 kernels, instance normalization and leaky ReLU. Three things
are added for this project:

* Pooling per crop. A stage halves an axis only if its voxels are not much larger than those of the finest axis, and if at
  least `MIN_SIZE` voxels remain. The patch of the crop tells how the voxel sizes compare: 1 x 8 x 8 for planes, 4 x 8 x 8
  for slabs with thick sections. All crops share the same weights.
* Conditioning. Each stage scales and shifts its channels (FiLM) by log2 voxel size per axis, level and instrument. It
  starts as the identity.
* Masks. With a mask, every convolution sees zeros in place of hidden voxels and writes only where its input was visible,
  and the normalization uses visible voxels only, as in sparse convolutions. Hidden voxels therefore have no influence on
  the encoder (Tian et al., ICLR 2023, and Woo et al., CVPR 2023, describe this for 2-D networks).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from .vit import Conditioning

CHANNELS = (32, 64, 128, 256, 320, 320)
BLOCKS = (1, 3, 4, 6, 6, 6)
MIN_SIZE = 4


def stage_strides(crop, patch, stages: int) -> list[tuple[int, int, int]]:
    """The stride of each stage per axis, for a crop in voxels and the patch that fits its voxel sizes."""
    size = [int(n) for n in crop]
    spacing = [8 // int(p) for p in patch]  # relative to the finest axis
    out = [(1, 1, 1)]
    for _ in range(stages - 1):
        can = [n % 2 == 0 and n // 2 >= MIN_SIZE for n in size]
        finest = min((e for e, c in zip(spacing, can) if c), default=0)
        s = [2 if c and e < 2 * finest else 1 for e, c in zip(spacing, can)]
        size = [n // k for n, k in zip(size, s)]
        spacing = [e * k for e, k in zip(spacing, s)]
        out.append(tuple(s))
    return out


def coarser(mask: torch.Tensor | None, stride) -> torch.Tensor | None:
    """The mask after a stage: a voxel is visible if any of its parts was."""
    return mask if mask is None or max(stride) == 1 else F.max_pool3d(mask, stride, stride)


class MaskedNorm(nn.InstanceNorm3d):
    """Instance normalization over the visible voxels, 0 elsewhere."""

    def __init__(self, channels: int):
        super().__init__(channels, eps=1e-5, affine=True)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        if mask is None:
            return super().forward(x)
        x, mask = x.float(), mask.float()
        n = mask.sum((2, 3, 4), keepdim=True).clamp_min(1)
        x = x - (x * mask).sum((2, 3, 4), keepdim=True) / n
        var = (x**2 * mask).sum((2, 3, 4), keepdim=True) / n
        shape = (1, -1, 1, 1, 1)
        return (x / (var + self.eps).sqrt() * self.weight.view(shape) + self.bias.view(shape)) * mask


class Residual(nn.Module):
    """Two convolutions with a residual path: mean pooling for the stride and a 1 x 1 x 1 convolution for the channels."""

    def __init__(self, c_in: int, c_out: int):
        super().__init__()
        self.conv1, self.norm1 = nn.Conv3d(c_in, c_out, 3, padding=1), MaskedNorm(c_out)
        self.conv2, self.norm2 = nn.Conv3d(c_out, c_out, 3, padding=1), MaskedNorm(c_out)
        self.skip = nn.Conv3d(c_in, c_out, 1, bias=False) if c_in != c_out else None
        self.skip_norm = MaskedNorm(c_out) if c_in != c_out else None

    def forward(self, x: torch.Tensor, stride, mask: torch.Tensor | None) -> torch.Tensor:
        """`mask` belongs to the output."""
        c = self.conv1
        y = F.leaky_relu(self.norm1(F.conv3d(x, c.weight, c.bias, stride, 1), mask), 0.01)
        y = self.norm2(self.conv2(y), mask)
        if max(stride) > 1:
            x = F.avg_pool3d(x, stride, stride)
        if self.skip is not None:
            x = self.skip_norm(self.skip(x), mask)
        return F.leaky_relu(x + y, 0.01)


class ResEncoder(nn.Module):
    def __init__(self, channels=CHANNELS, blocks=BLOCKS, n_modalities: int = 8, conditioning: bool = True,
                 modality_dropout: float = 0.3):
        super().__init__()
        self.channels = tuple(channels)
        self.stem, self.stem_norm = nn.Conv3d(1, channels[0], 3, padding=1), MaskedNorm(channels[0])
        before = (channels[0], *channels)
        self.stages = nn.ModuleList([nn.ModuleList([Residual(a if i == 0 else c, c) for i in range(n)])
                                     for a, c, n in zip(before, channels, blocks)])
        self.cond = self.film = None
        if conditioning:
            self.cond = Conditioning(256, n_modalities, modality_dropout)
            self.film = nn.ModuleList([nn.Linear(256, 2 * c) for c in channels])
            for m in self.film:
                nn.init.zeros_(m.weight)
                nn.init.zeros_(m.bias)

    def strides(self, g: dict) -> list[tuple[int, int, int]]:
        return stage_strides(g["image"].shape[2:], g["patch"], len(self.channels))

    def forward(self, g: dict, visible: torch.Tensor | None = None) -> list[torch.Tensor]:
        """The output of every stage, finest first, for a group of samples (`MAE.forward`)."""
        return self.compute(g["image"], self.strides(g), self.tables(g["spacing_um"], g["level"], g["modality"]), visible)

    def tables(self, spacing: torch.Tensor, level: torch.Tensor, modality: torch.Tensor) -> list[torch.Tensor]:
        """Scale and shift (b, 2 * channels) of every stage, or an empty list without conditioning."""
        if self.cond is None:
            return []
        cond = F.silu(self.cond(spacing, level, self.cond.drop(modality)))
        return [film(cond) for film in self.film]

    def compute(self, x: torch.Tensor, strides, tables: list[torch.Tensor],
                mask: torch.Tensor | None = None) -> list[torch.Tensor]:
        """`forward` with the result of `tables`."""
        if mask is not None:
            x = x * mask
        x = F.leaky_relu(self.stem_norm(self.stem(x), mask), 0.01)
        out = []
        for i, (stage, stride) in enumerate(zip(self.stages, strides)):
            mask = coarser(mask, stride)
            for j, block in enumerate(stage):
                x = block(x, stride if j == 0 else (1, 1, 1), mask)
            if tables:
                scale, shift = tables[i][:, :, None, None, None].chunk(2, 1)
                x = x * (1 + scale) + (shift if mask is None else shift * mask)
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


class ResDecoder(nn.Module):
    """U-Net decoder with one convolution per stage. Where a mask is given, learned vectors fill the hidden places."""

    def __init__(self, channels=CHANNELS, outputs: int = 1):
        super().__init__()
        pairs = [(channels[i + 1], channels[i]) for i in range(len(channels) - 1)]  # finest first, as the maps
        self.up = nn.ModuleList([nn.ConvTranspose3d(a, b, 2, 2) for a, b in pairs])
        self.conv = nn.ModuleList([nn.Conv3d(2 * b, b, 3, padding=1) for _, b in pairs])
        self.norm = nn.ModuleList([MaskedNorm(b) for _, b in pairs])
        self.fill = nn.ParameterList([nn.Parameter(torch.zeros(1, c, 1, 1, 1)) for c in channels])
        self.head = nn.Conv3d(channels[0], outputs, 1)

    def forward(self, maps: list[torch.Tensor], g: dict, visible: torch.Tensor | None = None) -> torch.Tensor:
        strides = stage_strides(g["image"].shape[2:], g["patch"], len(maps))
        filled, mask = [], visible
        for x, s, token in zip(maps, strides, self.fill):
            mask = coarser(mask, s)
            filled.append(x if mask is None else x + token * (1 - mask))
        x = filled[-1]
        for i in reversed(range(len(self.up))):
            up, s = self.up[i], strides[i + 1]
            w = up.weight  # along an axis that was not pooled, the mean of the kernel's two halves
            for ax in range(3):
                if s[ax] == 1:
                    w = w.mean(2 + ax, keepdim=True)
            x = torch.cat([F.conv_transpose3d(x, w, up.bias, s), filled[i]], 1)
            x = F.leaky_relu(self.norm[i](self.conv[i](x)), 0.01)
        return self.head(x)
