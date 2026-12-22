"""Masked reconstruction: the mask, the target and the loss that all pretraining models share, and the model for encoders
that work on whole crops (convolutional networks and hierarchical transformers).

The masking unit is the patch of the crop. Mask ratio, target and loss are those of the ViT, so models are compared on the
same task.
"""

from __future__ import annotations

import torch
from torch import nn

from .vit import patchify


def make_mask(batch: int, grid, ratio: float, device, has_data: torch.Tensor | None = None) -> torch.Tensor:
    """Indices of visible tokens, (B, n_keep), sorted. The same count for every sample.

    Tokens (or tubes) without data are chosen last: they show nothing, and `MAE` leaves them out of the loss.
    """
    gz, gy, gx = grid
    n = gz * gy * gx
    if 1 < gz < min(gy, gx):  # tubes
        cols = gy * gx
        noise = torch.rand(batch, cols, device=device)
        if has_data is not None:
            noise = noise + ~has_data.reshape(batch, gz, cols).any(1)
        c = noise.argsort(1)[:, :max(1, int(round(cols * (1 - ratio))))]
        z = torch.arange(gz, device=device)[None, :, None] * cols
        idx = (z + c[:, None, :]).reshape(batch, -1)
    else:
        noise = torch.rand(batch, n, device=device)
        if has_data is not None:
            noise = noise + ~has_data
        idx = noise.argsort(1)[:, :max(1, int(round(n * (1 - ratio))))]
    return idx.sort(1).values


def targets(raw: torch.Tensor, normalize: bool) -> torch.Tensor:
    """What the model has to predict for patches (b, n, voxels), optionally with mean 0 and variance 1 per patch."""
    if not normalize:
        return raw
    var = raw.var(-1, keepdim=True, unbiased=False)
    return (raw - raw.mean(-1, keepdim=True)) / (var + 1e-6).sqrt()


def error(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Mean squared error of each patch."""
    return ((pred.float() - target.float()) ** 2).mean(-1)


def mean_loss(losses: list[torch.Tensor], counted: list[torch.Tensor]) -> torch.Tensor:
    """Mean over the samples that had something to predict."""
    return torch.cat(losses).sum() / torch.cat(counted).sum().clamp_min(1)


def unpatchify(tokens: torch.Tensor, grid, patch) -> torch.Tensor:
    """Patches (b, n, voxels) of one channel as images (b, 1, D, H, W), the inverse of `patchify`."""
    b, (gz, gy, gx), (pz, py, px) = len(tokens), grid, (int(p) for p in patch)
    return tokens.reshape(b, gz, gy, gx, pz, py, px).permute(0, 1, 4, 2, 5, 3, 6).reshape(b, 1, gz * pz, gy * py, gx * px)


def filled_in(pred: torch.Tensor, raw: torch.Tensor, hidden: torch.Tensor, grid, patch, normalize: bool) -> dict:
    """For figures: images of what the model saw and of what it saw with the hidden patches as predicted. A prediction of
    normalized patches gets the true mean and contrast of each patch, which the model does not predict."""
    if normalize:
        pred = pred.float() * (raw.var(-1, keepdim=True, unbiased=False) + 1e-6).sqrt() + raw.mean(-1, keepdim=True)
    h = hidden[..., None]
    return {"visible": unpatchify(torch.where(h, torch.nan, raw), grid, patch),
            "filled": unpatchify(torch.where(h, pred.float(), raw), grid, patch)}


def to_voxels(tokens: torch.Tensor, grid, patch) -> torch.Tensor:
    """A value per patch (b, n) as one per voxel, (b, 1, D, H, W)."""
    x = tokens.reshape(-1, 1, *grid)
    for ax, p in enumerate(patch):
        x = x.repeat_interleave(int(p), 2 + ax)
    return x


class DenseMIM(nn.Module):
    """Pretraining of an encoder that sees the whole crop with the hidden patches blanked.

    `encoder(g, visible)` returns its feature maps for a group and `decoder(maps, g, visible)` one value per voxel, with
    `visible` (b, 1, D, H, W) 1 at the voxels of visible patches.
    """

    def __init__(self, encoder: nn.Module, decoder: nn.Module, mask_ratio: float = 0.75, norm_pix_loss: bool = True):
        super().__init__()
        self.encoder, self.decoder = encoder, decoder
        self.mask_ratio, self.norm_pix_loss = mask_ratio, norm_pix_loss
        self.keep_images = False  # also return `images` (`filled_in`) for each group

    def forward(self, groups: list[dict], mask_ratio: float | None = None) -> tuple[torch.Tensor, dict]:
        """Groups of samples of one shape, as for `MAE.forward`, without `context`."""
        ratio = self.mask_ratio if mask_ratio is None else mask_ratio
        losses, counted, n_tokens, n_visible, images = [], [], 0, 0, []
        for g in groups:
            if g.get("channels"):
                raise ValueError("this model has one input channel")
            if g.get("context"):
                raise ValueError("this model has no input for a context crop; set data.context_prob=0")
            raw, grid = patchify(g["image"], g["patch"])
            b, n = raw.shape[:2]
            keep = make_mask(b, grid, ratio, raw.device, g.get("has_data"))
            hidden = torch.ones(b, n, device=raw.device, dtype=torch.bool).scatter_(1, keep, False)
            visible = to_voxels((~hidden).to(raw.dtype), grid, g["patch"])
            pred = self.decoder(self.encoder(g, visible), g, visible)
            if g.get("has_data") is not None:
                hidden = hidden & g["has_data"]
            pred = patchify(pred, g["patch"])[0]
            if self.keep_images:
                images.append(filled_in(pred, raw, hidden, grid, g["patch"], self.norm_pix_loss))
            e = error(pred, targets(raw, self.norm_pix_loss))
            losses.append((e * hidden).sum(1) / hidden.sum(1).clamp_min(1))
            counted.append(hidden.any(1))
            n_tokens += b * n
            n_visible += keep.numel()
        b = sum(len(x) for x in losses)
        return mean_loss(losses, counted), {"tokens": round(n_tokens / b, 1), "visible": round(n_visible / b, 1),
                                            "each": [(x.detach(), ok) for x, ok in zip(losses, counted)],
                                            **({"images": images} if images else {})}
