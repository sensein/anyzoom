"""Masked autoencoding for the ViT encoder, with tube masking for slabs.

Slabs (more than one token along z, fewer than along y and x) are masked in tubes: a (y, x) token column is hidden
at every z, so the encoder cannot copy a masked token from the plane next to it. Other crops are masked token by
token. The decoder sees the encoder's visible tokens and a learned mask token at every hidden position, with the same
physical RoPE, and predicts each hidden patch's voxels (normalised per patch when `norm_pix_loss`).
"""

from __future__ import annotations

import torch
from torch import nn

from .vit import Block, PhysicalRoPE, ViTEncoder, patch_layer, patchify, run_blocks, token_centres_um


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


class MAE(nn.Module):
    def __init__(self, encoder: ViTEncoder, patches: list, decoder_dim: int = 384, decoder_depth: int = 4,
                 mask_ratio: float = 0.75, norm_pix_loss: bool = True):
        super().__init__()
        self.encoder = encoder
        self.mask_ratio = mask_ratio
        self.norm_pix_loss = norm_pix_loss
        dheads = max(1, decoder_dim // 64)
        self.enc_to_dec = nn.Linear(encoder.dim, decoder_dim)
        self.mask_token = nn.Parameter(torch.zeros(decoder_dim))
        nn.init.normal_(self.mask_token, std=0.02)
        self.dec_rope = PhysicalRoPE(decoder_dim // dheads, encoder.rope_min_um, encoder.rope_max_um)
        self.dec_blocks = nn.ModuleList([Block(decoder_dim, dheads, self.dec_rope, conditioned=False)
                                         for _ in range(decoder_depth)])
        self.dec_norm = nn.LayerNorm(decoder_dim, eps=1e-6)
        self.pred = patch_layer(encoder.patch_embed, decoder_dim, patches, reverse=True)

    def forward(self, groups: list[dict], mask_ratio: float | None = None) -> tuple[torch.Tensor, dict]:
        """Each group holds samples of one crop and patch shape: `image` (b, 1, D, H, W) in [0, 1], `spacing_um` (b, 3),
        `level`, `modality`, `patch`, and optionally `has_data` (b, n), which tokens hold any data.

        The loss is the mean over a sample's hidden tokens with data, then over the samples, so that a large crop counts
        as much as a small one.
        """
        ratio = self.mask_ratio if mask_ratio is None else mask_ratio
        enc = self.encoder
        raws, poss, keeps, vis, vis_pos, conds = [], [], [], [], [], []
        for g in groups:
            raw, grid = patchify(g["image"], g["patch"])
            pos = token_centres_um(grid, g["patch"], g["spacing_um"])
            keep = make_mask(raw.shape[0], grid, ratio, raw.device, g.get("has_data"))
            shown = torch.gather(raw, 1, keep[..., None].expand(-1, -1, raw.shape[-1]))
            vis.append(enc.embed(shown, g["patch"]))
            vis_pos.append(torch.gather(pos, 1, keep[..., None].expand(-1, -1, 3)))
            raws.append(raw)
            poss.append(pos)
            keeps.append(keep)
            conds.append(enc.condition(g["spacing_um"], g["level"], g["modality"]))
        latent = enc.forward_tokens(vis, vis_pos, conds if enc.conditioning else None)

        full = []
        for lat, keep, raw in zip(latent, keeps, raws):
            dec = self.enc_to_dec(lat)
            f = self.mask_token.to(dec.dtype).expand(*raw.shape[:2], -1).clone()
            full.append(f.scatter_(1, keep[..., None].expand(-1, -1, f.shape[-1]), dec))
        full = run_blocks(self.dec_blocks, self.dec_rope, full, poss, None, enc.attention, enc.pack_tokens)

        losses, counted, n_tokens, n_visible = [], [], 0, 0
        for g, x, keep, raw in zip(groups, full, keeps, raws):
            pred = self.pred(self.dec_norm(x), g["patch"])
            target = raw
            if self.norm_pix_loss:
                mean = target.mean(-1, keepdim=True)
                var = target.var(-1, keepdim=True, unbiased=False)
                target = (target - mean) / (var + 1e-6).sqrt()
            hidden = torch.ones(raw.shape[:2], device=raw.device, dtype=torch.bool).scatter_(1, keep, False)
            if g.get("has_data") is not None:
                hidden = hidden & g["has_data"]
            per_token = ((pred.float() - target.float()) ** 2).mean(-1)
            losses.append((per_token * hidden).sum(1) / hidden.sum(1).clamp_min(1))
            counted.append(hidden.any(1))
            n_tokens += raw.shape[0] * raw.shape[1]
            n_visible += keep.numel()
        losses, counted = torch.cat(losses), torch.cat(counted)
        b = losses.shape[0]
        return losses.sum() / counted.sum().clamp_min(1), {"tokens": round(n_tokens / b, 1), "visible": round(n_visible / b, 1)}
