"""Masked autoencoding for the ViT encoder, with tube masking for slabs.

Slabs (more than one token along z, fewer than along y and x) are masked in tubes: a (y, x) token column is hidden
at every z, so the encoder cannot copy a masked token from the plane next to it. Other crops are masked token by
token. The decoder sees the encoder's visible tokens and a learned mask token at every hidden position, with the same
physical RoPE, and predicts each hidden patch's voxels (normalised per patch when `norm_pix_loss`).
"""

from __future__ import annotations

import math

import torch
from torch import nn

from .vit import Block, PhysicalRoPE, ViTEncoder, patch_key, patchify, token_centres_um


def make_mask(batch: int, grid, ratio: float, device, generator: torch.Generator | None = None) -> torch.Tensor:
    """Indices of visible tokens, (B, n_keep), sorted. The same count for every sample."""
    gz, gy, gx = grid
    n = gz * gy * gx
    tube = 1 < gz < min(gy, gx)
    if tube:
        cols = gy * gx
        keep_cols = max(1, int(round(cols * (1 - ratio))))
        noise = torch.rand(batch, cols, device=device, generator=generator)
        c = noise.argsort(1)[:, :keep_cols]  # (B, keep_cols)
        z = torch.arange(gz, device=device)[None, :, None] * cols
        idx = (z + c[:, None, :]).reshape(batch, -1)
    else:
        keep = max(1, int(round(n * (1 - ratio))))
        idx = torch.rand(batch, n, device=device, generator=generator).argsort(1)[:, :keep]
    return idx.sort(1).values


class MAE(nn.Module):
    def __init__(self, encoder: ViTEncoder, patches: list, decoder_dim: int = 384, decoder_depth: int = 4,
                 mask_ratio: float = 0.75, norm_pix_loss: bool = True, in_chans: int = 1):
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
        self.pred = nn.ModuleDict({patch_key(p): nn.Linear(decoder_dim, in_chans * int(math.prod(p)))
                                   for p in patches})

    def forward(self, x: torch.Tensor, spacing_um: torch.Tensor, level: torch.Tensor, modality: torch.Tensor,
                patch, mask_ratio: float | None = None) -> tuple[torch.Tensor, dict]:
        ratio = self.mask_ratio if mask_ratio is None else mask_ratio
        raw, grid = patchify(x, patch)
        b, n, _ = raw.shape
        pos = token_centres_um(grid, patch, spacing_um)
        keep = make_mask(b, grid, ratio, x.device)
        gather = keep[..., None]
        enc = self.encoder
        tokens = enc.embed[patch_key(patch)](raw)
        vis = torch.gather(tokens, 1, gather.expand(-1, -1, tokens.shape[-1]))
        vis_pos = torch.gather(pos, 1, gather.expand(-1, -1, 3))
        cond = enc.condition(spacing_um, level, modality)
        latent = enc.forward_tokens(vis, vis_pos, cond)

        dec_vis = self.enc_to_dec(latent)
        full = self.mask_token.to(dec_vis.dtype).expand(b, n, -1).clone()
        full.scatter_(1, gather.expand(-1, -1, full.shape[-1]), dec_vis)
        ang = self.dec_rope.angles(pos)
        for blk in self.dec_blocks:
            full = blk(full, ang, None)
        pred = self.pred[patch_key(patch)](self.dec_norm(full))

        target = raw
        if self.norm_pix_loss:
            mean = target.mean(-1, keepdim=True)
            var = target.var(-1, keepdim=True, unbiased=False)
            target = (target - mean) / (var + 1e-6).sqrt()
        hidden = torch.ones(b, n, device=x.device, dtype=torch.bool)
        hidden.scatter_(1, keep, False)
        per_token = ((pred.float() - target.float()) ** 2).mean(-1)
        loss = (per_token * hidden).sum() / hidden.sum().clamp_min(1)
        return loss, {"tokens": n, "visible": keep.shape[1]}
