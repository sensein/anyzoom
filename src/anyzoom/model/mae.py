"""Masked autoencoding for the ViT encoder, with tube masking for slabs.

Slabs (more than one token along z, fewer than along y and x) are masked in tubes: a (y, x) token column is hidden
at every z, so the encoder cannot copy a masked token from the plane next to it. Other crops are masked token by
token. The decoder sees the encoder's visible tokens and a learned mask token at every hidden position, with the same
physical RoPE, and predicts each hidden patch's voxels (normalised per patch when `norm_pix_loss`).
"""

from __future__ import annotations

import torch
from torch import nn

from .vit import Block, PhysicalRoPE, ViTEncoder, patch_layer, patchify, run_blocks, token_centres_um, token_rows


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
                 mask_ratio: float = 0.75, norm_pix_loss: bool = True, context_concentration: float = 1.0):
        super().__init__()
        self.encoder = encoder
        self.mask_ratio = mask_ratio
        self.norm_pix_loss = norm_pix_loss
        self.context_concentration = context_concentration
        self.context_mark = nn.Parameter(torch.zeros(decoder_dim))  # added to the tokens of a context crop
        dheads = max(1, decoder_dim // 64)
        self.enc_to_dec = nn.Linear(encoder.dim, decoder_dim)
        self.mask_token = nn.Parameter(torch.zeros(decoder_dim))
        nn.init.normal_(self.mask_token, std=0.02)
        self.dec_rope = PhysicalRoPE(decoder_dim // dheads, encoder.rope_min_um, encoder.rope_max_um)
        self.dec_blocks = nn.ModuleList([Block(decoder_dim, dheads, self.dec_rope, conditioned=False)
                                         for _ in range(decoder_depth)])
        self.dec_norm = nn.LayerNorm(decoder_dim, eps=1e-6)
        self.pred = patch_layer(encoder.patch_embed, decoder_dim, patches, reverse=True)

    def shares(self, n: int, n_context: int, ratio: float) -> tuple[float, float]:
        """Mask ratios of a crop and its context: together they show the usual number of tokens, split by a Dirichlet draw.

        The mean split is in proportion to the crops. One draw serves a group, because all its samples must show equally
        many tokens.
        """
        a = 2 * self.context_concentration * n / (n + n_context)
        b = 2 * self.context_concentration - a
        share = float(torch.distributions.Beta(torch.tensor(a), torch.tensor(b)).sample())
        shown = (1 - ratio) * (n + n_context)
        # at least one token in 20 stays hidden, and what does not fit in one crop is shown in the other
        first = min(max(share * shown, shown - 0.95 * n_context), 0.95 * n)
        return 1 - first / n, 1 - (shown - first) / n_context

    def forward(self, groups: list[dict], mask_ratio: float | None = None) -> tuple[torch.Tensor, dict]:
        """Each group holds samples of one crop and patch shape: `image` (b, 1, D, H, W) in [0, 1], `spacing_um` (b, 3),
        `level`, `modality`, `patch`, and optionally `has_data` (b, n), which tokens hold any data, and `context`, a coarser
        crop with the same centre (see `ViTEncoder.forward`).

        The loss is the mean over a sample's hidden tokens with data, those of its context included, then over the samples,
        so that a large crop counts as much as a small one.
        """
        ratio = self.mask_ratio if mask_ratio is None else mask_ratio
        enc = self.encoder
        parts, vis, vis_pos, conds, rows = [], [], [], [], []
        for g in groups:
            c = g.get("context")
            crops = [_Part(g)] + ([_Part(c, c["offset_um"])] if c else [])
            ratios = self.shares(crops[0].n, crops[1].n, ratio) if c else (ratio,)
            shown, places = [], []
            for p, r in zip(crops, ratios):
                p.keep = make_mask(p.b, p.grid, r, p.raw.device, p.has_data)
                t = enc.embed(torch.gather(p.raw, 1, p.keep[..., None].expand(-1, -1, p.raw.shape[-1])), p.patch)
                shown.append(t if p is crops[0] else t + enc.context_mark)
                places.append(torch.gather(p.pos, 1, p.keep[..., None].expand(-1, -1, 3)))
            parts.append(crops)
            vis.append(torch.cat(shown, 1))
            vis_pos.append(torch.cat(places, 1))
            conds.append(enc.condition(g["spacing_um"], g["level"], g["modality"], c))
            rows.append(token_rows(crops[0].b, *(p.keep.shape[1] for p in crops), crops[0].raw.device) if c else None)
        latent = enc.forward_tokens(vis, vis_pos, conds if enc.conditioning else None, rows)

        full = []
        for lat, crops in zip(latent, parts):
            dec = self.enc_to_dec(lat)
            seq = []
            for p, d in zip(crops, dec.split([p.keep.shape[1] for p in crops], 1)):
                f = self.mask_token.to(dec.dtype).expand(p.b, p.n, -1).clone()
                f = f.scatter_(1, p.keep[..., None].expand(-1, -1, f.shape[-1]), d)
                seq.append(f if p is crops[0] else f + self.context_mark)
            full.append(torch.cat(seq, 1))
        poss = [torch.cat([p.pos for p in crops], 1) for crops in parts]
        full = run_blocks(self.dec_blocks, self.dec_rope, full, poss, None, enc.attention, enc.pack_tokens)

        losses, counted, n_tokens, n_visible = [], [], 0, 0
        for x, crops in zip(full, parts):
            errors, hiddens = [], []
            for p, t in zip(crops, self.dec_norm(x).split([p.n for p in crops], 1)):
                target = p.raw
                if self.norm_pix_loss:
                    mean = target.mean(-1, keepdim=True)
                    var = target.var(-1, keepdim=True, unbiased=False)
                    target = (target - mean) / (var + 1e-6).sqrt()
                hidden = torch.ones(p.b, p.n, device=target.device, dtype=torch.bool).scatter_(1, p.keep, False)
                hiddens.append(hidden if p.has_data is None else hidden & p.has_data)
                errors.append(((self.pred(t, p.patch).float() - target.float()) ** 2).mean(-1))
                n_tokens += p.b * p.n
                n_visible += p.keep.numel()
            error, hidden = torch.cat(errors, 1), torch.cat(hiddens, 1)
            losses.append((error * hidden).sum(1) / hidden.sum(1).clamp_min(1))
            counted.append(hidden.any(1))
        losses, counted = torch.cat(losses), torch.cat(counted)
        b = losses.shape[0]
        return losses.sum() / counted.sum().clamp_min(1), {"tokens": round(n_tokens / b, 1), "visible": round(n_visible / b, 1)}


class _Part:
    """The crops of a group, or their contexts, as patches with positions."""

    def __init__(self, g: dict, offset_um: torch.Tensor | None = None):
        self.patch, self.has_data = g["patch"], g.get("has_data")
        self.raw, self.grid = patchify(g["image"], self.patch)
        self.b, self.n = self.raw.shape[:2]
        self.pos = token_centres_um(self.grid, self.patch, g["spacing_um"])
        if offset_um is not None:
            self.pos = self.pos + offset_um[:, None]
        self.keep: torch.Tensor
