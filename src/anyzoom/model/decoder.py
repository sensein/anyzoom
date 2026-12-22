"""From feature maps to labels: a decoder with one query per structure, a linear probe, and their loss.

Both return, for a group of samples (`MAE.forward`), `mask` (b, classes, D, H, W), the logit of a class given that its parent
is present, and the query decoder also `density` (b, classes, *grid), log(1 + objects per mm^3). The probability of a class is
the product over the class and its ancestors (`probabilities`), so a layer is never more likely than the cortex around it.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from ..ontology import Ontology
from .vit import PhysicalRoPE, token_centres_um

Maps = list[tuple[torch.Tensor, torch.Tensor]]


def _block(a: int, b: int) -> nn.Sequential:
    return nn.Sequential(nn.Conv3d(a, b, 3, padding=1), nn.GroupNorm(8, b), nn.GELU())


def _to(x: torch.Tensor, size) -> torch.Tensor:
    return x if x.shape[2:] == tuple(size) else F.interpolate(x, tuple(size), mode="trilinear", align_corners=False)


class LinearProbe(nn.Module):
    """One linear layer on the normalized features of all maps, with its output enlarged to the voxels of the image."""

    def __init__(self, channels: list[int], classes: int):
        super().__init__()
        self.norms = nn.ModuleList([nn.BatchNorm3d(c, affine=False) for c in channels])
        self.head = nn.ModuleList([nn.Conv3d(c, classes, 1) for c in channels])

    def forward(self, g: dict, maps: Maps) -> dict[str, torch.Tensor]:
        size = g["image"].shape[2:]
        return {"mask": sum(_to(h(n(x)), size) for (x, _), n, h in zip(maps, self.norms, self.head))}


class QueryLayer(nn.Module):
    """Queries read the image, then each other."""

    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.norms = nn.ModuleList([nn.LayerNorm(dim) for _ in range(3)])
        self.read = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.talk = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim))

    def forward(self, q: torch.Tensor, memory: torch.Tensor, place: torch.Tensor) -> torch.Tensor:
        q = q + self.read(self.norms[0](q), memory + place, memory, need_weights=False)[0]
        y = self.norms[1](q)
        q = q + self.talk(y, y, y, need_weights=False)[0]
        return q + self.mlp(self.norms[2](q))


class QueryDecoder(nn.Module):
    """In the style of Mask2Former: a learned query per class, compared with a vector at every voxel.

    The vectors combine the feature maps with a shallow convolutional path from the image, because a plain ViT has no
    features finer than its patches. Voxel size and level enter through the queries.
    """

    def __init__(self, channels: list[int], classes: int, dim: int = 192, layers: int = 3, heads: int = 6, voxel_dim: int = 48,
                 rope_min_um: float = 16.0, rope_max_um: float = 410000.0, max_memory: int = 4096):
        super().__init__()
        self.max_memory = max_memory
        self.query = nn.Parameter(torch.randn(classes, dim))  # far apart, or the classes start equal and separate slowly
        self.scale = nn.Sequential(nn.Linear(4, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.memory = nn.ModuleList([nn.Sequential(nn.GroupNorm(1, c), nn.Conv3d(c, dim, 1)) for c in channels])
        self.rope = PhysicalRoPE(64, rope_min_um, rope_max_um)
        self.place = nn.Linear(self.rope.rot_dim, dim)
        self.layers = nn.ModuleList([QueryLayer(dim, heads) for _ in range(layers)])
        self.norm = nn.LayerNorm(dim)
        self.stem = _block(1, voxel_dim)
        self.shrink = nn.ModuleList([nn.Sequential(nn.GroupNorm(1, c), nn.Conv3d(c, voxel_dim, 1)) for c in channels])
        self.mix = nn.Sequential(_block(voxel_dim, voxel_dim), _block(voxel_dim, voxel_dim), nn.Conv3d(voxel_dim, voxel_dim, 1))
        self.to_mask, self.to_density = nn.Linear(dim, voxel_dim + 1), nn.Linear(dim, dim + 1)

    def forward(self, g: dict, maps: Maps) -> dict[str, torch.Tensor]:
        size = g["image"].shape[2:]
        voxels = self.stem(g["image"] - 0.5)
        for (x, _), shrink in zip(maps, self.shrink):
            voxels = voxels + _to(shrink(x), size)
        voxels = self.mix(voxels)

        # attention reads the finest map that is small enough
        i = next((i for i, (x, _) in enumerate(maps) if x[0, 0].numel() <= self.max_memory), len(maps) - 1)
        x, spacing = maps[i]
        grid = x.shape[2:]
        memory = self.memory[i](x).flatten(2).transpose(1, 2)
        place = self.place(torch.cat(self.rope.angles(token_centres_um(grid, (1, 1, 1), spacing)), -1).to(memory.dtype))
        scale = torch.cat([torch.log2(g["spacing_um"].clamp_min(1e-3)) / 10, g["level"].float()[:, None] / 8], -1)
        q = self.query + self.scale(scale)[:, None]
        for layer in self.layers:
            q = layer(q, memory, place)
        q = self.norm(q)
        m, d = self.to_mask(q), self.to_density(q)
        mask = torch.einsum("bke,bezyx->bkzyx", m[..., :-1], voxels) + m[..., -1:, None, None]
        dens = torch.einsum("bke,bne->bkn", d[..., :-1], memory) / d.shape[-1] ** 0.5 + d[..., -1:]
        return {"mask": mask, "density": F.softplus(dens).reshape(len(q), -1, *grid)}


def log_probabilities(mask: torch.Tensor, ontology: Ontology) -> torch.Tensor:
    """Log probability of each class: the sum of the conditional ones over the class and its ancestors."""
    paths = torch.from_numpy(ontology.paths()).to(mask.device, torch.float32)
    return torch.einsum("kc,bczyx->bkzyx", paths, F.logsigmoid(mask.float()))


def label_loss(out: dict[str, torch.Tensor], labels: torch.Tensor, annotated: list[list[str]], ontology: Ontology,
               shown: list[list[str]] | None = None, density: torch.Tensor | None = None,
               density_weight: float = 0.1) -> tuple[torch.Tensor, dict]:
    """Cross-entropy plus Dice for the classes that are known, and the density error.

    `labels` (b, D, H, W) holds class indices, BACKGROUND and UNKNOWN. `annotated` names, for each sample, the classes that
    its source annotates (`Ontology.targets`). `shown` (`Ontology.shown`) leaves out the outlines of classes that the view
    cannot show. `density` (b, classes, *grid) is in objects per mm^3, NaN where it is not known.
    """
    b, k = labels.shape[0], len(ontology)
    known = torch.stack([torch.from_numpy(ontology.targets(a)).to(labels.device)[labels[i]] for i, a in enumerate(annotated)])
    known = known.permute(0, 4, 1, 2, 3)  # (b, k, D, H, W)
    if shown is not None:
        use = torch.tensor([[s == "outline" for s in row] for row in shown], device=labels.device)
        known = torch.where(use[:, :, None, None, None], known, -1)
    logp = log_probabilities(out["mask"], ontology)
    p = logp.exp()
    log_not = torch.log1p(-p.clamp_max(1 - 1e-6))
    seen, positive = known >= 0, known == 1
    axes = (2, 3, 4)
    n = seen.sum(axes)
    entropy = -(torch.where(positive, logp, log_not) * seen).sum(axes) / n.clamp_min(1)
    overlap = 1 - (2 * (p * positive).sum(axes) + 1) / ((p * seen).sum(axes) + positive.sum(axes) + 1)
    counted = n > 0
    loss = ((entropy + overlap) * counted).sum() / counted.sum().clamp_min(1)
    info = {"mask": float(loss.detach()), "classes": int(counted.sum())}
    if density is not None and "density" in out:
        have = ~density.isnan()
        if shown is not None:
            have = have & torch.tensor([[s == "density" for s in r] for r in shown], device=labels.device)[:, :, None, None, None]
        gap = (out["density"].float() - torch.log1p(density.nan_to_num())).abs()
        d = (gap * have).sum() / have.sum().clamp_min(1)
        loss = loss + density_weight * d
        info["density"] = float(d.detach())
    assert p.shape[:2] == (b, k)
    return loss, info


def answer(out: dict[str, torch.Tensor], g: dict, ontology: Ontology, modality: str = "") -> list[dict[str, dict]]:
    """For each sample and class what the view can show: `outline` with the probability per voxel, `density` in objects per
    mm^3 per patch, or `none`: not resolvable in this view."""
    p = log_probabilities(out["mask"], ontology).exp()
    results = []
    for i, spacing in enumerate(g["spacing_um"].tolist()):
        row = {}
        for k, (c, how) in enumerate(zip(ontology.classes, ontology.shown(spacing, g["image"].shape[2:], modality))):
            row[c.name] = {"shown": how}
            if how == "outline":
                row[c.name]["probability"] = p[i, k]
            elif how == "density" and "density" in out:
                row[c.name]["density"] = torch.expm1(out["density"][i, k])
        results.append(row)
    return results
