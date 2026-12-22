"""A small encoder that learns the features of a large one (config section `student`, issue 32), for use in a browser.

Teacher and student see the same whole crops. After each of `depths` evenly spaced blocks, the tokens of the student are mapped
to the width of the teacher and compared with the teacher's normalized tokens at the same place: the loss is 1 minus the cosine,
averaged over the tokens with data. The maps are used in training only.

The teacher is a file `encoder.pt` of a finished run and is not part of the student's checkpoints. The encoders may be of
different kinds; where their feature maps have different grids, the finer one is averaged onto the coarser one.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from ..config import StudentConfig
from .masked import mean_loss


def taps(encoder: nn.Module, n: int) -> tuple[list[int], list[int]]:
    """`n` evenly spaced depths of an encoder, the last one included, and the width of the features there: blocks of a ViT, stages
    of the others."""
    widths = list(encoder.channels) if hasattr(encoder, "channels") else [encoder.dim] * len(encoder.blocks)
    at = sorted({max(1, round(len(widths) * i / n)) for i in range(1, n + 1)})
    return at, [widths[i - 1] for i in at]


def onto(x: torch.Tensor, grid) -> torch.Tensor:
    """The means of a map over the cells of a grid; a cell smaller than a voxel of the map gets the value of that voxel."""
    return x if tuple(x.shape[2:]) == tuple(grid) else F.adaptive_avg_pool3d(x, tuple(grid))


class Student(nn.Module):
    def __init__(self, encoder: nn.Module, cfg: StudentConfig, teacher: nn.Module):
        super().__init__()
        self.encoder, self.cfg = encoder, cfg
        self._teacher = [teacher.eval().requires_grad_(False)]  # in a list, so that it is neither trained nor saved
        (self.theirs, wide), (self.ours, narrow) = taps(teacher, cfg.depths), taps(encoder, cfg.depths)
        if len(self.ours) != len(self.theirs):
            raise ValueError(f"student.depths {cfg.depths}: the student has {len(self.ours)} depths and the teacher "
                             f"{len(self.theirs)}")
        self.maps = nn.ModuleList([nn.Conv3d(a, b, 1) for a, b in zip(narrow, wide)])

    @property
    def teacher(self) -> nn.Module:
        return self._teacher[0]

    def _apply(self, fn, *args, **kwargs):
        self._teacher[0]._apply(fn, *args, **kwargs)
        return super()._apply(fn, *args, **kwargs)

    def forward(self, groups: list[dict], mask_ratio: float | None = None) -> tuple[torch.Tensor, dict]:
        """The loss and numbers for the log. Nothing is hidden, so `mask_ratio` has no effect."""
        losses, counted, by_depth, tokens = [], [], torch.zeros(len(self.maps), device=groups[0]["image"].device), 0
        for g in groups:
            with torch.no_grad():
                goal = self.teacher.features(g, self.theirs)
            seen = self.encoder.features(g, self.ours)
            size = [n // p for n, p in zip(g["image"].shape[2:], g["patch"])]
            has = (g["has_data"].reshape(-1, 1, *size) if "has_data" in g else g["image"][:, :1] > 0).float()
            each = 0.0
            for i, ((x, _), (y, _), to) in enumerate(zip(seen, goal, self.maps)):
                grid = min(x.shape[2:], y.shape[2:], key=lambda s: s.numel())
                w = onto(has, grid)[:, 0].flatten(1) > 0
                near = F.cosine_similarity(onto(to(x), grid).flatten(2).float(), F.layer_norm(
                    onto(y, grid).flatten(2).transpose(1, 2).float(), y.shape[1:2]).transpose(1, 2), 1)
                loss = ((1 - near) * w).sum(1) / w.sum(1).clamp_min(1)
                each = each + loss / len(self.maps)
                by_depth[i] += (loss.detach() * w.any(1)).sum() / max(1, sum(len(h["image"]) for h in groups))
            losses.append(each)
            counted.append(has.flatten(1).any(1))
            tokens += seen[-1][0][0, 0].numel() * len(has)
        b = sum(len(x) for x in losses)
        return mean_loss(losses, counted), {"tokens": round(tokens / b, 1), "visible": round(tokens / b, 1),
                                            "each": [(x.detach(), ok) for x, ok in zip(losses, counted)],
                                            **{f"loss_depth_{i + 1}": v for i, v in enumerate(by_depth)}}
