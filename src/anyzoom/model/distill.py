"""Self-distillation between pyramid levels on top of masked autoencoding, for the scale-up (config section `distill`).

The teacher is a moving average of the student's encoder. It sees the coarse crop of a sample whole: the context crop, or the
crop itself where a block has none. Its tokens are assigned to learned prototypes, and the student predicts the assignments:

* `patch`, as in iBOT: at hidden tokens of the coarse crop. The student's prediction comes from the state of the MAE decoder
  at these tokens, so the student needs no second pass over the crop.
* `pooled`, from global to local: the student encodes a part of the fine crop by itself, shown differently, and predicts the
  assignment of the mean of the teacher's tokens at the same place. The voxels of the fine crop are two to four times smaller
  than those of the context (one to two levels). Without a context the fine crop is a window of the same crop.

Tokens are matched by position in micrometers. The box of the fine crop is widened by `tolerance` coarse voxels, because two
levels are registered only approximately if they were acquired separately.

Scores are centered as in DINO, or assignments are balanced over the prototypes by Sinkhorn iterations. The log has measures
of collapse: `teacher_entropy` of single assignments and `prototype_use`, the entropy of their mean, both as a share of the
largest value, and `feature_rank`, the effective rank of the teacher's pooled features in a batch.
"""

from __future__ import annotations

import copy
import math

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn

from ..config import DistillConfig
from .mae import MAE, _Part


class Head(nn.Module):
    """Features to scores for the prototypes: the cosine with each of them in a small space.

    With `centered`, for the teacher, the mean over the batch is taken off first. Tokens of an untrained encoder are much alike,
    so without this step all of them have nearly the same scores, all assignments are uniform, and the student learns to predict
    just that.
    """

    def __init__(self, dim: int, hidden: int, bottleneck: int, prototypes: int):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU(),
                                 nn.Linear(hidden, bottleneck))
        for m in self.mlp:
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                nn.init.zeros_(m.bias)
        self.prototypes = nn.Parameter(F.normalize(torch.randn(prototypes, bottleneck), dim=-1))

    def forward(self, x: torch.Tensor, centered: bool = False) -> torch.Tensor:
        z = self.mlp(x).float()
        if not centered:
            return F.linear(F.normalize(z, dim=-1), F.normalize(self.prototypes.float(), dim=-1))
        total = _reduce(torch.cat([z.detach().sum(0), z.new_tensor([float(len(z))])]))
        z = z - total[:-1] / total[-1].clamp_min(1)
        return F.linear(F.normalize(z, dim=-1), F.normalize(self.prototypes.float(), dim=-1))


def _reduce(x: torch.Tensor, op=None) -> torch.Tensor:
    if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
        dist.all_reduce(x, op or dist.ReduceOp.SUM)
    return x


@torch.no_grad()
def sinkhorn(scores: torch.Tensor, temperature: float, steps: int = 3) -> torch.Tensor:
    """Assignments (n, prototypes) that use all prototypes equally, over the samples of all processes."""
    x = scores.float() / temperature
    top = _reduce(x.max() if len(x) else x.new_tensor(-torch.inf), dist.ReduceOp.MAX)
    n, k = _reduce(x.new_tensor(float(len(x)))), x.shape[1]
    q = torch.exp(x - top)
    q = q / _reduce(q.sum())
    for _ in range(steps):
        q = q / _reduce(q.sum(0)).clamp_min(1e-30) / k
        q = q / q.sum(1, keepdim=True).clamp_min(1e-30) / n
    return q * n


def coverage(pos: torch.Tensor, size: torch.Tensor, low: torch.Tensor, high: torch.Tensor) -> torch.Tensor:
    """Share of the volume of each token that lies in a box, (b, n). `pos` (b, n, 3) are the centers of the tokens, `size` (b, 3)
    their sides, and `low` and `high` (b, 3) the corners of the box, all in the same frame in um."""
    half = size[:, None] / 2
    inside = torch.minimum(pos + half, high[:, None]) - torch.maximum(pos - half, low[:, None])
    return (inside.clamp_min(0) / size[:, None]).prod(-1)


def effective_rank(x: torch.Tensor) -> torch.Tensor:
    """exp of the entropy of the singular values of centered features (n, dim), as shares of their sum: 1 if all differ along
    one direction only, at most min(n - 1, dim)."""
    s = torch.linalg.svdvals(x.float() - x.float().mean(0))
    p = s / s.sum().clamp_min(1e-12)
    return torch.exp(-(p * torch.log(p.clamp_min(1e-12))).sum())


def _entropy(p: torch.Tensor) -> torch.Tensor:
    """As a share of the entropy of equal use of all prototypes."""
    return -(p * torch.log(p.clamp_min(1e-12))).sum(-1) / math.log(p.shape[-1])


def _mean(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """Mean of tokens (b, n, dim) with weights (b, n)."""
    return (x * w[..., None]).sum(1) / w.sum(1, keepdim=True).clamp_min(1e-6)


class Distill(nn.Module):
    def __init__(self, mae: MAE, cfg: DistillConfig):
        super().__init__()
        self.mae, self.cfg = mae, cfg
        dim = mae.encoder.dim
        self.predict = nn.Linear(mae.enc_to_dec.out_features, dim)
        self.head = Head(dim, cfg.hidden, cfg.bottleneck, cfg.prototypes)
        self.teacher, self.teacher_head = copy.deepcopy(mae.encoder), copy.deepcopy(self.head)
        for m in (self.teacher, self.teacher_head):
            m.requires_grad_(False)
        self.register_buffer("center_patch", torch.zeros(cfg.prototypes))
        self.register_buffer("center_pooled", torch.zeros(cfg.prototypes))
        self.progress = 0.0  # share of the run that is done; set by the trainer
        self.measure = True  # compute the rank of the features, which takes a singular value decomposition

    @property
    def encoder(self) -> nn.Module:
        return self.mae.encoder

    def train(self, mode: bool = True) -> Distill:
        super().train(mode)
        self.teacher.eval()  # it always knows the instrument
        return self

    # ----- the teacher

    @torch.no_grad()
    def restart_teacher(self) -> None:
        """Copy the student, after its weights were replaced."""
        self._follow(0.0)

    @torch.no_grad()
    def after_step(self) -> None:
        """Move the teacher toward the student. The momentum rises to 1 along a cosine."""
        self._follow(1 - (1 - self.cfg.momentum) * (math.cos(math.pi * self.progress) + 1) / 2)

    def _follow(self, momentum: float) -> None:
        for ours, theirs in ((self.teacher, self.mae.encoder), (self.teacher_head, self.head)):
            torch._foreach_lerp_(list(ours.parameters()), [p.detach() for p in theirs.parameters()], 1 - momentum)

    @property
    def temperature(self) -> float:
        low, high = self.cfg.teacher_temperature
        return low + (high - low) * min(self.progress / 0.1, 1.0)  # reached after a tenth of the run

    @torch.no_grad()
    def assign(self, scores: torch.Tensor, center: torch.Tensor) -> tuple[torch.Tensor, dict]:
        t = self.temperature
        plain = F.softmax((scores - center) / t, -1)
        if self.cfg.balance == "sinkhorn":
            q = sinkhorn(scores, t)
        else:
            q = plain
            if self.training:
                n = _reduce(scores.new_tensor(float(len(scores)))).clamp_min(1)
                center.lerp_(_reduce(scores.sum(0)) / n, 0.1)
        use = plain.mean(0) if len(plain) else plain.new_zeros(plain.shape[1])
        return q, {"teacher_entropy": _entropy(q).mean() if len(q) else use.sum(), "prototype_use": _entropy(use)}

    # ----- views

    @staticmethod
    def _tokens(enc, p: _Part, keep: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """Embedded tokens of a part and their positions, all or those of `keep` (b, n)."""
        raw, pos, at = p.raw, p.pos, enc.standing(p.grid)
        at = None if at is None else at.expand(p.b, -1, -1)
        if keep is not None:
            raw, pos, at = (None if x is None else torch.gather(x, 1, keep[..., None].expand(-1, -1, x.shape[-1]))
                            for x in (raw, pos, at))
        t = enc.embed(raw, p.patch)
        return (t if at is None else t + at), pos

    def local(self, g: dict) -> tuple[_Part, torch.Tensor, torch.Tensor, torch.Tensor]:
        """The fine view of a group: its part, the tokens shown (b, k), and the corners (b, 3) of its box in um from the first
        corner of the crop. With a context it is the whole crop, otherwise a window of half its tokens per axis."""
        p = _Part({**g, "image": g.get("image_local", g["image"])})
        dev, grid = p.raw.device, torch.tensor(p.grid)
        size = grid if g.get("context") else torch.where(grid > 1, (grid + 1) // 2, grid)
        room = (grid - size + 1).to(dev)
        start = (torch.rand(p.b, 3, device=dev) * room).long().minimum(room - 1)
        axes = [torch.arange(int(s), device=dev) for s in size]
        inside = torch.stack(torch.meshgrid(*axes, indexing="ij"), -1).reshape(1, -1, 3) + start[:, None]
        idx = (inside[..., 0] * p.grid[1] + inside[..., 1]) * p.grid[2] + inside[..., 2]
        order = torch.rand(idx.shape, device=dev)
        if p.has_data is not None:
            order = order + ~p.has_data.gather(1, idx)  # tokens without data are shown last
        k = max(1, round(idx.shape[1] * self.cfg.local_keep))
        idx = idx.gather(1, order.argsort(1)[:, :k])
        unit = g["spacing_um"] * g["spacing_um"].new_tensor(p.patch)
        return p, idx, start * unit, (start + size.to(dev)) * unit

    # ----- losses

    def _cross_entropy(self, scores: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
        return -(q * F.log_softmax(scores / self.cfg.student_temperature, -1)).sum(-1)

    def forward(self, groups: list[dict]) -> tuple[torch.Tensor, dict]:
        c = self.cfg
        if not c.on:
            return self.mae(groups)
        if any(g.get("channels") for g in groups):
            raise ValueError("self-distillation is not implemented for several channels")
        views: list = []
        loss, info = self.mae(groups, views=views)
        info = {**info, "loss_mae": loss.detach()}
        total = c.mae * loss

        coarse = [{**g["context"], "modality": g["modality"]} if g.get("context") else g for g in groups]
        parts = [_Part(g) for g in coarse]
        t = self.teacher
        with torch.no_grad():
            tokens, pos = zip(*(self._tokens(t, p) for p in parts))
            pos = [t.places(x, g["spacing_um"]) for x, g in zip(pos, coarse)]
            seen = t.forward_tokens(list(tokens), pos, t.conditions(coarse))
        if c.patch:
            chosen, states, of, first = [], [], [], 0
            for x, view in zip(seen, views):
                state, hidden = view[-1]  # of the coarse crop: the last part of the sequence
                k = min(c.patch_tokens, hidden.shape[1])
                idx = (torch.rand(hidden.shape, device=hidden.device) + hidden).topk(k, 1).indices
                valid = hidden.gather(1, idx)
                b, i = valid.nonzero(as_tuple=True)
                chosen.append(x[b, idx[b, i]])
                states.append(state[b, idx[b, i]])
                of.append(b + first)
                first += len(x)
            sample = torch.cat(of)
            q, how = self.assign(self.teacher_head(torch.cat(chosen), centered=True), self.center_patch)
            ce = self._cross_entropy(self.head(self.predict(torch.cat(states))), q)
            per = ce.new_zeros(first).index_add_(0, sample, ce)
            n = ce.new_zeros(first).index_add_(0, sample, torch.ones_like(ce))
            value = (per / n.clamp_min(1)).sum() / (n > 0).sum().clamp_min(1)
            total = total + c.patch * value
            info = {**info, "loss_patch": value.detach(), **how}
        if c.pooled:
            s = self.mae.encoder
            fine = [self.local(g) for g in groups]
            tokens, pos = zip(*(self._tokens(s, p, idx) for p, idx, _, _ in fine))
            pos = [s.places(x, g["spacing_um"]) for x, g in zip(pos, groups)]
            alone = [{k: v for k, v in g.items() if k != "context"} for g in groups]
            out = s.forward_tokens(list(tokens), pos, s.conditions(alone))
            shown = [torch.ones_like(idx, dtype=x.dtype) if p.has_data is None else p.has_data.gather(1, idx).to(x.dtype)
                     for (p, idx, _, _), x in zip(fine, out)]
            targets, counted = [], []
            for x, p, g, (_, _, low, high), w in zip(seen, parts, groups, fine, shown):
                away = g["context"]["offset_um"] if g.get("context") else 0.0  # the corner of the coarse crop
                voxel = g["context"]["spacing_um"] if g.get("context") else g["spacing_um"]
                wide = c.tolerance * voxel
                cover = coverage(p.pos, voxel * voxel.new_tensor(p.patch), low - away - wide, high - away + wide)
                if p.has_data is not None:
                    cover = cover * p.has_data
                targets.append(_mean(x.float(), cover))
                counted.append((cover.sum(1) > 0) & (w.sum(1) > 0))
            goal, ok = torch.cat(targets), torch.cat(counted)
            q, how = self.assign(self.teacher_head(goal[ok], centered=True), self.center_pooled)
            ce = self._cross_entropy(self.head(torch.cat([_mean(x, w) for x, w in zip(out, shown)])[ok]), q)
            value = ce.sum() / ok.sum().clamp_min(1)
            total = total + c.pooled * value
            info = {**info, "loss_pooled": value.detach(), **{f"{k}_pooled": v for k, v in how.items()}}
            if self.measure:
                info["feature_rank"] = effective_rank(goal[ok]) if ok.sum() > 1 else goal.new_zeros(())
        return total, info
