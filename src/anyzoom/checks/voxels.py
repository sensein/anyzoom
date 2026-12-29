"""Voxel scores of the dense heads of the U-Net (issue #12) on views of the snapshot bank: the prediction for one view, the counts
and
the probability histogram that the reports are made from, and the choice of views. Until December 2026 they were part of the
training
code (``hwseg.train.dense_eval``, #646).

There are no human labels for the bank, so scores against the rule-made targets (``anyzoom.checks.targets``) are consistency with
the
rule, not accuracy (DECISION-pseudo-labels.md, point 4)."""

from __future__ import annotations

import numpy as np


def _pad_to(x, multiple):
    """Edge-pad to a multiple of the strides, with more than one bottleneck voxel (instance norm needs it)."""
    size = [max(-(-n // m) * m, m) for n, m in zip(x.shape, multiple)]
    if all(s == m for s, m in zip(size, multiple)):
        size[-1] *= 2
    return np.pad(x, [(0, s - n) for s, n in zip(size, x.shape)], mode="edge")


def predict(net, x, spacing_um, device, amp=None):
    """Probabilities for one normalised view ``x`` (z, y, x): ``tissue`` (P(tissue)), ``nuc_fg``, ``nuc_dist``,
    ``cls`` (stratum probabilities). The view is edge-padded to a multiple of the network's strides."""
    import torch

    mult = tuple(getattr(net, "multiple", (1, 1, 1)))
    xp = _pad_to(np.asarray(x, np.float32), mult)
    sp = torch.from_numpy(np.log2(np.asarray(spacing_um, np.float32))[None]).to(device)
    was = net.training
    net.eval()
    with torch.no_grad(), torch.autocast(device.type, dtype=amp, enabled=amp is not None):
        out = net(torch.from_numpy(xp[None, None]).to(device), sp)
    net.train(was)
    out = out if isinstance(out, dict) else {"cls": out}
    crop = (0, *[slice(0, n) for n in x.shape])
    res = {}
    if "tissue" in out:
        res["tissue"] = out["tissue"].float().softmax(1)[:, 1].cpu().numpy()[crop]
    if "nuclei" in out:
        s = torch.sigmoid(out["nuclei"].float()).cpu().numpy()
        res["nuc_fg"], res["nuc_dist"] = s[:, 0][crop], s[:, 1][crop]
    if "cls" in out:
        res["cls"] = out["cls"].float().softmax(1)[0].cpu().numpy()
    return res


def mcc(tp, fp, fn, tn):
    """Matthews correlation from counts (None when a margin is empty)."""
    tp, fp, fn, tn = (float(v) for v in (tp, fp, fn, tn))
    den = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return float((tp * tn - fp * fn) / den) if den > 0 else None


def binary_report(tp, fp, fn, tn):
    tp, fp, fn, tn = (int(v) for v in (tp, fp, fn, tn))
    n = tp + fp + fn + tn
    pos, neg = tp + fn, fp + tn

    def div(a, b):
        return float(a / b) if b else None

    rec, spec = div(tp, pos), div(tn, neg)
    return {
        "n_voxels": n,
        "prevalence_target": div(pos, n),
        "prevalence_pred": div(tp + fp, n),
        "dice": div(2 * tp, 2 * tp + fp + fn),
        "iou": div(tp, tp + fp + fn),
        "precision": div(tp, tp + fp),
        "recall": rec,
        "specificity": spec,
        "balanced_accuracy": (rec + spec) / 2 if rec is not None and spec is not None else None,
        "mcc": mcc(tp, fp, fn, tn),
    }


def _counts(p, t):
    return np.array([(p & t).sum(), (p & ~t).sum(), (~p & t).sum(), (~p & ~t).sum()], np.int64)


BINS = 200  # probability histogram for PR-AUC (bin width 0.005)


def _hist(prob, t):
    """(2, BINS) counts of predicted probabilities for target-negative (row 0) and target-positive (row 1) voxels."""
    b = np.minimum((np.asarray(prob, np.float64) * BINS).astype(np.int64), BINS - 1)
    return np.stack([np.bincount(b[~t], minlength=BINS), np.bincount(b[t], minlength=BINS)]).astype(np.int64)


def pr_auc(h):
    """Average precision (step-wise area under the precision-recall curve) from a (2, BINS) histogram, thresholds at
    the bin edges from high to low. Ties inside a bin are one step; with 200 bins the error is small."""
    neg, pos = h[..., 0, ::-1].astype(np.float64), h[..., 1, ::-1].astype(np.float64)
    tp, fp = np.cumsum(pos, -1), np.cumsum(neg, -1)
    npos = tp[..., -1:]
    with np.errstate(divide="ignore", invalid="ignore"):
        prec = np.where(tp + fp > 0, tp / (tp + fp), 1.0)
        rec_step = np.where(npos > 0, pos / npos, 0.0)
    ap = (prec * rec_step).sum(-1)
    return np.where(npos[..., 0] > 0, ap, np.nan)


def pick(ds, max_views=0):
    """All rows, or a deterministic subsample stratified over (stain, level)."""
    n = len(ds.rows)
    if not max_views or max_views >= n:
        return list(range(n))
    by: dict = {}
    for j, r in enumerate(ds.rows):
        by.setdefault((r["stain"], int(r["level"])), []).append(j)
    out, groups = [], [by[k] for k in sorted(by)]
    while len(out) < max_views:
        for g in groups:
            if g and len(out) < max_views:
                out.append(g.pop(0))
    return sorted(out)
