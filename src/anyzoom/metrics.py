"""Scores of a segmentation, from counts that can be added over views, and their intervals over donors or acquisitions.

A view gives, for each class, how many voxels were found and not found in bins of the predicted probability (`histograms`), and
a confusion matrix of the labels. Counts are added within a unit (a donor or an acquisition) and turned into scores per unit.
The interval of a mean comes from drawing units with replacement, because voxels and views of one brain are not independent.
"""

from __future__ import annotations

import numpy as np

BINS = 200


def confusion(pred: np.ndarray, true: np.ndarray, known: np.ndarray, classes: int) -> np.ndarray:
    """Counts [true, predicted] of the known voxels; label 0 is background and class i is label i + 1."""
    n = classes + 1
    at = true[known].astype(np.int64) * n + pred[known].astype(np.int64)
    return np.bincount(at, minlength=n * n).reshape(n, n)


def histograms(prob: np.ndarray, positive: np.ndarray, known: np.ndarray) -> np.ndarray:
    """(classes, 2, BINS): known voxels without and with each class in bins of its probability. `prob` and `positive` are
    (classes, D, H, W)."""
    out = np.zeros((len(prob), 2, BINS), np.int64)
    for i, p in enumerate(prob):
        b = np.clip((p[known] * BINS).astype(np.int64), 0, BINS - 1)
        out[i] = np.bincount(b + BINS * positive[i][known].astype(np.int64), minlength=2 * BINS).reshape(2, BINS)
    return out


def _ratio(a, b) -> float | None:
    return float(a / b) if b > 0 else None


def average_precision(negative: np.ndarray, positive: np.ndarray) -> float | None:
    """Area under the precision-recall curve from histograms of scores; None without positives."""
    tp, fp = np.cumsum(positive[::-1]), np.cumsum(negative[::-1])
    if tp[-1] == 0:
        return None
    precision = tp / np.maximum(tp + fp, 1)
    return float((np.diff(np.concatenate([[0], tp])) * precision).sum() / tp[-1])


def scores(cm: np.ndarray, hist: np.ndarray | None, names: list[str]) -> dict:
    """Per class Dice, IoU, prevalence and area under the precision-recall curve; over all classes the mean Dice, balanced
    accuracy and Matthews correlation. A class without a labeled voxel has no Dice (None), whatever was predicted."""
    n = cm.sum()
    true, pred, hit = cm.sum(1).astype(float), cm.sum(0).astype(float), np.diag(cm).astype(float)
    per = {}
    for i, name in enumerate(names, 1):
        present = true[i] > 0
        per[name] = {"dice": _ratio(2 * hit[i], true[i] + pred[i]) if present else None,
                     "iou": _ratio(hit[i], true[i] + pred[i] - hit[i]) if present else None,
                     "recall": _ratio(hit[i], true[i]), "precision": _ratio(hit[i], pred[i]),
                     "prevalence": _ratio(true[i], n), "voxels": int(true[i]),
                     "pr_auc": average_precision(*hist[i - 1]) if hist is not None else None}
    dice = [p["dice"] for p in per.values() if p["dice"] is not None]
    recall = [hit[i] / true[i] for i in range(len(cm)) if true[i] > 0]
    c, s = hit.sum(), float(n)
    spread = np.sqrt(float(s * s - (pred**2).sum())) * np.sqrt(float(s * s - (true**2).sum()))
    return {"classes": per, "mean_dice": float(np.mean(dice)) if dice else None,
            "balanced_accuracy": float(np.mean(recall)) if recall else None,
            "mcc": float((c * s - (pred * true).sum()) / spread) if spread > 0 else None}


def components(mask: np.ndarray) -> np.ndarray:
    """Numbers of the parts of a 3-D mask that touch through a face; 0 outside. Union-find over runs along the last axis."""
    d, h, w = mask.shape
    flat = np.pad(mask.reshape(-1, w).astype(np.int8), ((0, 0), (1, 1)))
    step = np.diff(flat, axis=1)
    row, start = np.nonzero(step == 1)
    end = np.nonzero(step == -1)[1]
    parent = np.arange(len(row))

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    first = np.searchsorted(row, np.arange(d * h + 1))
    for r in np.unique(row):
        for other in ([r - 1] if r % h else []) + ([r - h] if r >= h else []):
            i, j = first[r], first[other]
            while i < first[r + 1] and j < first[other + 1]:
                if start[i] < end[j] and start[j] < end[i]:
                    a, b = root(i), root(j)
                    parent[max(a, b)] = min(a, b)
                if end[i] < end[j]:
                    i += 1
                else:
                    j += 1
    roots = np.array([root(i) for i in range(len(row))], np.int64)
    _, number = np.unique(roots, return_inverse=True)
    out = np.zeros((d * h, w), np.int32)
    for r, a, b, k in zip(row, start, end, number):
        out[r, a:b] = k + 1
    return out.reshape(d, h, w)


def match_instances(pred: np.ndarray, true: np.ndarray, iou: float = 0.5) -> tuple[int, int, int]:
    """Matched, predicted and labeled objects. At an IoU above 0.5 an object can match one other object only."""
    if iou < 0.5:
        raise ValueError("objects can match twice below an IoU of 0.5")
    p, pi = np.unique(pred, return_inverse=True)
    t, ti = np.unique(true, return_inverse=True)
    both = np.zeros((len(t), len(p)), np.int64)
    np.add.at(both, (ti.ravel(), pi.ravel()), 1)
    union = both.sum(1, keepdims=True) + both.sum(0, keepdims=True) - both
    keep = np.ix_(t > 0, p > 0)
    return int((both[keep] > iou * union[keep]).sum()), int((p > 0).sum()), int((t > 0).sum())


def f1(matched: int, predicted: int, labeled: int) -> float | None:
    return 2 * matched / (predicted + labeled) if labeled else None


def sign_flip(values: list[float | None], draws: int = 20000, seed: int = 0) -> float | None:
    """Two-sided p-value of paired differences, one for each unit: how often the mean would be at least as far from 0 if every
    difference could as well have had the other sign. Exact up to 14 units. None below five, where it cannot fall under 0.06."""
    x = np.array([v for v in values if v is not None], float)
    n = len(x)
    if n < 5:
        return None
    if n <= 14:
        signs = 1 - 2 * ((np.arange(2**n)[:, None] >> np.arange(n)) & 1)
    else:
        signs = np.vstack([np.ones((1, n)), np.random.default_rng(seed).choice([-1, 1], (draws, n))])
    return float((np.abs(signs @ x) >= abs(x.sum()) * (1 - 1e-9)).mean())


def interval(values: list[float | None], seed: int = 0, draws: int = 2000) -> dict:
    """Mean of the values of units and its 95 % bootstrap interval. No interval for fewer than three units, because drawing one
    or two again says nothing about others."""
    x = np.array([v for v in values if v is not None], float)
    if len(x) == 0:
        return {"mean": None, "low": None, "high": None, "units": 0}
    if len(x) < 3:
        return {"mean": float(x.mean()), "low": None, "high": None, "units": len(x)}
    m = x[np.random.default_rng(seed).integers(0, len(x), (draws, len(x)))].mean(1)
    lo, hi = np.percentile(m, [2.5, 97.5])
    return {"mean": float(x.mean()), "low": float(lo), "high": float(hi), "units": len(x)}
