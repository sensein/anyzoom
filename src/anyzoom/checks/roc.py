"""ROC-AUC for probability outputs, reported next to PR-AUC and made prevalence-aware.

ROC-AUC is the probability that a random positive voxel scores above a random negative one (ties count one half; the
Mann-Whitney statistic). It does not depend on prevalence: at 1 % prevalence a model can reach 0.99 while most of
its positive calls are wrong. So it is never reported alone (QA.md: "ROC-AUC only alongside PR-AUC"). Each ROC-AUC
comes with:

- the prevalence and the counts of positives and negatives behind it, and the chance level 0.5 (the PR-AUC floor is
  the prevalence);
- ``fpr_max`` = min(1, prevalence / (1 - prevalence)): the false-positive rate at which false positives equal the
  number of positives. Beyond it, precision is below 0.5 even at full recall;
- ``pauc_std``: McClish's standardized partial ROC-AUC over FPR in [0, fpr_max], the part of the curve where a
  detector can still be more right than wrong. 0.5 is chance and 1 is perfect, as for ROC-AUC; for balanced classes
  (fpr_max = 1) it equals ROC-AUC.

**One estimator for the estimate and its interval.** The accuracy report computes ROC-AUC, the partial AUC and PR-AUC
from counts of positives and negatives per score group (:func:`roc_from_histograms`,
``accuracy.ap_from_histograms``), both on all items and in every bootstrap draw, with the same groups
(:func:`score_edges`). Every distinct score of a positive is a group of its own, and the negatives between two of them
are another. That loses nothing: where a negative lies between two neighboring positive scores changes neither curve.
So these numbers equal :func:`roc_summary` and ``anyzoom.checks.metrics.average_precision``, ties included. Only a class
with more than ``MAX_POSITIVE_SCORES`` distinct positive scores is grouped more coarsely, again in the estimate and the
draws alike."""

from __future__ import annotations

import numpy as np

MAX_POSITIVE_SCORES = 4096


def score_edges(y, score, max_scores=None):
    """Upper edges of the score groups of one class: group i holds the scores in (edges[i - 1], edges[i]], and the
    last one those above every edge. The edges are the distinct scores of the positives and the numbers just below
    them, so tied positives and negatives share a group and nothing else does (module docstring).

    With more than ``max_scores`` (default ``MAX_POSITIVE_SCORES``) distinct positive scores, only that many of them
    are used, at even ranks. Fewer than 1 / (max_scores - 1) of the positives then lie between two of them, and the
    ROC-AUC differs from the exact one by less than half of that (0.00013)."""
    y, s = np.asarray(y, bool).ravel(), np.asarray(score).ravel()
    m = MAX_POSITIVE_SCORES if max_scores is None else int(max_scores)
    at = np.unique(s[y])
    if at.size > m:
        at = np.unique(np.sort(s[y])[np.round(np.linspace(0, int(y.sum()) - 1, m)).astype(np.int64)])
    return np.unique(np.r_[at, np.nextafter(at, np.array(-np.inf, at.dtype))])


def roc_curve(y, score):
    """(fpr, tpr) at every distinct score from high to low, starting at (0, 0) and ending at (1, 1); tied scores are
    one step (a diagonal segment)."""
    y, s = np.asarray(y, bool).ravel(), np.asarray(score, float).ravel()
    order = np.argsort(-s, kind="mergesort")
    s, y = s[order], y[order]
    last = np.r_[np.flatnonzero(np.diff(s)), len(s) - 1] if len(s) else np.zeros(0, np.int64)
    tp, fp = np.cumsum(y)[last], np.cumsum(~y)[last]
    npos, nneg = int(y.sum()), int((~y).sum())
    if npos == 0 or nneg == 0:
        return None, None
    return np.r_[0.0, fp / nneg], np.r_[0.0, tp / npos]


def _curve_from_counts(tp, fp):
    """(fpr, tpr) from cumulative counts ordered from the highest score down."""
    npos, nneg = tp[-1], fp[-1]
    if npos <= 0 or nneg <= 0:
        return None, None
    return np.r_[0.0, fp / nneg], np.r_[0.0, tp / npos]


def area(fpr, tpr, fmax=1.0) -> float:
    """Trapezoidal area under the curve over FPR in [0, fmax], interpolating linearly at fmax."""
    fmax = float(min(max(fmax, 0.0), 1.0))
    keep = fpr <= fmax
    x, y = fpr[keep], tpr[keep]
    if x[-1] < fmax:  # the curve is a step function of the thresholds: interpolate
        j = int(np.searchsorted(fpr, fmax, "left"))
        x0, x1, y0, y1 = fpr[j - 1], fpr[j], tpr[j - 1], tpr[j]
        yf = y0 + (y1 - y0) * (fmax - x0) / (x1 - x0) if x1 > x0 else y1
        x, y = np.r_[x, fmax], np.r_[y, yf]
    return float(np.sum(np.diff(x) * (y[1:] + y[:-1]) / 2))


def fpr_max(prevalence) -> float:
    """The FPR at which false positives equal the number of positives: min(1, prevalence / (1 - prevalence))."""
    p = float(prevalence)
    return 1.0 if p >= 0.5 else p / (1.0 - p)


def standardized_pauc(fpr, tpr, fmax) -> float:
    """McClish (1989): 0.5 * (1 + (pAUC - fmax^2 / 2) / (fmax - fmax^2 / 2)); 0.5 = chance, 1 = perfect."""
    if fmax <= 0:
        return float("nan")
    lo, hi = fmax * fmax / 2, fmax
    return 0.5 * (1 + (area(fpr, tpr, fmax) - lo) / (hi - lo))


def _summary(fpr, tpr, npos, nneg) -> dict:
    n = npos + nneg
    prev = npos / n if n else None
    if fpr is None:
        return dict(
            roc_auc=None, roc_auc_floor=0.5, prevalence=prev, n_pos=int(npos), n_neg=int(nneg), fpr_max=None, pauc_std=None
        )
    fm = fpr_max(prev)
    return dict(
        roc_auc=area(fpr, tpr),
        roc_auc_floor=0.5,
        prevalence=prev,
        n_pos=int(npos),
        n_neg=int(nneg),
        fpr_max=fm,
        pauc_std=standardized_pauc(fpr, tpr, fm),
    )


def roc_summary(y, score) -> dict:
    """ROC-AUC, its chance level, prevalence, counts, ``fpr_max`` and the standardized partial AUC (exact)."""
    y = np.asarray(y, bool).ravel()
    fpr, tpr = roc_curve(y, score)
    return _summary(fpr, tpr, int(y.sum()), int((~y).sum()))


def roc_auc(y, score):
    """Exact ROC-AUC (None without both positives and negatives)."""
    return roc_summary(y, score)["roc_auc"]


def roc_from_histograms(hp, hn) -> dict:
    """:func:`roc_summary` from score histograms of the positives (``hp``) and negatives (``hn``) over the same bins
    (low to high); scores within a bin count as ties."""
    hp, hn = np.asarray(hp, float), np.asarray(hn, float)
    keep = (hp[::-1] + hn[::-1]) > 0
    tp, fp = np.cumsum(hp[::-1])[keep], np.cumsum(hn[::-1])[keep]
    if tp.size == 0:
        return _summary(None, None, 0, 0)
    fpr, tpr = _curve_from_counts(tp, fp)
    return _summary(fpr, tpr, int(tp[-1]), int(fp[-1]))
