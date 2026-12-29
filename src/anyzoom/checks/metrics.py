"""Imbalance-aware classification metrics (numpy only): prevalence, per-class precision/recall/F1 and PR-AUC
(average precision), balanced accuracy, macro-F1, multiclass MCC, and the floors a classifier must beat
(majority-class accuracy, chance balanced accuracy, per-class PR-AUC floor = prevalence) with lift over them."""

from __future__ import annotations

import numpy as np


def confusion(y_true, y_pred, k):
    cm = np.zeros((k, k), np.int64)
    np.add.at(cm, (np.asarray(y_true, int), np.asarray(y_pred, int)), 1)
    return cm


def average_precision(y_bin, score):
    """Area under the precision-recall curve as average precision (step interpolation, ties grouped)."""
    y_bin, score = np.asarray(y_bin, bool), np.asarray(score, float)
    npos = int(y_bin.sum())
    if npos == 0:
        return float("nan")
    order = np.argsort(-score, kind="mergesort")
    s, y = score[order], y_bin[order]
    tp, fp = np.cumsum(y), np.cumsum(~y)
    last = np.r_[np.flatnonzero(np.diff(s)), len(s) - 1]  # end of each tie group
    prec, rec = tp[last] / (tp[last] + fp[last]), tp[last] / npos
    return float(np.sum(np.diff(np.r_[0.0, rec]) * prec))


def mcc_multiclass(cm):
    """Gorodkin's R_K (equals Matthews correlation for two classes)."""
    cm = np.asarray(cm, float)
    t, p, c, s = cm.sum(1), cm.sum(0), np.trace(cm), cm.sum()
    den = np.sqrt((s * s - p @ p) * (s * s - t @ t))
    return float((c * s - t @ p) / den) if den > 0 else 0.0


def classification_report(y_true, y_pred, proba=None, names=None):
    y_true, y_pred = np.asarray(y_true, int), np.asarray(y_pred, int)
    k = len(names) if names else int(max(y_true.max(initial=0), y_pred.max(initial=0)) + 1)
    names = list(names) if names else [str(i) for i in range(k)]
    n = len(y_true)
    cm = confusion(y_true, y_pred, k)
    support, predicted = cm.sum(1), cm.sum(0)
    present = support > 0
    per = {}
    for i, nm in enumerate(names):
        tp = cm[i, i]
        prec = tp / predicted[i] if predicted[i] else 0.0
        rec = tp / support[i] if support[i] else float("nan")
        f1 = 2 * prec * rec / (prec + rec) if support[i] and (prec + rec) > 0 else (0.0 if support[i] else float("nan"))
        ap = average_precision(y_true == i, proba[:, i]) if proba is not None else None
        prev = support[i] / n if n else float("nan")
        per[nm] = dict(
            support=int(support[i]),
            prevalence=float(prev),
            precision=float(prec),
            recall=float(rec),
            f1=float(f1),
            pr_auc=ap,
            pr_auc_floor=float(prev),
            pr_auc_lift=(ap / prev if ap is not None and prev > 0 else None),
        )
    rec = np.array([per[nm]["recall"] for nm in names])[present]
    f1s = np.array([per[nm]["f1"] for nm in names])[present]
    acc = float(np.trace(cm) / n) if n else float("nan")
    majority = float(support.max() / n) if n else float("nan")
    ba = float(np.mean(rec)) if rec.size else float("nan")
    chance_ba = 1.0 / max(int(present.sum()), 1)
    out = dict(
        n=int(n),
        classes=names,
        prevalence={nm: per[nm]["prevalence"] for nm in names},
        accuracy=acc,
        majority_accuracy=majority,
        accuracy_lift=(acc / majority if majority and majority > 0 else None),
        balanced_accuracy=ba,
        chance_balanced_accuracy=chance_ba,
        balanced_accuracy_lift=(ba / chance_ba if chance_ba else None),
        macro_f1=float(np.mean(f1s)) if f1s.size else float("nan"),
        mcc=mcc_multiclass(cm),
        per_class=per,
        confusion=cm.tolist(),
    )
    if proba is not None:
        aps = [per[nm]["pr_auc"] for nm, p in zip(names, present) if p]
        out["macro_pr_auc"] = float(np.mean(aps)) if aps else float("nan")
        out["macro_pr_auc_floor"] = float(np.mean([per[nm]["prevalence"] for nm, p in zip(names, present) if p]))
    return out
