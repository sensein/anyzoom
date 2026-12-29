"""Evaluation rules for the modeling plan (#160), stated in #155, as reusable code.

1. **Accuracy only on known truth** (synthetic, public labeled data, human annotations). Agreement between models, or
   with rule-made pseudo-labels, is consistency. Every report here carries a ``kind``: ``accuracy`` or
   ``consistency_not_accuracy``, chosen by the caller from the truth source (``truth_kind``).
2. **Imbalance-aware metrics**: prevalence, balanced accuracy, macro-F1, per-class precision / recall / F1, PR-AUC with
   its prevalence floor and lift, accuracy next to the majority-class floor, MCC; positives per class. When any
   class has fewer than ``MIN_POSITIVES`` (30) positives, 0 included, the summary scores and their intervals are
   withheld (None) and only per-class numbers and counts are reported (as in ``accuracy``).
3. **Group splits by donor; resample at small N**: ``repeated_group_folds`` (repeated group-wise k-fold),
   ``resampled_cv`` and cluster-bootstrap intervals (``stats.bootstrap_metric``) over donors, falling back to
   acquisitions when there are fewer than ``min_groups`` donors (and saying so), never to views or voxels.
4. **Nested selection with the objective declared first**: ``Objective`` is built before any data are scored and is
   recorded in the result; ``nested_select`` picks a method / threshold / hyper-parameter on inner group folds and
   reports it only on outer held-out groups. Probability cutoffs on dense outputs use ``accuracy.nested_cutoff``.

This module builds on ``anyzoom.checks.metrics`` (classification report), ``anyzoom.checks.voxels`` (binary voxel
counts, PR-AUC from histograms), ``stats`` (cluster bootstrap, group folds) and ``accuracy`` (group units); it does not
replace them."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np

from . import metrics as M
from . import stats as ST
from . import voxels as DE
from .accuracy import SUMMARY_KEYS

MIN_POSITIVES = 30
TRUTH_KINDS = {
    "synthetic": "accuracy",
    "public": "accuracy",
    "human": "accuracy",
    "consensus": "accuracy",
    "program": "consistency_not_accuracy",
    "pseudo": "consistency_not_accuracy",
    "model": "consistency_not_accuracy",
    "self": "consistency_not_accuracy",
}


def truth_kind(source: str) -> str:
    """``accuracy`` for known truth (synthetic, public, human, consensus), else ``consistency_not_accuracy``."""
    if source not in TRUTH_KINDS:
        raise ValueError(f"truth source {source!r}: one of {sorted(TRUTH_KINDS)}")
    return TRUTH_KINDS[source]


@dataclass(frozen=True)
class Objective:
    """The selection objective, declared before scoring (rule 4). ``metric`` is a key of the metric dicts the
    evaluate function returns; ``unit`` is the grouping of folds (donor, falling back to acquisition)."""

    metric: str
    direction: str = "max"
    unit: str = "donor"
    note: str = ""

    def __post_init__(self):
        if self.direction not in ("max", "min"):
            raise ValueError("Objective.direction must be max or min")
        if not self.metric:
            raise ValueError("Objective.metric must be named")

    def better(self, a, b) -> bool:
        if b is None or (isinstance(b, float) and math.isnan(b)):
            return a is not None and not (isinstance(a, float) and math.isnan(a))
        if a is None or (isinstance(a, float) and math.isnan(a)):
            return False
        return a > b if self.direction == "max" else a < b


def groups_for(meta_rows, unit="donor", min_groups=3):
    """(unit used, labels) from manifest-like dicts: ``unit`` if there are at least ``min_groups`` of it, else
    acquisitions (subject|stain|sample|acquisition), else (None, None). Never views."""

    def lab(r, u):
        if u == "donor":
            g = r.get("donor") or r.get("subject")
        elif u == "subject":
            g = r.get("subject")
        elif u == "acquisition":
            keys = [r.get(k) for k in ("subject", "stain", "sample", "acquisition")]
            g = "|".join(str(k) for k in keys) if any(keys) else None
        else:
            raise ValueError(f"unit {u!r}: donor, subject or acquisition")
        return None if g in (None, "") else str(g)

    for u in dict.fromkeys([unit, "acquisition"]):
        g = [lab(r, u) for r in meta_rows]
        if all(x is not None for x in g) and len(set(g)) >= min_groups:
            return u, g
    return None, None


def repeated_group_folds(groups, k=5, repeats=5, seed=0):
    """[(repeat, fold, train_idx, test_idx)]: group-wise k-fold (``stats.grouped_folds``) repeated with different
    seeds. A group is never on both sides of a split. With fewer than 2 groups there are no splits."""
    g = np.asarray(groups)
    if np.unique(g).size < 2:
        return []
    out = []
    for rep in range(int(repeats)):
        folds = ST.grouped_folds(g, k, seed + 1000 * rep)
        for f, test in enumerate(folds):
            out.append((rep, f, np.setdiff1d(np.arange(len(g)), test), test))
    return out


def _summ(vals):
    v = np.asarray([np.nan if x is None else float(x) for x in vals], float)
    v = v[np.isfinite(v)]
    if not v.size:
        return dict(mean=None, sd=None, q025=None, q975=None, n=0)
    return dict(
        mean=float(v.mean()),
        sd=float(v.std(ddof=1)) if v.size > 1 else None,
        q025=float(np.quantile(v, 0.025)),
        q975=float(np.quantile(v, 0.975)),
        n=int(v.size),
    )


def resampled_cv(groups, evaluate, k=5, repeats=5, seed=0, unit="donor") -> dict:
    """Repeated group-wise CV. ``evaluate(train_idx, test_idx) -> {metric: value}`` fits on train and scores test.
    Returns per-split metrics and their mean / sd / 2.5-97.5 % quantiles across splits (spread across resampled
    splits, not a confidence interval of a single estimate)."""
    splits = repeated_group_folds(groups, k, repeats, seed)
    if not splits:
        return dict(status="not run", reason="fewer than 2 groups", unit=unit)
    per = []
    for rep, f, tr, te in splits:
        m = evaluate(tr, te)
        per.append(
            dict(repeat=rep, fold=f, n_test=int(len(te)), test_groups=sorted({str(x) for x in np.asarray(groups)[te]}), metrics=m)
        )
    keys = sorted({k for p in per for k in p["metrics"]})
    return dict(
        status="ok",
        unit=unit,
        k=k,
        repeats=repeats,
        n_groups=int(np.unique(groups).size),
        splits=per,
        summary={key: _summ([p["metrics"].get(key) for p in per]) for key in keys},
    )


def nested_select(candidates, evaluate, groups, objective: Objective, outer_k=5, inner_k=4, repeats=1, seed=0) -> dict:
    """Nested group-wise selection among ``candidates`` (names of methods, thresholds or settings).

    ``evaluate(candidate, train_idx, test_idx) -> {metric: value}`` fits ``candidate`` on train and scores test. In
    each outer fold the candidate with the best mean inner-fold ``objective.metric`` (inner folds use only the outer
    training groups) is scored on the outer held-out groups. Reports per-fold choices, the held-out objective across
    folds, how often each candidate was chosen (selection stability) and the final choice on all items. Needs at
    least 3 groups."""
    groups = np.asarray(groups)
    cands = list(candidates)
    if not cands:
        raise ValueError("nested_select: no candidates")
    n_groups = int(np.unique(groups).size)
    if n_groups < 3:
        return dict(
            status="not run",
            reason=f"{n_groups} group(s): nested group-wise selection needs at least 3",
            objective=asdict(objective),
        )

    def choose(idx, k, s):
        sub = groups[idx]
        folds = ST.grouped_folds(sub, k, s)
        best, best_v, table = None, None, {}
        for c in cands:
            vals = []
            for f in folds:
                tr, te = idx[np.setdiff1d(np.arange(len(idx)), f)], idx[f]
                if len(tr) == 0 or len(te) == 0:
                    continue
                vals.append(evaluate(c, tr, te).get(objective.metric))
            s_ = _summ(vals)["mean"]
            table[str(c)] = s_
            if objective.better(s_, best_v):
                best, best_v = c, s_
        return (best if best is not None else cands[0]), table

    folds = []
    for rep, f, tr, te in repeated_group_folds(groups, outer_k, repeats, seed):
        c, table = choose(tr, inner_k, seed + 7 + rep)
        m = evaluate(c, tr, te)
        folds.append(
            dict(repeat=rep, fold=f, chosen=str(c), inner=table, held_out=m, test_groups=sorted({str(x) for x in groups[te]}))
        )
    final, table = choose(np.arange(len(groups)), outer_k, seed)
    freq = {str(c): sum(1 for f in folds if f["chosen"] == str(c)) / len(folds) for c in cands}
    return dict(
        status="ok",
        objective=asdict(objective),
        n_groups=n_groups,
        outer_k=outer_k,
        inner_k=inner_k,
        repeats=repeats,
        folds=folds,
        held_out_objective=_summ([f["held_out"].get(objective.metric) for f in folds]),
        selection_frequency=freq,
        final_choice=str(final),
        final_inner=table,
    )


# ----------------------------------------------------------------------------------------------------- reports


def classification(
    y_true,
    y_pred,
    proba=None,
    names=None,
    groups=None,
    unit=None,
    source="human",
    min_positives=MIN_POSITIVES,
    n_boot=1000,
    seed=0,
) -> dict:
    """Imbalance-aware multiclass report (``anyzoom.checks.metrics.classification_report``) plus positives per class,
    the minimum-positives rule, and cluster-bootstrap intervals over ``groups`` for balanced accuracy, macro-F1, MCC
    and macro PR-AUC. ``source`` names the truth and sets ``kind`` (rule 1).

    Minimum positives (rule 2): when any class has fewer than ``min_positives`` positives (0 included), the summary
    scores (``accuracy.SUMMARY_KEYS``) are set to None and no intervals are computed; prevalence, per-class numbers,
    the confusion matrix and the positives stay."""
    y_true, y_pred = np.asarray(y_true, int), np.asarray(y_pred, int)
    rep = M.classification_report(y_true, y_pred, proba, names)
    pos = {nm: rep["per_class"][nm]["support"] for nm in rep["classes"]}
    thin = sorted(nm for nm, n in pos.items() if n < min_positives)
    out = dict(
        kind=truth_kind(source),
        truth_source=source,
        positives=pos,
        min_positives=min_positives,
        thin_classes=thin,
        summary_withheld=None,
        report=rep,
        ci95=None,
    )
    if thin:
        out["summary_withheld"] = (
            f"{len(thin)} class(es) with fewer than {min_positives} positives: summary scores "
            "and intervals withheld; read per-class numbers"
        )
        for k in SUMMARY_KEYS:
            if k in rep:
                rep[k] = None
        return out
    if groups is not None:

        def fn(idx):
            r = M.classification_report(
                y_true[idx], y_pred[idx], None if proba is None else np.asarray(proba)[idx], rep["classes"]
            )
            d = dict(balanced_accuracy=r["balanced_accuracy"], macro_f1=r["macro_f1"], mcc=r["mcc"])
            if proba is not None:
                d["macro_pr_auc"] = r["macro_pr_auc"]
            return d

        out["ci95"] = dict(ST.bootstrap_metric(groups, fn, n_boot=n_boot, seed=seed), unit=unit)
    return out


BINARY_SUMMARY_KEYS = ("dice", "iou", "precision", "recall", "specificity", "balanced_accuracy", "mcc", "pr_auc", "pr_auc_lift")


def binary_from_counts(
    counts, hists=None, groups=None, unit=None, source="program", min_positives=MIN_POSITIVES, n_boot=1000, seed=0
) -> dict:
    """Imbalance-aware binary voxel report from per-view counts (tp, fp, fn, tn) and, optionally, per-view (2, BINS)
    probability histograms (``dense_eval._counts`` / ``_hist``): prevalence, Dice, IoU, balanced accuracy, MCC,
    PR-AUC with floor and lift, and cluster-bootstrap intervals over ``groups`` (views of one donor or acquisition
    resampled together).

    Minimum positives (rule 2): positives are the views with any target-positive voxel (as for regions in
    ``accuracy``). With fewer than ``min_positives`` of them, the summary scores (``BINARY_SUMMARY_KEYS``) are None
    and no intervals are computed; the summed counts, voxel numbers and prevalences stay."""
    c = np.asarray(counts, np.int64).reshape(-1, 4)
    n_pos = int(((c[:, 0] + c[:, 2]) > 0).sum())
    out = dict(
        kind=truth_kind(source),
        truth_source=source,
        n_views=int(len(c)),
        positive_views=n_pos,
        min_positives=min_positives,
        summary_withheld=None,
        ci95=None,
    )
    if not len(c):
        return out
    out.update(DE.binary_report(*c.sum(0)))
    out["counts"] = dict(zip(("tp", "fp", "fn", "tn"), (int(v) for v in c.sum(0))))
    h = None if hists is None else np.asarray(hists, np.int64)
    if h is not None:
        ap = float(DE.pr_auc(h.sum(0)))
        floor = out["prevalence_target"]
        out.update(
            pr_auc=None if math.isnan(ap) else ap,
            pr_auc_floor=floor,
            pr_auc_lift=(ap / floor if floor and not math.isnan(ap) else None),
        )
    if n_pos < min_positives:
        out["summary_withheld"] = (
            f"{n_pos} view(s) with positives, fewer than {min_positives}: summary scores and intervals withheld; read the counts"
        )
        for k in BINARY_SUMMARY_KEYS:
            if k in out:
                out[k] = None
        return out
    if groups is not None:

        def fn(idx):
            r = DE.binary_report(*c[idx].sum(0))
            d = dict(dice=r["dice"], balanced_accuracy=r["balanced_accuracy"], mcc=r["mcc"])
            if h is not None:
                v = float(DE.pr_auc(h[idx].sum(0)))
                d["pr_auc"] = None if math.isnan(v) else v
            return d

        out["ci95"] = dict(ST.bootstrap_metric(groups, fn, n_boot=n_boot, seed=seed), unit=unit)
    return out
