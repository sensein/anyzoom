"""Annotation-based accuracy (family 5): only human or consensus labels count as truth.

Truth comes from truth files (``truth.py``), one per view of the snapshot bank. A file whose labels come from a program or a
model is refused. Voxels that are unlabeled, ``unknown`` or ``ignore`` are not evaluated.

Truth class ids are mapped to the model's classes by name, then up the class hierarchy (a ``layer_3`` voxel counts as
``cortex``, then ``tissue``, for a model without layers); ``background`` maps to the model's background. A model with
several background classes (``background``, ``empty``, ...) is evaluated with them merged into one: predicting any of
them on a background voxel is correct. Classes that do not map are excluded and counted.

Reported per evaluation split (``gold``, ``heldout_subject``, ...; never pooled):

- the imbalance-aware report of ``anyzoom.checks.metrics.classification_report`` on argmax labels (prevalence, floors and
  lift, balanced accuracy, macro-F1, per-class precision / recall / F1 (= Dice) / PR-AUC, multiclass MCC, confusion
  matrix), plus per-class IoU and one-vs-rest MCC. MCC is undefined when the truth or the prediction is constant: it is
  then null in the JSON (NaN in ``binary_metrics``), never 0;
- positives per foreground class, counted as QA.md asks: instances (distinct instance ids of cells and vessel
  segments, or connected components when the truth has no instance ids) or views (regions, layers). A split or stratum
  where a foreground class has fewer than ``min_positives`` (30) positives is not summarized as a single number: its
  summary scores are withheld and it gets per-class numbers only. One with no foreground positives at all (empty views) is
  reported by its false
  positives;
- false positives on background: the share of truth-background voxels predicted as foreground, the predicted
  foreground fraction, and the number of views with any false-positive voxel, overall and per stratum;
- cluster-bootstrap 95 % CIs of the headline numbers, resampling donors (or the requested unit). With fewer than two
  donors the CI falls back to acquisitions, and with fewer than two acquisitions there is no CI; it never resamples
  views or voxels, which are not independent. A metric's interval also needs ``stats.MIN_CI_CLUSTERS`` clusters that
  inform it (``stats.bootstrap_metric``: donors with truth positives for recall, any donor with background voxels
  for the false-positive rate, the fewest donors holding any one class for the class-averaged summaries); below that
  it keeps its estimate, with the contributing clusters and the number of finite draws;
- the same per stratum (stain x level band x tissue);
- per-class probability cutoffs (one class vs the rest) chosen by **nested, subject-grouped cross-validation** with
  the objective declared up front: chosen on a separate tuning set when one is given (then applied unchanged to the
  evaluation split), otherwise estimated within the split by nested CV (outer-fold numbers only). Folds hold out whole
  donors, or whole acquisitions when there are fewer than 3 donors. Cutoffs are never chosen on the gold set and then
  reported on it, and the tuning set must share no donor and no view with the evaluated items (checked; it raises);
- per class with probabilities: ROC-AUC next to PR-AUC, with the prevalence, the FPR at which false positives equal
  the positives and the standardized partial ROC-AUC up to it (``roc``). Estimates and bootstrap draws come from one
  estimator (:func:`_score_metrics`);
- instance detection for cells and vessel segments (``instances``): one-to-one matching by IoU and, for point-like
  objects, by centroid distance; precision / recall / F1, ``ap_dsb`` (the Data Science Bowl's fixed-threshold AP,
  averaged over IoU 0.5-0.9), splits, merges, counts per unit area or volume against truth. Truth instances (ids, or
  components with ``ShapeOptions.connectivity``) are the same objects the positives count. Where the truth has no ids,
  objects that touch count as one: the split then carries ``warnings``, and the function warns;
- boundary error for regions and layers (``boundary``): ASSD, HD95 and boundary F-score in micrometers.

Detection and boundary numbers are computed per view and pooled; their CIs resample the same clusters as the rest.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np

from . import boundary as BD
from . import instances as IN
from . import roc as RC
from . import stats as ST

OBJECTIVES = ("mcc", "f1", "balanced_accuracy")
CI_UNITS = ("donor", "subject", "acquisition")  # never "view": views of one acquisition are not independent
LEVEL_BANDS = {0: "fine 0-1", 1: "fine 0-1", 2: "mid 2-3", 3: "mid 2-3", 4: "coarse 4-6", 5: "coarse 4-6", 6: "coarse 4-6"}
# single-number summaries of a classification_report, withheld where a class has too few positives
SUMMARY_KEYS = (
    "accuracy",
    "majority_accuracy",
    "accuracy_lift",
    "balanced_accuracy",
    "chance_balanced_accuracy",
    "balanced_accuracy_lift",
    "macro_f1",
    "mcc",
    "macro_pr_auc",
    "macro_pr_auc_floor",
    "macro_roc_auc",
)
POINT_LIKE = ("nucleus_soma",)  # classes also matched by centroid distance (cells: a few voxels at coarse levels)


@dataclass
class TruthItem:
    view: object  # views.View
    truth: np.ndarray  # (z, y, x) class ids of truth.py; 0 = not evaluated
    split: str = "gold"
    source: dict = field(default_factory=dict)
    instances: np.ndarray | None = None  # (z, y, x) instance ids for instance label sets (0 = none / not evaluated)


def truth_items(truths, views_by_id, set_name, split="gold") -> list[TruthItem]:
    """TruthItems from truth files (`truth.Truth` objects or paths). Each must name a loaded view and have its shape."""
    from .truth import Truth, TruthError, read_truth

    out = []
    for d in truths:
        t = d if isinstance(d, Truth) else read_truth(d)
        if t.view not in views_by_id:
            raise KeyError(f"truth: view {t.view!r} is not among the loaded views")
        if t.set_name != set_name:
            raise TruthError(f"{t.view}: holds the label set {t.set_name!r}, not {set_name!r}")
        v = views_by_id[t.view]
        if tuple(t.labels.shape) != tuple(v.volume.shape):
            raise TruthError(f"{t.view}: shape {t.labels.shape} != view {v.volume.shape}")
        lab = t.evaluated()
        inst = None
        if t.instances is not None:
            if t.instances.shape != t.labels.shape:
                raise TruthError(f"{t.view}: instances {t.instances.shape} != labels {t.labels.shape}")
            inst = np.where(lab == 0, 0, t.instances)
        out.append(
            TruthItem(v, lab, split, dict(view=t.view, content_hash=t.content_hash(), set=set_name, source=t.source), inst)
        )
    return out


def group_of(view, unit):
    """The view's cluster label for ``unit`` from its metadata, or None when the metadata lacks it (unlike
    ``View.group``, never the view id: a missing donor must not silently turn into one cluster per view)."""
    m = view.meta
    if unit == "donor":
        g = m.get("donor") or m.get("subject")
    elif unit == "subject":
        g = m.get("subject")
    elif unit == "acquisition":
        keys = [m.get(k) for k in ("subject", "stain", "sample", "acquisition")]
        g = "|".join(str(k) for k in keys) if any(keys) else None
    else:
        raise ValueError(f"group unit {unit!r}: accuracy resamples one of {CI_UNITS}")
    return None if g is None or g == "" else str(g)


def choose_groups(views, unit, min_groups):
    """(unit used, group labels) for resampling or group-wise folds: the requested unit if the views hold at least
    ``min_groups`` of it, else acquisitions, else (None, None). Never views."""
    for u in dict.fromkeys([unit, "acquisition"]):
        g = [group_of(v, u) for v in views]
        if all(x is not None for x in g) and len(set(g)) >= min_groups:
            return u, g
    return None, None


def check_disjoint(items, tune_items):
    """Raise if the tuning items share a view or a donor with the evaluated items (QA.md: cutoffs are chosen on
    validation data, never on the data they are reported on), or if donors are unknown so this cannot be checked."""
    ev_v, tu_v = {it.view.id for it in items}, {it.view.id for it in tune_items}
    ev_d, tu_d = [group_of(it.view, "donor") for it in items], [group_of(it.view, "donor") for it in tune_items]
    if None in ev_d or None in tu_d:
        raise ValueError("tuning / evaluation disjointness cannot be checked: some views have no donor or subject")
    shared_v, shared_d = sorted(ev_v & tu_v), sorted(set(ev_d) & set(tu_d))
    if shared_v or shared_d:
        raise ValueError(
            f"the tuning set overlaps the evaluated items: {len(shared_v)} shared view(s) {shared_v[:5]}, "
            f"{len(shared_d)} shared donor(s) {shared_d[:5]}; tune cutoffs on other donors"
        )


def eval_classes(model):
    """(evaluation class names, model class index -> evaluation class index): the model's classes with every
    background class merged into the first one."""
    bg = [model.classes.index(b) for b in model.background]
    names, col = [], []
    for i, c in enumerate(model.classes):
        if i in bg[1:]:
            col.append(None)
        else:
            col.append(len(names))
            names.append(c)
    for i in bg[1:]:
        col[i] = col[bg[0]]
    return names, np.asarray(col, np.int64)


def class_lut(model, class_map=None):
    """{truth class id: model class index} by name, class_map ({truth name: model class}) and hierarchy. Truth
    ``background`` maps to the model's first background class; :func:`eval_classes` merges all background classes, so
    a prediction of any of them counts as background."""
    from .truth import CLASSES, ancestors

    lut = {}
    for c in CLASSES:
        if c.kind == "special" and c.name != "background":
            continue
        name = (class_map or {}).get(c.name)
        if name is None:
            if c.name == "background":
                name = model.background[0] if model.background else None
            else:
                name = next((n for n in [c.name] + ancestors(c.name) if n in model.classes), None)
        if name in model.classes:
            lut[c.id] = model.classes.index(name)
    return lut


def instance_class_names(model) -> set:
    """Classes whose positives are counted as instances (cells, vessel segments); the rest count positive views."""
    from .truth import CLASSES

    return set(model.object_classes) | {c.name for c in CLASSES if c.kind == "instance"}


def _truth_instances(tm, it, inst, connectivity):
    """{instance class: truth instance label map} of one view: the label set's instance ids inside the class where it
    has them, else the connected components of the class with ``connectivity`` (the setting detection uses for the
    model's instances). Positives are counted and detections matched on these same maps, so both count the same
    objects and apply the same minimum."""
    out = {}
    for c in inst:
        m = tm == c
        if m.any():
            out[c] = np.where(m, np.asarray(it.instances), 0) if it.instances is not None else IN.components(m, connectivity)[0]
    return out


def _positive_units(tm, k, inst, tins):
    """Per evaluation class: positive instances (instance classes, the distinct ids of ``tins``, the maps of
    :func:`_truth_instances`) or 1 / 0 for a positive view (the rest)."""
    out = np.zeros(k, np.int64)
    for c in range(k):
        if c in inst:
            if c in tins:
                out[c] = int(np.unique(tins[c][tins[c] > 0]).size)
        elif (tm == c).any():
            out[c] = 1
    return out


@dataclass
class ShapeOptions:
    """Settings of the instance-detection and boundary metrics (see ``instances`` and ``boundary``)."""

    iou_thresholds: tuple = IN.IOU_THRESHOLDS
    centroid_max_um: float = 5.0  # centroid matching of point-like classes (POINT_LIKE)
    boundary_tol_um: float = 50.0  # boundary F-score tolerance
    split_merge_fraction: float = 0.5  # an instance counts toward a split / merge when more than this share lies in another
    connectivity: str = "full"  # instances = connected components of the class (predicted, and truth w/o ids)

    def describe(self) -> dict:
        return dict(
            iou_thresholds=[float(t) for t in self.iou_thresholds],
            centroid_max_um=self.centroid_max_um,
            point_like_classes=list(POINT_LIKE),
            boundary_tol_um=self.boundary_tol_um,
            split_merge_fraction=self.split_merge_fraction,
            connectivity=self.connectivity,
        )


def _region_size(keep, voxel_um):
    """(size, unit) of the evaluated voxels: mm^2 for single-plane views, else mm^3."""
    vz, vy, vx = (float(s) for s in voxel_um)
    if keep.shape[0] == 1:
        return float(keep.sum()) * vy * vx * 1e-6, "per mm^2"
    return float(keep.sum()) * vz * vy * vx * 1e-9, "per mm^3"


def _shape_stats(tm, pl, keep, it, names, fg, inst, opts, tins):
    """Per foreground class of one view: instance detection (instance classes, against the truth maps ``tins`` of
    :func:`_truth_instances`) or boundary statistics (the rest)."""
    det, bnd = {}, {}
    for c in fg:
        name = names[c]
        tmask, pmask = tm == c, (pl == c) & keep
        if c in inst:
            t_c = tins.get(c, np.zeros(tm.shape, np.int64))
            pins = IN.components(pmask, opts.connectivity)[0]
            det[name] = IN.detect(
                t_c,
                pins,
                it.view.voxel_um,
                opts.iou_thresholds,
                opts.centroid_max_um if name in POINT_LIKE else None,
                opts.split_merge_fraction,
            )
        else:
            bnd[name] = BD.boundary_stats(tmask, pmask, it.view.voxel_um, keep, opts.boundary_tol_um)
            bnd[name]["present"] = bool(tmask.any())
    return det, bnd


def _predict(model, items, lut, opts=None):
    """Per item, on the evaluated, mappable voxels: evaluation-class truth ``y``, probabilities (or one-hot labels)
    ``p``, positive units per class ``pos`` and false-positive counts ``fp`` = (evaluated voxels, truth-background
    voxels, of those predicted foreground, voxels predicted foreground), or None without a background class. With
    ``opts`` (:class:`ShapeOptions`), also per-class detection (``det``) and boundary (``bnd``) statistics and the
    size of the evaluated region (``size``, ``size_unit``). Truth instances without ids are connected components with
    ``opts.connectivity`` (full without ``opts``), for the positives and the detections alike."""
    conn = opts.connectivity if opts is not None else ShapeOptions.connectivity
    names, col = eval_classes(model)
    k = len(names)
    merge = np.zeros((len(model.classes), k), np.float32)
    merge[np.arange(len(model.classes)), col] = 1.0
    bg = int(col[model.classes.index(model.background[0])]) if model.background else None
    inst = {i for i, c in enumerate(names) if c in instance_class_names(model)}
    fg = [names.index(c) for c in model.foreground]
    out, excluded = [], {}
    for it in items:
        t = np.asarray(it.truth)
        ev = t > 0
        ids, cnt = np.unique(t[ev], return_counts=True)
        for i, n in zip(ids.tolist(), cnt.tolist()):
            if i not in lut:
                excluded[int(i)] = excluded.get(int(i), 0) + int(n)
        keep = ev & np.isin(t, list(lut))
        o = model.predict(it.view.volume, it.view.voxel_um)
        if o.kind != "dense":
            raise ValueError(
                "accuracy needs a dense model (voxel labels or probabilities); view classifiers need "
                "view-level truth, which the label schema does not define"
            )
        y = col[np.vectorize(lut.get, otypes=[np.int64])(t[keep])] if keep.any() else np.zeros(0, np.int64)
        p = o.proba[:, keep].T @ merge if o.proba is not None else np.eye(k, dtype=np.float32)[col[o.labels[keep]]]
        tm = np.full(t.shape, -1, np.int64)
        tm[keep] = y
        fp = None
        if bg is not None:
            pred = p.argmax(1)
            isbg = y == bg
            fp = (int(y.size), int(isbg.sum()), int((isbg & (pred != bg)).sum()), int((pred != bg).sum()))
        tins = _truth_instances(tm, it, inst, conn)
        row = dict(
            y=y,
            p=p.astype(np.float32),
            has_proba=o.proba is not None,
            pos=_positive_units(tm, k, inst, tins),
            fp=fp,
            no_ids=[names[c] for c in tins] if it.instances is None else [],
        )
        if opts is not None:
            # predicted evaluation class at every voxel, as the confusion matrix sees it (argmax after merging the
            # background classes)
            pl = np.tensordot(merge.T, o.proba, 1).argmax(0) if o.proba is not None else col[o.labels]
            row["det"], row["bnd"] = _shape_stats(tm, pl, keep, it, names, fg, inst, opts, tins)
            row["size"], row["size_unit"] = _region_size(keep, it.view.voxel_um)
        out.append(row)
    return out, excluded


def mcc_or_none(cm):
    """Gorodkin's R_K (``anyzoom.checks.metrics.mcc_multiclass``), but None where it is undefined (constant truth or
    prediction) instead of 0, matching ``binary_metrics`` (NaN, null in the JSON)."""
    from .metrics import mcc_multiclass

    cm = np.asarray(cm, float)
    t, p, s = cm.sum(1), cm.sum(0), cm.sum()
    return None if (s * s - p @ p) * (s * s - t @ t) <= 0 else mcc_multiclass(cm)


def cm_metrics(cm) -> dict:
    """Balanced accuracy, macro-F1 and MCC from a confusion matrix, with the definitions of
    ``anyzoom.checks.metrics.classification_report`` (means over classes present in the truth; Gorodkin's R_K, None
    where undefined)."""
    cm = np.asarray(cm, float)
    sup, pred, tp = cm.sum(1), cm.sum(0), np.diag(cm)
    present = sup > 0
    if not present.any():
        return dict(balanced_accuracy=None, macro_f1=None, mcc=None)
    rec = tp[present] / sup[present]
    prec = np.where(pred > 0, tp / np.maximum(pred, 1), 0.0)[present]
    f1 = np.where(prec + rec > 0, 2 * prec * rec / np.maximum(prec + rec, 1e-300), 0.0)
    return dict(balanced_accuracy=float(rec.mean()), macro_f1=float(f1.mean()), mcc=mcc_or_none(cm))


def per_class_overlap(cm, names) -> dict:
    """Per class, from the confusion matrix: IoU (Jaccard) = tp / (tp + fp + fn) and one-vs-rest MCC (both reported
    alongside the report of evaluate.metrics, which has precision / recall / F1 = Dice)."""
    cm = np.asarray(cm, float)
    n = cm.sum()
    out = {}
    for i, c in enumerate(names):
        tp = cm[i, i]
        fp, fn = cm[:, i].sum() - tp, cm[i, :].sum() - tp
        tn = n - tp - fp - fn
        m = binary_metrics(np.array([tp, fp, fn, tn]))["mcc"]
        out[c] = dict(
            iou=float(tp / (tp + fp + fn)) if tp + fp + fn > 0 else None, mcc_one_vs_rest=float(m) if np.isfinite(m) else None
        )
    return out


def score_histograms(items) -> np.ndarray:
    """(items, classes, 2, groups) counts of each class's probability over its positives and its negatives, for a list
    of (y, p). The score groups (``roc.score_edges``) come from all the items together, so the counts of any set of
    items add up; a class with fewer groups than another has empty ones at the end."""
    y, p = (np.concatenate(a) for a in zip(*items))
    k = p.shape[1]
    edges = [RC.score_edges(y == c, p[:, c]) for c in range(k)]
    out = np.zeros((len(items), k, 2, max(e.size for e in edges) + 1))
    for i, (yi, pi) in enumerate(items):
        for c in range(k if len(yi) else 0):
            g = np.searchsorted(edges[c], pi[:, c], "left")
            for j, sel in enumerate((yi == c, yi != c)):
                out[i, c, j] = np.bincount(g[sel], minlength=out.shape[3])
    return out


def pooled_histograms(hists, ix) -> np.ndarray:
    """(classes, 2, groups) counts summed over the items ``ix``, each as many times as it occurs there."""
    n = np.bincount(np.asarray(ix, np.int64), minlength=len(hists))
    use = np.flatnonzero(n)
    return np.tensordot(n[use].astype(float), hists[use], 1)


def ap_from_histograms(hp, hn):
    """Average precision from the counts per score group (ties per group), as in
    ``anyzoom.checks.metrics.average_precision``."""
    tp, fp = np.cumsum(hp[::-1]), np.cumsum(hn[::-1])
    keep = (hp[::-1] + hn[::-1]) > 0
    if tp[-1] <= 0:
        return float("nan")
    tp, fp = tp[keep], fp[keep]
    prec, rec = tp / (tp + fp), tp / tp[-1]
    return float(np.sum(np.diff(np.r_[0.0, rec]) * prec))


def _cat(preds, idx):
    if len(idx) == 0:
        return np.zeros(0, np.int64), np.zeros((0, 0), np.float32)
    return np.concatenate([preds[i]["y"] for i in idx]), np.concatenate([preds[i]["p"] for i in idx])


# ------------------------------------------------------------------------------------------------ binary cutoffs


def binary_counts(score, y, grid):
    """tp, fp, fn, tn for 'positive if score >= t' at every t of grid (vectorized)."""
    y = np.asarray(y, bool)
    pos, neg = np.sort(score[y]), np.sort(score[~y])
    tp = pos.size - np.searchsorted(pos, grid, "left")
    fp = neg.size - np.searchsorted(neg, grid, "left")
    return np.stack([tp, fp, pos.size - tp, neg.size - fp]).astype(np.float64)


def binary_metrics(c) -> dict:
    """Metrics from counts (tp, fp, fn, tn); arrays broadcast. MCC is NaN when undefined (a constant prediction or
    no positives)."""
    tp, fp, fn, tn = c
    with np.errstate(divide="ignore", invalid="ignore"):
        prec = np.where(tp + fp > 0, tp / (tp + fp), np.nan)
        rec = np.where(tp + fn > 0, tp / (tp + fn), np.nan)
        spec = np.where(tn + fp > 0, tn / (tn + fp), np.nan)
        f1 = np.where(2 * tp + fp + fn > 0, 2 * tp / (2 * tp + fp + fn), np.nan)
        den = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
        mcc = np.where(den > 0, (tp * tn - fp * fn) / den, np.nan)
        n = tp + fp + fn + tn
        prev = np.where(n > 0, (tp + fn) / n, np.nan)
    return dict(precision=prec, recall=rec, specificity=spec, f1=f1, mcc=mcc, balanced_accuracy=(rec + spec) / 2, prevalence=prev)


def _scalar(d):
    return {k: (None if not np.isfinite(v) else float(v)) for k, v in d.items()}


def choose_cutoff(counts, groups, idx, grid, objective, k, seed):
    """Cutoff maximizing the mean over group-wise folds of ``objective`` on the items ``idx`` (counts: per item, the
    (4, len(grid)) binary counts). For a fixed grid this is the cutoff whose objective, averaged over held-out groups,
    is best. Ties go to the cutoff nearest 0.5."""
    folds = ST.grouped_folds(np.asarray(groups)[idx], k, seed)
    per = np.array([binary_metrics(sum(counts[idx[j]] for j in f))[objective] for f in folds])
    with warnings.catch_warnings():  # grid points where every fold is undefined stay NaN
        warnings.simplefilter("ignore", RuntimeWarning)
        mean = np.nanmean(per, axis=0) if np.isfinite(per).any() else np.full(len(grid), np.nan)
    if not np.isfinite(mean).any():
        return 0.5, len(folds)
    best = np.nanmax(mean)
    cand = np.flatnonzero(np.isclose(mean, best, rtol=0, atol=1e-12))
    return float(grid[cand[np.argmin(np.abs(grid[cand] - 0.5))]]), len(folds)


def nested_cutoff(counts, groups, grid, objective="mcc", outer_k=5, inner_k=4, seed=0) -> dict:
    """Nested group-wise CV of the cutoff choice. Outer folds hold out whole groups (subjects / donors); in each, the
    cutoff is chosen by :func:`choose_cutoff` with inner group-wise folds on the remaining groups only, then applied to
    the held-out groups. Returns the per-fold cutoffs and held-out metrics, the pooled held-out metrics (counts summed
    over outer folds, each at its own cutoff) and the final cutoff chosen on all items."""
    groups = np.asarray(groups)
    n_groups = np.unique(groups).size
    if n_groups < 3:
        return dict(status="not run", reason=f"{n_groups} group(s): nested group-wise CV needs at least 3")
    folds, pooled = [], np.zeros(4)
    for test in ST.grouped_folds(groups, outer_k, seed):
        train = np.setdiff1d(np.arange(len(groups)), test)
        t, k_in = choose_cutoff(counts, groups, train, grid, objective, inner_k, seed + 1)
        gi = int(np.argmin(np.abs(grid - t)))
        c = sum(counts[j][:, gi] for j in test)
        pooled += c
        folds.append(
            dict(
                test_groups=sorted({str(g) for g in groups[test]}),
                cutoff=t,
                inner_folds=k_in,
                held_out=_scalar(binary_metrics(c)),
                positives=int(c[0] + c[2]),
            )
        )
    final, _ = choose_cutoff(counts, groups, np.arange(len(groups)), grid, objective, outer_k, seed)
    obj = np.array([f["held_out"][objective] for f in folds], dtype=float)
    return dict(
        status="ok",
        objective=objective,
        n_groups=int(n_groups),
        outer_folds=len(folds),
        folds=folds,
        held_out_pooled=_scalar(binary_metrics(pooled)),
        held_out_objective_mean=float(np.nanmean(obj)) if np.isfinite(obj).any() else None,
        held_out_objective_sd=float(np.nanstd(obj)) if np.isfinite(obj).sum() > 1 else None,
        final_cutoff=final,
    )


def _counts_by_item(preds, ci, grid):
    return [binary_counts(p["p"][:, ci], p["y"] == ci, grid) if p["y"].size else np.zeros((4, len(grid))) for p in preds]


# ------------------------------------------------------------------------------------------------ main entry


def accuracy(
    model,
    items,
    tune_items=None,
    class_map=None,
    objective="mcc",
    unit="donor",
    n_boot=1000,
    outer_k=5,
    inner_k=4,
    grid=None,
    min_positives=30,
    seed=0,
    shape=None,
) -> dict:
    """Family 5. ``items``: TruthItems to evaluate (split names kept apart); ``tune_items``: optional TruthItems from
    training subjects used only to choose cutoffs (they must share no donor and no view with ``items``); ``shape``:
    :class:`ShapeOptions` for the detection and boundary metrics (defaults when None). See the module docstring."""
    from .metrics import classification_report, confusion

    if objective not in OBJECTIVES:
        raise ValueError(f"objective {objective!r}: one of {OBJECTIVES}")
    if unit not in CI_UNITS:
        raise ValueError(f"ci unit {unit!r}: one of {CI_UNITS} (views of one acquisition are not independent)")
    if not items:
        return dict(
            kind="accuracy",
            family="accuracy",
            status="not run",
            reason="no annotations: the gold set and held-out subject labels do not exist yet",
        )
    if tune_items:
        check_disjoint(items, tune_items)
    grid = np.round(np.linspace(0.02, 0.98, 49), 4) if grid is None else np.asarray(grid, float)
    lut = class_lut(model, class_map)
    shape = shape or ShapeOptions()
    preds, excluded = _predict(model, items, lut, shape)
    names, _ = eval_classes(model)
    fg = [names.index(c) for c in model.foreground]
    inst = instance_class_names(model)
    units = ["instances" if c in inst else "views" for c in names]
    res = dict(
        kind="accuracy",
        family="accuracy",
        status="ok",
        settings=dict(
            objective=objective,
            ci_unit=unit,
            n_boot=n_boot,
            outer_k=outer_k,
            inner_k=inner_k,
            cutoff_grid=[float(grid[0]), float(grid[-1]), int(len(grid))],
            min_positives=min_positives,
            min_ci_clusters=ST.MIN_CI_CLUSTERS,
            class_map=class_map or {},
            classes=names,
            merged_background=model.background[1:] if len(model.background) > 1 else [],
            shape=shape.describe(),
        ),
        truth=dict(
            n_items=len(items),
            excluded_voxels_by_class_id=excluded,
            sources=[dict(view=it.view.id, split=it.split, **it.source) for it in items],
        ),
        splits={},
    )
    tune = None
    if tune_items:
        tpreds, _ = _predict(model, tune_items, lut)
        tu, tg = choose_groups([it.view for it in tune_items], unit, 3)
        if tg is None:
            why = f"the tuning set has fewer than 3 {unit}s and fewer than 3 acquisitions"
            tune = {names[ci]: dict(status="not run", reason=why) for ci in fg}
        else:
            tune = {
                names[ci]: dict(
                    nested_cutoff(_counts_by_item(tpreds, ci, grid), tg, grid, objective, outer_k, inner_k, seed), group_unit=tu
                )
                for ci in fg
                if tpreds[0]["has_proba"]
            }
        res["tuning"] = dict(
            n_items=len(tune_items),
            group_unit=tu,
            n_groups=len(set(tg)) if tg else 0,
            cutoffs=tune,
            sources=[dict(view=it.view.id, split=it.split, **it.source) for it in tune_items],
        )
    for split in dict.fromkeys(it.split for it in items):
        idx = [i for i, it in enumerate(items) if it.split == split]
        res["splits"][split] = _split_report(
            items,
            preds,
            idx,
            names,
            fg,
            units,
            tune,
            grid,
            objective,
            unit,
            n_boot,
            outer_k,
            inner_k,
            min_positives,
            seed,
            classification_report,
            confusion,
            shape.connectivity,
        )
    return res


def _false_positives(preds, sel):
    """False positives on truth-background voxels over the items ``sel`` (None without a background class)."""
    f = [preds[i]["fp"] for i in sel]
    if any(x is None for x in f):
        return None
    n, nbg, fp, pfg = (sum(x[j] for x in f) for j in range(4))
    return dict(
        background_voxels=int(nbg),
        foreground_fp_rate=fp / nbg if nbg else None,
        predicted_foreground_fraction=pfg / n if n else None,
        views_with_fp=int(sum(x[2] > 0 for x in f)),
        n_views=len(sel),
    )


def _positives_status(preds, sel, names, fg, units, min_positives):
    """Positives per foreground class (instances or views) and the summary status of the items ``sel``: ``ok``,
    ``below minimum`` (some class has 1..min_positives-1 positives: per-class numbers only) or ``no positives``."""
    pos = np.sum([preds[i]["pos"] for i in sel], axis=0)
    positives = {names[c]: dict(unit=units[c], n=int(pos[c])) for c in fg}
    below = [names[c] for c in fg if 0 < pos[c] < min_positives]
    if fg and all(pos[c] == 0 for c in fg):
        status, why = "no positives", "no foreground positives (empty views): only false positives are reported"
    elif below:
        status = "below minimum"
        why = (
            f"fewer than {min_positives} positives for "
            + ", ".join(f"{names[c]} ({int(pos[c])} {units[c]})" for c in fg if names[c] in below)
            + ": not summarized as a single number"
        )
    else:
        status, why = "ok", None
    return positives, below, status, why


def _missing_ids(preds, sel, names, connectivity):
    """({instance class: views whose truth holds it without instance ids}, a warning per such class) over ``sel``."""
    n = {nm: sum(nm in preds[i]["no_ids"] for i in sel) for nm in names}
    n = {nm: v for nm, v in n.items() if v}
    conn = "faces, edges or corners" if connectivity == "full" else "faces"
    return n, [
        f"{nm}: the truth has no instance ids in {v} of {len(sel)} view{'s' if len(sel) != 1 else ''}. Its objects "
        f"there are connected components (voxels joined by {conn}), so objects that touch count as one. That "
        "changes the positives, precision, recall, F1, AP_DSB, splits, merges and counts of this class."
        for nm, v in n.items()
    ]


def _per_class(rep):
    return {
        c: dict(support=s["support"], precision=s["precision"], recall=s["recall"], f1=s["f1"])
        for c, s in rep["per_class"].items()
    }


def _score_metrics(h) -> list[dict]:
    """Per class, from the counts of :func:`pooled_histograms`: ``roc.roc_from_histograms`` and ``pr_auc`` (None
    without positives). The report's estimates and every bootstrap draw come from this one function."""
    return [dict(RC.roc_from_histograms(hp, hn), pr_auc=ap_from_histograms(hp, hn) if hp.sum() > 0 else None) for hp, hn in h]


def _macro_scores(per) -> dict:
    """Macro PR-AUC and ROC-AUC of :func:`_score_metrics` over the classes with positives."""
    out = {}
    for m in ("pr_auc", "roc_auc"):
        v = [r[m] for r in per if r["n_pos"] and r[m] is not None]
        out[f"macro_{m}"] = float(np.mean(v)) if v else None
    return out


def _roc_report(h, names, rep) -> dict:
    """Per class (one vs the rest): PR-AUC, ROC-AUC and its prevalence-aware companions from the counts ``h`` of all
    items, also written to the classification report's per-class entries and macro averages."""
    per = _score_metrics(h)
    for nm, r in zip(names, per):
        e = rep["per_class"][nm]
        if r["pr_auc"] is not None:
            e.update(pr_auc=r["pr_auc"], pr_auc_lift=r["pr_auc"] / e["pr_auc_floor"])
        e.update(roc_auc=r["roc_auc"], roc_auc_floor=0.5, roc_pauc_std=r["pauc_std"], roc_fpr_max=r["fpr_max"])
    rep.update(_macro_scores(per))
    return dict(zip(names, per))


DET_CI = ("precision", "recall", "f1", "ap_dsb", "count_ratio")
# class-averaged summaries: a donor informs them only through the classes it holds (see _macro_support)
MACRO_KEYS = ("balanced_accuracy", "macro_f1", "mcc", "macro_pr_auc", "macro_roc_auc")
BND_CI = ("assd_um", "hd95_um", "bf")


def _det_summary(preds, sel, name):
    rows = [preds[i]["det"][name] for i in sel]
    units = {preds[i]["size_unit"] for i in sel}
    vol = sum(preds[i]["size"] for i in sel) if len(units) == 1 else None
    return IN.summarize(rows, vol, units.pop() if len(units) == 1 else None)


def _shape_values(preds, ix, det_names, bnd_names, roc_names, hists):
    """Flat {(section, class, metric): value} for one set of items (all of them, or a bootstrap draw)."""
    r = {}
    for nm in det_names:
        d = _det_summary(preds, ix, nm)
        for m in DET_CI:
            r[("detection", nm, m)] = d.get(m)
        if "centroid" in d:
            r[("detection", nm, "centroid_f1")] = d["centroid"]["f1"]
    for nm in bnd_names:
        b = BD.summarize([preds[i]["bnd"][nm] for i in ix])
        for m in BND_CI:
            r[("boundary", nm, m)] = b.get(m)
    if hists is not None and roc_names:
        per = _score_metrics(pooled_histograms(hists, ix)[[c for c, _ in roc_names]])
        for (_, nm), s in zip(roc_names, per):
            r.update({("roc", nm, m): s[m] for m in ("roc_auc", "pauc_std", "pr_auc")})
    return r


def _shape_and_roc(preds, idx, names, fg, units, roc, hists, groups, n_boot, seed, min_positives, positives) -> dict:
    """The split's ``detection`` (instance classes), ``boundary`` (other foreground classes) and ``roc`` (every class
    with probabilities) blocks, each per class with cluster-bootstrap CIs over the same groups as the split's CI.
    Detection and ROC entries of a foreground class with 1..min_positives-1 positives (instances or views, as in
    ``positives``) carry ``below_minimum``: their numbers and CIs are reported but are not a summary."""
    first = preds[idx[0]]
    det_names = [n for n in names if n in first.get("det", {})]
    bnd_names = [n for n in names if n in first.get("bnd", {})]
    roc_names = [(c, nm) for c, nm in enumerate(names) if roc and roc[nm]["roc_auc"] is not None]
    sub = [preds[i] for i in idx]  # bootstrap draws index positions within the split
    boot = ST.bootstrap_metric(
        groups, lambda ix: _shape_values(sub, ix, det_names, bnd_names, roc_names, hists), n_boot, seed + 7
    )
    ci = {}
    for (sec, nm, m), v in boot["metrics"].items():
        ci.setdefault(sec, {}).setdefault(nm, {})[m] = v
    out = {}
    if det_names:
        out["detection"] = {}
        for nm in det_names:
            d = _det_summary(preds, idx, nm)
            n = positives[nm]["n"]  # = d["n_true"]: both count the same truth instances
            d.update(below_minimum=0 < n < min_positives, ci=ci.get("detection", {}).get(nm, {}))
            out["detection"][nm] = d
    if bnd_names:
        out["boundary"] = {}
        for nm in bnd_names:
            rows = [preds[i]["bnd"][nm] for i in idx]
            b = BD.summarize(rows)
            b.update(views_with_class=int(sum(r["present"] for r in rows)), ci=ci.get("boundary", {}).get(nm, {}))
            out["boundary"][nm] = b
    if roc_names:
        out["roc"] = {
            "note": "Each estimate and its CI come from the same estimator, with tied scores grouped. "
            "ROC-AUC ignores prevalence: read it with PR-AUC and the partial AUC up "
            "to fpr_max, the FPR at which false positives equal the positives.",
            "per_class": {},
        }
        for _, nm in roc_names:
            n = positives[nm]["n"] if nm in positives else None  # background: no positives count, never flagged
            e = dict(
                roc[nm],
                pr_auc_floor=roc[nm]["prevalence"],
                positives=positives.get(nm),
                below_minimum=n is not None and 0 < n < min_positives,
                ci=ci.get("roc", {}).get(nm, {}),
            )
            out["roc"]["per_class"][nm] = e
    out["shape_ci"] = dict(n_clusters=boot["n_clusters"], n_boot=boot["n_boot"])
    return out


def _shape_strata(preds, sel) -> dict:
    """Point estimates of detection and boundary error for one stratum (no CI, like the rest of the strata)."""
    first = preds[sel[0]]
    out = {}
    if first.get("det"):
        out["detection"] = {}
        for nm in first["det"]:
            d = _det_summary(preds, sel, nm)
            out["detection"][nm] = {
                k: d.get(k)
                for k in ("n_true", "n_pred", "precision", "recall", "f1", "ap_dsb", "splits", "merges", "count_ratio")
            }
            if "centroid" in d:
                out["detection"][nm]["centroid_f1"] = d["centroid"]["f1"]
    if first.get("bnd"):
        out["boundary"] = {
            nm: {
                k: v
                for k, v in BD.summarize([preds[i]["bnd"][nm] for i in sel]).items()
                if k in ("n_used", "one_sided", "assd_um", "hd95_um", "bf")
            }
            for nm in first["bnd"]
        }
    return out


def _split_report(
    items,
    preds,
    idx,
    names,
    fg,
    units,
    tune,
    grid,
    objective,
    unit,
    n_boot,
    outer_k,
    inner_k,
    min_positives,
    seed,
    classification_report,
    confusion,
    connectivity,
):
    y, p = _cat(preds, idx)
    has_proba = bool(preds[idx[0]]["has_proba"])
    views = [items[i].view for i in idx]
    g_unit, groups = choose_groups(views, unit, 2)
    out = dict(
        n_items=len(idx),
        n_voxels=int(y.size),
        ci_unit_requested=unit,
        ci_unit=g_unit,
        n_clusters=len(set(groups)) if groups else 0,
    )
    if g_unit is None:
        out["ci_note"] = f"no CI: fewer than 2 {unit}s and fewer than 2 acquisitions (views are never resampled)"
        groups = ["all"] * len(idx)  # one cluster: bootstrap_metric returns estimates only
    elif g_unit != unit:
        out["ci_note"] = f"fewer than 2 {unit}s: the CI resamples acquisitions instead (views are never resampled)"
    if g_unit is not None and out["n_clusters"] < ST.MIN_CI_CLUSTERS:
        few = (
            f"no CIs: {out['n_clusters']} {g_unit}s, fewer than {ST.MIN_CI_CLUSTERS} (a percentile bootstrap over "
            "so few clusters is not a confidence interval); estimates only"
        )
        out["ci_note"] = f"{out['ci_note']}; {few}" if out.get("ci_note") else few
    if y.size == 0:
        out.update(status="not run", reason="no evaluated voxels map to model classes")
        return out
    rep = classification_report(y, p.argmax(1), p if has_proba else None, names=names)
    rep["mcc"] = mcc_or_none(rep["confusion"])
    hists = score_histograms([(preds[i]["y"], preds[i]["p"]) for i in idx]) if has_proba else None
    roc = _roc_report(pooled_histograms(hists, range(len(idx))), names, rep) if has_proba else None
    positives, below, status, why = _positives_status(preds, idx, names, fg, units, min_positives)
    out.update(summary=status, positives=positives, below_minimum=below, false_positives=_false_positives(preds, idx))
    if why:
        out["summary_note"] = why
    no_ids, notes = _missing_ids(preds, idx, names, connectivity)
    if notes:
        out["warnings"] = notes
        for n in notes:
            warnings.warn(f"split {items[idx[0]].split}: {n}", stacklevel=3)
    if status != "ok":  # per-class numbers only
        rep = {k: v for k, v in rep.items() if k not in SUMMARY_KEYS}
    out["report"] = rep

    # bootstrap on per-item sufficient statistics (confusion matrices, counts per score group, false-positive counts):
    # resampling never touches voxels again, so thousands of replicates stay cheap
    k = len(names)
    cms = [confusion(preds[i]["y"], preds[i]["p"].argmax(1), k) for i in idx]
    fps = [preds[i]["fp"] for i in idx]

    def fn(ix):
        r = cm_metrics(sum(cms[j] for j in ix)) if status == "ok" else {}
        if hists is not None and status == "ok":
            r.update(_macro_scores(_score_metrics(pooled_histograms(hists, ix))))
        if fps[0] is not None:
            nbg = sum(fps[j][1] for j in ix)
            r["foreground_fp_rate"] = sum(fps[j][2] for j in ix) / nbg if nbg else None
        return r

    def macro_support(idx_by):
        """A class-averaged metric is informed by a class only through the clusters holding it: its contributing
        clusters are the fewest clusters holding any one class present in the split (one donor with all the
        positives makes it one)."""
        has = np.array([[sum(cms[j] for j in ix)[c].sum() > 0 for c in range(k)] for ix in idx_by])
        present = has.any(0)
        n = int(has[:, present].sum(0).min()) if present.any() else 0
        return {m: n for m in MACRO_KEYS}

    out["per_class_overlap"] = per_class_overlap(sum(cms), names)
    out["ci"] = ST.bootstrap_metric(groups, fn, n_boot, seed, support=macro_support)
    if g_unit is None:
        out["ci"]["n_clusters"] = 0
    out.update(_shape_and_roc(preds, idx, names, fg, units, roc, hists, groups, n_boot, seed, min_positives, positives))
    for nm, d in out.get("detection", {}).items():
        d["views_without_ids"] = no_ids.get(nm, 0)
    strata = {}
    for i in idx:
        m = items[i].view.meta
        key = f"{m.get('stain')} | {LEVEL_BANDS.get(items[i].view.level, 'level ?')} | {m.get('tissue')}"
        strata.setdefault(key, []).append(i)
    out["strata"] = {}
    for key, sel in sorted(strata.items()):
        yy, pp = _cat(preds, sel)
        if not yy.size:
            continue
        r = classification_report(yy, pp.argmax(1), None, names=names)
        scm = np.asarray(r["confusion"], float)
        spos, sbelow, sstatus, swhy = _positives_status(preds, sel, names, fg, units, min_positives)
        e = dict(
            n_items=len(sel),
            n_voxels=int(yy.size),
            summary=sstatus,
            positives=spos,
            below_minimum=sbelow,
            prevalence=r["prevalence"],
            false_positives=_false_positives(preds, sel),
            # foreground classes with no positives here: the share of voxels predicted as them (all false)
            absent_class_predicted_fraction={names[c]: float(scm[:, c].sum() / yy.size) for c in fg if spos[names[c]]["n"] == 0},
        )
        if sstatus == "ok":
            e.update(balanced_accuracy=r["balanced_accuracy"], macro_f1=r["macro_f1"], mcc=mcc_or_none(r["confusion"]))
        else:
            e.update(summary_note=swhy, per_class=_per_class(r))
        e.update(_shape_strata(preds, sel))
        out["strata"][key] = e
    if not has_proba:
        out["cutoffs"] = dict(status="not run", reason="the model gives labels, not probabilities")
        return out
    cut = {}
    cu, cgroups = choose_groups(views, unit, 3)
    for ci in fg:
        name = names[ci]
        counts = _counts_by_item([preds[i] for i in idx], ci, grid)
        if tune and tune.get(name, {}).get("status") == "ok":
            t = tune[name]["final_cutoff"]
            gi = int(np.argmin(np.abs(grid - t)))
            met = _scalar(binary_metrics(sum(c[:, gi] for c in counts)))

            def fb(ix, counts=counts, gi=gi):
                return _scalar(binary_metrics(sum(counts[j][:, gi] for j in ix)))

            cut[name] = dict(
                status="ok",
                how="cutoff chosen by nested group-wise CV on the tuning set, applied here",
                cutoff=t,
                metrics=met,
                ci_unit=g_unit,
                ci=ST.bootstrap_metric(groups, fb, n_boot, seed),
            )
        elif cgroups is None:
            cut[name] = dict(
                status="not run",
                reason=f"nested group-wise CV needs at least 3 {unit}s or 3 acquisitions "
                "(it never splits views of one acquisition across folds)",
            )
        else:
            r = nested_cutoff(counts, cgroups, grid, objective, outer_k, inner_k, seed)
            r["group_unit"] = cu
            r["how"] = (
                f"no tuning set: nested CV within this split, folds of whole {cu}s; only the held-out "
                "(outer-fold) numbers estimate performance"
            )
            cut[name] = r
    out["cutoffs"] = cut
    return out
