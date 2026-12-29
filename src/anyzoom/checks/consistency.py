"""Consistency families (no ground truth needed). Every result carries ``kind: "consistency"``.

All four take a :class:`Runner` (a model plus a cache of its predictions on the original views, so the families share
model calls) and return a JSON-ready dict: ``status`` ("ok" or "not run" with a ``reason``), the ``settings`` used,
aggregated numbers with cluster-bootstrap 95 % CIs (clusters = acquisitions by default) and the per-item ``rows``.

Definitions (dense models; view classifiers get the analogous per-view quantity, noted in each function):

- *fraction* of a class: share of data voxels (volume > 0) in a region labeled with that class; *foreground fraction*:
  share labeled with any foreground class.
- *objects*: 3-D connected components of an object class, counted when their centroid lies in the region; *density*:
  objects per mm^3 of data voxels in the region (per mm^2 for single-plane views).
- *IoU* of two masks: |A and B| / |A or B|, 1.0 when both are empty (such cases are
  counted in ``both_empty``).
"""

from __future__ import annotations

import math
import time
import zlib

import numpy as np
from scipy import ndimage as ndi

from . import CONSISTENCY_NOTE
from . import stats as ST
from . import transforms as T
from .views import common_region


class Runner:
    """A model plus a cache of its predictions on original (untransformed) views, keyed by view id. Dense outputs are
    cached as labels only (probability maps of every view would not fit in memory)."""

    def __init__(self, model):
        self.model, self.cache, self.seconds = model, {}, []

    def predict(self, view):
        out = self.cache.get(view.id)
        if out is None:
            out = self.run(view.volume, view.voxel_um)
            if out.kind == "dense":
                out.proba = None
                out.labels = out.labels.astype(np.int16 if len(self.model.classes) > 127 else np.int8)
            self.cache[view.id] = out
        return out

    def run(self, volume, voxel_um):
        t0 = time.perf_counter()
        out = self.model.predict(volume, voxel_um)
        self.seconds.append(time.perf_counter() - t0)
        return out

    def timing(self) -> dict:
        s = np.asarray(self.seconds, float)
        return dict(calls=int(s.size), median_seconds=float(np.median(s)) if s.size else None, total_seconds=float(s.sum()))


# ------------------------------------------------------------------------------------------------ per-prediction


def objects(mask, region=None):
    """Number of 3-D connected components of ``mask`` whose centroid lies inside ``region`` (all when None)."""
    lab, n = ndi.label(mask)
    if n == 0:
        return 0
    if region is None:
        return int(n)
    idx = np.nonzero(lab)
    ids = lab[idx]
    cnt = np.bincount(ids, minlength=n + 1)[1:].astype(float)
    inside = np.ones(n, bool)
    for ax, sl in enumerate(region):
        c = np.bincount(ids, weights=idx[ax], minlength=n + 1)[1:] / np.maximum(cnt, 1)
        inside &= (c >= sl.start - 0.5) & (c < sl.stop - 0.5)
    return int(inside.sum())


def summarize(out, model, view, region=None) -> dict:
    """Class fractions, foreground fraction and object densities of one prediction in a region of its view. View
    classifiers: ``fractions`` are the predicted class probabilities and ``top`` the predicted class."""
    if out.kind == "view":
        p = out.proba if out.proba is not None else np.eye(len(model.classes))[int(out.labels)]
        return dict(
            kind="view",
            top=model.classes[int(out.labels)],
            fractions={c: float(p[i]) for i, c in enumerate(model.classes)},
            fg_fraction=float(sum(p[model.classes.index(c)] for c in model.foreground)),
        )
    region = region or tuple(slice(0, s) for s in out.labels.shape)
    lab = out.labels[region]
    m = view.volume[region] > 0
    if not m.any():
        m = np.ones(lab.shape, bool)
    vals = lab[m]
    res = dict(
        kind="dense",
        n_voxels=int(vals.size),
        fractions={c: float(np.mean(vals == i)) for i, c in enumerate(model.classes)},
        fg_fraction=float(np.mean(np.isin(vals, model.fg_index))),
    )
    vz, vy, vx = view.voxel_um
    plane = out.labels.shape[0] == 1
    size = vals.size * (vy * vx * 1e-6 if plane else vz * vy * vx * 1e-9)
    res["density_unit"] = "per mm^2" if plane else "per mm^3"
    res["objects"], res["density"] = {}, {}
    for c in model.object_classes:
        n = objects(out.labels == model.classes.index(c), region)
        res["objects"][c] = n
        res["density"][c] = n / size if size > 0 else None
    return res


def iou(a, b):
    u = np.logical_or(a, b).sum()
    return 1.0 if u == 0 else float(np.logical_and(a, b).sum() / u)


def resample_mask(mask, shape):
    """Area-weighted resampling of a boolean mask to another grid shape (linear, grid mode), thresholded at 0.5."""
    mask = np.asarray(mask, np.float32)
    if mask.shape == tuple(shape):
        return mask > 0.5
    f = [t / s for t, s in zip(shape, mask.shape)]
    r = ndi.zoom(mask, f, order=1, mode="nearest", grid_mode=True)
    out = np.zeros(shape, bool)
    sl = tuple(slice(0, min(a, b)) for a, b in zip(shape, r.shape))
    out[sl] = r[sl] > 0.5
    return out


def _ratio(a, b):
    """b / a; None when a is 0 (a ratio cannot be formed); both zero is reported separately."""
    if a is None or b is None or a <= 0:
        return None
    return float(b / a)


LOG2_CAP = 10.0  # |log2 ratio| reported for "vanished" (b = 0 < a) and "appeared" (a = 0 < b): a factor of 1024


def log2_ratio(a, b):
    """log2(b / a), capped at +-LOG2_CAP, so that pairs where the quantity vanishes or appears stay in the median
    (as -cap / +cap) instead of being dropped; NaN when both are 0 or missing (vacuous, counted separately)."""
    if a is None or b is None or (not a and not b):
        return float("nan")
    if not a:
        return LOG2_CAP
    if not b:
        return -LOG2_CAP
    return float(np.clip(math.log2(b / a), -LOG2_CAP, LOG2_CAP))


def _in(r, lo, hi):
    return r is not None and lo <= r <= hi


def gate_quantity(model):
    """What the registry's levels / intensity gates compare (``EvalModel.gate_quantity``): the density of the first
    object class (cells), or the foreground fraction (vessels, regions)."""
    q = getattr(model, "gate_quantity", None) or ("density" if model.object_classes else "fg_fraction")
    return ("density", model.object_classes[0]) if q == "density" else ("fg_fraction", None)


def _gate_value(s, q):
    kind, c = q
    return s["density"].get(c) if kind == "density" else s["fg_fraction"]


# --------------------------------------------------------------------------------------------- 1. scale consistency


def scale_consistency(
    runner, stacks, levels=None, min_common_vox=8, unit="acquisition", n_boot=1000, ratio_range=(0.5, 2.0), seed=0
) -> dict:
    """Same physical tissue at several pyramid levels (zoom stacks). For every pair of levels (a < b) of a stack whose
    common physical region spans at least ``min_common_vox`` voxels in-plane at the coarser level, compare in that
    region: class fractions (absolute difference), foreground fraction and object density (ratio b / a), and per
    foreground class the IoU of the masks after resampling level a's labels to level b's grid. View classifiers: the
    same center should get the same class (``same_top``) and close probabilities (total-variation distance ``tv``).

    ``ratio_range`` is the registry's levels gate range; ``in_range`` counts pairs whose gate quantity (see
    :func:`gate_quantity`) ratio falls inside it. Pairs where both levels have none of it are ``both_empty``."""
    model = runner.model
    q = gate_quantity(model)
    rows = []
    for st in stacks:
        lv = [x for x in st["levels"] if levels is None or x in levels]
        for i, a in enumerate(lv):
            for b in lv[i + 1 :]:
                va, vb = st["levels"][a], st["levels"][b]
                reg = common_region(va, vb)
                if reg is None:
                    continue
                ra, rb = reg
                if min(rb[1].stop - rb[1].start, rb[2].stop - rb[2].start) < min_common_vox:
                    continue
                oa, ob = runner.predict(va), runner.predict(vb)
                sa, sb = summarize(oa, model, va, ra), summarize(ob, model, vb, rb)
                row = dict(
                    stack=st["key"],
                    a=a,
                    b=b,
                    adjacent=(b == lv[i + 1]),
                    group=va.group(unit),
                    stain=va.meta.get("stain"),
                    tissue=va.meta.get("tissue"),
                    split=va.meta.get("split"),
                )
                if sa["kind"] == "view":
                    pa = np.array([sa["fractions"][c] for c in model.classes])
                    pb = np.array([sb["fractions"][c] for c in model.classes])
                    row.update(top=[sa["top"], sb["top"]], same_top=sa["top"] == sb["top"], tv=float(0.5 * np.abs(pa - pb).sum()))
                else:
                    row["fractions"] = {c: [sa["fractions"][c], sb["fractions"][c]] for c in model.classes}
                    row["abs_diff"] = {c: abs(sb["fractions"][c] - sa["fractions"][c]) for c in model.foreground}
                    row["fg_fraction"] = [sa["fg_fraction"], sb["fg_fraction"]]
                    row["density"] = {c: [sa["density"][c], sb["density"][c]] for c in model.object_classes}
                    row["density_unit"] = sa["density_unit"]
                    la, lb = oa.labels[ra], ob.labels[rb]
                    row["iou"] = {
                        c: iou(resample_mask(la == model.classes.index(c), lb.shape), lb == model.classes.index(c))
                        for c in model.foreground
                    }
                    ga, gb = _gate_value(sa, q), _gate_value(sb, q)
                    row["gate_values"] = [ga, gb]
                    row["both_empty"] = not ga and not gb
                    row["ratio"] = _ratio(ga, gb)
                    row["in_range"] = None if row["both_empty"] else _in(row["ratio"], *ratio_range)
                rows.append(row)
    if not rows:
        return dict(
            kind="consistency",
            family="scale",
            status="not run",
            reason="no zoom stacks with two or more levels that overlap (views need origins and levels)",
        )
    pairs = {}
    for key in sorted({(r["a"], r["b"]) for r in rows}):
        sel = [r for r in rows if (r["a"], r["b"]) == key]
        pairs[f"{key[0]}-{key[1]}"] = _scale_aggregate(model, sel, unit, n_boot, seed)
    adj = [r for r in rows if r["adjacent"]]
    res = dict(
        kind="consistency",
        family="scale",
        status="ok",
        note=CONSISTENCY_NOTE,
        settings=dict(
            levels=levels,
            min_common_vox=min_common_vox,
            ci_unit=unit,
            n_boot=n_boot,
            ratio_range=list(ratio_range),
            gate_quantity=list(q),
        ),
        n_stacks=len({r["stack"] for r in rows}),
        n_pairs=len(rows),
        adjacent=_scale_aggregate(model, adj, unit, n_boot, seed) if adj else None,
        pairs=pairs,
        rows=rows,
    )
    return res


def _scale_aggregate(model, rows, unit, n_boot, seed):
    g = [r["group"] for r in rows]
    out = dict(n=len(rows), n_clusters=len(set(g)))
    if "same_top" in rows[0]:
        out["same_top"] = ST.share([r["same_top"] for r in rows], g, n_boot, seed)
        out["tv"] = ST.summary([r["tv"] for r in rows], g, "median", n_boot, seed)
        return out
    out["abs_fraction_diff"] = {
        c: ST.summary([r["abs_diff"][c] for r in rows], g, "median", n_boot, seed) for c in model.foreground
    }
    out["iou"] = {c: ST.summary([r["iou"][c] for r in rows], g, "median", n_boot, seed) for c in model.foreground}
    out["log2_ratio"] = ST.summary([log2_ratio(*r["gate_values"]) for r in rows], g, "median", n_boot, seed)
    out["in_range"] = ST.share([r["in_range"] for r in rows], g, n_boot, seed)
    out["both_empty"] = int(sum(r["both_empty"] for r in rows))
    out["no_ratio"] = int(sum((r["ratio"] is None) and not r["both_empty"] for r in rows))
    for c in model.object_classes:
        out.setdefault("density_log2_ratio", {})[c] = ST.summary(
            [log2_ratio(*r["density"][c]) for r in rows], g, "median", n_boot, seed
        )
    return out


def _subsample(views, max_views):
    """Every k-th view (deterministic) so at most max_views remain; all when max_views is 0."""
    views = list(views)
    if not max_views or len(views) <= max_views:
        return views
    step = len(views) / float(max_views)
    return [views[int(i * step)] for i in range(int(max_views))]


def _data(view):
    m = view.volume > 0
    return m if m.any() else np.ones(m.shape, bool)


def _meta(v, unit):
    m = v.meta
    return dict(view=v.id, group=v.group(unit), stain=m.get("stain"), tissue=m.get("tissue"), level=v.level, split=m.get("split"))


# ------------------------------------------------------------------------------------------- 2. contrast consistency


def contrast_consistency(
    runner, views, names=None, unit="acquisition", n_boot=1000, min_iou=0.5, ratio_range=(0.67, 1.5), max_views=0, seed=0
) -> dict:
    """Monotone intensity maps and added noise (``transforms``) should not change the result. Per view and transform,
    over the original view's data voxels: IoU of each foreground class mask with the untransformed prediction, the
    share of voxels whose label changed, and the ratio of the gate quantity (object density or foreground fraction).
    ``gate_iou`` is the smallest per-class IoU of a row (the registry's intensity gate uses its minimum over views and
    transforms, with ``min_iou`` and ``ratio_range``). View classifiers: ``same_top`` and ``tv`` as in scale."""
    model = runner.model
    names = list(names or (list(T.INTENSITY) + list(T.NOISE)))
    q = gate_quantity(model)
    rows = []
    for v in _subsample(views, max_views):
        o0 = runner.predict(v)
        s0 = summarize(o0, model, v)
        m = _data(v)
        for name in names:
            vt = T.apply(name, v.volume, seed=zlib.crc32(v.id.encode()))
            ot = runner.run(vt, v.voxel_um)
            row = dict(_meta(v, unit), transform=name)
            if o0.kind == "view":
                pa = np.array([s0["fractions"][c] for c in model.classes])
                st_ = summarize(ot, model, v)
                pb = np.array([st_["fractions"][c] for c in model.classes])
                row.update(same_top=s0["top"] == st_["top"], tv=float(0.5 * np.abs(pa - pb).sum()))
            else:
                a, b = o0.labels[m], ot.labels[m]
                row["iou"] = {c: iou(a == model.classes.index(c), b == model.classes.index(c)) for c in model.foreground}
                row["gate_iou"] = min(row["iou"].values()) if row["iou"] else None
                row["changed"] = float(np.mean(a != b))
                g0, gt = _gate_value(s0, q), _gate_value(summarize(ot, model, v), q)
                row["gate_values"] = [g0, gt]
                row["both_empty"] = not g0 and not gt
                row["ratio"] = _ratio(g0, gt)
                row["in_range"] = None if row["both_empty"] else _in(row["ratio"], *ratio_range)
            rows.append(row)
    if not rows:
        return dict(kind="consistency", family="contrast", status="not run", reason="no views")
    per = {}
    for name in names:
        sel = [r for r in rows if r["transform"] == name]
        g = [r["group"] for r in sel]
        a = dict(n=len(sel), n_clusters=len(set(g)))
        if "same_top" in sel[0]:
            a["same_top"] = ST.share([r["same_top"] for r in sel], g, n_boot, seed)
            a["tv"] = ST.summary([r["tv"] for r in sel], g, "median", n_boot, seed)
        else:
            a["iou"] = {c: ST.summary([r["iou"][c] for r in sel], g, "median", n_boot, seed) for c in model.foreground}
            gi = [r["gate_iou"] for r in sel if r["gate_iou"] is not None]
            a["gate_iou_min"] = min(gi) if gi else None
            a["share_iou_ok"] = ST.share(
                [None if r["gate_iou"] is None else r["gate_iou"] >= min_iou for r in sel], g, n_boot, seed
            )
            a["changed"] = ST.summary([r["changed"] for r in sel], g, "median", n_boot, seed)
            a["log2_ratio"] = ST.summary([log2_ratio(*r["gate_values"]) for r in sel], g, "median", n_boot, seed)
            a["in_range"] = ST.share([r["in_range"] for r in sel], g, n_boot, seed)
            rs = [r["ratio"] for r in sel if r["ratio"] is not None]
            a["ratio_range"] = [min(rs), max(rs)] if rs else None
            a["both_empty"] = int(sum(r["both_empty"] for r in sel))
            a["no_ratio"] = int(sum(r["ratio"] is None and not r["both_empty"] for r in sel))
        per[name] = a
    return dict(
        kind="consistency",
        family="contrast",
        status="ok",
        note=CONSISTENCY_NOTE,
        settings=dict(
            transforms=names,
            ci_unit=unit,
            n_boot=n_boot,
            min_iou=min_iou,
            ratio_range=list(ratio_range),
            gate_quantity=list(q),
            max_views=max_views,
        ),
        n_views=len({r["view"] for r in rows}),
        transforms=per,
        rows=rows,
    )


# ------------------------------------------------------------------------------------------- 3. empty views


def empty_behavior(
    runner,
    views,
    kinds=("zeros", "flat", "dark", "saturated"),
    max_fg=0.001,
    unit="acquisition",
    n_boot=1000,
    max_views=0,
    real_tissue="empty",
    seed=0,
) -> dict:
    """Views with nothing to find. *Synthetic*: each view turned into zeros / flat / dark / saturated
    (``transforms.empties``); foreground fraction over all voxels and objects found. *Real*: bank views of the heuristic
    ``empty`` stratum (outside tissue by an Otsu / distance rule, not an annotation); foreground fraction over their data
    voxels. View classifiers: probability mass on foreground classes (``fg``) and the predicted class."""
    model = runner.model
    rows = []
    for v in _subsample(views, max_views):
        e = T.empties(v.volume)
        for kind in kinds:
            o = runner.run(e[kind], v.voxel_um)
            rows.append(dict(_meta(v, unit), source="synthetic", empty=kind, **_empty_row(model, o, None)))
    for v in views:
        if real_tissue and v.meta.get("tissue") == real_tissue:
            rows.append(
                dict(
                    _meta(v, unit),
                    source="real",
                    empty=f"stratum:{real_tissue}",
                    **_empty_row(model, runner.predict(v), _data(v)),
                )
            )
    if not rows:
        return dict(kind="consistency", family="empty", status="not run", reason="no views")
    per = {}
    for kind in dict.fromkeys(r["empty"] for r in rows):
        sel = [r for r in rows if r["empty"] == kind]
        g = [r["group"] for r in sel]
        fg = [r["fg"] for r in sel]
        a = dict(
            n=len(sel),
            n_clusters=len(set(g)),
            worst_fg=max(fg),
            fg=ST.summary(fg, g, "median", n_boot, seed),
            share_over=ST.share([x > max_fg for x in fg], g, n_boot, seed),
        )
        if "objects" in sel[0]:
            a["max_objects"] = max(r["objects"] for r in sel)
        if "top" in sel[0]:
            tops = [r["top"] for r in sel]
            a["top_classes"] = {c: tops.count(c) for c in sorted(set(tops))}
        per[kind] = a
    syn = [r["fg"] for r in rows if r["source"] == "synthetic"]
    return dict(
        kind="consistency",
        family="empty",
        status="ok",
        note=CONSISTENCY_NOTE,
        settings=dict(
            kinds=list(kinds), max_fg=max_fg, real_tissue=real_tissue, ci_unit=unit, n_boot=n_boot, max_views=max_views
        ),
        worst_synthetic_fg=max(syn) if syn else None,
        empties=per,
        rows=rows,
    )


def _empty_row(model, o, mask):
    if o.kind == "view":
        p = o.proba if o.proba is not None else np.eye(len(model.classes))[int(o.labels)]
        return dict(fg=float(sum(p[i] for i in model.fg_index)), top=model.classes[int(o.labels)])
    lab = o.labels if mask is None else o.labels[mask]
    n = sum(objects(o.labels == model.classes.index(c)) for c in model.object_classes)
    return dict(fg=float(np.mean(np.isin(lab, model.fg_index))) if lab.size else 0.0, objects=int(n))


# ------------------------------------------------------------------------------------------- 4. reference agreement


def _dice(a, b):
    s = int(a.sum()) + int(b.sum())
    return 1.0 if s == 0 else float(2 * np.logical_and(a, b).sum() / s)


def _kappa(a, b):
    """Cohen's kappa of two binary masks."""
    a, b = a.ravel().astype(bool), b.ravel().astype(bool)
    if a.size == 0:
        return None
    po = float(np.mean(a == b))
    pa, pb = float(a.mean()), float(b.mean())
    pe = pa * pb + (1 - pa) * (1 - pb)
    return 1.0 if pe >= 1 else (po - pe) / (1 - pe)


def class_pairs(model, ref, class_map=None):
    """(model class, reference class) pairs compared one to one: same-name foreground classes, plus ``class_map``
    ({model class: reference class}) entries."""
    pairs = [(c, c) for c in model.foreground if c in ref.foreground]
    for a, b in (class_map or {}).items():
        if a in model.classes and b in ref.classes and (a, b) not in pairs:
            pairs.append((a, b))
    return pairs


def reference_agreement(
    runner, refs, views, class_map=None, unit="acquisition", n_boot=1000, iou_threshold=0.5, max_views=0, seed=0
) -> dict:
    """Agreement with reference models (``refs``: Runners) on the same views: foreground vs background (Dice, IoU,
    Cohen's kappa over data voxels), Dice per mapped class (:func:`class_pairs`), and for object classes one-to-one
    instance matching of connected components at IoU >= ``iou_threshold`` (``truth.instance_agreement``: F1,
    count ratio). Agreement between pipelines that share failure modes is not evidence that either is right."""
    from .truth import instance_agreement

    model = runner.model
    sel = _subsample(views, max_views)
    out = dict(
        kind="consistency",
        family="reference",
        status="ok",
        note=CONSISTENCY_NOTE,
        settings=dict(ci_unit=unit, n_boot=n_boot, iou_threshold=iou_threshold, class_map=class_map or {}, max_views=max_views),
        references={},
    )
    for ref in refs:
        rm = ref.model
        pairs = class_pairs(model, rm, class_map)
        objs = [(a, b) for a, b in pairs if a in model.object_classes and b in rm.object_classes]
        if not objs and model.object_classes and rm.object_classes:
            objs = [(model.object_classes[0], rm.object_classes[0])]
        rows, skipped = [], 0
        for v in sel:
            a, b = runner.predict(v), ref.predict(v)
            if a.kind != b.kind:
                skipped += 1
                continue
            row = _meta(v, unit)
            if a.kind == "view":
                ta, tb = model.classes[int(a.labels)], rm.classes[int(b.labels)]
                row.update(top=[ta, tb], same_top=(ta, tb) in pairs or ta == tb)
            else:
                m = _data(v)
                fa, fb = np.isin(a.labels[m], model.fg_index), np.isin(b.labels[m], rm.fg_index)
                row.update(
                    fg_dice=_dice(fa, fb),
                    fg_iou=iou(fa, fb),
                    fg_kappa=_kappa(fa, fb),
                    both_empty=not fa.any() and not fb.any(),
                    dice={
                        f"{x}~{y}": _dice(a.labels[m] == model.classes.index(x), b.labels[m] == rm.classes.index(y))
                        for x, y in pairs
                    },
                )
                for x, y in objs:
                    ia = ndi.label(a.labels == model.classes.index(x))[0]
                    ib = ndi.label(b.labels == rm.classes.index(y))[0]
                    r = instance_agreement(ib, ia, iou_threshold)  # model judged against the reference
                    row.setdefault("objects", {})[f"{x}~{y}"] = dict(
                        f1=r["f1"],
                        precision=r["precision"],
                        recall=r["recall"],
                        n_model=r["n_b"],
                        n_reference=r["n_a"],
                        count_ratio=(r["n_b"] / r["n_a"]) if r["n_a"] else None,
                    )
            rows.append(row)
        out["references"][rm.name] = _ref_aggregate(rm, pairs, objs, rows, skipped, unit, n_boot, seed)
    if not refs:
        out.update(status="not run", reason="no reference models given")
    return out


def _ref_aggregate(rm, pairs, objs, rows, skipped, unit, n_boot, seed):
    a = dict(model=rm.describe(), class_pairs=[list(p) for p in pairs], n=len(rows), skipped_kind_mismatch=skipped)
    if not rows:
        a["status"] = "not run"
        a["reason"] = "dense and view outputs cannot be compared" if skipped else "no views"
        return a
    g = [r["group"] for r in rows]
    a["n_clusters"] = len(set(g))
    if "same_top" in rows[0]:
        a["same_top"] = ST.share([r["same_top"] for r in rows], g, n_boot, seed)
    else:
        for k in ("fg_dice", "fg_iou", "fg_kappa"):
            a[k] = ST.summary([np.nan if r[k] is None else r[k] for r in rows], g, "median", n_boot, seed)
        a["both_empty"] = int(sum(r["both_empty"] for r in rows))
        a["dice"] = {k: ST.summary([r["dice"][k] for r in rows], g, "median", n_boot, seed) for k in rows[0]["dice"]}
        for x, y in objs:
            k = f"{x}~{y}"
            ob = [r["objects"][k] for r in rows]
            a.setdefault("objects", {})[k] = dict(
                f1=ST.summary([np.nan if o["f1"] is None else o["f1"] for o in ob], g, "median", n_boot, seed),
                log2_count_ratio=ST.summary([log2_ratio(o["n_reference"], o["n_model"]) for o in ob], g, "median", n_boot, seed),
            )
    a["rows"] = rows
    return a


def strata_agreement(runner, views, unit="acquisition", n_boot=1000, seed=0) -> dict:
    """Agreement with the snapshot bank's heuristic tissue strata (Otsu / distance / top-hat rules on a ~100 um grid,
    not annotations), for models whose classes include stratum names. View classifiers: the predicted class of the
    view; dense models: the majority label in a ~100 um box at the view center. Strict agreement compares with the
    sampled stratum; lenient accepts any stratum flagged at the center (strata overlap: vessels lie in cortex).
    Imbalance-aware metrics come from ``anyzoom.checks.metrics.classification_report``."""
    from .metrics import classification_report
    from .snapshot import TISSUES

    model = runner.model
    shared = [c for c in model.classes if c in TISSUES]
    use = [v for v in views if v.meta.get("tissue") in shared]
    if not shared or not use:
        return dict(
            kind="consistency",
            family="strata",
            status="not run",
            reason="model classes do not include bank strata" if not shared else "no views of those strata",
        )
    y, p, proba, g, lenient = [], [], [], [], []
    for v in use:
        o = runner.predict(v)
        if o.kind == "view":
            k = int(o.labels)
            proba.append(o.proba if o.proba is not None else np.eye(len(model.classes))[k])
        else:
            k = _center_label(o.labels, v.voxel_um, len(model.classes))
        y.append(model.classes.index(v.meta["tissue"]))
        p.append(k)
        g.append(v.group(unit))
        flags = str(v.meta.get("tissue_flags") or v.meta["tissue"]).split("|")
        lenient.append(model.classes[k] in flags)
    y, p = np.array(y), np.array(p)
    P = np.array(proba) if len(proba) == len(use) else None
    rep = classification_report(y, p, P, names=model.classes)

    def fn(ix):
        r = classification_report(y[ix], p[ix], None, names=model.classes)
        return dict(balanced_accuracy=r["balanced_accuracy"], macro_f1=r["macro_f1"], mcc=r["mcc"])

    return dict(
        kind="consistency",
        family="strata",
        status="ok",
        note=CONSISTENCY_NOTE,
        settings=dict(ci_unit=unit, n_boot=n_boot, classes=shared),
        n=len(use),
        report=rep,
        ci=ST.bootstrap_metric(g, fn, n_boot, seed),
        lenient_agreement=ST.share(lenient, g, n_boot, seed),
    )


def _center_label(lab, voxel_um, k, box_um=100.0):
    c = [s // 2 for s in lab.shape]
    h = [max(0, int(round(box_um / 2 / d))) for d in voxel_um]
    sl = tuple(slice(max(0, ci - hi), min(s, ci + hi + 1)) for ci, hi, s in zip(c, h, lab.shape))
    return int(np.argmax(np.bincount(lab[sl].ravel().astype(int), minlength=k)))


# ------------------------------------------------------------------------------------------------ overview


def overview(runner, views, unit="acquisition", n_boot=1000, detect_strata=("cortex", "white_matter"), seed=0) -> dict:
    """What the model outputs on the original views, per pyramid level and per stratum: median foreground fraction
    (view classifiers: probability on foreground classes), the share of views with a non-empty result, and object
    densities. ``detects_something`` lists views of the ``detect_strata`` (tissue interior, where every task has
    something to find) with an empty result; the registry's 'detects something' gate requires none."""
    model = runner.model
    rows = []
    for v in views:
        s = summarize(runner.predict(v), model, v)
        r = dict(_meta(v, unit), fg=s["fg_fraction"], fractions=s["fractions"])
        if s["kind"] == "dense":
            r["density"] = s["density"]
            r["density_unit"] = s["density_unit"]
            r["nonempty"] = s["fg_fraction"] > 0
        else:
            r["top"] = s["top"]
            r["nonempty"] = s["top"] in model.foreground
        rows.append(r)
    if not rows:
        return dict(kind="overview", status="not run", reason="no views")

    def agg(sel):
        g = [r["group"] for r in sel]
        a = dict(
            n=len(sel),
            n_clusters=len(set(g)),
            fg=ST.summary([r["fg"] for r in sel], g, "median", n_boot, seed),
            nonempty=ST.share([r["nonempty"] for r in sel], g, n_boot, seed),
        )
        for c in model.object_classes:
            a.setdefault("density", {})[c] = ST.summary(
                [np.nan if r["density"][c] is None else r["density"][c] for r in sel], g, "median", n_boot, seed
            )
        return a

    levels = sorted({r["level"] for r in rows if r["level"] is not None})
    tissues = sorted({str(r["tissue"]) for r in rows})
    tissue = [r for r in rows if r["tissue"] in detect_strata]
    missing = [r["view"] for r in tissue if not r["nonempty"]]
    return dict(
        kind="overview",
        status="ok",
        n_views=len(rows),
        timing=runner.timing(),
        by_level={str(lv): agg([r for r in rows if r["level"] == lv]) for lv in levels},
        by_tissue={t: agg([r for r in rows if str(r["tissue"]) == t]) for t in tissues},
        detects_something=dict(
            strata=list(detect_strata), views=len(tissue), empty_results=len(missing), first_empty=missing[:10]
        ),
        rows=rows,
    )
