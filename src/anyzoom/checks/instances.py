"""Instance detection against truth: one-to-one matching, precision / recall / F1 at a threshold, average precision
over IoU thresholds, splits and merges, and counts per unit area or volume.

Instances are integer label maps (0 = no instance), one id per object, as in truth files (``truth.py``); a
model's instances are the connected components of its predicted class (:func:`components`).

- **Matching by IoU** (masks, :func:`match_iou`): a true and a predicted instance can be paired when their IoU is at
  least the threshold; each instance is paired at most once. The matching maximizes the number of pairs, then the sum
  of their IoUs. For thresholds of 0.5 and above, greedy matching by decreasing IoU is that optimum: instances within
  one label map are disjoint, so an instance overlaps at most one other with IoU > 0.5, and at IoU exactly 0.5 only
  as a star (two halves inside one instance) whose pairs all have IoU 0.5. Greedy then gives the same pairs and
  numbers as ``truth.instance_agreement``, which the training of the U-Net and the reference-agreement family
  use (tested). Below 0.5 the optimum comes from the Hungarian algorithm (``scipy.optimize.linear_sum_assignment``),
  run per connected group of candidate pairs.
- **Matching by centroid distance** (point-like objects such as cells at coarse levels, :func:`match_points`):
  pairs closer than ``max_dist_um`` micrometers, again maximizing the number of pairs, then the closeness.
- **Scores** (:func:`detection_scores`): precision TP / (TP + FP), recall TP / (TP + FN), F1 2TP / (2TP + FP + FN),
  and the average precision of the 2018 Data Science Bowl, as Cellpose and StarDist report it: AP(t) = TP / (TP + FP
  + FN) at IoU threshold t, averaged over the thresholds (``IOU_THRESHOLDS``, 0.5 to 0.9 in steps of 0.05 as QA.md
  asks), reported as ``ap_dsb``. Predicted instances carry no confidence score here, so this is a fixed-threshold
  score, not the score-ranked AP (or mAP) of COCO or PASCAL VOC; ``map`` is kept as an alias of ``ap_dsb`` for readers
  of earlier reports.
- **Splits and merges** (:func:`splits_merges`): a predicted instance belongs to the true instance holding more than
  ``min_fraction`` (default half) of its voxels; a true instance with two or more predicted instances is **split**.
  Symmetrically, a true instance belongs to the predicted instance holding more than ``min_fraction`` of it; a
  predicted instance with two or more true instances is a **merge**. With ``min_fraction`` >= 0.5 an instance
  belongs to at most one other, so no tie needs breaking and the counts do not depend on the ids.

All of it is a number against truth: it is accuracy when the truth is human or consensus labels, and consistency when
it is another pipeline (the caller labels it)."""

from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

IOU_THRESHOLDS = tuple(float(t) for t in np.round(np.arange(0.5, 0.9001, 0.05), 2))


def components(mask, connectivity="full"):
    """(labels, n): connected components of a boolean mask. ``connectivity`` "full" (26-neighbors in 3-D, as the
    accuracy family counts positives without instance ids) or "face" (6-neighbors, ``scipy.ndimage.label``'s
    default)."""
    mask = np.asarray(mask, bool)
    if connectivity == "full":
        st = np.ones((3,) * mask.ndim, bool)
    elif connectivity == "face":
        st = ndi.generate_binary_structure(mask.ndim, 1)
    else:
        raise ValueError(f"connectivity {connectivity!r}: 'full' or 'face'")
    lab, n = ndi.label(mask, structure=st)
    return lab, int(n)


def overlaps(truth, pred) -> dict:
    """Sparse overlap table of two label maps of one shape: the ids and sizes of the true (``t_ids``, ``t_size``) and
    predicted (``p_ids``, ``p_size``) instances, and for every overlapping pair the index of each (``ti``, ``pj``, into
    the id arrays) and the number of shared voxels (``inter``)."""
    t, p = np.asarray(truth).ravel(), np.asarray(pred).ravel()
    if t.shape != p.shape:
        raise ValueError(f"shape mismatch: {np.shape(truth)} vs {np.shape(pred)}")
    t_ids, t_size = np.unique(t[t > 0], return_counts=True)
    p_ids, p_size = np.unique(p[p > 0], return_counts=True)
    both = (t > 0) & (p > 0)
    if both.any():
        ti = np.searchsorted(t_ids, t[both])
        pj = np.searchsorted(p_ids, p[both])
        key, inter = np.unique(ti.astype(np.int64) * max(len(p_ids), 1) + pj, return_counts=True)
        ti, pj = key // max(len(p_ids), 1), key % max(len(p_ids), 1)
    else:
        ti = pj = inter = np.zeros(0, np.int64)
    return dict(
        t_ids=t_ids,
        p_ids=p_ids,
        t_size=t_size.astype(np.int64),
        p_size=p_size.astype(np.int64),
        ti=ti.astype(np.int64),
        pj=pj.astype(np.int64),
        inter=inter.astype(np.int64),
    )


def pair_iou(ov) -> np.ndarray:
    """IoU of every overlapping pair of an :func:`overlaps` table."""
    i = ov["inter"].astype(float)
    return i / (ov["t_size"][ov["ti"]] + ov["p_size"][ov["pj"]] - i) if i.size else np.zeros(0)


def _greedy(ti, pj, score):
    order = np.lexsort((pj, ti, -score))  # highest score first; ties by index, so deterministic
    used_t, used_p, out = set(), set(), []
    for k in order:
        a, b = int(ti[k]), int(pj[k])
        if a not in used_t and b not in used_p:
            used_t.add(a)
            used_p.add(b)
            out.append(int(k))
    return out


def _hungarian(ti, pj, score):
    """Indices of the candidate pairs in a matching that maximizes the number of pairs, then the sum of ``score``
    (each in [0, 1]); solved per connected group of candidates."""
    from scipy.optimize import linear_sum_assignment
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    if ti.size == 0:
        return []
    ut, ti_c = np.unique(ti, return_inverse=True)
    up, pj_c = np.unique(pj, return_inverse=True)
    nt, n_p = ut.size, up.size
    g = coo_matrix((np.ones(ti.size), (ti_c, nt + pj_c)), shape=(nt + n_p, nt + n_p))
    _, comp = connected_components(g, directed=False)
    out = []
    for c in np.unique(comp[ti_c]):
        ks = np.flatnonzero(comp[ti_c] == c)
        rows, r_inv = np.unique(ti_c[ks], return_inverse=True)
        cols, c_inv = np.unique(pj_c[ks], return_inverse=True)
        if ks.size == 1:
            out.append(int(ks[0]))
            continue
        w = np.zeros((rows.size, cols.size))
        k_at = np.full((rows.size, cols.size), -1, np.int64)
        # one more pair always outweighs any gain in the summed score: the scores of a matching sum to < n + 1
        w[r_inv, c_inv] = 1.0 + score[ks] / (min(rows.size, cols.size) + 1.0)
        k_at[r_inv, c_inv] = ks
        r, cc = linear_sum_assignment(w, maximize=True)
        out += [int(k_at[a, b]) for a, b in zip(r, cc) if k_at[a, b] >= 0]
    return out


def match_iou(truth, pred, threshold=0.5, ov=None, method="auto") -> dict:
    """One-to-one matching of true and predicted instances at IoU >= ``threshold`` (see the module docstring).
    Returns tp, fp (unmatched predicted), fn (unmatched true), n_true, n_pred, the matched pairs (true id, predicted
    id, IoU) and their summed IoU. ``method``: "auto" (greedy at thresholds >= 0.5, else Hungarian), "greedy" or
    "hungarian"."""
    ov = overlaps(truth, pred) if ov is None else ov
    iou = pair_iou(ov)
    keep = iou >= threshold
    ti, pj, s = ov["ti"][keep], ov["pj"][keep], iou[keep]
    if method == "auto":
        method = "greedy" if threshold >= 0.5 else "hungarian"
    if method not in ("greedy", "hungarian"):
        raise ValueError(f"method {method!r}: auto, greedy or hungarian")
    ks = _greedy(ti, pj, s) if method == "greedy" else _hungarian(ti, pj, s)
    n_t, n_p, tp = len(ov["t_ids"]), len(ov["p_ids"]), len(ks)
    pairs = [(int(ov["t_ids"][ti[k]]), int(ov["p_ids"][pj[k]]), float(s[k])) for k in ks]
    return dict(
        threshold=float(threshold),
        n_true=n_t,
        n_pred=n_p,
        tp=tp,
        fp=n_p - tp,
        fn=n_t - tp,
        iou_sum=float(sum(x[2] for x in pairs)),
        pairs=pairs,
    )


def centroids(labels, voxel_um, ids=None):
    """(ids, centroids in um): the center of mass of each instance of a label map, in micrometers from the corner of
    voxel (0, 0, 0) (voxel i spans [i, i + 1) x voxel size, so its center is at (i + 0.5) x voxel size)."""
    lab = np.asarray(labels)
    ids = np.unique(lab[lab > 0]) if ids is None else np.asarray(ids)
    if ids.size == 0:
        return ids, np.zeros((0, lab.ndim))
    c = np.asarray(ndi.center_of_mass(np.ones(lab.shape), lab, ids), float).reshape(len(ids), lab.ndim)
    return ids, (c + 0.5) * np.asarray(voxel_um, float)


def match_points(true_um, pred_um, max_dist_um) -> dict:
    """One-to-one matching of points (n, d) and (m, d), in micrometers, at distance <= ``max_dist_um``: the most pairs,
    then the smallest summed distance. Returns tp, fp, fn, n_true, n_pred, pairs (true index, predicted index,
    distance) and the summed distance."""
    from scipy.spatial import cKDTree

    a, b = np.asarray(true_um, float), np.asarray(pred_um, float)
    ti = pj = np.zeros(0, np.int64)
    d = np.zeros(0)
    if a.size and b.size:
        sdm = cKDTree(a).sparse_distance_matrix(cKDTree(b), float(max_dist_um), output_type="ndarray")
        ti, pj, d = sdm["i"].astype(np.int64), sdm["j"].astype(np.int64), sdm["v"].astype(float)
    close = 1.0 - d / float(max_dist_um) if max_dist_um > 0 else np.ones_like(d)
    ks = _hungarian(ti, pj, close)
    pairs = [(int(ti[k]), int(pj[k]), float(d[k])) for k in ks]
    tp = len(pairs)
    return dict(
        max_dist_um=float(max_dist_um),
        n_true=len(a),
        n_pred=len(b),
        tp=tp,
        fp=len(b) - tp,
        fn=len(a) - tp,
        dist_sum=float(sum(x[2] for x in pairs)),
        pairs=pairs,
    )


def splits_merges(truth=None, pred=None, min_fraction=0.5, ov=None) -> dict:
    """Splits and merges (see the module docstring): ``splits`` true instances covered by two or more predicted
    instances (``split_pieces`` of those predicted instances), ``merges`` predicted instances covering two or more true
    instances (``merged_true`` of those true instances). ``min_fraction`` must be in [0.5, 1)."""
    if not 0.5 <= min_fraction < 1:
        raise ValueError(f"min_fraction {min_fraction}: in [0.5, 1), so that an instance belongs to at most one other")
    ov = overlaps(truth, pred) if ov is None else ov
    nt, n_p = len(ov["t_ids"]), len(ov["p_ids"])
    ti, pj, inter = ov["ti"], ov["pj"], ov["inter"].astype(float)
    # more than half of an instance lies in at most one instance of the other (disjoint) map: no ties to break
    per_true = np.bincount(ti[inter > min_fraction * ov["p_size"][pj]], minlength=nt)  # predicted owned per true
    per_pred = np.bincount(pj[inter > min_fraction * ov["t_size"][ti]], minlength=n_p)  # true owned per predicted
    return dict(
        min_fraction=float(min_fraction),
        splits=int((per_true >= 2).sum()),
        split_pieces=int(per_true[per_true >= 2].sum()),
        merges=int((per_pred >= 2).sum()),
        merged_true=int(per_pred[per_pred >= 2].sum()),
    )


def _div(a, b):
    return float(a / b) if b else None


def detection_scores(tp, fp, fn) -> dict:
    """Precision, recall, F1 and AP = TP / (TP + FP + FN) from counts (None where the denominator is 0)."""
    return dict(
        precision=_div(tp, tp + fp), recall=_div(tp, tp + fn), f1=_div(2 * tp, 2 * tp + fp + fn), ap=_div(tp, tp + fp + fn)
    )


def detect(truth, pred, voxel_um, thresholds=IOU_THRESHOLDS, centroid_max_um=None, min_fraction=0.5) -> dict:
    """Sufficient statistics of one view for :func:`summarize`: instance counts, tp / fp / fn at each IoU threshold,
    the summed IoU of the matches at the first threshold, splits and merges, and (with ``centroid_max_um``) tp / fp /
    fn of centroid matching. ``truth`` and ``pred`` are label maps of one shape restricted to the evaluated voxels."""
    ov = overlaps(truth, pred)
    out = dict(n_true=len(ov["t_ids"]), n_pred=len(ov["p_ids"]), thresholds=[float(t) for t in thresholds], tp=[], fp=[], fn=[])
    for k, t in enumerate(thresholds):
        m = match_iou(None, None, t, ov=ov)
        out["tp"].append(m["tp"])
        out["fp"].append(m["fp"])
        out["fn"].append(m["fn"])
        if k == 0:
            out["iou_sum"] = m["iou_sum"]
    out.update({k: v for k, v in splits_merges(ov=ov, min_fraction=min_fraction).items() if k != "min_fraction"})
    if centroid_max_um is not None:
        _, ct = centroids(truth, voxel_um, ov["t_ids"])
        _, cp = centroids(pred, voxel_um, ov["p_ids"])
        m = match_points(ct, cp, centroid_max_um)
        out["centroid"] = dict(tp=m["tp"], fp=m["fp"], fn=m["fn"], dist_sum=m["dist_sum"])
    return out


def summarize(rows, volume_mm=None, unit="per mm^3") -> dict:
    """Pooled detection numbers over views (counts summed, then scores): per threshold precision / recall / F1 / AP,
    ``ap_dsb`` (the Data Science Bowl score: AP(t) = TP / (TP + FP + FN) averaged over the thresholds; ``map`` is the
    same value under its earlier name), mean IoU of the matches at the first threshold, splits and merges, centroid
    matching, and counts (and, with ``volume_mm``, densities) of true and predicted instances."""
    rows = list(rows)
    if not rows:
        return dict(n_views=0)
    thr = rows[0]["thresholds"]
    tp, fp, fn = (np.sum([r[k] for r in rows], axis=0) for k in ("tp", "fp", "fn"))
    n_t, n_p = sum(r["n_true"] for r in rows), sum(r["n_pred"] for r in rows)
    per = {f"{t:.2f}": detection_scores(int(a), int(b), int(c)) for t, a, b, c in zip(thr, tp, fp, fn)}
    aps = [v["ap"] for v in per.values()]
    ap_dsb = float(np.mean(aps)) if all(a is not None for a in aps) else None
    out = dict(
        n_views=len(rows),
        n_true=int(n_t),
        n_pred=int(n_p),
        thresholds=thr,
        per_threshold=per,
        **{k: v for k, v in per[f"{thr[0]:.2f}"].items()},
        ap_dsb=ap_dsb,
        map=ap_dsb,  # map: compatibility alias of ap_dsb (earlier reports)
        mean_matched_iou=_div(sum(r["iou_sum"] for r in rows), int(tp[0])),
        count_ratio=_div(n_p, n_t),
        splits=int(sum(r["splits"] for r in rows)),
        split_pieces=int(sum(r["split_pieces"] for r in rows)),
        merges=int(sum(r["merges"] for r in rows)),
        merged_true=int(sum(r["merged_true"] for r in rows)),
    )
    out["threshold"] = thr[0]
    if volume_mm:
        out.update(density_true=n_t / volume_mm, density_pred=n_p / volume_mm, density_unit=unit)
    if all("centroid" in r for r in rows):
        c = {k: sum(r["centroid"][k] for r in rows) for k in ("tp", "fp", "fn")}
        out["centroid"] = dict(
            detection_scores(c["tp"], c["fp"], c["fn"]),
            **c,
            mean_dist_um=_div(sum(r["centroid"]["dist_sum"] for r in rows), c["tp"]),
        )
    return out
