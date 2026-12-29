"""Boundary error between a true and a predicted region mask, in micrometers (anisotropic voxels included).

- **Boundary voxels** (:func:`boundary`): voxels of the mask with a face neighbor (6 in 3-D) that is evaluated and not
  in the mask. Neighbors outside the view or outside the evaluated region do not make a boundary: the edge of a crop,
  or of the annotated part of it, is not an edge of the region.
- **Distances**: from each boundary voxel of one mask to the nearest boundary voxel of the other, between voxel
  centers, with the voxel size as sampling (``scipy.ndimage.distance_transform_edt``).
- **ASSD** (average symmetric surface distance): the mean of both sets of distances together.
- **HD95** (95th-percentile Hausdorff distance): the larger of the two directed 95th percentiles, as in MONAI and
  DeepMind's surface-distance package.
- **Boundary F-score** at tolerance ``tol_um``: precision = share of predicted boundary voxels within ``tol_um`` of the
  true boundary, recall = share of true boundary voxels within ``tol_um`` of the predicted one, F = 2PR / (P + R).

When only one side has a boundary in a view, its distances are undefined. They are set to the view's diagonal
(``cap_um``, the largest distance possible in it), so such views stay in the summaries instead of being dropped, and
they are counted (``one_sided``). When neither side has one (the class is absent from both, or fills the evaluated
region in both), the view says nothing about boundaries; it is left out and counted (``no_boundary``)."""

from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi


def boundary(mask, region=None) -> np.ndarray:
    """Boundary voxels of ``mask`` inside the evaluated ``region`` (both boolean, same shape; region None = all)."""
    m = np.asarray(mask, bool)
    r = np.ones(m.shape, bool) if region is None else np.asarray(region, bool)
    m = m & r
    out = np.zeros(m.shape, bool)
    for ax in range(m.ndim):
        if m.shape[ax] < 2:
            continue
        lo = [slice(None)] * m.ndim
        hi = [slice(None)] * m.ndim
        lo[ax], hi[ax] = slice(0, -1), slice(1, None)
        lo, hi = tuple(lo), tuple(hi)
        # a voxel is on the boundary if a neighbor along this axis is evaluated and outside the mask
        out[lo] |= m[lo] & r[hi] & ~m[hi]
        out[hi] |= m[hi] & r[lo] & ~m[lo]
    return out


def distances_to(target, sources, voxel_um) -> np.ndarray:
    """Distance (um) from each True voxel of ``sources`` to the nearest True voxel of ``target`` (non-empty)."""
    edt = ndi.distance_transform_edt(~np.asarray(target, bool), sampling=np.asarray(voxel_um, float))
    return edt[np.asarray(sources, bool)]


def diagonal_um(shape, voxel_um) -> float:
    """The largest distance between two voxel centers of a view."""
    return float(np.linalg.norm((np.asarray(shape, float) - 1) * np.asarray(voxel_um, float)))


def boundary_stats(truth, pred, voxel_um, region=None, tol_um=50.0, cap_um=None) -> dict:
    """Sufficient statistics of one view and one class for :func:`summarize`, plus its own ASSD, HD95 and boundary F
    (None when neither mask has a boundary). ``truth`` and ``pred`` are boolean masks of the class."""
    t, p = np.asarray(truth, bool), np.asarray(pred, bool)
    bt, bp = boundary(t, region), boundary(p, region)
    nt, n_p = int(bt.sum()), int(bp.sum())
    cap = diagonal_um(t.shape, voxel_um) if cap_um is None else float(cap_um)
    out = dict(n_true=nt, n_pred=n_p, tol_um=float(tol_um), cap_um=cap)
    if nt == 0 and n_p == 0:
        out.update(status="no boundary", sum_tp=0.0, sum_pt=0.0, within_t=0, within_p=0, assd=None, hd95=None, bf=None)
        return out
    if nt and n_p:
        d_tp, d_pt = distances_to(bp, bt, voxel_um), distances_to(bt, bp, voxel_um)  # true -> pred, pred -> true
        status = "ok"
    else:
        d_tp, d_pt = np.full(nt, cap), np.full(n_p, cap)
        status = "one sided"
    within_t, within_p = int((d_tp <= tol_um).sum()) if n_p else 0, int((d_pt <= tol_um).sum()) if nt else 0
    hd = max(float(np.percentile(d, 95)) for d in (d_tp, d_pt) if d.size)
    prec, rec = (within_p / n_p if n_p else None), (within_t / nt if nt else None)
    out.update(
        status=status,
        sum_tp=float(d_tp.sum()),
        sum_pt=float(d_pt.sum()),
        within_t=within_t,
        within_p=within_p,
        assd=float((d_tp.sum() + d_pt.sum()) / (nt + n_p)),
        hd95=hd,
        bf=_f(prec, rec),
    )
    return out


def _f(prec, rec):
    """F from precision and recall; an undefined side (no voxels) with the other at any value gives 0."""
    if prec is None or rec is None:
        return 0.0
    return 2 * prec * rec / (prec + rec) if prec + rec > 0 else 0.0


def summarize(rows) -> dict:
    """Over the views of a split or stratum: ASSD pooled over all boundary voxels, HD95 averaged over views, boundary
    F from pooled counts, and how many views had a boundary on both sides, on one side only, or on neither."""
    rows = list(rows)
    use = [r for r in rows if r["status"] != "no boundary"]
    out = dict(
        n_views=len(rows),
        n_used=len(use),
        one_sided=sum(r["status"] == "one sided" for r in rows),
        no_boundary=len(rows) - len(use),
        tol_um=rows[0]["tol_um"] if rows else None,
    )
    if not use:
        return dict(out, assd_um=None, hd95_um=None, bf=None, bf_precision=None, bf_recall=None)
    nt, n_p = sum(r["n_true"] for r in use), sum(r["n_pred"] for r in use)
    prec = sum(r["within_p"] for r in use) / n_p if n_p else None
    rec = sum(r["within_t"] for r in use) / nt if nt else None
    return dict(
        out,
        assd_um=float(sum(r["sum_tp"] + r["sum_pt"] for r in use) / (nt + n_p)),
        hd95_um=float(np.mean([r["hd95"] for r in use])),
        bf=_f(prec, rec),
        bf_precision=prec,
        bf_recall=rec,
        n_true_boundary_voxels=int(nt),
        n_pred_boundary_voxels=int(n_p),
    )
