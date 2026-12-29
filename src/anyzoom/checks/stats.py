"""Uncertainty and resampling helpers.

Voxels and views from one acquisition are not independent replicates, so every interval resamples whole clusters
(acquisitions or donors) with replacement. ``summary`` reuses ``anyzoom.checks.zoomstats.cluster_bootstrap`` (percentile CI of a
statistic over pooled values); ``bootstrap_metric`` does the same for a metric recomputed on the resampled items
(balanced accuracy, macro-F1, ...). With fewer than two clusters there is nothing to resample, and with fewer than
``MIN_CI_CLUSTERS`` (5) the interval is withheld too: a percentile bootstrap over 2-4 clusters has only 3-35 distinct
draws, so its "95 %" interval is mostly the spread of those few clusters, not a confidence interval. Both helpers then
return the estimate with ``lo`` and ``hi`` set to None and ``n_clusters`` so a reader sees why (the report prints
"no CI: 3 clusters").

The threshold applies per metric, to the clusters that inform it, not to the clusters in the split. Five donors with
truth positives in only one of them give a recall that one donor determines: every draw without that donor has an
undefined recall and is dropped, and every remaining draw repeats the same donor, so the "interval" collapses onto the
estimate. ``bootstrap_metric`` therefore counts, per metric, the contributing clusters (by default those on which the
metric is defined when computed from that cluster alone: donors with truth positives for recall, donors with
predictions for precision, donors with background voxels, empty ones included, for a false-positive rate; a caller can
supply its own count, e.g. the fewest donors holding any one class for a class-averaged metric) and the number of
finite draws, and withholds the interval of a metric with fewer than ``min_clusters`` contributing clusters, keeping its
estimate. ``grouped_folds`` makes deterministic group-wise folds for the nested cross-validation in ``accuracy``."""

from __future__ import annotations

import math

import numpy as np

from .zoomstats import cluster_bootstrap

MIN_CI_CLUSTERS = 5  # fewer clusters: estimates only (read at call time, so a caller or test can change it)


def _clean(x):
    x = float(x)
    return None if not math.isfinite(x) else x


def _min_clusters(min_clusters):
    return MIN_CI_CLUSTERS if min_clusters is None else int(min_clusters)


def summary(values, clusters, stat="median", n_boot=1000, seed=0, min_clusters=None) -> dict:
    """{est, lo, hi, n, n_clusters, stat}: the statistic over finite values with a cluster-bootstrap 95 % CI, or no
    interval (lo = hi = None) with fewer than ``min_clusters`` clusters (default ``MIN_CI_CLUSTERS``)."""
    fn = {"median": np.nanmedian, "mean": np.nanmean, "min": np.nanmin, "max": np.nanmax}[stat]
    v = np.asarray(values, float)
    c = np.asarray(clusters)
    ok = np.isfinite(v)
    if not ok.any():
        return dict(est=None, lo=None, hi=None, n=0, n_clusters=0, stat=stat)
    nc = int(np.unique(c[ok]).size)
    if nc < max(2, _min_clusters(min_clusters)):
        return dict(est=_clean(fn(v[ok])), lo=None, hi=None, n=int(ok.sum()), n_clusters=nc, stat=stat)
    r = cluster_bootstrap(v, c, stat=fn, n_boot=n_boot, seed=seed)
    return dict(est=_clean(r["est"]), lo=_clean(r["lo"]), hi=_clean(r["hi"]), n=r["n"], n_clusters=r["n_clusters"], stat=stat)


def share(flags, clusters, n_boot=1000, seed=0, min_clusters=None) -> dict:
    """Share of True among the non-missing flags, with a cluster-bootstrap CI (same rule on few clusters)."""
    f = np.array([np.nan if x is None else float(bool(x)) for x in flags], float)
    return summary(f, clusters, stat="mean", n_boot=n_boot, seed=seed, min_clusters=min_clusters)


def contributing_clusters(idx_by, fn, names, support=None) -> dict:
    """{metric: number of clusters that inform it}. Default: the clusters on which ``fn`` gives a finite value when
    computed from that cluster's items alone. ``support(idx_by) -> {metric: count}`` overrides the metrics it names."""
    alone = [fn(ix) for ix in idx_by]
    out = {k: int(sum(r.get(k) is not None and math.isfinite(float(r[k])) for r in alone)) for k in names}
    if support is not None:
        out.update({k: int(v) for k, v in support(idx_by).items() if k in out})
    return out


def bootstrap_metric(clusters, fn, n_boot=1000, seed=0, level=0.95, min_clusters=None, support=None) -> dict:
    """fn(item_indices) -> {name: value}. Returns {name: {est, lo, hi, n_clusters, n_clusters_total, n_valid_draws}}
    with est on all items and a percentile CI from resampling clusters (all items of a drawn cluster enter, as many
    times as it is drawn); the CI is taken over the finite draws only (``n_valid_draws`` of ``n_boot``). Per metric,
    ``n_clusters`` counts the clusters that inform it (:func:`contributing_clusters`; ``support`` as there): with fewer
    than ``min_clusters`` (default ``MIN_CI_CLUSTERS``) the metric keeps its estimate with lo = hi = None and says why
    in its ``ci_withheld``. With 2 to ``min_clusters - 1`` clusters in all, no draw is made and the result says why in
    ``ci_withheld``."""
    c = np.asarray(clusters)
    labels = np.unique(c)
    idx_by = [np.flatnonzero(c == g) for g in labels]
    est = fn(np.arange(len(c)))
    out = {k: dict(est=_clean(v) if v is not None else None, lo=None, hi=None) for k, v in est.items()}
    if labels.size < 2:
        return dict(metrics=out, n_clusters=int(labels.size), n_boot=0)
    mc = _min_clusters(min_clusters)
    sup = contributing_clusters(idx_by, fn, list(est), support)
    for k, m in out.items():
        m.update(n_clusters=sup[k], n_clusters_total=int(labels.size))
    if labels.size < mc:
        return dict(
            metrics=out,
            n_clusters=int(labels.size),
            n_boot=0,
            ci_withheld=f"{labels.size} clusters, fewer than {mc}: too few for a percentile bootstrap",
        )
    rng = np.random.default_rng(seed)
    draws = {k: [] for k in est}
    for _ in range(n_boot):
        pick = rng.integers(0, labels.size, labels.size)
        r = fn(np.concatenate([idx_by[j] for j in pick]))
        for k in draws:
            v = r.get(k)
            draws[k].append(np.nan if v is None else float(v))
    a = (1 - level) / 2
    for k, d in draws.items():
        d = np.asarray(d, float)
        ok = np.isfinite(d)
        out[k]["n_valid_draws"] = int(ok.sum())
        if sup[k] < mc:
            out[k]["ci_withheld"] = (
                f"{sup[k]} of {labels.size} clusters inform this metric, fewer than {mc}: the draws "
                "would repeat those clusters, so no interval"
            )
        elif ok.any():
            out[k]["lo"], out[k]["hi"] = _clean(np.quantile(d[ok], a)), _clean(np.quantile(d[ok], 1 - a))
    return dict(metrics=out, n_clusters=int(labels.size), n_boot=int(n_boot))


def grouped_folds(groups, k, seed=0) -> list[np.ndarray]:
    """Split the unique groups into min(k, n_groups) folds (seeded shuffle, round robin). Returns, per fold, the
    indices of the items whose group is in that fold."""
    g = np.asarray(groups)
    labels = np.unique(g)
    k = int(min(k, labels.size))
    if k < 2:
        return [np.arange(len(g))]
    order = np.random.default_rng(seed).permutation(labels.size)
    fold_of = {labels[j]: i % k for i, j in enumerate(order)}
    f = np.array([fold_of[x] for x in g])
    return [np.flatnonzero(f == i) for i in range(k)]
