#!/usr/bin/env python3
"""Zoom and content survey of the snapshot bank (issue #9).

  python scripts/snapshots/zoom_survey.py stats     --bank $ANYZOOM_WORK/snapshot-bank/v1 --out $OUT [--workers 8]
  python scripts/snapshots/zoom_survey.py summarize --out $OUT [--figs DIR]

`stats` computes per-view statistics (anyzoom.checks.zoomstats.view_stats) for every view in the bank and writes
per_view.csv.gz. `summarize` keeps model-facing choices on the train split only (assert_train_only), summarises per
stain group x level x tissue with acquisition-level bootstrap CIs, runs a cheap view-level probe of normalisation and
scale conditioning, reports the held-out sets separately, and writes summary.json plus small figures.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import os
import sys
from collections import defaultdict
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "src"))
from anyzoom.checks import snapshot as S  # noqa: E402
from anyzoom.checks import zoomstats as Z  # noqa: E402

MAIN = ("YO", "NN", "LEC")
KEEP = (
    "view_id",
    "split",
    "subject",
    "donor",
    "stain",
    "sample",
    "acquisition",
    "level",
    "voxel_z_um",
    "voxel_y_um",
    "voxel_x_um",
    "tissue",
    "center_index",
    "chunks_missing",
    "shard",
    "array_key",
)
TISSUE_ORDER = ("cortex", "white_matter", "edge", "sulci", "vessels", "seam", "empty")


# ------------------------------------------------------------------------------------------------------ stats


def _shard_stats(args):
    bank, shard, rows = args
    z = np.load(os.path.join(bank, shard))
    out = []
    for r in rows:
        sp = (float(r["voxel_z_um"]), float(r["voxel_y_um"]), float(r["voxel_x_um"]))
        st = Z.view_stats(z[r["array_key"]].astype(np.float32), sp)
        out.append({**{k: r[k] for k in KEEP}, **st})
    return out


def cmd_stats(a):
    rows = S.read_manifest_csv_gz(os.path.join(a.bank, "manifest.csv.gz"))
    by = defaultdict(list)
    for r in rows:
        by[r["shard"]].append(r)
    tasks = [(a.bank, s, rs) for s, rs in sorted(by.items())]
    with Pool(a.workers) as p:
        res = [x for part in p.imap(_shard_stats, tasks) for x in part]
    keys = list(KEEP) + sorted({k for r in res for k in r} - set(KEEP))
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, "per_view.csv.gz")
    with gzip.open(path, "wt") as f:
        w = csv.DictWriter(f, keys, lineterminator="\n")
        w.writeheader()
        w.writerows(res)
    print(f"wrote {len(res)} rows to {path}")


# -------------------------------------------------------------------------------------------------- summarize


def load(out):
    with gzip.open(os.path.join(out, "per_view.csv.gz"), "rt") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k, v in list(r.items()):
            if k in ("view_id", "split", "subject", "donor", "stain", "sample", "acquisition", "tissue", "shard", "array_key"):
                continue
            try:
                r[k] = float(v) if v != "" else float("nan")
            except ValueError:
                pass
        r["level"] = int(r["level"])
        r["acq"] = f"{r['subject']}|{r['stain']}|{r['sample']}|{r['acquisition']}"
        r["group"] = r["stain"] if r["stain"] in MAIN else "minor"
        r["mag"] = "15x" if r["voxel_x_um"] < 1.2 * 2 ** r["level"] else "4x"  # level-0 x voxel 0.34 vs 2.3-2.6 um
    return rows


def col(rows, k):
    return np.array([r.get(k, float("nan")) for r in rows], float)


def boot_fn(rows, fn, n_boot=1000, seed=0, cluster="acq"):
    """CI of fn(rows) resampling clusters (acquisitions by default) with replacement."""
    groups = defaultdict(list)
    for r in rows:
        groups[r[cluster]].append(r)
    keys = sorted(groups)
    est = fn(rows)
    if len(keys) < 2:
        return dict(est=est, lo=float("nan"), hi=float("nan"), n_clusters=len(keys), n=len(rows))
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(keys), len(keys))
        bs.append(fn([r for j in pick for r in groups[keys[j]]]))
    bs = np.array(bs, float)
    return dict(
        est=est, lo=float(np.nanquantile(bs, 0.025)), hi=float(np.nanquantile(bs, 0.975)), n_clusters=len(keys), n=len(rows)
    )


def r3(d):
    if isinstance(d, dict):
        return {k: r3(v) for k, v in d.items()}
    if isinstance(d, list):
        return [r3(v) for v in d]
    if isinstance(d, float):
        return None if not math.isfinite(d) else round(d, 4)
    return d


STATS = (
    "p50",
    "dyn_range",
    "rms_contrast",
    "peak_excess",
    "peak_excess_adj",
    "michelson",
    "noise",
    "snr",
    "acf_x_vox",
    "acf_x_um",
    "acf_y_um",
    "acf_z_um",
    "aniso_zx",
    "aniso_yx",
    "blob_sigma_vox",
    "blob_sigma_um",
    "spec_slope",
    "cells_per_mm2",
    "blobs2v_per_mm2",
    "blobs2v_per_1e4vox",
    "coverage",
)
FLAGS = ("acf_x_cens", "acf_y_cens", "acf_z_cens", "blob_at_lo", "blob_at_hi")  # reported as shares (means)


def table(rows, keys=("group", "mag", "level", "tissue")):
    """Median (flags: share) and acquisition-bootstrap CI of every statistic per stratum."""
    strata = defaultdict(list)
    for r in rows:
        strata[tuple(r[k] for k in keys)].append(r)
    out = []
    for k in sorted(strata, key=lambda t: tuple(str(x) for x in t)):
        rs = strata[k]
        e = dict(zip(keys, k))
        acqs = [r["acq"] for r in rs]
        for s in STATS + FLAGS:
            b = Z.cluster_bootstrap(col(rs, s), acqs, stat=np.nanmean if s in FLAGS else np.nanmedian, n_boot=500)
            e[s] = [b["est"], b["lo"], b["hi"]]
        # medians of ACF lengths over uncensored views only (with their count)
        for ax in ("x", "z"):
            unc = [r for r in rs if r[f"acf_{ax}_cens"] == 0]
            e[f"acf_{ax}_vox_uncens"] = [float(np.nanmedian(col(unc, f"acf_{ax}_vox"))) if unc else float("nan"), len(unc)]
        e["n_views"], e["n_acq"] = len(rs), len({r["acq"] for r in rs})
        e["n_donors"] = len({r["donor"] for r in rs})
        out.append(e)
    return out


def scale_slopes(rows, size_key, scale_key="voxel_x_um", tissues=None, uncensored=None):
    """log-log slope of a size statistic vs voxel size, per group, with acquisition CI. uncensored: a flag column;
    views with the flag set are dropped (so the fit is not driven by the estimator's ceiling)."""
    res = {}
    for g in sorted({r["group"] for r in rows}):
        rs = [
            r
            for r in rows
            if r["group"] == g and (tissues is None or r["tissue"] in tissues) and (uncensored is None or r[uncensored] == 0)
        ]
        fn = lambda q: Z.loglog_slope(col(q, scale_key), col(q, size_key))  # noqa: E731
        res[g] = boot_fn(rs, fn)
        res[g]["levels"] = sorted({r["level"] for r in rs})
    return res


def peak_retention(rows):
    """Per zoom stack (same centre, all levels): change of peak excess (raw and noise-adjusted) vs level 0, log units."""
    stacks = defaultdict(dict)
    for r in rows:
        stacks[(r["acq"], r["tissue"], r["center_index"])][r["level"]] = r
    out = defaultdict(list)
    for st in stacks.values():
        if 0 not in st or not np.isfinite(st[0].get("peak_excess_adj", float("nan"))):
            continue
        for lv, r in st.items():
            out[lv].append(
                dict(
                    acq=r["acq"],
                    d=r["peak_excess"] - st[0]["peak_excess"],
                    d_adj=r["peak_excess_adj"] - st[0]["peak_excess_adj"],
                    d_noise=3.09 * (r["noise"] - st[0]["noise"]),
                    ratio=r["dyn_range"] / st[0]["dyn_range"] if st[0]["dyn_range"] > 0 else float("nan"),
                )
            )
    res = {}
    for lv in sorted(out):
        q = out[lv]
        a = [x["acq"] for x in q]
        res[lv] = {k: Z.cluster_bootstrap([x[k] for x in q], a, n_boot=500) for k in ("d", "d_adj", "d_noise", "ratio")}
    return res


def variance_ci(rs, y, n_boot=500, seed=0):
    """Variance shares (acquisition, tissue, level; in that order) with a bootstrap over acquisitions; resampled copies
    of an acquisition count as distinct acquisitions."""
    y = np.asarray(y, float)
    acq = [r["acq"] for r in rs]
    est = Z.variance_shares(y, dict(acquisition=acq, tissue=[r["tissue"] for r in rs], level=[r["level"] for r in rs]))
    idx = defaultdict(list)
    for i, a in enumerate(acq):
        idx[a].append(i)
    keys = sorted(idx)
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(keys), len(keys))
        ii = [i for j in pick for i in idx[keys[j]]]
        lab = [f"{keys[j]}#{c}" for c, j in enumerate(pick) for _ in idx[keys[j]]]
        s = Z.variance_shares(
            y[ii], dict(acquisition=lab, tissue=[rs[i]["tissue"] for i in ii], level=[rs[i]["level"] for i in ii])
        )
        bs.append([s["acquisition"], s["tissue"], s["level"]])
    bs = np.array(bs)
    lo, hi = np.nanquantile(bs, 0.025, 0), np.nanquantile(bs, 0.975, 0)
    return {k: [est[k], float(lo[i]), float(hi[i])] for i, k in enumerate(("acquisition", "tissue", "level"))} | {
        "residual": est["residual"],
        "n_views": len(rs),
        "n_acq": len(keys),
    }


def norm_variance(rows):
    """Share of the variance of several view statistics explained by acquisition, tissue and level (main stains, views
    with coverage > 0.5). Noise and ACF length are on a log scale."""
    rs = [r for r in rows if r["coverage"] > 0.5 and r["group"] in MAIN]
    out = {}
    for s, f in (("p50", None), ("dyn_range", None), ("noise", np.log), ("acf_x_vox", np.log)):
        q = [r for r in rs if np.isfinite(r.get(s, float("nan"))) and r[s] > 0]
        y = col(q, s)
        out[s] = variance_ci(q, f(y) if f else y)
    q = [r for r in rows if r["coverage"] > 0.5]
    out["p50_all_stains"] = variance_ci(q, col(q, "p50"))
    return out


def heldout_vs_train(train, held, keys=("p50", "noise", "snr", "dyn_range")):
    """For each held-out stain x level x tissue view, where it falls relative to the train acquisitions: the range of
    per-acquisition medians in the same stratum. Returns per set, stain and statistic the share of strata outside that
    range and the median difference from the median of acquisition medians."""
    acq_med = defaultdict(lambda: defaultdict(list))
    for r in train:
        acq_med[(r["stain"], r["level"], r["tissue"])][r["acq"]].append(r)
    out = {}
    for sname, rs in held.items():
        for st in sorted({r["stain"] for r in rs}):
            e = {}
            for k in keys:
                outside, diffs, n = 0, [], 0
                for r in (x for x in rs if x["stain"] == st):
                    meds = [np.nanmedian(col(v, k)) for v in acq_med[(st, r["level"], r["tissue"])].values()]
                    meds = [m for m in meds if np.isfinite(m)]
                    if len(meds) < 2 or not np.isfinite(r[k]):
                        continue
                    n += 1
                    outside += int(r[k] < min(meds) or r[k] > max(meds))
                    diffs.append(r[k] - float(np.median(meds)))
                e[k] = dict(
                    share_outside=outside / n if n else float("nan"),
                    n=n,
                    median_diff=float(np.median(diffs)) if diffs else float("nan"),
                    n_train_acq=len({a for v in acq_med.values() for a in v if a.split("|")[1] == st}),
                )
            out[f"{sname}|{st}"] = e
    return out


# ------------------------------------------------------------------------------------------------------ probe

QK = ("p1", "p5", "p25", "p50", "p75", "p95", "p99")
KINDS = ("raw", "rawtex", "acqonly", "acq", "view")


def features(rows, kind, vox, acq_ref=None):
    """View-level features for the probe.
    raw: absolute log-intensity quantiles + coverage. rawtex: raw + texture. acqonly: quantiles minus the acquisition's
    median view p50 (per-slab normalisation) + coverage. acq: acqonly + texture. view: per-view standardised quantile
    shape + texture. Texture = scale-free LoG energy profile, log ACF lengths in voxels, spectral slope, log SNR.
    vox adds log2 of the x voxel size."""
    X = []
    for r in rows:
        q = np.array([r[k] for k in QK], float)
        if kind in ("raw", "rawtex"):
            f = list(q)
        elif kind in ("acq", "acqonly"):
            f = list(q - acq_ref[r["acq"]])
        else:
            f = list((q - q[3]) / max(q[5] - q[1], 1e-3))
        f.append(r["coverage"])
        if kind in ("rawtex", "acq", "view"):
            le = np.array([r[f"loge_{s:.2f}"] for s in Z.LOG_SIGMAS_VOX], float)
            le = np.log(np.maximum(le, 1e-12))
            f += list(le - le.mean()) + [
                math.log(max(r[k], 1e-3)) if np.isfinite(r[k]) else 0.0 for k in ("acf_x_vox", "acf_y_vox", "acf_z_vox")
            ]
            f += [r["spec_slope"], math.log(max(r["snr"], 1e-3)) if np.isfinite(r["snr"]) else 0.0]
        if vox:
            f.append(math.log2(float(r["voxel_x_um"])))
        X.append(f)
    return np.nan_to_num(np.array(X, float), nan=0.0, posinf=0.0, neginf=0.0)


def softmax_fit(X, y, k, l2=1.0):
    from scipy.optimize import minimize

    n, d = X.shape
    Y = np.eye(k)[y]

    def f(w):
        W = w.reshape(d + 1, k)
        z = X @ W[:-1] + W[-1]
        z -= z.max(1, keepdims=True)
        lp = z - np.log(np.exp(z).sum(1, keepdims=True))
        loss = -(Y * lp).sum() / n + 0.5 * l2 * (W[:-1] ** 2).sum() / n
        g = np.exp(lp) - Y
        gW = np.vstack([X.T @ g / n + l2 * W[:-1] / n, g.mean(0)])
        return loss, gW.ravel()

    w = minimize(f, np.zeros((d + 1) * k), jac=True, method="L-BFGS-B", options=dict(maxiter=500)).x
    return w.reshape(d + 1, k)


def class_metrics(y, p, k):
    """Balanced accuracy, macro-F1, multiclass MCC, per-class recall and precision, and class prevalence."""
    y, p = np.asarray(y), np.asarray(p)
    rec = [float(np.mean(p[y == c] == c)) if np.any(y == c) else float("nan") for c in range(k)]
    prec = [float(np.mean(y[p == c] == c)) if np.any(p == c) else 0.0 for c in range(k)]
    f1 = [2 * a * b / (a + b) if a + b > 0 else 0.0 for a, b in zip(rec, prec)]
    C = np.zeros((k, k))
    np.add.at(C, (y, p), 1)
    t, pp, c, s = C.sum(1), C.sum(0), np.trace(C), C.sum()
    den = math.sqrt(max((s * s - pp @ pp) * (s * s - t @ t), 0.0))
    return dict(
        ba=float(np.nanmean(rec)),
        macro_f1=float(np.mean(f1)),
        mcc=float((c * s - t @ pp) / den) if den else 0.0,
        recall=rec,
        precision=prec,
        prevalence=(t / s).tolist() if s else [],
    )


def bal_acc(y, p, k):
    return class_metrics(y, p, k)["ba"]


def paired_boot(pa, pb, k, n_boot=1000, seed=0):
    """BA(a) - BA(b) on the same views, with a CI from resampling acquisitions (the same draw for both)."""
    ga, gb = defaultdict(list), defaultdict(list)
    for x in pa:
        ga[x["acq"]].append(x)
    for x in pb:
        gb[x["acq"]].append(x)
    keys = sorted(ga)

    def ba(q):
        return bal_acc(np.array([x["y"] for x in q]), np.array([x["p"] for x in q]), k)

    rng = np.random.default_rng(seed)
    d = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(keys), len(keys))
        d.append(ba([x for j in pick for x in ga[keys[j]]]) - ba([x for j in pick for x in gb[keys[j]]]))
    return dict(est=ba(pa) - ba(pb), lo=float(np.quantile(d, 0.025)), hi=float(np.quantile(d, 0.975)))


def probe(train_rows, eval_sets, seed=0):
    """Leave-one-acquisition-out, cross-level transfer of a softmax probe for the (heuristic) tissue type.
    acq_ref (each acquisition's median view p50) is computed from that acquisition's own unlabelled views, including
    held-out acquisitions: transductive per-slab normalisation, as a deployed model would do on a new slab."""
    S.assert_train_only(train_rows)
    classes = list(TISSUE_ORDER)
    k = len(classes)
    acq_ref = defaultdict(list)
    for rs in [train_rows] + list(eval_sets.values()):
        for r in rs:
            if r["coverage"] > 0.5:
                acq_ref[r["acq"]].append(r["p50"])
    acq_ref = {a: float(np.median(v)) for a, v in acq_ref.items()}
    regimes = {
        "fine->coarse": ((0, 1, 2), (4, 5, 6)),
        "coarse->fine": ((4, 5, 6), (0, 1, 2)),
        "all->all": (tuple(range(7)), tuple(range(7))),
    }
    variants = [(kind, vox) for kind in KINDS for vox in (False, True)]
    acqs = sorted({r["acq"] for r in train_rows})
    res, preds_all, metrics = {}, {}, {}
    for reg, (la, lb) in regimes.items():
        for kind, vox in variants:
            name = f"{kind}{'+vox' if vox else ''}"
            preds = []
            for a in acqs:
                tr = [r for r in train_rows if r["acq"] != a and r["level"] in la]
                te = [r for r in train_rows if r["acq"] == a and r["level"] in lb]
                if not te:
                    continue
                Xtr, Xte = features(tr, kind, vox, acq_ref), features(te, kind, vox, acq_ref)
                mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
                W = softmax_fit((Xtr - mu) / sd, np.array([classes.index(r["tissue"]) for r in tr]), k)
                p = np.argmax(((Xte - mu) / sd) @ W[:-1] + W[-1], 1)
                preds += [dict(acq=r["acq"], view=r["view_id"], y=classes.index(r["tissue"]), p=int(pi)) for r, pi in zip(te, p)]
            preds.sort(key=lambda x: x["view"])
            preds_all[(reg, name)] = preds
            fn = lambda q: bal_acc(np.array([x["y"] for x in q]), np.array([x["p"] for x in q]), k)  # noqa: E731
            res[f"{reg}|{name}"] = boot_fn(preds, fn, n_boot=500, seed=seed)
            metrics[f"{reg}|{name}"] = class_metrics([x["y"] for x in preds], [x["p"] for x in preds], k)
    comps = [
        ("rawtex", "raw"),
        ("acqonly", "raw"),
        ("acq", "rawtex"),
        ("acq", "acqonly"),
        ("acq", "view"),
        ("view", "rawtex"),
    ] + [(f"{kd}+vox", kd) for kd in KINDS]
    paired = {
        f"{reg}|{a} - {b}": paired_boot(preds_all[(reg, a)], preds_all[(reg, b)], k, seed=seed)
        for reg in regimes
        for a, b in comps
    }
    held = {}
    for kind, vox in variants:
        name = f"{kind}{'+vox' if vox else ''}"
        Xtr = features(train_rows, kind, vox, acq_ref)
        mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
        W = softmax_fit((Xtr - mu) / sd, np.array([classes.index(r["tissue"]) for r in train_rows]), k)
        for sname, rs in eval_sets.items():
            p = np.argmax(((features(rs, kind, vox, acq_ref) - mu) / sd) @ W[:-1] + W[-1], 1)
            y = np.array([classes.index(r["tissue"]) for r in rs])
            held[f"{sname}|{name}"] = dict(class_metrics(y, p, k), n=len(rs), n_acq=len({r["acq"] for r in rs}))
    return dict(cv=res, metrics=metrics, paired=paired, heldout=held, chance=1.0 / k, classes=classes)


# ----------------------------------------------------------------------------------------------------- figures


def figures(train, figdir):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(figdir, exist_ok=True)
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
    colors = {"YO": "#2a6fdb", "NN": "#d9822b", "LEC": "#3a9e5c", "minor": "#8a8a8a"}

    def med_by(rows, key, xs="voxel_x_um", stat=np.nanmedian):
        lv = defaultdict(list)
        for r in rows:
            lv[r["level"]].append(r)
        x, y, lo, hi = [], [], [], []
        for lvl in sorted(lv):
            b = Z.cluster_bootstrap(col(lv[lvl], key), [r["acq"] for r in lv[lvl]], stat=stat, n_boot=300)
            x.append(np.median(col(lv[lvl], xs)))
            y.append(b["est"])
            lo.append(b["lo"])
            hi.append(b["hi"])
        return [np.array(t, float) for t in (x, y, lo, hi)]

    def band(a, x, y, lo, hi, c):
        a.fill_between(x, np.where(np.isfinite(lo), lo, y), np.where(np.isfinite(hi), hi, y), color=c, alpha=0.15, lw=0)

    tissue_rows = [r for r in train if r["tissue"] in ("cortex", "white_matter")]
    # Fig 1: ACF length in voxels (with the estimator ceiling), share censored, blob argmax at the scale limits
    fig, ax = plt.subplots(1, 3, figsize=(9.5, 2.8))
    for g in ("YO", "NN", "LEC"):
        for mag, ls in (("4x", "-"), ("15x", "--")):
            rs = [r for r in tissue_rows if r["group"] == g and r["mag"] == mag]
            if not rs:
                continue
            x, y, lo, hi = med_by(rs, "acf_x_vox")
            ax[0].plot(x, y, ls, marker="o", ms=3, color=colors[g], label=f"{g} {mag}")
            band(ax[0], x, y, lo, hi, colors[g])
            x, y, lo, hi = med_by(rs, "acf_x_cens", stat=np.nanmean)
            ax[1].plot(x, y, ls, marker="o", ms=3, color=colors[g])
            x, y, _, _ = med_by(rs, "blob_at_hi", stat=np.nanmean)
            ax[2].plot(x, y, ls, marker="^", ms=3, color=colors[g])
            x, y, _, _ = med_by(rs, "blob_at_lo", stat=np.nanmean)
            ax[2].plot(x, y, ls, marker="v", ms=3, color=colors[g], alpha=0.5)
    ceil = Z.acf_ceiling((16, 128, 128), 2)
    ax[0].axhline(ceil, ls=":", color="k", lw=0.8, label=f"ceiling {ceil:g} vox")
    ax[0].set_yscale("log")
    ax[0].set_title("ACF length along x (voxels)")
    ax[1].set_title("share of views past the ACF ceiling")
    ax[2].set_title("LoG argmax at 16 vox (^) / 1 vox (v)")
    for a in ax:
        a.set_xscale("log")
        a.set_xlabel("voxel size x (um)")
    ax[1].set_ylim(-0.02, 1.02)
    ax[2].set_ylim(-0.02, 1.02)
    ax[0].legend(frameon=False, fontsize=6)
    fig.tight_layout()
    fig.savefig(os.path.join(figdir, "fig1_scale.png"), dpi=90)
    plt.close(fig)

    # Fig 2: intensity and noise vs level, per tissue (main stains, 4x)
    fig, ax = plt.subplots(1, 4, figsize=(10, 2.6))
    tcol = dict(zip(TISSUE_ORDER, ("#c0392b", "#2c3e50", "#e67e22", "#8e44ad", "#16a085", "#7f8c8d", "#bdc3c7")))
    main4 = [r for r in train if r["group"] in MAIN and r["mag"] == "4x"]
    for t in TISSUE_ORDER:
        rs = [r for r in main4 if r["tissue"] == t]
        for i, key in enumerate(("p50", "dyn_range", "noise", "snr")):
            x, y, lo, hi = med_by(rs, key)
            ax[i].plot(x, y, marker="o", ms=2.5, color=tcol[t], label=t, lw=1)
    for a, t in zip(ax, ("median log(I+1)", "p99 - p1 (log units)", "noise sigma (log units)", "SNR")):
        a.set_xscale("log")
        a.set_xlabel("voxel size x (um)")
        a.set_title(t)
    ax[3].set_yscale("log")
    ax[0].legend(frameon=False, fontsize=6, ncol=2)
    fig.tight_layout()
    fig.savefig(os.path.join(figdir, "fig2_intensity_noise.png"), dpi=90)
    plt.close(fig)

    # Fig 3: per-acquisition median intensity of cortex/WM views vs level (the normalisation problem)
    fig, ax = plt.subplots(1, 2, figsize=(6.5, 2.6))
    for a in sorted({r["acq"] for r in train}):
        rs = [r for r in train if r["acq"] == a]
        g = rs[0]["group"]
        for i, t in enumerate(("cortex", "white_matter")):
            lv = sorted({r["level"] for r in rs if r["tissue"] == t})
            med = [np.median([r["p50"] for r in rs if r["tissue"] == t and r["level"] == lvl]) for lvl in lv]
            ax[i].plot(lv, med, color=colors[g], lw=0.8, alpha=0.9 if g in MAIN else 0.4)
    for a, t in zip(ax, ("cortex views", "white-matter views")):
        a.set_xlabel("pyramid level")
        a.set_ylabel("median log(I+1)")
        a.set_title(t + " (median per acquisition)")
    fig.tight_layout()
    fig.savefig(os.path.join(figdir, "fig3_acq_intensity.png"), dpi=90)
    plt.close(fig)


def probe_figure(pr, figdir):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    regs = ("fine->coarse", "coarse->fine", "all->all")
    names = [f"{kd}{v}" for kd in KINDS for v in ("", "+vox")]
    fig, ax = plt.subplots(figsize=(7.5, 2.6))
    w = 0.08
    for j, n in enumerate(names):
        e = [pr["cv"][f"{r}|{n}"] for r in regs]
        y = np.array([x["est"] for x in e])
        err = np.array([[x["est"] - x["lo"] for x in e], [x["hi"] - x["est"] for x in e]])
        ax.bar(np.arange(3) + (j - 4.5) * w, y, w, yerr=err, capsize=1, label=n, color=plt.cm.tab20(j), error_kw=dict(lw=0.5))
    ax.axhline(pr["chance"], ls=":", color="k", lw=0.8)
    ax.set_xticks(range(3))
    ax.set_xticklabels(regs)
    ax.set_ylabel("balanced accuracy (7 heuristic types)")
    ax.set_ylim(0, 0.7)
    ax.legend(frameon=False, fontsize=6, ncol=5)
    fig.tight_layout()
    fig.savefig(os.path.join(figdir, "fig4_probe.png"), dpi=90)
    plt.close(fig)


def cmd_summarize(a):
    rows = load(a.out)
    split = S.load_split(a.splits) if a.splits else S.load_split()
    for r in rows:
        assert S.split_of(r, split) == r["split"], r["view_id"]
    train = [r for r in rows if r["split"] == "train"]
    S.assert_train_only(train)
    held = {s: [r for r in rows if r["split"] == s] for s in ("heldout_subject", "heldout_slab")}
    out = dict(n_views=len(rows), n_train=len(train), n_held={k: len(v) for k, v in held.items()})
    out["acf_validation"] = {
        f"{sh}|axis{ax}": dict(zip(("rows", "ceiling"), Z.acf_validation(sh, ax)))
        for sh, ax in (((16, 128, 128), 2), ((16, 128, 128), 1), ((16, 128, 128), 0))
    }
    out["table_train"] = table(train)
    out["table_heldout"] = {k: table(v, ("stain", "level", "tissue")) for k, v in held.items()}
    tis = ("cortex", "white_matter")
    out["slopes_train"] = {k: scale_slopes(train, k, tissues=tis) for k in ("acf_x_um", "blob_sigma_um")}
    out["slopes_train_uncensored"] = {
        "acf_x_um": scale_slopes(train, "acf_x_um", tissues=tis, uncensored="acf_x_cens"),
        "acf_x_um_4x_L0-2": scale_slopes(
            [r for r in train if r["mag"] == "4x" and r["level"] <= 2], "acf_x_um", tissues=tis, uncensored="acf_x_cens"
        ),
        "acf_x_um_15x": scale_slopes([r for r in train if r["mag"] == "15x"], "acf_x_um", tissues=tis, uncensored="acf_x_cens"),
    }
    yo = [r for r in train if r["stain"] == "YO" and r["tissue"] in tis]
    out["yo_matched"] = {}
    for l15, l4 in ((3, 0), (4, 1), (5, 2), (6, 3)):
        e = {}
        for tag, rs in (
            ("15x", [r for r in yo if r["mag"] == "15x" and r["level"] == l15]),
            ("4x", [r for r in yo if r["mag"] == "4x" and r["level"] == l4]),
        ):
            e[tag] = {
                k: Z.cluster_bootstrap(
                    col(rs, k), [r["acq"] for r in rs], n_boot=300, stat=np.nanmean if k in FLAGS else np.nanmedian
                )
                for k in (
                    "voxel_x_um",
                    "acf_x_vox",
                    "acf_x_cens",
                    "blob_sigma_vox",
                    "blob_at_lo",
                    "blob_at_hi",
                    "p50",
                    "noise",
                    "snr",
                    "spec_slope",
                )
            }
            e[tag]["level"] = l15 if tag == "15x" else l4
            e[tag]["n_views"] = len(rs)
        out["yo_matched"][f"15x L{l15} vs 4x L{l4}"] = e
    out["peak_retention_train"] = peak_retention([r for r in train if r["group"] in MAIN and r["mag"] == "4x"])
    out["variance_train"] = norm_variance(train)
    out["heldout_vs_train"] = heldout_vs_train(train, held)
    out["probe"] = probe(train, held)
    with open(os.path.join(a.out, "summary.json"), "w") as f:
        json.dump(r3(out), f, indent=1)
    if a.figs:
        figures(train, a.figs)
        probe_figure(out["probe"], a.figs)
    print(json.dumps(r3({k: out[k] for k in ("acf_validation", "slopes_train_uncensored")}), indent=1)[:4000])


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("stats")
    s.add_argument("--bank", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    s = sub.add_parser("summarize")
    s.add_argument("--out", required=True)
    s.add_argument("--figs", default=None)
    s.add_argument("--splits", default=None)
    a = p.parse_args(argv)
    {"stats": cmd_stats, "summarize": cmd_summarize}[a.cmd](a)


if __name__ == "__main__":
    main()
