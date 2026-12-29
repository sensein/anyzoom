"""Evaluation harness (issue #16): instance detection, boundary error and ROC-AUC against truth.

Hand-made cases with known answers (a perfect match, a split, a merge, a shift by k voxels, anisotropic voxels, empty
prediction or truth), agreement with brute force on small random cases, ROC-AUC against the Mann-Whitney rank
statistic, invariance to relabeling instance ids, and the accuracy family, report and CLI carrying the new sections.
CPU only, synthetic data, no network."""

import itertools
import json
import warnings

import numpy as np
import pytest
from scipy.stats import mannwhitneyu, rankdata

from anyzoom.checks import accuracy as A
from anyzoom.checks import boundary as BD
from anyzoom.checks import instances as IN
from anyzoom.checks import models as M
from anyzoom.checks import report as R
from anyzoom.checks import roc as RC
from anyzoom.checks import stats as ST
from anyzoom.checks import truth as L
from anyzoom.checks import views as V
from anyzoom.checks.metrics import average_precision


def boxes(shape, *specs):
    """A label map with one instance per (id, slices) spec."""
    lab = np.zeros(shape, np.int64)
    for iid, sl in specs:
        lab[sl] = iid
    return lab


def random_instances(rng, shape=(6, 7), n=5, max_size=4):
    """A label map of up to n random, possibly touching or overlapping-then-overwritten boxes (ids 1..n)."""
    lab = np.zeros(shape, np.int64)
    for i in range(1, n + 1):
        lo = [int(rng.integers(0, s)) for s in shape]
        hi = [min(s, a + int(rng.integers(1, max_size + 1))) for a, s in zip(lo, shape)]
        lab[tuple(slice(a, b) for a, b in zip(lo, hi))] = i
    return lab


# ------------------------------------------------------------------------------------------------ instance matching


def test_perfect_match_has_full_scores_at_every_threshold():
    t = boxes((4, 20, 20), (1, np.s_[:, 1:5, 1:5]), (2, np.s_[1:3, 10:14, 2:9]), (3, np.s_[:, 15:19, 12:18]))
    p = np.where(t > 0, 10 + 7 * t, 0)  # same instances, other ids
    d = IN.detect(t, p, (2.0, 1.0, 1.0), centroid_max_um=1.0)
    assert d["tp"] == [3] * len(IN.IOU_THRESHOLDS) and set(d["fp"]) == {0} and set(d["fn"]) == {0}
    assert d["splits"] == d["merges"] == 0 and d["centroid"] == dict(tp=3, fp=0, fn=0, dist_sum=0.0)
    s = IN.summarize([d])
    assert s["f1"] == s["precision"] == s["recall"] == s["map"] == s["mean_matched_iou"] == 1.0
    assert s["thresholds"] == [0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9]


def test_a_split_true_instance_is_counted_and_matched_once():
    t = boxes((1, 4, 8), (1, np.s_[:, :, :]))
    p = boxes((1, 4, 8), (1, np.s_[:, :, :6]), (2, np.s_[:, :, 6:]))  # 3/4 and 1/4 of it
    m = IN.match_iou(t, p, 0.5)
    assert (m["tp"], m["fp"], m["fn"]) == (1, 1, 0) and m["pairs"] == [(1, 1, 0.75)]
    assert IN.match_iou(t, p, 0.8)["tp"] == 0
    assert IN.splits_merges(t, p) == dict(min_fraction=0.5, splits=1, split_pieces=2, merges=0, merged_true=0)
    s = IN.summarize([IN.detect(t, p, (1, 1, 1))])
    assert s["precision"] == 0.5 and s["recall"] == 1.0 and s["ap"] == pytest.approx(0.5)
    assert s["per_threshold"]["0.80"] == dict(precision=0.0, recall=0.0, f1=0.0, ap=0.0)
    assert s["map"] == pytest.approx((0.5 * 6 + 0.0 * 3) / 9)  # matched at 0.50-0.75, not at 0.80-0.90


def test_a_merge_is_counted_and_matched_once():
    t = boxes((1, 4, 8), (1, np.s_[:, :, :6]), (2, np.s_[:, :, 6:]))
    p = boxes((1, 4, 8), (5, np.s_[:, :, :]))
    m = IN.match_iou(t, p, 0.5)
    assert (m["tp"], m["fp"], m["fn"]) == (1, 0, 1)
    assert IN.splits_merges(t, p) == dict(min_fraction=0.5, splits=0, split_pieces=0, merges=1, merged_true=2)
    # a predicted instance that holds more than half of only one true instance is not a merge
    t3 = boxes((1, 4, 9), (1, np.s_[:, :, :6]), (2, np.s_[:, :, 6:]))
    assert IN.splits_merges(t3, boxes((1, 4, 9), (5, np.s_[:, :, :7])))["merges"] == 0  # 1 of 3 columns of t2
    assert IN.splits_merges(t3, boxes((1, 4, 9), (5, np.s_[:, :, :8])))["merges"] == 1  # 2 of 3 columns


def test_empty_prediction_or_truth():
    t = boxes((2, 6, 6), (1, np.s_[:, :2, :2]), (2, np.s_[:, 4:, 4:]))
    e = np.zeros_like(t)
    s = IN.summarize([IN.detect(t, e, (1, 1, 1), centroid_max_um=2.0)])
    assert (s["n_true"], s["n_pred"], s["precision"], s["recall"], s["f1"], s["map"]) == (2, 0, None, 0.0, 0.0, 0.0)
    assert s["centroid"]["fn"] == 2 and s["count_ratio"] == 0.0
    s = IN.summarize([IN.detect(e, t, (1, 1, 1))])
    assert (s["precision"], s["recall"], s["f1"], s["count_ratio"]) == (0.0, None, 0.0, None)
    s = IN.summarize([IN.detect(e, e, (1, 1, 1))])
    assert s["f1"] is None and s["map"] is None and s["splits"] == 0


def test_greedy_is_optimal_at_iou_half_and_above_and_matches_labels_instance_agreement():
    """The reference family uses labels.instance_agreement: the new
    matcher gives the same numbers there, so one implementation can serve both without changing them."""
    rng = np.random.default_rng(1)
    for _ in range(300):
        t, p = random_instances(rng), random_instances(rng)
        for thr in (0.5, 0.6, 0.75, 0.9):
            g, h = IN.match_iou(t, p, thr, method="greedy"), IN.match_iou(t, p, thr, method="hungarian")
            assert g["tp"] == h["tp"] and g["iou_sum"] == pytest.approx(h["iou_sum"])
            ref = L.instance_agreement(t, p, thr)
            assert (g["tp"], g["fp"], g["fn"]) == (ref["matched"], ref["unmatched_b"], ref["unmatched_a"])
            if g["tp"]:
                assert g["iou_sum"] / g["tp"] == pytest.approx(ref["mean_iou"])


def brute_force_matching(cand, n_t, n_p):
    """(most pairs, largest summed score) over every one-to-one matching of candidate pairs {(i, j): score}."""
    best = (0, 0.0)
    rows = list(range(n_t))
    for perm in itertools.permutations(list(range(n_p)) + [None] * n_t, n_t):
        pairs = [(i, j) for i, j in zip(rows, perm) if j is not None and (i, j) in cand]
        key = (len(pairs), sum(cand[q] for q in pairs))
        if key[0] > best[0] or (key[0] == best[0] and key[1] > best[1] + 1e-12):
            best = key
    return best


def test_hungarian_matching_equals_brute_force_below_iou_half():
    rng = np.random.default_rng(2)
    checked = 0
    for _ in range(200):
        t, p = random_instances(rng, n=4, max_size=5), random_instances(rng, n=4, max_size=5)
        ov = IN.overlaps(t, p)
        if len(ov["t_ids"]) > 4 or len(ov["p_ids"]) > 4:
            continue
        iou = IN.pair_iou(ov)
        for thr in (0.1, 0.2, 0.34):
            cand = {(int(i), int(j)): float(s) for i, j, s in zip(ov["ti"], ov["pj"], iou) if s >= thr}
            n, total = brute_force_matching(cand, len(ov["t_ids"]), len(ov["p_ids"]))
            m = IN.match_iou(t, p, thr)
            assert m["tp"] == n and m["iou_sum"] == pytest.approx(total)
            checked += 1
    assert checked > 300


def test_greedy_is_not_optimal_below_half_which_is_why_hungarian_is_used():
    # t1 overlaps p1 strongly and p2 weakly; t2 overlaps only p1: greedy takes (t1, p1) and leaves t2 unmatched
    t = boxes((1, 1, 10), (1, np.s_[:, :, 0:6]), (2, np.s_[:, :, 6:10]))
    p = boxes((1, 1, 10), (1, np.s_[:, :, 2:9]), (2, np.s_[:, :, 0:2]))
    assert IN.match_iou(t, p, 0.3, method="greedy")["tp"] == 1
    assert IN.match_iou(t, p, 0.3)["tp"] == 2


def brute_force_splits_merges(t, p, f=0.5):
    """Splits and merges by their definition, with every true / predicted pair compared explicitly."""
    ti, pi = [i for i in np.unique(t) if i], [j for j in np.unique(p) if j]
    inter = {(i, j): int(((t == i) & (p == j)).sum()) for i in ti for j in pi}
    own_t = {i: sum(inter[i, j] > f * (p == j).sum() for j in pi) for i in ti}  # predicted instances inside i
    own_p = {j: sum(inter[i, j] > f * (t == i).sum() for i in ti) for j in pi}  # true instances inside j
    return dict(
        splits=sum(v >= 2 for v in own_t.values()),
        split_pieces=sum(v for v in own_t.values() if v >= 2),
        merges=sum(v >= 2 for v in own_p.values()),
        merged_true=sum(v for v in own_p.values() if v >= 2),
    )


def test_splits_and_merges_equal_brute_force():
    rng = np.random.default_rng(3)
    for _ in range(200):
        t, p = random_instances(rng, (8, 9), 6), random_instances(rng, (8, 9), 6)
        for f in (0.5, 0.7):
            got = IN.splits_merges(t, p, f)
            got.pop("min_fraction")
            assert got == brute_force_splits_merges(t, p, f)
    with pytest.raises(ValueError):
        IN.splits_merges(t, p, 0.3)  # below half an instance could belong to two others


def test_detection_is_invariant_to_relabeling_instance_ids():
    rng = np.random.default_rng(4)
    for _ in range(100):
        t, p = random_instances(rng, (3, 8, 9), 7), random_instances(rng, (3, 8, 9), 7)

        def relabel(lab):
            ids = np.unique(lab[lab > 0])
            new = rng.permutation(1000)[: ids.size] + 1
            out = np.zeros_like(lab)
            for a, b in zip(ids, new):
                out[lab == a] = b
            return out

        a = IN.detect(t, p, (3.0, 1.0, 1.0), thresholds=(0.2, 0.5, 0.7), centroid_max_um=2.5)
        b = IN.detect(relabel(t), relabel(p), (3.0, 1.0, 1.0), thresholds=(0.2, 0.5, 0.7), centroid_max_um=2.5)
        assert {k: v for k, v in a.items() if k not in ("iou_sum", "centroid")} == {
            k: v for k, v in b.items() if k not in ("iou_sum", "centroid")
        }
        assert a["iou_sum"] == pytest.approx(b["iou_sum"])
        assert {k: a["centroid"][k] for k in ("tp", "fp", "fn")} == {k: b["centroid"][k] for k in ("tp", "fp", "fn")}
        assert a["centroid"]["dist_sum"] == pytest.approx(b["centroid"]["dist_sum"])


def test_centroid_matching_uses_micrometers_with_anisotropic_voxels():
    t = boxes((5, 9, 9), (1, np.s_[1:2, 4:5, 4:5]))
    p = boxes((5, 9, 9), (7, np.s_[2:3, 4:5, 4:5]))  # one voxel deeper: 5 um with dz = 5
    assert IN.centroids(t, (5.0, 1.0, 1.0))[1].tolist() == [[7.5, 4.5, 4.5]]  # voxel centers at (i + 0.5) x size
    assert IN.detect(t, p, (5.0, 1.0, 1.0), centroid_max_um=5.0)["centroid"]["tp"] == 1
    assert IN.detect(t, p, (5.0, 1.0, 1.0), centroid_max_um=4.9)["centroid"]["tp"] == 0
    assert IN.detect(t, p, (1.0, 1.0, 1.0), centroid_max_um=1.0)["centroid"]["tp"] == 1


def test_point_matching_equals_brute_force():
    rng = np.random.default_rng(5)
    for _ in range(150):
        a, b = rng.random((int(rng.integers(0, 5)), 3)) * 10, rng.random((int(rng.integers(0, 5)), 3)) * 10
        r = float(rng.uniform(1, 6))
        cand = {
            (i, j): 1 - float(np.linalg.norm(a[i] - b[j])) / r
            for i in range(len(a))
            for j in range(len(b))
            if np.linalg.norm(a[i] - b[j]) <= r
        }
        n, close = brute_force_matching(cand, len(a), len(b))
        m = IN.match_points(a, b, r)
        assert m["tp"] == n and m["tp"] - m["dist_sum"] / r == pytest.approx(close)
        assert m["fp"] == len(b) - n and m["fn"] == len(a) - n


# ------------------------------------------------------------------------------------------------ boundary error


def half_space(shape, axis, cut):
    m = np.zeros(shape, bool)
    sl = [slice(None)] * len(shape)
    sl[axis] = slice(0, cut)
    m[tuple(sl)] = True
    return m


@pytest.mark.parametrize("axis,size", [(2, 3.0), (1, 2.0), (0, 5.0)])
@pytest.mark.parametrize("k", [1, 2, 4])
def test_a_shift_by_k_voxels_gives_k_voxel_sizes(axis, size, k):
    voxel = [1.0, 1.0, 1.0]
    voxel[axis] = size
    shape = (12, 16, 20)
    t, p = half_space(shape, axis, 5), half_space(shape, axis, 5 + k)
    r = BD.boundary_stats(t, p, voxel, tol_um=k * size)
    assert r["status"] == "ok" and r["assd"] == pytest.approx(k * size) and r["hd95"] == pytest.approx(k * size)
    assert r["bf"] == 1.0 and BD.boundary_stats(t, p, voxel, tol_um=k * size - 0.01)["bf"] == 0.0
    # the same shift in index space, other voxel sizes: only the shifted axis matters
    other = [7.0, 7.0, 7.0]
    other[axis] = size
    assert BD.boundary_stats(t, p, other)["assd"] == pytest.approx(k * size)


def test_perfect_boundary_and_edges_that_are_not_boundaries():
    t = half_space((4, 10, 10), 2, 6)
    r = BD.boundary_stats(t, t, (2.0, 1.0, 1.0))
    assert (r["assd"], r["hd95"], r["bf"]) == (0.0, 0.0, 1.0) and r["n_true"] == 4 * 10
    # the crop edges are not boundaries: a mask filling the view has none
    full = np.ones((4, 10, 10), bool)
    assert BD.boundary(full).sum() == 0 and BD.boundary_stats(full, full, (1, 1, 1))["status"] == "no boundary"
    # an unannotated band between the classes: no boundary is measurable there
    region = np.ones((4, 10, 10), bool)
    region[:, :, 5:7] = False
    assert BD.boundary(t, region).sum() == 0


def test_empty_prediction_or_truth_counts_with_the_view_diagonal():
    t = half_space((4, 10, 12), 2, 6)
    e = np.zeros_like(t)
    diag = float(np.linalg.norm([3 * 2.0, 9 * 1.0, 11 * 1.0]))
    for a, b in ((t, e), (e, t)):
        r = BD.boundary_stats(a, b, (2.0, 1.0, 1.0))
        assert r["status"] == "one sided" and r["assd"] == pytest.approx(diag) and r["hd95"] == pytest.approx(diag)
        assert r["bf"] == 0.0 and r["cap_um"] == pytest.approx(diag)
    r = BD.boundary_stats(e, e, (2.0, 1.0, 1.0))
    assert r["status"] == "no boundary" and r["assd"] is None and r["bf"] is None
    s = BD.summarize([BD.boundary_stats(t, t, (2.0, 1.0, 1.0)), BD.boundary_stats(t, e, (2.0, 1.0, 1.0)), r])
    assert (s["n_views"], s["n_used"], s["one_sided"], s["no_boundary"]) == (3, 2, 1, 1)
    # pooled ASSD: 80 zero distances from the matching view, 40 capped ones from the one-sided view
    assert s["assd_um"] == pytest.approx(40 * diag / 120) and s["hd95_um"] == pytest.approx(diag / 2)
    assert s["bf_recall"] == 0.5 and s["bf_precision"] == 1.0 and s["bf"] == pytest.approx(2 / 3)


def brute_boundary(m, region):
    out = np.zeros(m.shape, bool)
    for idx in np.ndindex(m.shape):
        if not (m[idx] and region[idx]):
            continue
        for ax in range(m.ndim):
            for d in (-1, 1):
                j = list(idx)
                j[ax] += d
                if 0 <= j[ax] < m.shape[ax] and region[tuple(j)] and not m[tuple(j)]:
                    out[idx] = True
    return out


def test_boundary_metrics_equal_brute_force_on_random_masks():
    rng = np.random.default_rng(6)
    done = 0
    for _ in range(120):
        shape = (int(rng.integers(1, 4)), int(rng.integers(3, 8)), int(rng.integers(3, 8)))
        t, p = rng.random(shape) < rng.uniform(0.2, 0.8), rng.random(shape) < rng.uniform(0.2, 0.8)
        region = rng.random(shape) < 0.9
        voxel = tuple(float(v) for v in rng.uniform(0.5, 4.0, 3))
        bt, bp = brute_boundary(t, region), brute_boundary(p, region)
        assert np.array_equal(BD.boundary(t, region), bt) and np.array_equal(BD.boundary(p, region), bp)
        if not bt.any() or not bp.any():
            continue
        ct, cp = np.argwhere(bt) * voxel, np.argwhere(bp) * voxel
        dist = np.linalg.norm(ct[:, None] - cp[None], axis=-1)
        d_tp, d_pt = dist.min(1), dist.min(0)
        tol = float(rng.uniform(0.5, 5.0))
        r = BD.boundary_stats(t, p, voxel, region, tol_um=tol)
        assert r["assd"] == pytest.approx((d_tp.sum() + d_pt.sum()) / (d_tp.size + d_pt.size))
        assert r["hd95"] == pytest.approx(max(np.percentile(d_tp, 95), np.percentile(d_pt, 95)))
        prec, rec = (d_pt <= tol).mean(), (d_tp <= tol).mean()
        assert r["bf"] == pytest.approx(2 * prec * rec / (prec + rec) if prec + rec else 0.0)
        done += 1
    assert done > 60


# ------------------------------------------------------------------------------------------------ ROC-AUC


def test_roc_auc_equals_the_rank_statistic_with_ties():
    rng = np.random.default_rng(7)
    for _ in range(50):
        n = int(rng.integers(5, 400))
        y = rng.random(n) < rng.uniform(0.02, 0.6)
        if y.all() or not y.any():
            y[0], y[-1] = True, False
        s = np.round(rng.random(n) + 0.4 * y, int(rng.integers(0, 3)))  # coarse rounding makes ties
        r = rankdata(s)
        n1, n0 = int(y.sum()), int((~y).sum())
        u = (r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
        assert RC.roc_auc(y, s) == pytest.approx(u)
        assert RC.roc_auc(y, s) == pytest.approx(mannwhitneyu(s[y], s[~y]).statistic / (n1 * n0))
        pairs = (s[y][:, None] > s[~y][None]).mean() + 0.5 * (s[y][:, None] == s[~y][None]).mean()
        assert RC.roc_auc(y, s) == pytest.approx(pairs)


def test_roc_from_histograms_equals_exact_on_binned_scores():
    rng = np.random.default_rng(8)
    bins = 64
    y = rng.random(3000) < 0.1
    s = (np.floor(np.clip(rng.normal(0.4 + 0.3 * y, 0.15), 0, 0.999) * bins) + 0.5) / bins  # bin centers
    b = (s * bins).astype(int)
    hp, hn = np.bincount(b[y], minlength=bins), np.bincount(b[~y], minlength=bins)
    ex, hi = RC.roc_summary(y, s), RC.roc_from_histograms(hp, hn)
    for k in ("roc_auc", "pauc_std", "fpr_max", "prevalence"):
        assert hi[k] == pytest.approx(ex[k])


def exact(y, s):
    """The reference estimators, on the scores themselves."""
    r = RC.roc_summary(y, s)
    return dict(roc_auc=r["roc_auc"], pauc_std=r["pauc_std"], pr_auc=average_precision(y, s))


def random_scores(seed):
    """Tissue scores and truth for 5 to 8 donors: many ties, scores squeezed into 0.999-1 (an overconfident model), or
    neither; prevalence and separation differ by donor."""
    rng = np.random.default_rng(seed)
    prev, sep, kind, out = rng.uniform(0.02, 0.6), rng.uniform(0.0, 3.0), ("ties", "squeezed", "plain")[seed % 3], []
    for _ in range(rng.integers(5, 9)):
        y = rng.random((1, 12, 12)) < np.clip(prev * rng.uniform(0.5, 1.5), 0.02, 0.9)
        s = 1 / (1 + np.exp(-rng.normal(sep * y * rng.uniform(0.6, 1.4), 1.0)))
        s = np.round(s * 8) / 8 if kind == "ties" else 0.999 + 0.001 * s if kind == "squeezed" else s
        out.append((y, s.astype(np.float32)))
    return out


@pytest.mark.parametrize("seed", range(12))
def test_estimate_and_bootstrap_draw_match_the_reference_estimators(seed):
    # #115: the same function gives the report's estimates and every draw; it has to agree with the exact estimators on
    # the voxels that a draw holds, tied scores included
    views = [(y.ravel(), s.ravel()) for y, s in random_scores(seed)]
    h = A.score_histograms([(y.astype(int), np.stack([1 - s, s], 1)) for y, s in views])
    rng = np.random.default_rng(seed)
    for ix in [np.arange(len(views))] + [rng.integers(0, len(views), len(views)) for _ in range(5)]:
        y, s = (np.concatenate([views[i][j] for i in ix]) for j in (0, 1))
        got = A._score_metrics(A.pooled_histograms(h, ix))
        for c, ref in ((1, exact(y, s)), (0, exact(~y, 1 - s))):
            assert {m: got[c][m] for m in ref} == pytest.approx(ref, abs=1e-12), (c, ix)


SOFT_TISSUE = M.EvalModel(lambda v, sp: np.stack([1 - v, v]), ["background", "tissue"], name="soft")


@pytest.mark.parametrize("seed", range(30))
def test_intervals_contain_their_estimate_on_random_scores(seed):
    # With 512 fixed bins, 279 of 800 intervals of such cases missed the estimate (a squeezed model got 0.50-0.50 around
    # an ROC-AUC of 0.79). This is a property of these inputs, not a promise: see the next test
    items = []
    for d, (y, s) in enumerate(random_scores(seed)):
        v = V.View(
            id=f"v{d}",
            volume=s,
            voxel_um=(2.0, 2.0, 2.0),
            origin_um=(0.0, 0.0, 0.0),
            level=0,
            meta=dict(donor=f"d{d}", subject=f"d{d}", stain="YO", sample="0", acquisition=f"a{d}", tissue="cortex"),
        )
        items.append(A.TruthItem(v, np.where(y, L.class_id("tissue"), L.class_id("background")), "gold"))
    g = A.accuracy(SOFT_TISSUE, items, n_boot=200, min_positives=1)["splits"]["gold"]
    met = [(k, g["ci"]["metrics"][k], g["report"][k]) for k in ("macro_pr_auc", "macro_roc_auc")]
    for c, r in g["roc"]["per_class"].items():
        met += [(f"{c} {m}", r["ci"][m], r[m]) for m in ("roc_auc", "pr_auc", "pauc_std")]
    assert len(met) == 8
    for name, e, shown in met:
        assert e["est"] == shown and e["lo"] <= e["est"] <= e["hi"], name


def test_a_percentile_interval_is_not_moved_to_contain_its_estimate():
    # a biased statistic: a draw holds fewer different clusters than the data. Moving the interval would hide that (#65)
    r = ST.bootstrap_metric(np.arange(20), lambda ix: dict(m=float(np.unique(ix).size)), n_boot=200)["metrics"]["m"]
    assert r["est"] == 20 and r["hi"] < 20


def test_many_distinct_positive_scores_are_grouped_in_the_estimate_and_the_draws_alike():
    rng = np.random.default_rng(4)
    y = rng.random(60_000) < 0.3
    s = 1 / (1 + np.exp(-rng.normal(1.2 * y, 1.0))).astype(np.float32)
    s[rng.random(y.size) < 0.1] = 0.75  # a large tie among them
    assert np.unique(s[y]).size > RC.MAX_POSITIVE_SCORES
    assert RC.score_edges(y, s).size <= 2 * RC.MAX_POSITIVE_SCORES
    h = A.score_histograms([(y.astype(int), np.stack([1 - s, s], 1))])
    got, ref = A._score_metrics(A.pooled_histograms(h, [0]))[1], exact(y, s)
    assert got["roc_auc"] == pytest.approx(ref["roc_auc"], abs=0.5 / (RC.MAX_POSITIVE_SCORES - 1))
    assert got["pauc_std"] == pytest.approx(ref["pauc_std"], abs=2e-4) and got["pr_auc"] == pytest.approx(ref["pr_auc"], abs=2e-4)
    few = RC.score_edges(y, s, max_scores=10)  # the limit is what makes them differ
    assert few.size <= 20 and np.isin(0.75, few)


def test_roc_is_prevalence_aware():
    rng = np.random.default_rng(9)
    pos, neg = rng.normal(1.0, 1.0, 400), rng.normal(0.0, 1.0, 4000)
    rare = RC.roc_summary(np.r_[np.ones(40, bool), np.zeros(4000, bool)], np.r_[pos[:40], neg])
    common = RC.roc_summary(np.r_[np.ones(400, bool), np.zeros(400, bool)], np.r_[pos, neg[:400]])
    assert rare["roc_auc"] == pytest.approx(common["roc_auc"], abs=0.08)  # ROC-AUC barely moves ...
    assert rare["fpr_max"] == pytest.approx(40 / 4000) and common["fpr_max"] == 1.0
    assert rare["pauc_std"] < common["pauc_std"] - 0.1  # ... the useful part of the curve does
    assert common["pauc_std"] == pytest.approx(common["roc_auc"])  # fpr_max = 1: the whole curve
    # chance and perfect
    y = np.r_[np.ones(10, bool), np.zeros(990, bool)]
    assert RC.roc_summary(y, np.zeros(1000))["roc_auc"] == 0.5 and RC.roc_summary(y, np.zeros(1000))["pauc_std"] == 0.5
    perfect = RC.roc_summary(y, y.astype(float))
    assert perfect["roc_auc"] == 1.0 and perfect["pauc_std"] == 1.0
    assert RC.roc_summary(np.ones(5, bool), np.arange(5.0))["roc_auc"] is None


def test_partial_area_interpolates_inside_a_segment():
    fpr, tpr = np.array([0.0, 0.5, 1.0]), np.array([0.0, 1.0, 1.0])
    assert RC.area(fpr, tpr) == pytest.approx(0.75)
    assert RC.area(fpr, tpr, 0.25) == pytest.approx(0.25 * 0.5 / 2)
    assert RC.standardized_pauc(fpr, fpr, 0.3) == pytest.approx(0.5)


# ------------------------------------------------------------------------------------------------ the accuracy family


def edge_view(vid, donor, edge, shape=(4, 24, 32), voxel=(5.0, 2.0, 3.0), tissue="cortex"):
    """A view with tissue (bright) at x >= edge and background left of it."""
    vol = np.full(shape, 3.0, np.float32)
    vol[..., edge:] = 8.0
    meta = dict(donor=donor, subject=donor, stain="LEC", sample="0", acquisition=f"acq-{donor}", tissue=tissue, split="gold")
    return V.View(id=vid, volume=vol, voxel_um=voxel, origin_um=(0.0, 0.0, 0.0), level=2, meta=meta)


def shifted_tissue(k):
    """Tissue probabilities from intensity, moved k voxels toward +x (so its boundary sits k voxels off)."""

    def fn(v, sp):
        p = 1.0 / (1.0 + np.exp(-(v - 5.5) * 4.0))
        p = np.roll(p, k, axis=2)
        p[..., :k] = 0.0
        return np.stack([1 - p, p]).astype(np.float32)

    return M.EvalModel(fn, ["background", "tissue"], name=f"tissue-shift-{k}")


@pytest.fixture
def cis_from_two_clusters(monkeypatch):
    """The synthetic splits here have 2-4 donors, below the 5 clusters a CI needs (stats.MIN_CI_CLUSTERS): tests of
    the intervals themselves lower the rule."""
    monkeypatch.setattr(ST, "MIN_CI_CLUSTERS", 2)


def region_docs(views, edges):
    """Contiguous region truth: background left of the edge, cortex from the edge on (no band without labels)."""
    docs = []
    for v, e in zip(views, edges):
        lab = np.full(v.volume.shape, L.class_id("cortex"), np.uint8)
        lab[..., :e] = L.BACKGROUND
        docs.append(L.Truth(v.id, lab, "human"))
    return docs


def region_items(n=4):
    edges = [10 + 2 * i for i in range(n)]
    vs = [edge_view(f"r{i}", f"d{i}", e) for i, e in enumerate(edges)]
    return A.truth_items(region_docs(vs, edges), {v.id: v for v in vs}, "regions")


@pytest.mark.parametrize("k", [0, 2])
def test_accuracy_reports_boundary_error_with_a_known_shift(k, cis_from_two_clusters):
    s = A.accuracy(shifted_tissue(k), region_items(), n_boot=50, min_positives=2)["splits"]["gold"]
    b = s["boundary"]["tissue"]
    assert (b["n_views"], b["n_used"], b["one_sided"], b["views_with_class"]) == (4, 4, 0, 4)
    assert b["assd_um"] == pytest.approx(3.0 * k) and b["hd95_um"] == pytest.approx(3.0 * k)  # dx = 3 um
    assert b["bf"] == 1.0  # tolerance 50 um
    assert b["ci"]["assd_um"]["est"] == pytest.approx(3.0 * k) and b["ci"]["assd_um"]["lo"] is not None
    assert s["shape_ci"]["n_clusters"] == 4
    assert all(e["boundary"]["tissue"]["assd_um"] == pytest.approx(3.0 * k) for e in s["strata"].values())
    tight = A.accuracy(shifted_tissue(k), region_items(), n_boot=10, min_positives=2, shape=A.ShapeOptions(boundary_tol_um=1.0))[
        "splits"
    ]["gold"]["boundary"]["tissue"]
    assert tight["bf"] == (1.0 if k == 0 else 0.0) and tight["tol_um"] == 1.0
    assert "detection" not in s  # regions: no instances


def test_accuracy_measures_no_boundary_across_an_unannotated_band():
    edges = [10 + 2 * i for i in range(4)]
    vs = [edge_view(f"g{i}", f"d{i}", e) for i, e in enumerate(edges)]
    docs = region_docs(vs, edges)
    for d, e in zip(docs, edges):  # annotators left two columns on each side of the edge open
        d.labels[..., e - 2 : e + 2] = 0
    items = A.truth_items(docs, {v.id: v for v in vs}, "regions")
    b = A.accuracy(shifted_tissue(1), items, n_boot=10, min_positives=2)["splits"]["gold"]["boundary"]["tissue"]
    assert (b["n_used"], b["no_boundary"], b["assd_um"]) == (0, 4, None)


def test_accuracy_reports_roc_auc_next_to_pr_auc(cis_from_two_clusters):
    s = A.accuracy(shifted_tissue(2), region_items(), n_boot=50, min_positives=2)["splits"]["gold"]
    pc = s["report"]["per_class"]["tissue"]
    assert {"pr_auc", "pr_auc_floor", "roc_auc", "roc_auc_floor", "roc_pauc_std", "roc_fpr_max"} <= set(pc)
    assert 0.5 < pc["roc_auc"] < 1.0 and pc["roc_auc_floor"] == 0.5
    assert pc["roc_fpr_max"] == pytest.approx(min(1.0, pc["prevalence"] / (1 - pc["prevalence"])))
    r = s["roc"]["per_class"]["tissue"]
    assert r["roc_auc"] == pc["roc_auc"] and r["pr_auc"] == pytest.approx(pc["pr_auc"]) and r["pr_auc_floor"] == pc["prevalence"]
    assert r["ci"]["roc_auc"]["est"] == pc["roc_auc"] and "binned_est" not in r["ci"]["roc_auc"]
    assert s["report"]["macro_roc_auc"] == pytest.approx(
        np.mean([s["report"]["per_class"][c]["roc_auc"] for c in ("background", "tissue")])
    )
    m = s["ci"]["metrics"]["macro_roc_auc"]
    assert m["est"] == s["report"]["macro_roc_auc"] and m["lo"] <= m["hi"]
    # below the minimum of positives: no macro number, per-class ROC-AUC stays
    low = A.accuracy(shifted_tissue(2), region_items(), n_boot=10)["splits"]["gold"]
    assert low["summary"] == "below minimum" and "macro_roc_auc" not in low["report"]
    assert "macro_roc_auc" not in low["ci"]["metrics"] and low["report"]["per_class"]["tissue"]["roc_auc"] == pc["roc_auc"]
    # labels only: no ROC
    lab = M.EvalModel(lambda v, sp: (v > 5.5).astype(np.int32), ["background", "tissue"])
    s2 = A.accuracy(lab, region_items(), n_boot=10, min_positives=2)["splits"]["gold"]
    assert "roc" not in s2 and "roc_auc" not in s2["report"]["per_class"]["tissue"]


def test_roc_entries_below_the_minimum_of_positives_are_flagged():
    # 4 views with tissue: 4 positives (views) for a region class, below the default minimum of 30
    s = A.accuracy(shifted_tissue(2), region_items(), n_boot=10)["splits"]["gold"]
    assert s["summary"] == "below minimum" and s["below_minimum"] == ["tissue"]
    t, bg = s["roc"]["per_class"]["tissue"], s["roc"]["per_class"]["background"]
    assert t["below_minimum"] is True and t["positives"] == dict(unit="views", n=4) and t["roc_auc"] is not None
    assert bg["below_minimum"] is False and bg["positives"] is None  # background has no positives count
    ok = A.accuracy(shifted_tissue(2), region_items(), n_boot=10, min_positives=4)["splits"]["gold"]
    assert ok["summary"] == "ok" and ok["roc"]["per_class"]["tissue"]["below_minimum"] is False
    rows = R._roc_rows(s["roc"])
    assert [r[0] for r in rows] == ["background", "tissue (below minimum)"]
    html = R.render_html(
        R.build(
            shifted_tissue(2),
            R.data_summary([it.view for it in region_items()], "test"),
            {"accuracy": A.accuracy(shifted_tissue(2), region_items(), n_boot=10)},
        )
    )
    assert "<td>tissue (below minimum)</td>" in html


def test_accuracy_withholds_cis_with_fewer_than_five_donors():
    s = A.accuracy(shifted_tissue(2), region_items(4), n_boot=50, min_positives=2)
    assert s["settings"]["min_ci_clusters"] == 5
    g = s["splits"]["gold"]
    assert g["n_clusters"] == 4 and "no CIs: 4 donors, fewer than 5" in g["ci_note"] and "fewer than 5" in g["ci"]["ci_withheld"]
    for m in ("balanced_accuracy", "macro_f1", "mcc", "macro_roc_auc", "foreground_fp_rate"):
        e = g["ci"]["metrics"][m]
        assert e["est"] is not None and e["lo"] is None and e["hi"] is None and e["n_clusters"] == 4, m
    assert g["shape_ci"] == dict(n_clusters=4, n_boot=0)
    assert g["boundary"]["tissue"]["ci"]["assd_um"]["lo"] is None
    assert g["roc"]["per_class"]["tissue"]["ci"]["roc_auc"]["lo"] is None
    rep = R.build(shifted_tissue(2), R.data_summary([it.view for it in region_items(4)], "test"), {"accuracy": s})
    html, card = R.render_html(rep), R.render_card(rep)
    assert "no CI (4 donors)" in html and "CI over 4 donors" not in html and "(no CI: 4 clusters)" in card
    assert "withheld (estimates only)" in " ".join(rep["notes"])
    five = A.accuracy(shifted_tissue(2), region_items(5), n_boot=50, min_positives=2)["splits"]["gold"]
    assert five["n_clusters"] == 5 and "ci_note" not in five and "ci_withheld" not in five["ci"]
    b = five["ci"]["metrics"]["balanced_accuracy"]
    assert b["lo"] is not None and b["lo"] <= b["hi"] and five["shape_ci"]["n_boot"] == 50
    assert "CI over 5 donors" in R.render_html(
        R.build(
            shifted_tissue(2),
            R.data_summary([it.view for it in region_items(5)], "test"),
            {"accuracy": A.accuracy(shifted_tissue(2), region_items(5), n_boot=20, min_positives=2)},
        )
    )


def cube_view(vid, donor, cells, shape=(4, 16, 40)):
    """2 x 2 x 2 bright cubes at the given (y, x) corners; returns the view and the instance ids (one per cube)."""
    vol = np.full(shape, 4.0, np.float32)
    inst = np.zeros(shape, np.int64)
    for i, (y, x) in enumerate(cells):
        vol[1:3, y : y + 2, x : x + 2] = 8.0
        inst[1:3, y : y + 2, x : x + 2] = i + 1
    meta = dict(donor=donor, subject=donor, stain="YO", sample="0", acquisition=f"acq-{donor}", tissue="cortex", split="gold")
    return V.View(id=vid, volume=vol, voxel_um=(2.0, 2.0, 2.0), origin_um=(0.0, 0.0, 0.0), level=0, meta=meta), inst


def cell_truth(v, inst):
    return L.Truth(v.id, np.where(inst > 0, L.class_id("nucleus_soma"), L.BACKGROUND), "human", set_name="cells", instances=inst)


def cell_items(views_inst):
    return A.truth_items([cell_truth(*p) for p in views_inst], {v.id: v for v, _ in views_inst}, "cells")


def threshold_cells(t=6.0):
    def fn(v, sp):
        p = 1.0 / (1.0 + np.exp(-(v - t) * 3.0))
        return np.stack([1 - p, p]).astype(np.float32)

    return M.EvalModel(fn, ["background", "nucleus_soma"], name="cells", object_classes=["nucleus_soma"])


def test_accuracy_reports_detection_splits_and_merges(cis_from_two_clusters):
    # view 0: 6 separate cubes; view 1: 4 separate cubes plus two touching (one predicted component: a merge);
    # view 2: one long true cell that the model sees as two (a split: the truth lists it as one instance)
    v0 = cube_view("a", "d0", [(1, 1 + 5 * i) for i in range(6)])
    v1 = cube_view("b", "d1", [(1, 1 + 5 * i) for i in range(4)] + [(8, 1), (8, 3)])
    v2, inst2 = cube_view("c", "d2", [(1, 1), (1, 10)])
    inst2[inst2 == 2] = 1  # the two cubes are one true instance ...
    v2.volume[1:3, 1:3, 3:10] = 5.0  # ... joined by a dim bridge the model misses
    inst2[1:3, 1:3, 3:10] = 1
    items = cell_items([v0, v1, (v2, inst2)])
    s = A.accuracy(threshold_cells(), items, n_boot=50, min_positives=5)["splits"]["gold"]
    d = s["detection"]["nucleus_soma"]
    assert (d["n_true"], d["n_pred"]) == (6 + 6 + 1, 6 + 5 + 2)
    assert (d["splits"], d["split_pieces"], d["merges"], d["merged_true"]) == (1, 2, 1, 2)
    # at IoU 0.5: 6 + 4 + (the merged component has IoU 0.5 with each cube: one match) = 11; the bridged cell matches
    # neither piece at IoU >= 0.5 (8 / 44 voxels each). Centroids (max 5 um): the merged component lies 2 um from
    # each cube (one match); the pieces lie 9 um from the long cell's centroid (none)
    assert d["per_threshold"]["0.50"]["precision"] == pytest.approx(11 / 13) and d["recall"] == pytest.approx(11 / 13)
    assert d["centroid"]["tp"] == 11 and d["density_unit"] == "per mm^3"
    assert d["density_true"] == pytest.approx(13 / (3 * 4 * 16 * 40 * 8e-9))
    assert d["below_minimum"] is False and d["ci"]["f1"]["est"] == d["f1"] and d["ci"]["f1"]["lo"] is not None
    assert s["strata"]["YO | fine 0-1 | cortex"]["detection"]["nucleus_soma"]["merges"] == 1
    assert "boundary" not in s  # cells: no region boundary
    assert s["positives"]["nucleus_soma"]["n"] == d["n_true"]


def test_detection_split_with_known_pieces():
    # one true cell 2 x 2 x 6 (24 voxels) with a dim column inside: the model finds pieces of 8 and 12 voxels
    v, inst = cube_view("s", "d0", [])
    v.volume[1:3, 1:3, 1:7] = 8.0
    v.volume[1:3, 1:3, 3] = 5.0
    inst[1:3, 1:3, 1:7] = 1
    w, inst_w = cube_view("t", "d1", [(1, 1)])
    s = A.accuracy(threshold_cells(), cell_items([(v, inst), (w, inst_w)]), n_boot=10, min_positives=1)
    d = s["splits"]["gold"]["detection"]["nucleus_soma"]
    assert (d["n_true"], d["n_pred"], d["splits"], d["split_pieces"], d["merges"]) == (2, 3, 1, 2, 0)
    assert d["per_threshold"]["0.50"]["recall"] == 1.0 and d["precision"] == pytest.approx(2 / 3)  # IoU 12 / 24 = 0.5
    assert d["per_threshold"]["0.55"]["recall"] == 0.5 and d["below_minimum"] is False


def test_detection_counts_only_the_annotated_part_of_a_view():
    # 8 cubes; only the left half of each view (x < 20, 4 cubes) is annotated: the model's cubes on the right are not
    # false positives, they are outside the truth
    vi = [cube_view(n, d, [(1, 1 + 5 * i) for i in range(8)]) for n, d in (("a", "d0"), ("b", "d1"))]
    docs = [cell_truth(v, inst) for v, inst in vi]
    for t in docs:
        t.labels[..., 20:] = 0
    items = A.truth_items(docs, {v.id: v for v, _ in vi}, "cells")
    d = A.accuracy(threshold_cells(), items, n_boot=10, min_positives=1)["splits"]["gold"]["detection"]["nucleus_soma"]
    assert (d["n_true"], d["n_pred"], d["precision"], d["recall"]) == (8, 8, 1.0, 1.0)
    assert d["density_true"] == pytest.approx(8 / (2 * 4 * 16 * 20 * 8e-9))  # per annotated volume


def test_detection_without_instance_ids_uses_components_and_shape_options():
    v0 = cube_view("a", "d0", [(1, 1 + 5 * i) for i in range(5)])
    v1 = cube_view("b", "d1", [(1, 1), (8, 1), (10, 3)])  # the last two touch on an edge only
    items = cell_items([v0, v1])
    no_ids = [A.TruthItem(it.view, it.truth, it.split, it.source) for it in items]
    full = A.accuracy(threshold_cells(), no_ids, n_boot=10, min_positives=1)["splits"]["gold"]["detection"]["nucleus_soma"]
    face = A.accuracy(
        threshold_cells(),
        no_ids,
        n_boot=10,
        min_positives=1,
        shape=A.ShapeOptions(connectivity="face", iou_thresholds=(0.3, 0.9)),
    )
    fd = face["splits"]["gold"]["detection"]["nucleus_soma"]
    assert full["n_true"] == full["n_pred"] == 7 and full["f1"] == 1.0  # 26-connected: 7 instances
    assert fd["n_true"] == fd["n_pred"] == 8 and fd["thresholds"] == [0.3, 0.9] and fd["threshold"] == 0.3
    assert face["settings"]["shape"]["connectivity"] == "face"


def line_view(vid, donor, shape=(1, 3, 60)):
    meta = dict(donor=donor, subject=donor, stain="YO", sample="0", acquisition=f"acq-{donor}", tissue="cortex", split="gold")
    return V.View(
        id=vid, volume=np.zeros(shape, np.float32), voxel_um=(2.0, 2.0, 2.0), origin_um=(0.0, 0.0, 0.0), level=0, meta=meta
    )


BG, NUC = L.class_id("background"), L.class_id("nucleus_soma")
# labels only: a voxel is a nucleus where the view is bright, so the test sets exactly what the model finds
LIT_CELLS = M.EvalModel(
    lambda v, sp: (v > 0.5).astype(np.int32), ["background", "nucleus_soma"], name="lit", object_classes=["nucleus_soma"]
)


def nuclei_items(per_donor):
    """Five donors with one (1, 3, 60) view each, fully annotated (background or nucleus). ``per_donor[d]`` = (true
    nuclei, of those found): single-voxel nuclei at [0, 1, 0::2], the model finding the first ones (x < 2 * found)."""
    items = []
    for d, (n_true, found) in enumerate(per_donor):
        v = line_view(f"v{d}", f"d{d}")
        t = np.full(v.volume.shape, BG, np.int64)
        t[0, 1, 0 : 2 * n_true : 2] = NUC
        v.volume[0, 1, 0 : 2 * found : 2] = 1.0
        items.append(A.TruthItem(v, t, "gold"))
    return items


def test_cis_need_five_donors_that_inform_the_metric_not_five_in_the_split():
    # #131: five donors, all 30 nuclei in donor 1, 12 of them found. Recall 0.40 used to come with "0.40-0.40": every
    # draw without donor 1 has no recall and was dropped, every other draw repeats donor 1
    s = A.accuracy(LIT_CELLS, nuclei_items([(30, 12)] + [(0, 0)] * 4), n_boot=300)["splits"]["gold"]
    assert s["n_clusters"] == 5 and "ci_note" not in s and s["summary"] == "ok"
    d = s["detection"]["nucleus_soma"]
    assert (d["n_true"], d["n_pred"], d["recall"]) == (30, 12, pytest.approx(0.4))
    for m in ("recall", "precision", "f1", "ap_dsb", "count_ratio"):
        e = d["ci"][m]
        assert e["est"] == d[m] and e["lo"] is None and e["hi"] is None, m  # the estimate stays
        assert (e["n_clusters"], e["n_clusters_total"]) == (1, 5) and "1 of 5 clusters" in e["ci_withheld"], m
        assert 0 < e["n_valid_draws"] < 300, m  # draws with donor 1 only
    for m in A.MACRO_KEYS[:3]:  # class-averaged: the nucleus class lives in one donor
        assert s["ci"]["metrics"][m]["n_clusters"] == 1 and s["ci"]["metrics"][m]["lo"] is None, m
    # the false-positive rate keeps the four empty donors: all five inform it
    fp = s["ci"]["metrics"]["foreground_fp_rate"]
    assert (fp["n_clusters"], fp["n_valid_draws"], fp["lo"], fp["hi"]) == (5, 300, 0.0, 0.0)
    html = R.render_html(
        R.build(
            LIT_CELLS,
            R.data_summary([it.view for it in nuclei_items([(1, 1)] * 5)], "test"),
            {"accuracy": A.accuracy(LIT_CELLS, nuclei_items([(30, 12)] + [(0, 0)] * 4), n_boot=50)},
        )
    )
    assert "0.400 (no CI: 1 of 5 clusters inform it)" in html


def test_cis_with_positives_spread_over_five_donors():
    # the contrast: 6 nuclei in each donor, 1 to 5 of them found (recall 15 / 30); every donor informs every metric
    s = A.accuracy(LIT_CELLS, nuclei_items([(6, f) for f in range(1, 6)]), n_boot=300)["splits"]["gold"]
    d = s["detection"]["nucleus_soma"]
    assert (d["n_true"], d["recall"], d["precision"]) == (30, pytest.approx(0.5), 1.0)
    r = d["ci"]["recall"]
    assert (r["n_clusters"], r["n_valid_draws"]) == (5, 300) and "ci_withheld" not in r
    assert r["lo"] < r["est"] < r["hi"]
    assert d["ci"]["precision"]["lo"] == d["ci"]["precision"]["hi"] == 1.0
    b = s["ci"]["metrics"]["balanced_accuracy"]
    assert b["n_clusters"] == 5 and b["lo"] is not None and b["lo"] <= b["hi"]


def diagonal_item(ids=None):
    v = line_view("diag", "d0", (1, 30, 30))
    eye = np.eye(30, dtype=bool)[None]
    t = np.full(v.volume.shape, BG, np.int64)
    t[eye] = NUC
    v.volume[eye] = 1.0
    inst = None
    if ids is not None:
        inst = np.zeros(v.volume.shape, np.int64)
        inst[eye] = ids
    return A.TruthItem(v, t, "gold", instances=inst)


@pytest.mark.parametrize(
    "conn, ids, n",
    [
        ("face", None, 30),
        ("full", None, 1),  # components
        ("face", np.arange(1, 31), 30),
        ("full", np.arange(1, 31), 30),
        ("face", 7, 1),
        ("full", 7, 1),
    ],
)  # explicit instance ids
def test_positives_and_detection_count_the_same_truth_instances(conn, ids, n):
    # #132: a diagonal of 30 nucleus voxels is 30 objects with face connectivity and one with full connectivity; the
    # summary counted it with full connectivity whatever the setting, the detection with the setting. Instance ids,
    # when the label set has them, decide in both paths, whatever the connectivity
    s = A.accuracy(LIT_CELLS, [diagonal_item(ids)], n_boot=10, shape=A.ShapeOptions(connectivity=conn))["splits"]["gold"]
    d = s["detection"]["nucleus_soma"]
    assert s["positives"]["nucleus_soma"]["n"] == d["n_true"] == n
    assert d["below_minimum"] == ("nucleus_soma" in s["below_minimum"]) == (n < 30)
    assert s["summary"] == ("ok" if n >= 30 else "below minimum")
    (st,) = s["strata"].values()
    assert st["positives"]["nucleus_soma"]["n"] == st["detection"]["nucleus_soma"]["n_true"] == n


def test_truth_without_instance_ids_gives_a_warning():
    v0, v1 = cube_view("a", "d0", [(1, 1), (8, 1), (10, 3)]), cube_view("b", "d1", [(1, 1), (1, 6)])
    items = cell_items([v0, v1])
    items[0] = A.TruthItem(v0[0], items[0].truth, "gold")  # ids in one of the two views only
    with pytest.warns(UserWarning, match="split gold: nucleus_soma: the truth has no instance ids in 1 of 2 views"):
        acc = A.accuracy(threshold_cells(), items, n_boot=10, min_positives=1)
    s = acc["splits"]["gold"]
    (w,) = s["warnings"]
    assert "objects that touch count as one" in w and "faces, edges or corners" in w
    assert s["detection"]["nucleus_soma"]["views_without_ids"] == 1
    rep = R.build(threshold_cells(), R.data_summary([v0[0], v1[0]], "test"), {"accuracy": acc})
    assert f"<div class='callout'>Warning. {w}</div>" in R.render_html(rep) and f"- **Warning**, gold: {w}" in R.render_card(rep)
    with pytest.warns(UserWarning, match="voxels joined by faces\\)"):
        A.accuracy(threshold_cells(), items, n_boot=10, min_positives=1, shape=A.ShapeOptions(connectivity="face"))


def test_no_instance_warning_with_ids_or_without_instances():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        cells = A.accuracy(threshold_cells(), cell_items([cube_view("a", "d0", [(1, 1), (8, 1)])]), n_boot=10, min_positives=1)
        regions = A.accuracy(shifted_tissue(1), region_items(), n_boot=10)  # no instance class is evaluated
        empty = A.accuracy(LIT_CELLS, nuclei_items([(0, 0)]), n_boot=10)  # no nucleus in the truth
    for a in (cells, regions, empty):
        assert "warnings" not in a["splits"]["gold"]
    assert cells["splits"]["gold"]["detection"]["nucleus_soma"]["views_without_ids"] == 0


def test_the_fixed_threshold_detection_score_is_named_ap_dsb():
    t = boxes((4, 12), (1, (slice(0, 2), slice(0, 2))), (2, (slice(0, 2), slice(4, 8))))
    p = boxes((4, 12), (1, (slice(0, 2), slice(0, 2))), (2, (slice(0, 2), slice(4, 6))))
    s = IN.summarize([IN.detect(t, p, (1.0, 1.0))])
    assert s["ap_dsb"] == pytest.approx((1.0 + 8 / 3) / 9)  # both matched at IoU 0.50, one from 0.55 on
    assert s["ap_dsb"] == pytest.approx(np.mean([v["ap"] for v in s["per_threshold"].values()]))
    assert s["map"] == s["ap_dsb"]  # compatibility alias for earlier reports
    acc = A.accuracy(LIT_CELLS, nuclei_items([(6, f) for f in range(1, 6)]), n_boot=20)
    g = acc["splits"]["gold"]
    assert "ap_dsb" in g["detection"]["nucleus_soma"]["ci"] and "map" not in g["detection"]["nucleus_soma"]["ci"]
    assert "ap_dsb" in next(iter(g["strata"].values()))["detection"]["nucleus_soma"]
    rep = R.build(LIT_CELLS, R.data_summary([it.view for it in nuclei_items([(1, 1)] * 5)], "test"), {"accuracy": acc})
    html, card = R.render_html(rep), R.render_card(rep)
    assert "AP_DSB (mean AP over IoU 0.50-0.90)" in html and "mAP (IoU" not in html and "AP_DSB" in card
    # a report written before the rename (key "map") renders the same numbers
    old = json.loads(json.dumps(rep).replace('"ap_dsb"', '"map"'))
    assert R.render_html(old) == html


# ------------------------------------------------------------------------------------------------ report and CLI


def soft_otsu():
    """A probabilistic tissue model for the CLI test (``python:test_checks_metrics:soft_otsu``)."""

    def fn(v, sp):
        m = v > 0
        t = float(np.mean(np.percentile(v[m], [1, 99]))) if m.any() else 0.0
        p = 1.0 / (1.0 + np.exp(-(v - t) * 4.0))
        p[~m] = 0.0
        return np.stack([1 - p, p]).astype(np.float32)

    return M.EvalModel(fn, ["background", "tissue"], name="soft-otsu")


def test_report_html_and_card_show_the_new_sections(cis_from_two_clusters):
    acc = A.accuracy(shifted_tissue(2), region_items(), n_boot=20, min_positives=2)
    cells = A.accuracy(
        threshold_cells(),
        cell_items([cube_view("a", "d0", [(1, 1), (1, 6)]), cube_view("b", "d1", [(1, 1), (1, 3)])]),
        n_boot=20,
        min_positives=1,
    )
    acc["splits"]["cells"] = cells["splits"]["gold"]
    rep = R.build(shifted_tissue(2), R.data_summary([it.view for it in region_items()], "test"), {"accuracy": acc})
    html, card = R.render_html(rep), R.render_card(rep)
    for text in (
        "Instance detection",
        "Boundary error",
        "ROC-AUC next to PR-AUC",
        "macro ROC-AUC",
        "AP_DSB (mean AP over IoU 0.50-0.90)",
        "partial ROC-AUC, standardized",
    ):
        assert text in html
    for text in (
        "Instance detection",
        "Boundary error in micrometers",
        "macro ROC-AUC (chance 0.5)",
        "issue #25",
        "| gold | tissue | 4 of 4 (0 one-sided) | 6.0 [6.0, 6.0] | 6.0 [6.0, 6.0] | 1.000 [1.000, 1.000] |",
    ):
        assert text in card
    assert json.loads(json.dumps(rep, allow_nan=False))["families"]["accuracy"]["splits"]["gold"]["boundary"]


def test_cli_accuracy_writes_detection_boundary_and_roc_sections(tmp_path, cis_from_two_clusters):
    from anyzoom.checks.__main__ import main

    vs = []
    for s in range(3):
        vs += V.synthetic_stack(
            levels=(0, 1), seed=s, subject=f"syn{s}", center_um=(1000.0, 5000.0 + 3000 * s, 5000.0), edge_offset_um=-100.0
        )
    gold = tmp_path / "gold"
    for v in vs:  # truth: background left of the scene's edge, cortex right of it
        x = v.origin_um[2] + (np.arange(v.volume.shape[2]) + 0.5) * v.voxel_um[2]
        e = int(np.searchsorted(x, 4900.0))
        L.write_truth(region_docs([v], [e])[0], gold)
    out = tmp_path / "rep"
    assert (
        main(
            [
                "run",
                "--model",
                "python:test_checks_metrics:soft_otsu",
                "--synthetic",
                "3",
                "--levels",
                "0-1",
                "--n-boot",
                "20",
                "--families",
                "accuracy",
                "--truth",
                str(gold),
                "--min-positives",
                "3",
                "--boundary-tol-um",
                "20",
                "--iou-thresholds",
                "0.5,0.75",
                "--out",
                str(out),
            ]
        )
        == 0
    )
    rep = json.loads((out / "report.json").read_text())
    acc = rep["families"]["accuracy"]
    s = acc["splits"]["gold"]
    assert acc["settings"]["shape"]["boundary_tol_um"] == 20.0 and acc["settings"]["shape"]["iou_thresholds"] == [0.5, 0.75]
    b = s["boundary"]["tissue"]
    assert b["n_used"] == 6 and b["tol_um"] == 20.0 and b["assd_um"] < 20.0 and b["ci"]["hd95_um"]["lo"] is not None
    assert s["roc"]["per_class"]["tissue"]["roc_auc"] > 0.9 and s["report"]["macro_roc_auc"] > 0.9
    html, card = (out / "report.html").read_text(), (out / "card-section.md").read_text()
    assert "Boundary error" in html and "ROC-AUC next to PR-AUC" in html and "<script" not in html
    assert "Boundary error in micrometers (boundary F at 20.0 um)" in card and "macro ROC-AUC" in card
    assert main(["render", str(out / "report.json"), "--out", str(tmp_path / "again")]) == 0
    assert (tmp_path / "again" / "report.html").read_text() == html
