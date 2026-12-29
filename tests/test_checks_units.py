"""Evaluation harness (issue #16): unit tests for what the scenario tests in test_checks.py reach only indirectly or
not at all. The resampling helpers (stats) and input perturbations (transforms) are checked directly; then the error
and edge branches of accuracy, consistency, the model adapters and the views; the report's formatting and its "not run"
renderings; the bank loader and the CLI on a small synthetic bank; and the card hook in scripts/model_gates/report.py.
CPU only, no network, no bank shards (the synthetic bank reuses real manifest rows, as tests/test_cases.py does)."""

import hashlib
import json
import math
import pathlib

import numpy as np
import pytest

from anyzoom.checks import accuracy as A
from anyzoom.checks import consistency as K
from anyzoom.checks import models as M
from anyzoom.checks import report as R
from anyzoom.checks import snapshot as S
from anyzoom.checks import stats as ST
from anyzoom.checks import transforms as T
from anyzoom.checks import truth as L
from anyzoom.checks import views as V
from anyzoom.checks.__main__ import main

ROOT = pathlib.Path(__file__).resolve().parents[1]
TWO = ["background", "tissue"]


def stack(subject="s0", levels=(0, 1), **kw):
    return V.synthetic_stack(levels=levels, subject=subject, edge_offset_um=-100.0, **kw)


# ------------------------------------------------------------------------------------------------ stats


def test_summary_without_finite_values_is_empty():
    assert ST.summary([np.nan, np.inf, -np.inf], ["a", "b", "c"]) == dict(
        est=None, lo=None, hi=None, n=0, n_clusters=0, stat="median"
    )


def test_summary_with_one_cluster_has_an_estimate_but_no_interval():
    r = ST.summary([1.0, 2.0, 6.0, np.nan], ["a"] * 4, stat="mean", n_boot=50)
    assert r == dict(est=3.0, lo=None, hi=None, n=3, n_clusters=1, stat="mean")
    r = ST.summary([1.0, 2.0, 3.0, 4.0], ["a", "a", "b", "b"], stat="max", n_boot=200, min_clusters=2)
    assert r["est"] == 4.0 and r["lo"] <= r["est"] <= r["hi"] == 4.0 and r["n_clusters"] == 2
    with pytest.raises(KeyError):
        ST.summary([1.0], ["a"], stat="mode")


def test_share_ignores_missing_flags():
    r = ST.share([True, None, False, True, None], ["a", "a", "b", "b", "c"], n_boot=100, min_clusters=2)
    assert r["est"] == pytest.approx(2 / 3) and r["n"] == 3 and r["n_clusters"] == 2  # cluster c has no flag left
    assert 0.0 <= r["lo"] <= r["est"] <= r["hi"] <= 1.0


def test_bootstrap_metric_resamples_whole_clusters_and_skips_undefined_draws():
    clusters = ["a"] * 3 + ["b"] * 3 + ["c"] * 3
    vals = np.array([0, 0, 0, 1, 1, 1, 5, 5, 5], float)
    seen = []

    def fn(ix):
        seen.append(np.asarray(ix))
        u = vals[ix]
        return dict(mean=float(u.mean()), undefined_unless_c=float(u.max()) if (u == 5).any() else None)

    r = ST.bootstrap_metric(clusters, fn, n_boot=300, seed=1, min_clusters=3)
    assert r["n_clusters"] == 3 and r["n_boot"] == 300
    m = r["metrics"]["mean"]
    assert m["est"] == pytest.approx(2.0) and 0.0 <= m["lo"] < m["est"] < m["hi"] <= 5.0
    assert (m["n_clusters"], m["n_clusters_total"], m["n_valid_draws"]) == (3, 3, 300)
    assert [len(ix) for ix in seen[:4]] == [9, 3, 3, 3]  # the estimate, then each cluster alone (its support)
    for ix in seen[4:]:  # each draw takes all three items of every cluster it picks
        assert len(ix) == 9 and all(np.sum(np.isin(ix, [3 * j, 3 * j + 1, 3 * j + 2])) % 3 == 0 for j in range(3))
    # only cluster c informs this metric: draws without c are undefined, and every draw with c gives 5. The "interval"
    # [5, 5] would be the one cluster repeated, so it is withheld (#131); the estimate and the valid draws stay
    u = r["metrics"]["undefined_unless_c"]
    assert u["est"] == 5.0 and u["lo"] is None and u["hi"] is None and u["n_clusters"] == 1
    assert 0 < u["n_valid_draws"] < 300 and "1 of 3 clusters inform this metric" in u["ci_withheld"]
    assert R.ci(u) == "5.000 (no CI: 1 of 3 clusters inform it)"
    assert ST.bootstrap_metric(clusters, fn, n_boot=300, seed=1, min_clusters=3) == r


def test_bootstrap_metric_counts_contributing_clusters_per_metric():
    # 6 clusters of 2 items; positives only in clusters 0 and 1, background (negatives) everywhere
    clusters = [f"c{i // 2}" for i in range(12)]
    pos = np.array([3, 1, 2, 2] + [0] * 8, float)
    hit = np.array([2, 1, 1, 2] + [0] * 8, float)
    neg = np.full(12, 10.0)
    fpos = np.array([0, 1] * 6, float)

    def fn(ix):
        p, h, n, f = pos[ix].sum(), hit[ix].sum(), neg[ix].sum(), fpos[ix].sum()
        return dict(recall=h / p if p else None, fp_rate=f / n if n else None)

    r = ST.bootstrap_metric(clusters, fn, n_boot=400, seed=3)
    rec, fp = r["metrics"]["recall"], r["metrics"]["fp_rate"]
    assert rec["est"] == pytest.approx(6 / 8) and rec["n_clusters"] == 2 and rec["lo"] is None
    assert 0 < rec["n_valid_draws"] < 400
    # the false-positive rate keeps the four clusters without positives: all six inform it
    assert fp["n_clusters"] == 6 and fp["n_valid_draws"] == 400 and fp["lo"] <= fp["est"] <= fp["hi"]
    # a caller's own count overrides the default for the metrics it names
    r2 = ST.bootstrap_metric(clusters, fn, n_boot=400, seed=3, support=lambda idx_by: {"fp_rate": 1})
    assert r2["metrics"]["fp_rate"]["n_clusters"] == 1 and r2["metrics"]["fp_rate"]["lo"] is None
    assert r2["metrics"]["recall"] == rec


def test_bootstrap_metric_with_one_cluster_gives_estimates_only():
    r = ST.bootstrap_metric(["x"] * 4, lambda ix: dict(n=len(ix), none=None, nan=float("nan")), n_boot=100)
    assert r == dict(
        metrics=dict(
            n=dict(est=4.0, lo=None, hi=None), none=dict(est=None, lo=None, hi=None), nan=dict(est=None, lo=None, hi=None)
        ),
        n_clusters=1,
        n_boot=0,
    )


@pytest.mark.parametrize("n_clusters", [2, 3, 4])
def test_cis_over_fewer_than_five_clusters_are_withheld(n_clusters):
    clusters = [f"c{i // 2}" for i in range(2 * n_clusters)]
    vals = np.arange(2 * n_clusters, dtype=float)
    calls = []

    def fn(ix):
        calls.append(len(ix))
        return dict(mean=float(vals[ix].mean()), none=None)

    r = ST.bootstrap_metric(clusters, fn, n_boot=200)
    assert ST.MIN_CI_CLUSTERS == 5 and calls == [2 * n_clusters] + [2] * n_clusters  # estimate and support: no draw
    assert r["n_clusters"] == n_clusters and r["n_boot"] == 0 and "fewer than 5" in r["ci_withheld"]
    assert r["metrics"]["mean"] == dict(
        est=pytest.approx(vals.mean()), lo=None, hi=None, n_clusters=n_clusters, n_clusters_total=n_clusters
    )
    assert r["metrics"]["none"] == dict(est=None, lo=None, hi=None, n_clusters=0, n_clusters_total=n_clusters)
    s = ST.summary(vals, clusters, "median", n_boot=200)
    assert s == dict(est=pytest.approx(np.median(vals)), lo=None, hi=None, n=2 * n_clusters, n_clusters=n_clusters, stat="median")
    sh = ST.share([v > 2 for v in vals], clusters, n_boot=200)
    assert sh["lo"] is None and sh["hi"] is None and sh["n_clusters"] == n_clusters
    assert R.ci(r["metrics"]["mean"]) == f"{R.fmt(float(vals.mean()))} (no CI: {n_clusters} clusters)"
    assert R.ci(s).endswith(f"(no CI: {n_clusters} clusters)")


def test_cis_from_five_clusters_on_and_the_rule_is_read_at_call_time(monkeypatch):
    clusters = [f"c{i // 2}" for i in range(10)]
    vals = np.arange(10, dtype=float)
    r = ST.bootstrap_metric(clusters, lambda ix: dict(mean=float(vals[ix].mean())), n_boot=200)
    assert r["n_clusters"] == 5 and r["n_boot"] == 200 and "ci_withheld" not in r
    assert r["metrics"]["mean"]["lo"] < r["metrics"]["mean"]["est"] < r["metrics"]["mean"]["hi"]
    assert (r["metrics"]["mean"]["n_clusters"], r["metrics"]["mean"]["n_valid_draws"]) == (5, 200)
    s = ST.summary(vals, clusters, "median", n_boot=200)
    assert s["lo"] <= s["est"] <= s["hi"] and s["n_clusters"] == 5
    # NaN values do not count: a cluster with no finite value is not a cluster of the summary
    s4 = ST.summary(np.where(np.arange(10) < 2, np.nan, vals), clusters, "median", n_boot=200)
    assert s4["n_clusters"] == 4 and s4["lo"] is None and s4["n"] == 8
    monkeypatch.setattr(ST, "MIN_CI_CLUSTERS", 6)
    assert ST.bootstrap_metric(clusters, lambda ix: dict(m=1.0), n_boot=50)["n_boot"] == 0
    assert ST.summary(vals, clusters, n_boot=50)["lo"] is None
    assert ST.summary(vals, clusters, n_boot=50, min_clusters=2)["lo"] is not None  # an explicit rule wins


def test_grouped_folds_partition_items_and_never_split_a_group():
    groups = ["d0"] * 3 + ["d1"] * 2 + ["d2"] * 4 + ["d3"] + ["d4"] * 2
    folds = ST.grouped_folds(groups, 3, seed=5)
    assert len(folds) == 3
    assert sorted(np.concatenate(folds).tolist()) == list(range(len(groups)))
    owner = {}
    for i, f in enumerate(folds):
        for j in f:
            assert owner.setdefault(groups[j], i) == i  # a group lies in one fold only
    assert [f.tolist() for f in ST.grouped_folds(groups, 3, seed=5)] == [f.tolist() for f in folds]
    assert len(ST.grouped_folds(groups, 50)) == 5  # at most one fold per group
    for k, g in ((1, groups), (4, ["only"] * 6)):  # fewer than two folds: one fold with every item
        (f,) = ST.grouped_folds(g, k)
        assert f.tolist() == list(range(len(g)))


# ------------------------------------------------------------------------------------------------ transforms


def _vol(seed=0, shape=(2, 32, 32)):
    v = (3.0 + 2.0 * np.random.default_rng(seed).random(shape)).astype(np.float32)
    v[:, :, :4] = 0  # no data
    return v


def test_apply_rejects_unknown_transforms():
    with pytest.raises(ValueError, match="unknown transform 'gain x2'.*gain x4.*noise x2"):
        T.apply("gain x2", _vol())


def test_intensity_maps_act_on_raw_intensity_and_requantize():
    v = _vol()
    d = v[:, :, 4:]
    raw = np.expm1(d.astype(np.float64))
    g4 = T.apply("gain x4", v)[:, :, 4:]
    assert np.allclose(g4, np.log1p(np.clip(np.round(raw * 4), 1, 65535)), atol=1e-6)
    dim = T.apply("gain x0.25", np.where(v > 0, np.float32(0.2), 0).astype(np.float32))
    assert np.all(dim[:, :, 4:] == np.float32(np.log1p(1.0)))  # a dimmer exposure is small, never "no data"
    sat = T.apply("gain x4", np.where(v > 0, np.float32(np.log1p(60000.0)), 0).astype(np.float32))
    assert np.all(sat[:, :, 4:] == np.float32(np.log1p(65535.0)))  # clipped to uint16
    g2 = T.apply("gamma 2", v)[:, :, 4:]
    assert np.expm1(g2.max()) == pytest.approx(np.round(raw.max()), rel=1e-5)  # gamma keeps the brightest voxel
    lc = T.apply("logc 0.5", v)[:, :, 4:]
    assert np.ptp(lc) < 0.6 * np.ptp(d) and abs(np.median(lc) - np.median(d)) < 0.05


def test_view_noise_has_a_floor():
    v = _vol()
    assert T.view_noise(np.zeros((1, 16, 16), np.float32)) == 1e-3
    few = np.zeros((1, 16, 16), np.float32)
    few[0, :2, :10] = np.linspace(2.0, 4.0, 20).reshape(2, 10)  # 20 data voxels: too few to estimate the noise
    assert T.view_noise(few) == pytest.approx(0.01 * 2.0)
    assert T.view_noise(np.where(v > 0, np.float32(4.0), 0).astype(np.float32)) == 1e-3  # flat: no noise, no range
    assert 0 < T.view_noise(v) < 1.0


def test_noise_is_seeded_scaled_and_keeps_no_data():
    v = _vol(shape=(4, 64, 64))
    a, b, c = T.apply("noise x2", v, seed=3), T.apply("noise x2", v, seed=3), T.apply("noise x2", v, seed=4)
    assert np.array_equal(a, b) and not np.array_equal(a, c)
    assert np.all(a[:, :, :4] == 0) and np.all(a[:, :, 4:] > 0)
    s2 = np.std(a - v)
    s4 = np.std(T.apply("noise x4", v, seed=3) - v)
    sig = T.view_noise(v)
    assert s2 == pytest.approx(sig * math.sqrt(3), rel=0.1) and s4 == pytest.approx(sig * math.sqrt(15), rel=0.1)
    assert np.array_equal(T.noise(1.0)(v), np.asarray(v, np.float32))  # factor 1: no added noise
    assert not np.array_equal(T.noise(2.0)(v, seed=-1), v)  # negative seeds are folded, not refused


def test_empty_views_have_nothing_to_find():
    v = _vol()
    d = v > 0
    e = T.empties(v)
    assert e["zeros"].dtype == np.float32 and not e["zeros"].any()
    assert np.all(e["flat"][d] == np.median(v[d])) and np.all(e["flat"][~d] == 0)
    assert np.all(e["dark"][~d] == 0) and np.all((e["dark"][d] > 0) & (e["dark"][d] < v[d]))
    q30 = np.quantile(np.expm1(v[d].astype(np.float64)), 0.3)
    assert np.all(np.expm1(e["saturated"][d]) <= np.round(q30) + 1e-3) and np.all(e["saturated"][~d] == 0)
    nothing = T.empties(np.zeros((1, 8, 8), np.float32))
    assert all(not x.any() for x in nothing.values())


# ------------------------------------------------------------------------------------------------ accuracy


def human_doc(view, fill="cortex", set_name="regions"):
    lab = np.full(view.volume.shape, L.class_id(fill), np.uint8)
    lab[..., : view.volume.shape[2] // 2] = L.BACKGROUND
    return L.Truth(view.id, lab, "human", set_name=set_name)


def tissue_model(name="half"):
    """Tissue in the right half of every view, as probabilities (the left half background)."""

    def fn(v, sp):
        p = np.zeros((2,) + v.shape, np.float32)
        p[0, :, :, : v.shape[2] // 2] = 0.9
        p[1, :, :, : v.shape[2] // 2] = 0.1
        p[0, :, :, v.shape[2] // 2 :] = 0.2
        p[1, :, :, v.shape[2] // 2 :] = 0.8
        return p

    return M.EvalModel(fn, TWO, name=name)


def items_for(subjects, fill="cortex", split="gold"):
    vs = [v for s in subjects for v in stack(s)]
    return A.truth_items([human_doc(v, fill) for v in vs], {v.id: v for v in vs}, "regions", split=split), vs


def test_truth_documents_must_name_a_loaded_view_of_the_same_shape():
    (v,) = stack(levels=(0,))
    with pytest.raises(KeyError, match="is not among the loaded views"):
        A.truth_items([human_doc(v)], {}, "regions")
    other = V.View("other", np.ones((16, 64, 64), np.float32), v.voxel_um, v.origin_um, 0, dict(v.meta))
    with pytest.raises(ValueError, match="shape"):
        A.truth_items([human_doc(v)], {v.id: other}, "regions")


def test_group_units_never_fall_back_to_views():
    (v,) = stack(levels=(0,))
    assert A.group_of(v, "subject") == "s0" and A.group_of(v, "donor") == "s0"
    assert A.group_of(v, "acquisition") == "s0|SYN|0|acq-s0"
    bare = V.View("bare", v.volume, v.voxel_um, meta={"donor": ""})
    assert A.group_of(bare, "donor") is None and A.group_of(bare, "subject") is None and A.group_of(bare, "acquisition") is None
    with pytest.raises(ValueError, match="group unit 'view'"):
        A.group_of(v, "view")
    one_donor = [V.View(f"v{i}", v.volume, v.voxel_um, meta=dict(donor="d", subject="d", acquisition=f"a{i}")) for i in range(3)]
    assert A.choose_groups(one_donor, "donor", 2) == ("acquisition", ["d|None|None|a0", "d|None|None|a1", "d|None|None|a2"])
    assert A.choose_groups(one_donor[:1], "donor", 2) == (None, None)
    assert A.choose_groups([bare, bare], "donor", 1) == (None, None)


def test_disjointness_cannot_be_checked_without_donors():
    items, vs = items_for(["s0"])
    anon = A.TruthItem(V.View("anon", vs[0].volume, vs[0].voxel_um, meta={}), items[0].truth)
    with pytest.raises(ValueError, match="cannot be checked"):
        A.check_disjoint(items, [anon])
    with pytest.raises(ValueError, match="cannot be checked"):
        A.accuracy(tissue_model(), items, tune_items=[anon], n_boot=5)


def test_accuracy_refuses_bad_settings_and_view_classifiers():
    items, _ = items_for(["s0"])
    with pytest.raises(ValueError, match="objective 'auc'"):
        A.accuracy(tissue_model(), items, objective="auc")
    with pytest.raises(ValueError, match="ci unit 'view'"):
        A.accuracy(tissue_model(), items, unit="view")
    view_clf = M.EvalModel(lambda v, sp: np.array([0.3, 0.7]), TWO, name="clf")
    with pytest.raises(ValueError, match="dense model"):
        A.accuracy(view_clf, items, n_boot=5)


def test_truth_classes_the_model_cannot_predict_are_excluded_and_counted():
    items, _ = items_for(["s0", "s1"], fill="white_matter")
    wm = L.class_id("white_matter")
    no_bg = M.EvalModel(lambda v, sp: np.zeros(v.shape, np.int32), ["cortex", "gray"], background=(), name="no-bg")
    r = A.accuracy(no_bg, items, n_boot=5, min_positives=1)
    ex = r["truth"]["excluded_voxels_by_class_id"]
    assert set(ex) == {wm, L.BACKGROUND} and ex[wm] > 0 and ex[L.BACKGROUND] > 0  # no tissue ancestor, no background class
    s = r["splits"]["gold"]
    assert s["status"] == "not run" and "no evaluated voxels" in s["reason"] and s["n_voxels"] == 0
    cortex_only = M.EvalModel(lambda v, sp: np.zeros(v.shape, np.int32), ["background", "cortex"], name="cortex-only")
    r2 = A.accuracy(cortex_only, items, n_boot=5, min_positives=1)
    assert r2["truth"]["excluded_voxels_by_class_id"] == {wm: ex[wm]}
    s2 = r2["splits"]["gold"]
    assert s2["summary"] == "no positives" and s2["positives"] == {"cortex": {"unit": "views", "n": 0}}
    assert s2["false_positives"]["foreground_fp_rate"] == 0.0 and s2["false_positives"]["views_with_fp"] == 0


def test_a_model_without_background_has_no_false_positive_counts():
    items, _ = items_for(["s0", "s1", "s2"])
    regions = M.EvalModel(lambda v, sp: np.zeros(v.shape, np.int32), ["cortex", "white_matter"], background=(), name="regions")
    s = A.accuracy(regions, items, n_boot=10, min_positives=1)["splits"]["gold"]
    assert s["false_positives"] is None and "foreground_fp_rate" not in s["ci"]["metrics"]
    assert all(e["false_positives"] is None for e in s["strata"].values())
    assert s["report"]["per_class"]["cortex"]["recall"] == 1.0


def test_metric_shortcuts_are_none_or_nan_where_undefined():
    assert A.cm_metrics(np.zeros((3, 3))) == dict(balanced_accuracy=None, macro_f1=None, mcc=None)
    assert A.mcc_or_none([[5, 0], [3, 0]]) is None  # constant prediction
    assert A.mcc_or_none([[5, 1], [1, 5]]) == pytest.approx(4 / 6)
    assert math.isnan(A.ap_from_histograms(np.zeros(8), np.ones(8)))  # no positives
    assert A.ap_from_histograms(np.r_[np.zeros(7), 3.0], np.r_[2.0, np.zeros(7)]) == 1.0
    ov = A.per_class_overlap(np.array([[4, 0], [0, 0]]), ["bg", "fg"])
    assert ov["fg"] == dict(iou=None, mcc_one_vs_rest=None) and ov["bg"]["iou"] == 1.0
    y, p = A._cat([], [])
    assert y.shape == (0,) and p.shape == (0, 0)


def test_cutoff_defaults_to_one_half_when_every_fold_is_undefined():
    grid = np.array([0.25, 0.5, 0.75])
    counts = [np.zeros((4, 3)) for _ in range(4)]  # no positives and no negatives anywhere
    assert A.choose_cutoff(counts, ["a", "b", "c", "d"], np.arange(4), grid, "mcc", 2, 0) == (0.5, 2)


def test_tuning_set_with_too_few_donors_does_not_choose_cutoffs():
    gold, _ = items_for(["g0", "g1", "g2"])
    tune, _ = items_for(["t0"], split="tune")
    r = A.accuracy(tissue_model(), gold, tune_items=tune, n_boot=5, min_positives=1, outer_k=3, inner_k=2)
    assert r["tuning"]["cutoffs"]["tissue"]["status"] == "not run" and r["tuning"]["group_unit"] is None
    assert r["splits"]["gold"]["cutoffs"]["tissue"]["status"] == "ok"  # falls back to nested CV within the split


# ------------------------------------------------------------------------------------------------ models


def test_eval_model_rejects_inconsistent_definitions_and_outputs():
    with pytest.raises(ValueError, match="at least one class"):
        M.EvalModel(lambda v, sp: 0, [])
    with pytest.raises(ValueError, match="density needs object classes"):
        M.EvalModel(lambda v, sp: 0, TWO, gate_quantity="density")
    with pytest.raises(ValueError, match="gate_quantity 'volume'"):
        M.EvalModel(lambda v, sp: 0, TWO, gate_quantity="volume")
    vol = np.ones((2, 4, 4), np.float32)
    out = M.EvalModel(lambda v, sp: np.array([1]), TWO).predict(vol, (1, 1, 1))
    assert out.kind == "view" and int(out.labels) == 1 and out.proba is None
    for bad, msg in (
        (2, "label 2 outside"),
        (np.array([0.5, 0.2, 0.3]), "3 values for 2 classes"),
        (np.full((2, 4, 4), 2), "labels outside 0..1"),
        (np.full((2, 4, 4), -1), "labels outside 0..1"),
    ):
        with pytest.raises(ValueError, match=msg):
            M.EvalModel(lambda v, sp, b=bad: b, TWO).predict(vol, (1, 1, 1))
    m = M.EvalModel(lambda v, sp: v > 0, TWO)  # boolean masks are labels
    assert m.predict(vol, (1, 1, 1)).labels.dtype == np.int32
    assert M.from_callable(lambda v, sp: 0, ["empty", "x"]).describe()["background"] == ["empty"]


def test_input_normalization_and_probabilities():
    assert not M.normalize_input(np.zeros((1, 4, 4), np.float32)).any()
    v = np.linspace(1.0, 5.0, 64, dtype=np.float32).reshape(1, 8, 8)
    n = M.normalize_input(v)
    assert n.min() < 0.05 and n.max() > 0.95
    one = M._to_proba(np.zeros((1, 1, 2, 2), np.float32))
    assert one.shape == (2, 2, 2) and np.allclose(one, 0.5)
    two = M._to_proba(np.array([[[0.0], [math.log(3.0)]]], np.float32))
    assert np.allclose(two[:, 0], [0.25, 0.75])
    raw = np.array([[[0.1], [0.2]]], np.float32)
    assert np.array_equal(M._to_proba(raw, already_proba=True), raw[0])


def test_resolve_specs():
    with pytest.raises(ValueError, match="builtin model 'nope'"):
        M.resolve("builtin:nope")
    with pytest.raises(ValueError, match="model spec 'tf:x'"):
        M.resolve("tf:x")
    assert M.resolve("python:anyzoom.checks.models:otsu_tissue").name == "otsu-tissue"
    with pytest.raises(TypeError, match="must return an EvalModel"):
        M.resolve("python:collections:OrderedDict")
    with pytest.raises(ValueError, match="model spec 'program:hier_cells'"):  # taken out in December 2026 (#646)
        M.resolve("program:hier_cells")
    assert M.constant(("background", "tissue", "empty"), 2).name == "constant-empty"


def test_train_run_adapter_needs_class_names_and_a_checkpoint(tmp_path):
    pytest.importorskip("torch")
    import yaml

    cfg = {"data": {"task": "none", "patch": [16, 64, 64]}, "model": {"name": "tiny3d"}, "run": {"name": "noclass"}}
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    with pytest.raises(ValueError, match="pass the class names"):
        M.resolve(f"torch-run:{tmp_path}")
    with pytest.raises(FileNotFoundError, match="no readable checkpoint"):
        M.resolve(f"torch-run:{tmp_path}", classes="background,nucleus_soma".split(","))


def test_onnx_adapter_needs_class_names(tmp_path):
    pytest.importorskip("onnxruntime")
    path = tmp_path / "m.onnx"
    path.write_bytes(b"not read before the class check")
    with pytest.raises(ValueError, match="pass the class names"):
        M.onnx_model(path)


# ------------------------------------------------------------------------------------------------ views


def test_view_groups_boxes_and_stack_keys():
    v = V.View(
        "v1", np.zeros((1, 4, 4), np.float32), (1.0, 2.0, 2.0), meta=dict(subject="s", shard="sh", tissue="wm", center_index=3)
    )
    assert v.group("view") == "v1" and v.group("subject") == "s" and v.group("donor") == "s"
    assert v.group("acquisition") == "s|None|None|None" and V.View("v2", v.volume, v.voxel_um).group() == "v2"
    with pytest.raises(ValueError, match="unknown group unit"):
        v.group("slab")
    assert v.box_um() is None and V.common_region(v, v) is None and not v.data_mask.any()
    assert v.stack_key == "sh|wm|3" and V.View("v3", v.volume, v.voxel_um, meta=dict(stack="k")).stack_key == "k"
    a, b = stack(levels=(0,))[0], stack(levels=(0,), center_um=(1000.0, 9000.0, 5000.0))[0]
    assert V.common_region(a, b) is None  # 4 mm apart along y: no overlap
    assert V.zoom_stacks([V.View("nolevel", v.volume, v.voxel_um)]) == []


@pytest.fixture(scope="module")
def bank(tmp_path_factory):
    """Real manifest rows of two held-out zoom stacks per split (all their levels) with synthetic arrays; one row's
    manifest split column is forged to 'train' (splits.json must still decide)."""
    rows = S.read_manifest_csv_gz(ROOT / "snapshot-bank" / "v1" / "manifest.csv.gz")
    keep = []
    for sp in ("heldout_subject", "heldout_slab"):
        stacks = []
        for r in rows:
            k = (r["shard"], r["tissue"], r["center_index"])
            if r["split"] == sp and (k in stacks or len(stacks) < 2):
                if k not in stacks:
                    stacks.append(k)
                keep.append(dict(r))
    keep[0]["split"] = "train"
    d = tmp_path_factory.mktemp("bank")
    rng = np.random.default_rng(0)
    arrays = {}
    for r in keep:
        arrays.setdefault(r["shard"], {})[r["array_key"]] = (3.0 + rng.random((16, 128, 128))).astype(np.float16)
    sums = []
    for sh, arrs in arrays.items():
        p = d / sh
        p.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(p, **arrs)
        sums.append(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {sh}")
    (d / "SHA256SUMS").write_text("\n".join(sums) + "\n")
    S.write_manifest_csv_gz(keep, d / "manifest.csv.gz")
    return d, keep, arrays


def test_load_bank_takes_the_split_from_splits_json_and_limits_stacks(bank):
    d, keep, arrays = bank
    kw = dict(manifest=str(d / "manifest.csv.gz"), sha256sums=str(d / "SHA256SUMS"))
    vs = V.load_bank(d, **kw)
    assert len(vs) == len(keep) and {v.meta["split"] for v in vs} == {"heldout_subject", "heldout_slab"}
    forged = next(v for v in vs if v.id == keep[0]["view_id"])
    assert forged.meta["split"] == "heldout_subject"  # not the forged manifest column
    r0 = keep[0]
    assert forged.volume.dtype == np.float32 and np.array_equal(
        forged.volume, arrays[r0["shard"]][r0["array_key"]].astype(np.float32)
    )
    assert forged.voxel_um == (float(r0["voxel_z_um"]), float(r0["voxel_y_um"]), float(r0["voxel_x_um"]))
    assert forged.origin_um == (float(r0["origin_z_um"]), float(r0["origin_y_um"]), float(r0["origin_x_um"]))
    assert forged.level == int(r0["level"])
    one = V.load_bank(d, splits=("heldout_slab",), max_stacks=1, **kw)
    assert one and len(V.zoom_stacks(one)) == 1 and {v.meta["split"] for v in one} == {"heldout_slab"}
    lv = sorted({int(r["level"]) for r in keep})[:2]
    assert {v.level for v in V.load_bank(d, levels=lv, **kw)} == set(lv)
    assert V.load_bank(d, stains=("NO_SUCH_STAIN",), **kw) == []


def test_load_bank_verifies_shards(bank, tmp_path):
    d, keep, _ = bank
    bad = tmp_path / "SHA256SUMS"
    bad.write_text("".join(f"{'0' * 64}  {line.split()[1]}\n" for line in (d / "SHA256SUMS").read_text().splitlines()))
    with pytest.raises(ValueError, match="sha256"):
        V.load_bank(d, manifest=str(d / "manifest.csv.gz"), sha256sums=str(bad))
    assert len(V.load_bank(d, manifest=str(d / "manifest.csv.gz"), sha256sums=str(bad), verify=False)) == len(keep)


def test_cli_runs_on_a_bank_directory(bank, tmp_path):
    d, keep, _ = bank
    out = tmp_path / "rep"
    args = [
        "run",
        "--model",
        "builtin:otsu-tissue",
        "--bank-dir",
        str(d),
        "--manifest",
        str(d / "manifest.csv.gz"),
        "--families",
        "scale,empty",
        "--n-boot",
        "10",
        "--max-stacks",
        "1",
        "--split",
        "heldout_subject",
        "--out",
        str(out),
    ]
    with pytest.raises(ValueError, match="sha256"):  # the committed v1 SHA256SUMS does not list them
        main(args)
    assert main(args + ["--no-verify", "--name", "otsu-on-bank"]) == 0
    rep = json.loads((out / "report.json").read_text())
    assert rep["model"]["name"] == "otsu-on-bank" and rep["data"]["source"].startswith(
        "snapshot bank v1 shards (heldout_subject)"
    )
    assert rep["data"]["n_views"] == sum(
        1
        for r in keep
        if r["split"] in ("heldout_subject", "train")
        and (r["shard"], r["tissue"], r["center_index"]) == (keep[0]["shard"], keep[0]["tissue"], keep[0]["center_index"])
    )
    assert rep["families"]["scale"]["status"] == "ok" and rep["data"]["splits"] == {"heldout_subject": rep["data"]["n_views"]}
    assert set(rep["data"]["files"]) == {"manifest", "splits"}


# ------------------------------------------------------------------------------------------------ consistency


def test_ratio_helpers_and_kappa():
    assert K._ratio(0, 3) is None and K._ratio(None, 1) is None and K._ratio(2, 3) == 1.5
    assert math.isnan(K.log2_ratio(0, 0)) and math.isnan(K.log2_ratio(None, 1))
    assert K.log2_ratio(0, 5) == K.LOG2_CAP and K.log2_ratio(5, 0) == -K.LOG2_CAP and K.log2_ratio(2, 8) == 2.0
    assert K.log2_ratio(1, 2**20) == K.LOG2_CAP
    assert K._kappa(np.zeros(0), np.zeros(0)) is None and K._kappa(np.ones(4), np.ones(4)) == 1.0
    assert K._kappa(np.array([1, 0, 1, 0]), np.array([0, 1, 0, 1])) == -1.0
    m = np.zeros((1, 6, 6), bool)
    m[0, 1, 1] = m[0, 4, 4] = True
    assert K.objects(m) == 2 and K.objects(np.zeros((1, 3, 3), bool)) == 0
    assert np.array_equal(K.resample_mask(m, m.shape), m)


def test_class_pairs_take_same_names_and_the_class_map():
    a = M.EvalModel(lambda v, sp: 0, ["background", "tissue", "cortex"])
    b = M.EvalModel(lambda v, sp: 0, ["bg", "tissue", "gray"], background=["bg"])
    assert K.class_pairs(a, b) == [("tissue", "tissue")]
    assert K.class_pairs(a, b, {"cortex": "gray", "tissue": "tissue", "x": "gray"}) == [("tissue", "tissue"), ("cortex", "gray")]


def view_classifier(name="clf", top=lambda sp: 1):
    return M.EvalModel(lambda v, sp: np.eye(2)[top(sp)], ["empty", "cortex"], name=name)


def test_families_with_no_views_or_references_are_not_run():
    run = K.Runner(M.otsu_tissue())
    assert K.contrast_consistency(run, [], n_boot=5)["status"] == "not run"
    assert K.empty_behavior(run, [], kinds=(), n_boot=5)["status"] == "not run"
    assert K.overview(run, [], n_boot=5)["status"] == "not run"
    assert K.scale_consistency(run, V.zoom_stacks(stack(levels=(0,))), n_boot=5)["status"] == "not run"
    r = K.reference_agreement(run, [], stack(), n_boot=5)
    assert r["status"] == "not run" and r["reason"] == "no reference models given"


def test_view_classifiers_in_the_consistency_families():
    vs = stack("s0") + stack("s1")
    clf = K.Runner(view_classifier())
    co = K.contrast_consistency(clf, vs, n_boot=20)
    assert co["status"] == "ok" and all(t["same_top"]["est"] == 1.0 and t["tv"]["est"] == 0.0 for t in co["transforms"].values())
    em = K.empty_behavior(clf, vs, kinds=("zeros", "flat"), n_boot=20)
    assert em["empties"]["zeros"]["top_classes"] == {"cortex": 4} and em["worst_synthetic_fg"] == 1.0
    ov = K.overview(clf, vs, n_boot=20)
    assert ov["status"] == "ok" and all(a["nonempty"]["est"] == 1.0 for a in ov["by_level"].values())
    ref = K.reference_agreement(clf, [K.Runner(view_classifier("other", lambda sp: 0)), K.Runner(M.otsu_tissue())], vs, n_boot=20)
    assert ref["references"]["other"]["same_top"]["est"] == 0.0
    mism = ref["references"]["otsu-tissue"]
    assert mism["status"] == "not run" and mism["skipped_kind_mismatch"] == len(vs) and "cannot be compared" in mism["reason"]
    html = R.render_html(
        R.build(clf.model, R.data_summary(vs, "synthetic", {}), dict(contrast=co, empty=em, reference=ref, overview=ov))
    )
    assert "same class (share)" in html and "dense and view outputs cannot be compared" in html


def test_strata_agreement_of_a_dense_model_reads_the_center():
    vs = [v for v in V.load_public_sample() if v.level == 3]  # 3 stains x 7 strata
    tissues = list(S.TISSUES)
    const = M.EvalModel(lambda v, sp: np.full(v.shape, tissues.index("white_matter"), np.int32), tissues, name="wm")
    r = K.strata_agreement(K.Runner(const), vs, n_boot=10)
    assert r["status"] == "ok" and r["report"]["per_class"]["white_matter"]["recall"] == 1.0
    assert K._center_label(np.arange(27).reshape(3, 3, 3) % 2, (1.0, 1.0, 1.0), 2, box_um=0.0) == 1


# ------------------------------------------------------------------------------------------------ report


def test_clean_fmt_and_ci_formatting():
    assert R.clean({1: (np.int64(2), np.float32(np.nan)), "a": np.array([1.5, np.inf]), "b": np.bool_(True)}) == {
        "1": [2, None],
        "a": [1.5, None],
        "b": True,
    }
    assert [R.fmt(x) for x in (None, True, 3, 0.5, 0.0, 12345.0, 0.0004, "s")] == [
        "-",
        "yes",
        "3",
        "0.500",
        "0.000",
        "1.23e+04",
        "4.00e-04",
        "s",
    ]
    assert R.ci(None) == "-" and R.ci(dict(est=None)) == "-"
    assert R.ci(dict(est=0.5, lo=None, n_clusters=1)) == "0.500 (no CI: 1 cluster)"
    assert R.ci(dict(est=0.5, lo=None)) == "0.500 (no CI)"
    assert R.ci(dict(est=0.5, lo=0.25, hi=0.75), nd=2) == "0.50 [0.25, 0.75]"


def test_paths_are_made_shareable(tmp_path, monkeypatch):
    monkeypatch.setenv("ANYZOOM_WORK", str(tmp_path / "work"))
    assert R.rel_path(str(ROOT / "docs" / "x.md")) == "docs/x.md"
    assert R.rel_path(str(tmp_path / "work" / "runs" / "a")) == "$ANYZOOM_WORK/runs/a"
    assert R.rel_path(str(pathlib.Path.home() / "w" / "x")) == "~/w/x" or pathlib.Path.home() == pathlib.Path("/")
    assert R.rel_path("/srv/data/bank/v1") == ".../bank/v1"
    assert R.sha256_file(None) is None and R.sha256_file(tmp_path / "missing") is None
    (tmp_path / "f").write_bytes(b"abc")
    assert R.sha256_file(tmp_path / "f") == hashlib.sha256(b"abc").hexdigest()


def test_default_notes_cover_train_views_few_clusters_and_no_accuracy():
    notes = R.default_notes(
        dict(train_views=3, n_views=5, n_acquisitions=2, n_donors=1, source="public-sample.npz"),
        {"strata": {"status": "ok"}, "accuracy": {"status": "not run", "reason": "no annotations"}},
    )
    text = " ".join(notes)
    assert "3 of the 5 views are from the train split" in text and "Only 2 acquisitions" in text
    assert "1 donor:" in text and "single middle planes" in text and "heuristic labels" in text
    assert "No accuracy is reported: no annotations." in text
    assert R.default_notes(dict(n_views=9, n_acquisitions=9, n_donors=4, source="bank"), {"accuracy": {"status": "ok"}}) == []


def test_not_run_families_render_in_the_card_and_page():
    vs = stack("s0")
    fam = {k: dict(status="not run", reason=f"{k} reason") for k in ("scale", "contrast", "empty", "reference", "strata")}
    fam["accuracy"] = dict(status="not run", reason="no annotations")
    rep = R.build(M.otsu_tissue(), R.data_summary(vs, "synthetic", {}), fam)
    card, html = R.render_card(rep), R.render_html(rep)
    assert "No consistency family was run." in card and "No bootstrap intervals." in card
    for k in ("scale", "contrast", "empty", "reference", "strata"):
        assert f"not run ({k} reason)" in card and f"Not run: {k} reason" in html
    assert "Not run: no annotations." in card
    with pytest.raises(ValueError, match="missing: \\['overview', 'empty', 'contrast', 'scale'\\]"):
        R.gate_content(rep)
    assert R.dot_interval_svg([("a", None, None, None, "")], 0, 1) == ""


def test_accuracy_rendering_of_not_run_and_below_minimum_splits():
    items, vs = items_for(["s0", "s1", "s2", "s3"])
    acc = A.accuracy(tissue_model(), items, n_boot=10, min_positives=1000, outer_k=3, inner_k=2)
    s = acc["splits"]["gold"]
    assert s["summary"] == "below minimum" and "balanced_accuracy" not in s["report"] and "fewer than 1000" in s["summary_note"]
    acc["splits"]["held"] = dict(
        n_items=2, status="not run", reason="no evaluated voxels map to model classes", ci_unit="donor", ci_unit_requested="donor"
    )
    rep = R.build(tissue_model(), R.data_summary(vs, "synthetic", {}), dict(accuracy=acc))
    card, html = R.render_card(rep), R.render_html(rep)
    assert "| held | 2 | not run: no evaluated voxels map to model classes |" in card
    assert "fewer than 1000 positives" in card and "accuracy (gold) resamples donors" in card
    assert "Not run: no evaluated voxels map to model classes" in html and "callout" in html
    one = A.accuracy(tissue_model(), items_for(["solo"])[0], n_boot=10, min_positives=1)["splits"]["gold"]
    assert one["ci_unit"] is None and one["n_clusters"] == 0 and "no CI" in one["ci_note"]
    rep1 = R.build(tissue_model(), R.data_summary(vs, "synthetic", {}), dict(accuracy=dict(acc, splits=dict(gold=one))))
    assert "has no CI" in R.render_card(rep1) and "(no CI)" in R.render_card(rep1)


def test_accuracy_page_shows_merged_backgrounds_exclusions_strata_and_tuned_cutoffs():
    gold, vs = items_for(["g0", "g1", "g2"])
    tune, _ = items_for(["t0", "t1", "t2"], split="tune")
    wm, _ = items_for(["w0"], fill="white_matter")
    two_bg = M.EvalModel(tissue_model().fn, ["background", "empty"], background=("background", "empty"), name="two-bg")
    assert A.eval_classes(two_bg)[0] == ["background"]  # no foreground left: per-class only
    m = M.EvalModel(
        lambda v, sp: np.concatenate([tissue_model().fn(v, sp), np.zeros((1,) + v.shape, np.float32)]),
        ["background", "cortex", "empty"],
        name="merged",
    )
    acc = A.accuracy(m, gold + wm, tune_items=tune, n_boot=10, min_positives=1, outer_k=3, inner_k=2)
    assert acc["settings"]["merged_background"] == ["empty"] and acc["tuning"]["cutoffs"]["cortex"]["status"] == "ok"
    cut = acc["splits"]["gold"]["cutoffs"]["cortex"]
    assert (
        cut["status"] == "ok"
        and "tuning set" in cut["how"]
        and cut["cutoff"] == acc["tuning"]["cutoffs"]["cortex"]["final_cutoff"]
    )
    acc["splits"]["gold"]["cutoffs"]["extra"] = dict(status="not run", reason="too few groups")
    strata = K.strata_agreement(
        K.Runner(M.EvalModel(lambda v, sp: np.eye(7)[1], list(S.TISSUES), name="c")), V.load_public_sample()[:21], n_boot=10
    )
    html = R.render_html(R.build(m, R.data_summary(vs, "synthetic", {}), dict(accuracy=acc, strata=strata)))
    assert "Background classes merged for evaluation: empty" in html and "excluded" in html
    assert "cutoff chosen by nested group-wise CV on the tuning set" in html and "too few groups" in html
    assert "Lenient agreement" in html


def test_gate_content_refuses_view_classifiers(tmp_path):
    vs = stack("s0") + stack("s1")
    clf = K.Runner(view_classifier())
    fam = dict(
        scale=K.scale_consistency(clf, V.zoom_stacks(vs), n_boot=5),
        contrast=K.contrast_consistency(clf, vs, n_boot=5),
        empty=K.empty_behavior(clf, vs, n_boot=5),
        overview=K.overview(clf, vs, n_boot=5),
    )
    rep = R.build(clf.model, R.data_summary(vs, "synthetic", {}), fam)
    with pytest.raises(ValueError, match="view classifiers"):
        R.gate_content(rep)
    path = tmp_path / "content.json"
    R.merge_gate_content(path, "a", {"pass": True})
    R.merge_gate_content(path, "b", {"pass": np.float32(0.5)})
    assert json.loads(path.read_text()) == {"a": {"pass": True}, "b": {"pass": 0.5}}


# ------------------------------------------------------------------------------------------------ CLI


def test_cli_argument_errors(tmp_path):
    out = str(tmp_path / "o")
    with pytest.raises(SystemExit, match="unknown families \\['speed'\\]"):
        main(["run", "--model", "builtin:constant", "--synthetic", "1", "--families", "scale,speed", "--out", out])
    with pytest.raises(SystemExit, match="no views selected"):
        main(["run", "--model", "builtin:constant", "--public-sample", "--stains", "NOPE", "--families", "scale", "--out", out])
    with pytest.raises(SystemExit):  # argparse: one data source only
        main(["run", "--model", "builtin:constant", "--synthetic", "1", "--public-sample", "--out", out])
    from anyzoom.checks.__main__ import _levels, _map, _truths

    assert _levels("") is None and _levels("0-2,5") == [0, 1, 2, 5] and _map("a=b,c=d=e") == {"a": "b", "c": "d=e"}
    doc = tmp_path / "one"
    f = str(L.write_truth(human_doc(stack(levels=(0,))[0]), doc))
    assert _truths([f]) == [f] and _truths([str(doc)]) == [f] and _truths(None) == []


def test_cli_gate_content_needs_a_model_id_and_the_gate_families(tmp_path):
    out, content = tmp_path / "rep", tmp_path / "content.json"
    base = ["run", "--model", "builtin:otsu-tissue", "--synthetic", "2", "--levels", "0-1", "--n-boot", "5", "--out", str(out)]
    with pytest.raises(SystemExit, match="--gate-content needs --gate-model-id"):
        main(base + ["--families", "scale", "--gate-content", str(content)])
    assert not out.exists()  # refused before evaluating anything
    with pytest.raises(SystemExit, match="gate content needs the overview, empty, contrast and scale families"):
        main(base + ["--families", "scale", "--gate-content", str(content), "--gate-model-id", "m"])
    assert not content.exists()


def test_cli_gate_subcommand_maps_a_report(tmp_path, capsys):
    out, content = tmp_path / "rep", tmp_path / "content.json"
    assert (
        main(
            [
                "run",
                "--model",
                "builtin:otsu-tissue",
                "--synthetic",
                "3",
                "--levels",
                "0-1",
                "--n-boot",
                "10",
                "--families",
                "scale,contrast,empty",
                "--out",
                str(out),
            ]
        )
        == 0
    )
    capsys.readouterr()
    assert main(["gate", str(out / "report.json"), "--content", str(content), "--model-id", "otsu_cli"]) == 0
    line = capsys.readouterr().out.strip()
    entry = json.loads(content.read_text())["otsu_cli"]
    assert line.endswith("-> " + ("pass" if entry["pass"] else "fail"))
    assert json.loads(line.split(" -> ")[0]) == {k: v["pass"] for k, v in entry["gates"].items()}


# ------------------------------------------------------------------------------------------------ truth files


def test_a_truth_file_comes_back_as_written(tmp_path):
    lab = np.zeros((2, 3, 4), np.uint8)
    lab[0], lab[1, 0] = L.class_id("nucleus_soma"), L.UNKNOWN
    inst = np.arange(24).reshape(2, 3, 4)
    t = L.Truth("bank-v1/000123", lab, "human", set_name="cells", instances=inst, annotator="a1")
    p = L.write_truth(t, tmp_path)
    back = L.read_truth(p)
    assert p.name == "bank-v1_000123.npz" and back.content_hash() == t.content_hash()
    assert (back.instances == inst).all() and (back.view, back.set_name, back.annotator) == (t.view, "cells", "a1")
    assert not back.evaluated()[1].any()  # unknown is not evaluated
    with pytest.raises(L.TruthError, match="another view"):
        L.write_truth(L.Truth("bank-v1_000123", lab, "human"), tmp_path)


def test_what_cannot_be_truth_is_refused(tmp_path):
    v = stack(levels=(0,))[0]
    lab = human_doc(v).labels
    for source in ("pseudo", "program", "model"):
        with pytest.raises(L.TruthError, match="never evaluation truth"):
            A.truth_items([L.Truth(v.id, lab, source)], {v.id: v}, "regions")
    with pytest.raises(L.TruthError, match="unknown class ids \\[99\\]"):
        L.Truth(v.id, np.full(lab.shape, 99), "human").evaluated()
    for odd in (258, 1.7):  # as uint8 these would be the classes 2 and 1
        with pytest.raises(L.TruthError, match="unknown class ids"):
            L.write_truth(L.Truth(v.id, np.full(lab.shape, odd), "human"), tmp_path)
    with pytest.raises(TypeError):
        L.Truth(v.id, lab)  # who made it must be said
    with pytest.raises(L.TruthError, match="label set 'regions', not 'cells'"):
        A.truth_items([human_doc(v)], {v.id: v}, "cells")
    np.savez(tmp_path / "x.npz", labels=lab)
    with pytest.raises(L.TruthError, match="not a truth file"):
        L.read_truth(tmp_path / "x.npz")


def test_gate_thresholds_come_with_the_package_or_from_a_registry(tmp_path):
    g = R.load_gates()
    assert set(g) == {"empty", "intensity", "levels"}
    (tmp_path / "registry.json").write_text(json.dumps({"models": [], "gates": {"empty": {}}}))
    assert R.load_gates(tmp_path / "registry.json") == {"empty": {}}
