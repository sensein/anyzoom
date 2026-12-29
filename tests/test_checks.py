"""Evaluation harness (issue #16) on synthetic volumes with known answers and on the committed public sample
(snapshot-bank/v1/public-sample.npz). CPU only, no network, no bank shards."""

import math

import numpy as np
import pytest

from anyzoom.checks import consistency as K
from anyzoom.checks import models as M
from anyzoom.checks import snapshot
from anyzoom.checks import stats as ST
from anyzoom.checks import truth as L
from anyzoom.checks import views as V


def syn_stacks(n=4, levels=(0, 1, 2), edge=-100.0, **kw):
    out = []
    for s in range(n):
        out += V.synthetic_stack(
            levels=levels, seed=s, subject=f"syn{s}", center_um=(1000.0, 5000.0 + 3000 * s, 5000.0), edge_offset_um=edge, **kw
        )
    return out


class SceneOracle:
    """A model that marks the voxel holding each true blob center of the synthetic scene. It needs the view's origin,
    which the model interface does not pass, so tests hand it over through a lookup by voxel size."""

    def __init__(self, views, density=20000.0):
        self.by_sp = {tuple(round(s, 4) for s in v.voxel_um): v for v in views}
        self.density = density

    def __call__(self, vol, sp):
        v = self.by_sp[tuple(round(s, 4) for s in sp)]
        o, d, n = (np.asarray(x, float) for x in (v.origin_um, v.voxel_um, vol.shape))
        seed = int(v.meta["subject"][3:])
        pts = V._scene_blobs(o, o + n * d, self.density, seed)
        pts = pts[pts[:, 2] >= v.meta["edge_x_um"]]
        lab = np.zeros(vol.shape, np.int32)
        idx = np.floor((pts - o) / d).astype(int)
        lab[tuple(idx.T)] = 1
        return lab


# ------------------------------------------------------------------------------------------------ views


def test_common_region_maps_the_same_physical_box():
    a, b = V.synthetic_stack(levels=(0, 1), seed=0)
    ra, rb = V.common_region(a, b)
    assert [s.stop - s.start for s in ra] == [16, 128, 128]  # the finer view lies inside the coarser one
    assert [s.stop - s.start for s in rb] == [8, 64, 64]
    lo_a = np.asarray(a.origin_um) + [s.start * d for s, d in zip(ra, a.voxel_um)]
    lo_b = np.asarray(b.origin_um) + [s.start * d for s, d in zip(rb, b.voxel_um)]
    assert np.allclose(lo_a, lo_b, atol=max(b.voxel_um))


def test_public_sample_loads_as_21_complete_zoom_stacks():
    vs = V.load_public_sample()
    assert len(vs) == 147 and all(v.volume.shape == (1, 128, 128) and v.volume.dtype == np.float32 for v in vs)
    st = V.zoom_stacks(vs)
    assert len(st) == 21 and all(list(s["levels"]) == list(range(7)) for s in st)
    a, b = st[0]["levels"][0], st[0]["levels"][1]
    assert np.allclose(a.meta["center_x_um"], b.meta["center_x_um"])
    ra, rb = V.common_region(a, b)  # planes: z taken whole, y / x intersected
    assert rb[1].stop - rb[1].start == pytest.approx(64, abs=2) and ra[2].stop - ra[2].start == 128
    assert {v.group("acquisition") for v in vs}.__len__() == 3


# ------------------------------------------------------------------------------------------------ models


def test_eval_model_normalizes_every_output_kind():
    vol = np.ones((2, 4, 4), np.float32)
    dense_p = M.EvalModel(lambda v, sp: np.stack([1 - v * 0.2, v * 0.2]), ["background", "tissue"]).predict(vol, (1, 1, 1))
    assert dense_p.kind == "dense" and dense_p.labels.max() == 0 and dense_p.proba.shape == (2, 2, 4, 4)
    dense_l = M.EvalModel(lambda v, sp: np.ones(v.shape, np.int64), ["background", "tissue"]).predict(vol, (1, 1, 1))
    assert dense_l.kind == "dense" and dense_l.labels.min() == 1
    view = M.EvalModel(lambda v, sp: np.array([0.2, 0.7, 0.1]), ["a", "b", "empty"]).predict(vol, (1, 1, 1))
    assert view.kind == "view" and int(view.labels) == 1
    m = M.EvalModel(lambda v, sp: np.zeros((3, 3)), ["background", "tissue"])
    with pytest.raises(ValueError, match="does not fit"):
        m.predict(vol, (1, 1, 1))
    with pytest.raises(ValueError, match="integer labels"):
        M.EvalModel(lambda v, sp: v, ["background", "tissue"]).predict(vol, (1, 1, 1))
    assert M.EvalModel(lambda v, sp: 0, ["background", "cortex", "empty"]).foreground == ["cortex"]


# ------------------------------------------------------------------------------------------------ 1. scale


def test_scale_consistency_passes_scale_aware_and_flags_voxel_scale_models():
    vs = syn_stacks(levels=(0, 1))
    for v in vs:
        v.meta["edge_x_um"] = 5000.0 - 100.0
    stacks = V.zoom_stacks(vs)
    oracle = M.EvalModel(SceneOracle(vs), ["background", "nucleus_soma"], name="oracle", object_classes=["nucleus_soma"])
    good = K.scale_consistency(K.Runner(oracle), stacks, n_boot=200)
    assert good["status"] == "ok" and good["kind"] == "consistency" and good["n_stacks"] == 4
    p = good["pairs"]["0-1"]
    assert abs(p["density_log2_ratio"]["nucleus_soma"]["est"]) < 0.25  # same objects per mm^3 at both levels
    assert p["in_range"]["est"] == 1.0
    bad = K.scale_consistency(K.Runner(M.voxel_blobs()), stacks, n_boot=200)["pairs"]["0-1"]
    assert bad["density_log2_ratio"]["nucleus_soma"]["est"] < -0.8  # a fixed voxel scale loses objects
    assert bad["in_range"]["est"] < 0.5


def test_scale_consistency_regions_iou_and_fractions(monkeypatch):
    stacks = V.zoom_stacks(syn_stacks(levels=(0, 1, 2), edge=-100.0))
    r = K.scale_consistency(K.Runner(M.otsu_tissue()), stacks, n_boot=200)
    for key in ("0-1", "1-2", "0-2"):
        assert r["pairs"][key]["iou"]["tissue"]["est"] > 0.95
        assert r["pairs"][key]["abs_fraction_diff"]["tissue"]["est"] < 0.05
    assert r["adjacent"]["n"] == 8 and r["adjacent"]["n_clusters"] == 4
    ci = r["pairs"]["0-1"]["log2_ratio"]  # 4 acquisitions: fewer than 5 clusters, estimate only
    assert ci["est"] is not None and ci["lo"] is None and ci["hi"] is None and ci["n_clusters"] == 4
    monkeypatch.setattr(ST, "MIN_CI_CLUSTERS", 2)  # the interval itself, as it is computed from 5 clusters on
    ci = K.scale_consistency(K.Runner(M.otsu_tissue()), stacks, n_boot=200)["pairs"]["0-1"]["log2_ratio"]
    assert ci["lo"] <= ci["est"] <= ci["hi"]


def test_scale_consistency_view_classifier_same_center_same_answer():
    stacks = V.zoom_stacks(syn_stacks(n=2, levels=(0, 1, 2)))
    flip = M.EvalModel(lambda v, sp: np.array([1.0, 0.0]) if sp[2] < 3 else np.array([0.0, 1.0]), ["cortex", "empty"])
    r = K.scale_consistency(K.Runner(flip), stacks, n_boot=100)
    assert r["pairs"]["1-2"]["same_top"]["est"] == 1.0 and r["pairs"]["0-1"]["same_top"]["est"] == 0.0
    assert r["pairs"]["0-1"]["tv"]["est"] == pytest.approx(1.0)


def test_scale_consistency_on_public_sample_runs_every_level():
    vs = V.load_public_sample()
    r = K.scale_consistency(K.Runner(M.otsu_tissue()), V.zoom_stacks(vs), n_boot=100)
    assert r["status"] == "ok" and r["n_stacks"] == 21
    assert set(r["pairs"]) >= {f"{a}-{a + 1}" for a in range(6)}
    assert all(math.isfinite(row["iou"]["tissue"]) for row in r["rows"])


# ------------------------------------------------------------------------------------------------ 2. contrast


def fixed_threshold(t=5.0):
    """A model with an absolute log-intensity threshold: not contrast invariant (negative control)."""
    return M.EvalModel(lambda v, sp: ((v > t) & (v > 0)).astype(np.int32), ["background", "tissue"], name="fixed")


def test_contrast_consistency_separates_invariant_and_fixed_threshold_models():
    vs = syn_stacks(n=3, levels=(0, 1))
    good = K.contrast_consistency(K.Runner(M.otsu_tissue()), vs, n_boot=100)
    assert good["status"] == "ok" and set(good["transforms"]) == {
        "gain x0.25",
        "gain x4",
        "gamma 0.5",
        "gamma 2",
        "logc 0.5",
        "logc 2",
        "noise x2",
        "noise x4",
    }
    for name in ("gain x0.25", "gain x4", "gamma 2", "logc 2"):
        assert good["transforms"][name]["iou"]["tissue"]["est"] > 0.95, name
        assert good["transforms"][name]["in_range"]["est"] == 1.0
    bad = K.contrast_consistency(K.Runner(fixed_threshold()), vs, names=["gain x0.25", "gain x4"], n_boot=100)
    assert bad["transforms"]["gain x0.25"]["gate_iou_min"] < 0.5  # tissue drops below the fixed threshold
    assert bad["transforms"]["gain x0.25"]["share_iou_ok"]["est"] == 0.0


def test_transforms_keep_no_data_and_are_monotone():
    from anyzoom.checks import transforms as T

    rng = np.random.default_rng(0)
    v = (3.0 + rng.random((2, 32, 32))).astype(np.float32)
    v[:, :, :4] = 0
    for name in list(T.INTENSITY) + list(T.NOISE):
        t = T.apply(name, v, seed=1)
        assert t.shape == v.shape and np.all(t[:, :, :4] == 0) and np.all(t[:, :, 4:] > 0), name
        if name in T.INTENSITY:  # monotone (up to uint16 quantization)
            a, b = v[:, :, 4:].ravel(), t[:, :, 4:].ravel()
            o = np.argsort(a)
            assert np.all(np.diff(b[o]) >= -1e-6), name
    e = T.empties(v)
    assert set(e) == {"zeros", "flat", "dark", "saturated"} and not e["zeros"].any()
    assert np.ptp(e["flat"][:, :, 4:]) == 0


# ------------------------------------------------------------------------------------------------ 3. empty views


def test_empty_behavior_flags_a_model_that_always_finds_something():
    vs = syn_stacks(n=2, levels=(0,))
    ok = K.empty_behavior(K.Runner(M.log_blobs()), vs, kinds=("zeros", "flat"), n_boot=50)
    assert ok["status"] == "ok" and ok["worst_synthetic_fg"] <= 0.001
    bad = K.empty_behavior(K.Runner(M.constant()), vs, n_boot=50)
    assert bad["worst_synthetic_fg"] == 1.0 and bad["empties"]["zeros"]["share_over"]["est"] == 1.0


def test_empty_behavior_uses_the_real_empty_stratum_of_the_public_sample():
    vs = V.load_public_sample()
    r = K.empty_behavior(K.Runner(M.otsu_tissue()), vs, kinds=("zeros",), n_boot=50, max_views=10)
    real = r["empties"]["stratum:empty"]
    assert real["n"] == 21 and 0.0 <= real["fg"]["est"] <= 1.0  # 3 stains x 7 levels of the 'empty' stratum


# ------------------------------------------------------------------------------------------------ 4. references


def test_reference_agreement_is_labeled_consistency_and_matches_itself():
    vs = syn_stacks(n=2, levels=(0, 1))
    run = K.Runner(M.otsu_tissue())
    r = K.reference_agreement(run, [K.Runner(M.otsu_tissue()), K.Runner(fixed_threshold(7.5))], vs, n_boot=50)
    assert r["kind"] == "consistency" and "not accuracy" in r["note"]
    same = r["references"]["otsu-tissue"]
    assert same["fg_dice"]["est"] == 1.0 and same["fg_kappa"]["est"] == 1.0 and same["class_pairs"] == [["tissue", "tissue"]]
    assert r["references"]["fixed"]["fg_dice"]["est"] < 0.5


def test_reference_agreement_objects_against_the_scene():
    vs = syn_stacks(n=2, levels=(0,))
    for v in vs:
        v.meta["edge_x_um"] = 5000.0 - 100.0
    oracle = M.EvalModel(SceneOracle(vs), ["background", "nucleus_soma"], name="oracle", object_classes=["nucleus_soma"])
    r = K.reference_agreement(K.Runner(M.voxel_blobs()), [K.Runner(oracle)], vs, n_boot=50)
    ob = r["references"]["oracle"]["objects"]["nucleus_soma~nucleus_soma"]
    assert ob["f1"]["est"] is not None and ob["log2_count_ratio"]["est"] is not None


def test_strata_agreement_reuses_the_train_metrics_report():
    vs = V.load_public_sample()
    const = M.EvalModel(lambda v, sp: np.eye(7)[0], list(snapshot.TISSUES), name="c")
    r = K.strata_agreement(K.Runner(const), vs, n_boot=50)
    assert r["status"] == "ok" and r["n"] == 147 and r["kind"] == "consistency"
    assert r["report"]["balanced_accuracy"] == pytest.approx(1 / 7)  # a constant answer is at chance
    assert r["report"]["per_class"]["cortex"]["recall"] == 1.0


# ------------------------------------------------------------------------------------------------ 5. accuracy


def soft_tissue(t=5.0, k=3.0):
    def fn(v, sp):
        p = 1.0 / (1.0 + np.exp(-(v - t) * k))
        p[v <= 0] = 0.0
        return np.stack([1 - p, p]).astype(np.float32)

    return M.EvalModel(fn, ["background", "tissue"], name="soft-tissue")


def truth_docs(views, source="human", cls="cortex"):
    """Truth of synthetic views: tissue right of the edge (as cortex), background left, a band without labels and a strip
    marked ignore."""
    docs = []
    for v in views:
        x = v.origin_um[2] + (np.arange(v.volume.shape[2]) + 0.5) * v.voxel_um[2]
        edge = int(np.searchsorted(x, v.meta["edge_x_um"]))
        lab = np.zeros(v.volume.shape, np.uint8)
        lab[..., : max(edge - 3, 0)] = L.BACKGROUND
        lab[..., edge + 3 :] = L.class_id(cls)
        lab[0, :8] = L.IGNORE
        docs.append(L.Truth(v.id, lab, source))
    return docs


def acc_views(n_donors=6, split="gold"):
    vs = []
    for s in range(n_donors):
        for v in V.synthetic_stack(
            levels=(0, 1), seed=s, subject=f"don{s}", center_um=(1000.0, 5000.0 + 3000 * s, 5000.0), edge_offset_um=60.0 * (s - 2)
        ):
            v.meta.update(edge_x_um=5000.0 + 60.0 * (s - 2), split=split)
            vs.append(v)
    return vs


def test_truth_must_be_human_and_maps_through_the_hierarchy():
    from anyzoom.checks import accuracy as A

    vs = acc_views(2)
    by = {v.id: v for v in vs}
    with pytest.raises(L.TruthError):
        A.truth_items(truth_docs(vs[:1], source="pseudo"), by, "regions")
    items = A.truth_items(truth_docs(vs), by, "regions")
    lut = A.class_lut(soft_tissue())
    assert lut[L.class_id("cortex")] == 1 and lut[L.class_id("layer_3")] == 1 and lut[L.BACKGROUND] == 0
    assert all(int((it.truth == L.IGNORE).sum()) == 0 for it in items)  # ignore is never evaluated


def test_accuracy_report_with_nested_grouped_cv_cutoffs():
    from anyzoom.checks import accuracy as A

    vs = acc_views(6)
    items = A.truth_items(truth_docs(vs), {v.id: v for v in vs}, "regions")
    r = A.accuracy(soft_tissue(), items, n_boot=50, outer_k=3, inner_k=2, min_positives=5)
    s = r["splits"]["gold"]
    assert r["kind"] == "accuracy" and s["ci_unit"] == "donor" and s["n_clusters"] == 6 and s["summary"] == "ok"
    n_pos = sum(bool((it.truth == L.class_id("cortex")).any()) for it in items)  # views with any cortex (tissue)
    assert 6 < n_pos <= 12 and s["positives"] == {"tissue": {"unit": "views", "n": n_pos}}
    rep = s["report"]
    assert rep["balanced_accuracy"] > 0.95 and rep["mcc"] > 0.9 and set(rep["per_class"]) == {"background", "tissue"}
    assert 0 < rep["prevalence"]["tissue"] < 1 and rep["per_class"]["tissue"]["pr_auc"] > 0.95
    ov = s["per_class_overlap"]["tissue"]
    assert ov["iou"] == pytest.approx(rep["per_class"]["tissue"]["f1"] / (2 - rep["per_class"]["tissue"]["f1"]))
    assert ov["mcc_one_vs_rest"] == pytest.approx(rep["mcc"])  # two classes: one-vs-rest MCC = MCC
    ci = s["ci"]["metrics"]["balanced_accuracy"]
    assert ci["lo"] <= ci["est"] <= ci["hi"]
    cut = s["cutoffs"]["tissue"]
    assert cut["status"] == "ok" and cut["outer_folds"] == 3 and len(cut["folds"]) == 3
    assert all(set(f["test_groups"]).isdisjoint(set(g["test_groups"])) for f in cut["folds"] for g in cut["folds"] if f is not g)
    assert cut["held_out_pooled"]["mcc"] > 0.9


def test_accuracy_applies_cutoffs_tuned_on_a_separate_set():
    from anyzoom.checks import accuracy as A

    tune_v, gold_v = acc_views(4, "tune"), acc_views(2, "gold")
    for v in gold_v:
        v.id = v.id.replace("don", "gold")
        v.meta["subject"] = v.meta["donor"] = v.meta["donor"].replace("don", "gold")
    tune = A.truth_items(truth_docs(tune_v), {v.id: v for v in tune_v}, "regions", split="tune")
    gold = A.truth_items(truth_docs(gold_v), {v.id: v for v in gold_v}, "regions")
    r = A.accuracy(soft_tissue(), gold, tune_items=tune, n_boot=20, outer_k=4, inner_k=3, min_positives=2)
    assert r["tuning"]["cutoffs"]["tissue"]["status"] == "ok"
    c = r["splits"]["gold"]["cutoffs"]["tissue"]
    assert c["cutoff"] == r["tuning"]["cutoffs"]["tissue"]["final_cutoff"] and c["metrics"]["mcc"] > 0.9


def test_nested_cutoff_finds_the_separating_threshold_and_needs_three_groups():
    from anyzoom.checks import accuracy as A

    rng = np.random.default_rng(0)
    grid = np.round(np.linspace(0.02, 0.98, 49), 4)
    counts, groups = [], []
    for g in range(6):
        y = rng.random(400) < 0.2
        s = np.where(y, rng.uniform(0.6, 1.0, 400), rng.uniform(0.0, 0.45, 400))
        counts.append(A.binary_counts(s, y, grid))
        groups.append(f"s{g}")
    r = A.nested_cutoff(counts, groups, grid, "mcc", outer_k=3, inner_k=2)
    assert 0.45 <= r["final_cutoff"] <= 0.6 and r["held_out_pooled"]["mcc"] == pytest.approx(1.0)
    assert A.nested_cutoff(counts[:2], groups[:2], grid)["status"] == "not run"


def test_accuracy_without_annotations_is_reported_as_not_run():
    from anyzoom.checks import accuracy as A

    r = A.accuracy(soft_tissue(), [])
    assert r["status"] == "not run" and "no annotations" in r["reason"]


def one_donor_views(n_acq=4):
    """Views of one donor (as the held-out subject split): n_acq acquisitions of two levels each."""
    vs = acc_views(n_acq)
    for v in vs:
        v.meta.update(
            donor="donorX", subject="donorX", acquisition=f"acq{v.meta['acquisition'][-1]}", edge_x_um=v.meta["edge_x_um"]
        )
        v.id = v.id.replace("don", "x")
    return vs


def test_accuracy_with_one_donor_resamples_acquisitions_never_views():
    from anyzoom.checks import accuracy as A
    from anyzoom.checks import report as R

    vs = one_donor_views(4)
    items = A.truth_items(truth_docs(vs), {v.id: v for v in vs}, "regions")
    r = A.accuracy(soft_tissue(), items, n_boot=50, outer_k=3, inner_k=2, min_positives=5)
    s = r["splits"]["gold"]
    assert s["ci_unit_requested"] == "donor" and s["ci_unit"] == "acquisition" and s["n_clusters"] == 4
    assert "acquisitions instead" in s["ci_note"] and s["ci"]["n_clusters"] == 4
    cut = s["cutoffs"]["tissue"]
    assert cut["status"] == "ok" and cut["group_unit"] == "acquisition"
    acq = {v.id: A.group_of(v, "acquisition") for v in vs}
    assert {g for f in cut["folds"] for g in f["test_groups"]} == set(acq.values())  # folds hold out acquisitions
    card = R.render_card(R.build(soft_tissue(), R.data_summary(vs, "test"), {"accuracy": r}))
    assert "accuracy (gold) resamples acquisitions (fewer than 2 donors)" in card and "resamples donors" not in card
    # one donor and one acquisition: no CI and no nested CV, rather than resampling views
    one = {v.id for v in vs if acq[v.id] == acq[vs[0].id]}
    r1 = A.accuracy(soft_tissue(), [it for it in items if it.view.id in one], n_boot=20, min_positives=1)
    s1 = r1["splits"]["gold"]
    assert s1["ci_unit"] is None and s1["n_clusters"] == 0 and "no CI" in s1["ci_note"]
    assert s1["ci"]["metrics"]["balanced_accuracy"]["lo"] is None and s1["ci"]["metrics"]["balanced_accuracy"]["est"] > 0.9
    assert s1["cutoffs"]["tissue"]["status"] == "not run"
    assert "no CI" in R.ci_units_text({"families": {"accuracy": r1}})
    with pytest.raises(ValueError):
        A.accuracy(soft_tissue(), items, unit="view")


def blob_view(vid, donor, n_cells, touching=0, empty=False, tissue="cortex"):
    """A (4, 32, 48) view with n_cells bright 2x2x2 cubes on a grid; the first ``touching`` pairs share a face.
    Returns the view, its cell mask and the instance-id volume (one id per cube)."""
    vol = np.full((4, 32, 48), 4.0, np.float32)
    inst = np.zeros(vol.shape, np.int64)
    for i in range(n_cells):
        y, x = 1 + 4 * (i // 10), 1 + 4 * (i % 10)
        if i < 2 * touching and i % 2 == 1:
            x -= 2  # shift onto the previous cube's face
        vol[1:3, y : y + 2, x : x + 2] = 8.0
        inst[1:3, y : y + 2, x : x + 2] = i + 1
    meta = dict(donor=donor, subject=donor, stain="YO", sample="0", acquisition=f"acq-{donor}", tissue=tissue, split="gold")
    v = V.View(id=vid, volume=vol, voxel_um=(2.0, 2.0, 2.0), origin_um=(0.0, 0.0, 0.0), level=0, meta=meta)
    return v, inst > 0, inst


def cells_model(classes=("background", "nucleus_soma")):
    def fn(v, sp):
        p = 1.0 / (1.0 + np.exp(-(v - 6.0) * 3.0))
        out = [1 - p, p] if len(classes) == 2 else [np.zeros_like(p), 1 - p, p]  # 3 classes: never "background"
        return np.stack(out).astype(np.float32)

    return M.EvalModel(fn, list(classes), name="cells", object_classes=["nucleus_soma"])


def cell_docs(views_masks):
    """Truth with one instance per cube, and background elsewhere."""
    return [
        L.Truth(v.id, np.where(inst > 0, L.class_id("nucleus_soma"), L.BACKGROUND), "human", set_name="cells", instances=inst)
        for v, _, inst in views_masks
    ]


def test_min_positives_counts_instances_for_cells_and_views_for_regions():
    from anyzoom.checks import accuracy as A

    # regions: at most 12 positive views < 30 -> no single-number summary, per-class numbers only, in the split and strata
    vs = acc_views(6)
    items = A.truth_items(truth_docs(vs), {v.id: v for v in vs}, "regions")
    n_pos = sum(bool((it.truth == L.class_id("cortex")).any()) for it in items)
    s = A.accuracy(soft_tissue(), items, n_boot=20, outer_k=3, inner_k=2)["splits"]["gold"]
    assert s["summary"] == "below minimum" and s["below_minimum"] == ["tissue"] and f"{n_pos} views" in s["summary_note"]
    assert "balanced_accuracy" not in s["report"] and "mcc" not in s["report"] and "balanced_accuracy" not in s["ci"]["metrics"]
    assert s["report"]["per_class"]["tissue"]["recall"] > 0.9
    assert all(
        e["summary"] == "below minimum" and "balanced_accuracy" not in e and "per_class" in e for e in s["strata"].values()
    )
    # cells: 35 instances in 2 views reach 30; two touching cubes are 2 instances by id but 1 connected component
    vm = [blob_view("c0", "d0", 20, touching=1), blob_view("c1", "d1", 15)]
    by = {v.id: v for v, _, _ in vm}
    cells = A.truth_items(cell_docs(vm), by, "cells")
    assert cells[0].instances is not None and int(cells[0].instances.max()) == 20
    s = A.accuracy(cells_model(), cells, n_boot=20)["splits"]["gold"]
    assert s["positives"] == {"nucleus_soma": {"unit": "instances", "n": 35}} and s["summary"] == "ok"
    assert s["report"]["mcc"] > 0.95
    no_ids = [A.TruthItem(it.view, it.truth, it.split, it.source) for it in cells]  # components fallback
    s2 = A.accuracy(cells_model(), no_ids, n_boot=20)["splits"]["gold"]
    assert s2["positives"]["nucleus_soma"]["n"] == 34
    assert A.accuracy(cells_model(), cells, n_boot=20, min_positives=36)["splits"]["gold"]["summary"] == "below minimum"


def test_empty_views_report_false_positives():
    from anyzoom.checks import accuracy as A

    vm = [blob_view("c0", "d0", 20), blob_view("c1", "d1", 15)]
    ev, _, _ = blob_view("e0", "d2", 3, tissue="empty")  # bright spots the truth calls background
    by = {v.id: v for v, _, _ in vm} | {ev.id: ev}
    cells = A.truth_items(cell_docs(vm), by, "cells")
    empty = A.truth_items(cell_docs([(ev, None, np.zeros(ev.volume.shape, np.int64))]), by, "cells")
    s = A.accuracy(cells_model(), cells + empty, n_boot=20)["splits"]["gold"]
    st = s["strata"]["YO | fine 0-1 | empty"]
    assert st["summary"] == "no positives" and st["positives"]["nucleus_soma"]["n"] == 0 and "balanced_accuracy" not in st
    n_fp, n = 3 * 8, ev.volume.size
    assert st["false_positives"]["foreground_fp_rate"] == pytest.approx(n_fp / n)
    assert st["false_positives"]["views_with_fp"] == 1 and st["absent_class_predicted_fraction"]["nucleus_soma"] == pytest.approx(
        n_fp / n
    )
    assert s["false_positives"]["views_with_fp"] == 1 and s["ci"]["metrics"]["foreground_fp_rate"]["est"] > 0
    assert s["strata"]["YO | fine 0-1 | cortex"]["false_positives"]["foreground_fp_rate"] == 0.0


def test_all_background_classes_count_as_background():
    from anyzoom.checks import accuracy as A

    vm = [blob_view("c0", "d0", 20), blob_view("c1", "d1", 15)]
    cells = A.truth_items(cell_docs(vm), {v.id: v for v, _, _ in vm}, "cells")
    m = cells_model(("background", "empty", "nucleus_soma"))  # predicts "empty", never "background"
    assert m.background == ["background", "empty"]
    r = A.accuracy(m, cells, n_boot=20)
    s = r["splits"]["gold"]
    assert r["settings"]["merged_background"] == ["empty"] and list(s["report"]["per_class"]) == ["background", "nucleus_soma"]
    assert s["report"]["per_class"]["background"]["recall"] == 1.0 and s["false_positives"]["foreground_fp_rate"] == 0.0


def test_undefined_mcc_is_null_in_both_multiclass_and_binary_metrics():
    from anyzoom.checks import accuracy as A

    assert A.cm_metrics([[90, 10], [0, 0]])["mcc"] is None  # truth has one class: MCC undefined, not 0
    assert A.cm_metrics([[100, 0], [0, 0]])["mcc"] is None  # perfect on one class: still undefined
    assert A.cm_metrics([[50, 0], [0, 50]])["mcc"] == pytest.approx(1.0)
    assert math.isnan(float(A.binary_metrics(np.array([0.0, 0.0, 0.0, 100.0]))["mcc"]))
    assert A.mcc_or_none([[40, 10], [10, 40]]) == pytest.approx(0.6)


def test_tuning_set_must_not_share_donors_or_views_with_the_evaluated_items(tmp_path):
    from anyzoom.checks import accuracy as A
    from anyzoom.checks.__main__ import main

    vs = acc_views(4)
    items = A.truth_items(truth_docs(vs), {v.id: v for v in vs}, "regions")
    gold, tune = items[:4], items[4:]  # donors 0-1 vs 2-3: disjoint
    assert A.accuracy(soft_tissue(), gold, tune_items=tune, n_boot=10, min_positives=1)["status"] == "ok"
    with pytest.raises(ValueError, match="shared donor"):
        A.accuracy(soft_tissue(), gold, tune_items=items[3:], n_boot=10)  # donor 1 on both sides
    with pytest.raises(ValueError, match="shared view"):
        A.accuracy(soft_tissue(), gold, tune_items=items[:1] + tune, n_boot=10)
    d = tmp_path / "docs"
    syn = V.synthetic_stack(levels=(0, 1), seed=0, subject="syn0", center_um=(1000.0, 5000.0, 5000.0), edge_offset_um=-100.0)
    for v in syn:
        v.meta["edge_x_um"] = 4900.0
    for doc in truth_docs(syn):
        L.write_truth(doc, d)
    with pytest.raises(SystemExit, match="overlaps"):
        main(
            [
                "run",
                "--model",
                "builtin:otsu-tissue",
                "--synthetic",
                "2",
                "--levels",
                "0-1",
                "--families",
                "accuracy",
                "--truth",
                str(d),
                "--tune-truth",
                str(d),
                "--out",
                str(tmp_path / "rep"),
            ]
        )


def test_macro_pr_auc_estimate_in_the_ci_is_the_one_of_the_report():
    from anyzoom.checks import accuracy as A

    vs = acc_views(6)
    items = A.truth_items(truth_docs(vs), {v.id: v for v in vs}, "regions")
    s = A.accuracy(soft_tissue(), items, n_boot=20, outer_k=3, inner_k=2, min_positives=5)["splits"]["gold"]
    m = s["ci"]["metrics"]["macro_pr_auc"]
    assert m["est"] is not None and m["est"] == s["report"]["macro_pr_auc"] and "binned_est" not in m and "note" not in m


def test_bootstrap_shortcuts_match_the_metrics_definitions():
    from anyzoom.checks import accuracy as A
    from anyzoom.checks import metrics as TM

    rng = np.random.default_rng(3)
    y = rng.integers(0, 4, 5000)
    y[y == 3] = 2  # class 3 absent from the truth
    p = rng.dirichlet(np.ones(4), 5000)
    p[np.arange(5000), y] += rng.random(5000)
    p /= p.sum(1, keepdims=True)
    ref = TM.classification_report(y, p.argmax(1), p, names=list("abcd"))
    got = A.cm_metrics(TM.confusion(y, p.argmax(1), 4))
    for k in ("balanced_accuracy", "macro_f1", "mcc"):
        assert got[k] == pytest.approx(ref[k], abs=1e-12), k
    h = A.score_histograms([(y[:2000], p[:2000]), (y[2000:], p[2000:])]).sum(0)  # two views
    for c in range(3):
        assert A.ap_from_histograms(*h[c]) == pytest.approx(ref["per_class"]["abc"[c]]["pr_auc"], abs=1e-12)


# ------------------------------------------------------------------------------------------------ adapters


def _train_run(tmp_path):
    """A run directory as the training code wrote it: config.yaml + checkpoints/ckpt-*.pt (tiny3d, untrained)."""
    import torch
    import yaml

    from anyzoom.checks import unet as TM

    cfg = {
        "data": {"task": "tissue", "patch": [16, 64, 64]},
        "model": {"name": "tiny3d", "width": 16, "depth": 3, "spacing_input": True},
        "run": {"name": "evaltest"},
    }
    rdir = tmp_path / "evaltest-run"
    (rdir / "checkpoints").mkdir(parents=True)
    (rdir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    torch.manual_seed(0)
    net = TM.build(cfg, 7)
    torch.save(dict(step=5, model=net.state_dict(), config_hash="0123456789"), rdir / "checkpoints" / "ckpt-0000005.pt")
    return rdir


def test_torch_run_adapter_view_classifier(tmp_path):
    pytest.importorskip("torch")
    m = M.resolve(f"torch-run:{_train_run(tmp_path)}")
    assert m.classes[0] == "cortex" and m.foreground == [c for c in m.classes if c != "empty"]
    assert m.info["step"] == 5 and m.info["spacing_input"] is True
    vs = V.load_public_sample()[:14]
    o = m.predict(vs[0].volume, vs[0].voxel_um)
    assert o.kind == "view" and o.proba.shape == (7,) and o.proba.sum() == pytest.approx(1.0, abs=1e-5)
    r = K.strata_agreement(K.Runner(m), vs, n_boot=20)
    assert r["status"] == "ok" and r["n"] == 14
    sc = K.scale_consistency(K.Runner(m), V.zoom_stacks(vs), n_boot=20)
    assert "same_top" in sc["adjacent"]


def test_torch_dense_adapter_pads_and_crops():
    torch = pytest.importorskip("torch")

    class Seg(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.c = torch.nn.Conv3d(1, 3, 3, padding=1)

        def forward(self, x):
            assert all(s % 4 == 0 for s in x.shape[2:])
            return self.c(x)

    m = M.torch_model(Seg(), ["background", "nucleus_soma", "vessel_segment"], pad_multiple=4)
    o = m.predict(np.random.default_rng(0).random((3, 30, 29)).astype(np.float32) + 1, (2.4, 3.5, 2.4))
    assert o.kind == "dense" and o.proba.shape == (3, 3, 30, 29) and m.info["spacing_input"] is False


@pytest.mark.filterwarnings("ignore::DeprecationWarning")
def test_onnx_adapter_matches_torch(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("onnxruntime")
    pytest.importorskip("onnx")

    class Seg(torch.nn.Module):
        def __init__(self):
            super().__init__()
            torch.manual_seed(1)
            self.c = torch.nn.Conv3d(1, 2, 3, padding=1)
            self.s = torch.nn.Linear(3, 2)

        def forward(self, x, spacing):
            return self.c(x) + self.s(spacing)[:, :, None, None, None]

    net = Seg().eval()
    shape = (4, 16, 16)
    x, sp = torch.zeros((1, 1) + shape), torch.zeros((1, 3))
    path = tmp_path / "seg.onnx"
    try:
        torch.onnx.export(net, (x, sp), str(path), input_names=["x", "spacing"], output_names=["logits"], dynamo=False)
    except Exception:  # newer torch: dynamo exporter only
        pytest.importorskip("onnxscript")
        torch.onnx.export(net, (x, sp), str(path), input_names=["x", "spacing"], output_names=["logits"])
    (tmp_path / "seg.onnx.json").write_text('{"classes": ["background", "tissue"]}')
    om = M.resolve(f"onnx:{path}")
    tm = M.torch_model(net, ["background", "tissue"])
    v = (2.0 + np.random.default_rng(2).random(shape)).astype(np.float32)
    a, b = om.predict(v, (2.4, 3.5, 2.4)), tm.predict(v, (2.4, 3.5, 2.4))
    assert om.classes == ["background", "tissue"] and om.info["sha256"] and om.info["inputs"] == ["x", "spacing"]
    assert np.allclose(a.proba, b.proba, atol=1e-5)


def test_reference_model_on_the_public_sample():
    vs = [v for v in V.load_public_sample() if v.level in (0, 1) and v.meta["stain"] == "LEC"][:4]
    ref = M.resolve("builtin:voxel-blobs")
    assert M.otsu_tissue().gate_quantity == "fg_fraction" and ref.gate_quantity == M.log_blobs().gate_quantity == "density"
    r = K.reference_agreement(K.Runner(M.otsu_tissue()), [K.Runner(ref)], vs, n_boot=20)
    agg = r["references"][ref.name]
    assert agg["n"] == 4 and agg["fg_dice"]["est"] is not None and agg["class_pairs"] == []


# ------------------------------------------------------------------------------------------------ report, CLI, gates


def test_cli_writes_a_self_contained_report_and_card(tmp_path):
    import json

    from anyzoom.checks.__main__ import main

    out = tmp_path / "rep"
    assert (
        main(
            [
                "run",
                "--model",
                "builtin:otsu-tissue",
                "--public-sample",
                "--levels",
                "0-3",
                "--n-boot",
                "50",
                "--max-views",
                "12",
                "--reference",
                "builtin:constant",
                "--out",
                str(out),
            ]
        )
        == 0
    )
    rep = json.loads((out / "report.json").read_text())
    assert rep["schema"] == "anyzoom.checks.report" and rep["data"]["n_views"] == 84 and rep["data"]["n_stacks"] == 21
    assert {k for k, f in rep["families"].items() if f["status"] == "ok"} >= {
        "scale",
        "contrast",
        "empty",
        "reference",
        "overview",
    }
    assert rep["families"]["accuracy"]["status"] == "not run" and rep["families"]["scale"]["kind"] == "consistency"
    html = (out / "report.html").read_text()
    assert html.startswith("<!DOCTYPE html>") and "<svg" in html and "<script" not in html
    assert "http://" not in html.replace("http://www.w3.org", "") and "https://" not in html  # no CDN, nothing fetched
    card = (out / "card-section.md").read_text()
    assert card.startswith("## Evaluation (anyzoom.checks)") and "### Consistency, not accuracy" in card
    assert "Not run: no annotations" in card
    assert main(["render", str(out / "report.json"), "--out", str(tmp_path / "again")]) == 0
    assert (tmp_path / "again" / "report.html").read_text() == html


def test_report_has_no_host_name_and_no_absolute_paths(tmp_path):
    import json
    import socket

    from anyzoom.checks import report as R
    from anyzoom.checks.__main__ import main

    out = tmp_path / "deep" / "rep"
    assert (
        main(
            [
                "run",
                "--model",
                "builtin:otsu-tissue",
                "--public-sample",
                str(V.PUBLIC_SAMPLE),
                "--levels",
                "0-1",
                "--n-boot",
                "10",
                "--families",
                "scale",
                "--out",
                str(out),
            ]
        )
        == 0
    )
    text = (out / "report.json").read_text() + (out / "report.html").read_text() + (out / "card-section.md").read_text()
    rep = json.loads((out / "report.json").read_text())
    assert "host" not in rep["provenance"] and "argv" not in rep["provenance"]
    assert socket.gethostname() not in text and str(tmp_path) not in text and V.ROOT not in text
    assert rep["settings"]["out"] == ".../deep/rep" and rep["settings"]["public_sample"] == "snapshot-bank/v1/public-sample.npz"
    assert rep["data"]["files"]["public_sample"]["path"] == "snapshot-bank/v1/public-sample.npz"
    assert R.scrub_paths({"a": ["torch-run:/x/y/run", "p01/p99", "http://www.w3.org/2000/svg"]}) == {
        "a": ["torch-run:.../y/run", "p01/p99", "http://www.w3.org/2000/svg"]
    }


def test_gate_content_keeps_other_models(tmp_path):
    import json

    from anyzoom.checks.__main__ import main

    out, content = tmp_path / "rep", tmp_path / "content.json"
    content.write_text(json.dumps({"other_model": {"pass": True}}))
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
                "20",
                "--families",
                "scale,contrast,empty",
                "--out",
                str(out),
                "--gate-content",
                str(content),
                "--gate-model-id",
                "otsu_test",
            ]
        )
        == 0
    )
    data = json.loads(content.read_text())
    assert set(data) == {"other_model", "otsu_test"}
    e = data["otsu_test"]
    assert set(e["gates"]) == {"detects_something", "empty", "intensity", "levels"} and e["source"] == "anyzoom.checks"
    assert e["gates"]["levels"]["pass"] is True and e["gates"]["intensity"]["min_iou"] > 0.5


def test_cli_accuracy_from_a_folder_of_truth_files(tmp_path):
    import json

    from anyzoom.checks.__main__ import main

    vs = []
    for s in range(3):
        vs += V.synthetic_stack(
            levels=(0, 1), seed=s, subject=f"syn{s}", center_um=(1000.0, 5000.0 + 3000 * s, 5000.0), edge_offset_um=-100.0
        )
    for v in vs:
        v.meta["edge_x_um"] = 4900.0
    gold = tmp_path / "gold"
    for d in truth_docs(vs):
        L.write_truth(d, gold)
    out = tmp_path / "rep"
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
                "20",
                "--families",
                "accuracy",
                "--truth",
                str(gold),
                "--min-positives",
                "3",
                "--out",
                str(out),
            ]
        )
        == 0
    )
    rep = json.loads((out / "report.json").read_text())
    acc = rep["families"]["accuracy"]
    assert acc["status"] == "ok" and acc["truth"]["n_items"] == 6 and len(acc["truth"]["sources"][0]["content_hash"]) == 64
    s = acc["splits"]["gold"]
    assert s["n_clusters"] == 3 and s["report"]["balanced_accuracy"] > 0.9
    assert s["cutoffs"]["status"] == "not run"  # labels, not probabilities
    assert "Accuracy against human annotation" in (out / "card-section.md").read_text()
