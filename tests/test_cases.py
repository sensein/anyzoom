"""Use cases by data geometry (issue #155): case manifests (deterministic, splits preserved), the case recipes, the
``data.case`` loader option, the evaluation-rule helpers (``anyzoom.checks.protocol``) and the benchmark loader.
CPU only, no network: a small synthetic bank reuses real manifest rows, so the real splits.json decides the split."""

import hashlib
import json
import pathlib
from collections import Counter

import numpy as np
import pytest

from anyzoom.checks import bank as D
from anyzoom.checks import cases as CS
from anyzoom.checks import protocol as P
from anyzoom.checks import snapshot as S

ROOT = pathlib.Path(__file__).resolve().parents[1]
BANK = ROOT / "snapshot-bank" / "v1"
CASE_DIR = BANK / "cases"


@pytest.fixture(scope="module")
def rows():
    return S.read_manifest_csv_gz(BANK / "manifest.csv.gz")


@pytest.fixture(scope="module")
def split():
    return S.load_split()


# ------------------------------------------------------------------------------------------------- manifests


def test_committed_case_manifests_match_a_rebuild(tmp_path):
    summ = CS.build(tmp_path)
    for case in CS.CASES:
        assert (tmp_path / f"{case}.csv.gz").read_bytes() == (CASE_DIR / f"{case}.csv.gz").read_bytes(), case
    assert json.loads((CASE_DIR / "summary.json").read_text()) == json.loads(json.dumps(summ))


def test_case_splits_follow_splits_json_and_heldout_stays_out(rows, split):
    by_id = {r["view_id"]: r for r in rows}
    for case in CS.CASES:
        cr = CS.read_case_manifest(case)
        assert cr, case
        for c in cr:
            assert c["split"] == S.split_of(by_id[c["view_id"]], split)
        S.assert_train_only([by_id[c["view_id"]] for c in cr if c["split"] == "train"], split)
        donors = {}
        for c in cr:
            if c["split"] in CS.BENCH_SPLITS:
                donors.setdefault(c["split"], set()).add(c["donor"])
        assert donors == {"heldout_subject": {"SChmi53"}, "heldout_slab": {"MITU01"}}
        train_ids = {c["view_id"] for c in cr if c["split"] == "train"}
        assert not train_ids & {c["view_id"] for c in cr if c["split"] != "train"}


def test_case_parameters(rows):
    real = {r["view_id"] for r in rows if int(r["chunks_missing"]) > 0}
    v3 = CS.read_case_manifest("vol3d")
    assert not real & {c["view_id"] for c in v3} and len(v3) == len(rows) - len(real)
    assert all(c["n_planes"] == "16" and float(c["gap_fraction"]) == 0 for c in v3)
    gaps = CS.read_case_manifest("vol3d_gaps")
    kinds = Counter(c["gap_kind"] for c in gaps)
    assert kinds["real"] == len(real) and kinds["planes"] > 0 and kinds["chunk"] > 0 and len(gaps) == len(rows)
    assert all(0 < float(c["gap_fraction"]) < 0.25 for c in gaps if c["gap_kind"] != "real")
    for c in gaps:
        if c["gap_kind"] == "planes":
            miss = sorted(set(range(16)) - {int(k) for k in c["kept_planes"].split(";")})
            assert 1 <= len(miss) <= 2 and (len(miss) == 1 or miss[1] - miss[0] > 1), c["view_id"]
    st = CS.read_case_manifest("stack2d_gaps")
    assert Counter(c["variant"] for c in st) == {f"s{s}": len(rows) for s in CS.STRIDES}
    for c in st:
        s = int(c["variant"][1:])
        kept = [int(k) for k in c["kept_planes"].split(";")]
        assert np.all(np.diff(kept) == s) and kept[0] < s
        assert float(c["plane_spacing_um"]) == pytest.approx(s * float(c["voxel_z_um"]), rel=1e-4)
    p2 = CS.read_case_manifest("plane2d")
    assert {c["kept_planes"] for c in p2} == {"8"} and len(p2) == len(rows)


def test_apply_case_masked_and_compact():
    v = np.arange(16 * 8 * 8, dtype=np.float32).reshape(16, 8, 8) + 1
    c = dict(
        view_id="x",
        case="stack2d_gaps",
        variant="s4",
        kept_planes="1;5;9;13",
        gap_box="",
        gap_kind="stride",
        voxel_z_um="2",
        voxel_y_um="3",
        voxel_x_um="2",
        plane_spacing_um="8",
    )
    m, obs, _ = CS.apply_case(v, c, "masked")
    assert m.shape == v.shape and np.all(m[[0, 2, 3, 4]] == 0) and np.all(m[1] == v[1]) and obs[:, 0, 0].sum() == 4
    k, obs_k, planes_k = CS.apply_case(v, c, "compact")
    assert k.shape == (4, 8, 8) and list(planes_k) == [1, 5, 9, 13] and obs_k.all()
    assert list(CS.case_spacing(c, "compact")) == [8, 3, 2] and list(CS.case_spacing(c, "masked")) == [2, 3, 2]
    box = dict(c, kept_planes=";".join(map(str, range(16))), gap_box="2:6;0:4;4:8", gap_kind="chunk")
    m, obs, _ = CS.apply_case(v, box, "masked")
    assert np.all(m[2:6, 0:4, 4:8] == 0) and obs.sum() == v.size - 4 * 4 * 4
    with pytest.raises(ValueError, match="compact"):
        CS.apply_case(v, box, "compact")
    real = dict(box, gap_box="", gap_kind="real")
    v2 = v.copy()
    v2[3] = 0
    _, obs, _ = CS.apply_case(v2, real, "masked")
    assert not obs[3].any() and obs[4].all()


def test_join_refuses_a_tampered_split(rows, split):
    cr = CS.read_case_manifest("plane2d")
    held = next(c for c in cr if c["split"] == "heldout_subject")
    with pytest.raises(ValueError, match="splits.json"):
        CS.join(rows, [dict(held, split="train")], split)
    assert len(CS.join(rows, cr, split, "heldout_slab")) == sum(c["split"] == "heldout_slab" for c in cr)


# ------------------------------------------------------------------------------------------------- loader


@pytest.fixture(scope="module")
def bank(tmp_path_factory):
    rows = S.read_manifest_csv_gz(BANK / "manifest.csv.gz")
    train_shards = sorted({r["shard"] for r in rows if r["split"] == "train"})[:1]
    keep = [r for r in rows if r["shard"] in train_shards and r["level"] == "2"]
    for sp in CS.BENCH_SPLITS:
        keep += [r for r in rows if r["split"] == sp and r["level"] == "2"][:3]
    d = tmp_path_factory.mktemp("bank")
    rng = np.random.default_rng(0)
    by_shard, sums = {}, []
    for r in keep:
        by_shard.setdefault(r["shard"], {})[r["array_key"]] = (2 + 0.3 * rng.standard_normal((16, 128, 128))).astype(np.float16)
        r["p01"], r["p99"] = "0.0", "5.0"
    for sh, arrs in by_shard.items():
        p = d / sh
        p.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(p, **arrs)
        sums.append(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {sh}")
    (d / "SHA256SUMS").write_text("\n".join(sums) + "\n")
    S.write_manifest_csv_gz(keep, d / "manifest.csv.gz")
    CS.build(d / "cases", manifest=d / "manifest.csv.gz")
    return d


def settings(bank, *over):
    return D.settings(
        None,
        [
            f"data.bank_dir={bank}",
            f"data.manifest={bank / 'manifest.csv.gz'}",
            f"data.case_dir={bank / 'cases'}",
            f"data.sha256sums={bank / 'SHA256SUMS'}",
            *over,
        ],
    )


@pytest.mark.parametrize(
    "case,layout,variants,zs",
    [
        ("vol3d", "masked", [], {16}),
        ("vol3d_gaps", "masked", [], {16}),
        ("stack2d_gaps", "masked", ["s4"], {16}),
        ("stack2d_gaps", "compact", ["s4"], {4}),
        ("plane2d", "compact", [], {1}),
        ("plane2d", "masked", [], {16}),
    ],
)
def test_bank_views_with_case(bank, case, layout, variants, zs):
    cfg = settings(bank, f"data.case={case}", f"data.case_layout={layout}", f"data.case_variants={json.dumps(variants)}")
    tr = D.build(cfg, "train")
    S.assert_train_only(tr.rows)
    assert all(r["case"]["case"] == case for r in tr.rows)
    if variants:
        assert {r["case"]["variant"] for r in tr.rows} == set(variants)
    for which in CS.BENCH_SPLITS:
        ev = D.build(cfg, which)
        assert {r["case"]["split"] for r in ev.rows} == {which}
        shapes = set()
        for j, r in enumerate(ev.rows):
            raw = ev.view(j)
            v, _, sp, obs = ev.apply_case(j, raw)
            shapes.add(ev.normalize(v, r).shape[0])
            if layout == "compact" and case == "stack2d_gaps":
                assert sp[0] == pytest.approx(float(r["case"]["plane_spacing_um"]))
            if layout == "masked" and case != "vol3d":
                assert np.all(v[~obs] == 0) and np.all(v[obs] == raw[obs])
        assert shapes == zs


def test_compact_layout_needs_whole_planes(bank):
    with pytest.raises(ValueError, match="compact"):
        D.build(settings(bank, "data.case=vol3d_gaps", "data.case_layout=compact"), "heldout_slab")


def test_dense_targets_observed_vs_all(bank):
    over = ["data.case=stack2d_gaps", "data.case_variants=[s8]", "data.dense=[tissue]"]

    def present(*more):
        ds = D.build(settings(bank, *over, *more), "heldout_slab")
        v = ds.view(0)
        return ds, ds.apply_case(0, v, ds.view_targets(0, v)[0])[1]["present"]

    ds, a_obs = present()
    _, a_all = present("data.case_targets=all")
    kept = [int(k) for k in ds.rows[0]["case"]["kept_planes"].split(";")]
    miss = [i for i in range(16) if i not in kept]
    assert a_obs[miss].sum() == 0 and a_all[miss].sum() > 0
    assert np.array_equal(a_obs[kept], a_all[kept])


# ------------------------------------------------------------------------------------------- evaluation rules


def test_truth_kind_and_objective():
    assert P.truth_kind("human") == P.truth_kind("synthetic") == "accuracy"
    assert P.truth_kind("program") == P.truth_kind("model") == "consistency_not_accuracy"
    with pytest.raises(ValueError):
        P.truth_kind("vibes")
    o = P.Objective("mcc")
    assert o.better(0.5, 0.4) and not o.better(None, 0.1) and o.better(0.1, None)
    assert P.Objective("loss", "min").better(0.1, 0.2)
    with pytest.raises(ValueError):
        P.Objective("mcc", "up")


def test_repeated_group_folds_never_split_a_group():
    g = np.repeat(list("abcdefg"), 5)
    splits = P.repeated_group_folds(g, k=3, repeats=4, seed=1)
    assert len(splits) == 12
    for _, _, tr, te in splits:
        assert not set(g[tr]) & set(g[te]) and len(tr) + len(te) == len(g)
    assert P.repeated_group_folds(["a"] * 5) == []


def test_groups_for_falls_back_to_acquisition():
    rows = [dict(donor="d1", subject="s", stain="YO", sample=str(i % 4), acquisition="a") for i in range(8)]
    unit, g = P.groups_for(rows, "donor", min_groups=3)
    assert unit == "acquisition" and len(set(g)) == 4
    assert P.groups_for([dict(donor="", subject="")] * 3, "donor") == (None, None)


def test_resampled_cv_and_nested_select_pick_the_right_threshold():
    from anyzoom.checks.voxels import mcc

    rng = np.random.default_rng(0)
    g = np.repeat(np.arange(8), 40)
    y = rng.random(len(g)) < 0.2
    score = np.where(y, rng.normal(0.7, 0.1, len(g)), rng.normal(0.3, 0.1, len(g)))

    def mcc_at(t, idx):
        p, t_ = score[idx] > t, y[idx]
        return mcc((p & t_).sum(), (p & ~t_).sum(), (~p & t_).sum(), (~p & ~t_).sum())

    cv = P.resampled_cv(g, lambda tr, te: {"mcc": mcc_at(0.5, te)}, k=4, repeats=3)
    assert cv["status"] == "ok" and len(cv["splits"]) == 12 and cv["summary"]["mcc"]["mean"] > 0.8
    res = P.nested_select([0.1, 0.5, 0.9], lambda c, tr, te: {"mcc": mcc_at(c, te)}, g, P.Objective("mcc"), outer_k=4, inner_k=3)
    assert res["status"] == "ok" and res["final_choice"] == "0.5" and res["selection_frequency"]["0.5"] == 1.0
    assert res["objective"]["metric"] == "mcc"
    assert P.nested_select([1], lambda *a: {}, ["a", "b"], P.Objective("mcc"))["status"] == "not run"


def test_classification_and_binary_reports():
    groups = np.repeat(np.arange(10), 10)
    y = np.array([0] * 50 + [1] * 10 + [2] * 40)  # class b: 10 positives, under the minimum
    pred = y.copy()
    pred[:5] = 1
    proba = np.eye(3)[pred]
    rep = P.classification(y, pred, proba, ["a", "b", "c"], groups, unit="donor", source="human", n_boot=50)
    assert rep["kind"] == "accuracy" and rep["thin_classes"] == ["b"] and rep["summary_withheld"]
    for k in ("balanced_accuracy", "macro_f1", "mcc", "accuracy", "macro_pr_auc"):
        assert rep["report"][k] is None, k
    assert rep["ci95"] is None and rep["positives"] == {"a": 50, "b": 10, "c": 40}
    assert rep["report"]["prevalence"]["b"] == pytest.approx(0.1) and rep["report"]["per_class"]["b"]["recall"] == 1.0
    absent = P.classification(
        np.r_[np.zeros(50), np.ones(50)].astype(int), np.zeros(100, int), None, ["a", "b", "c"], min_positives=30
    )
    assert absent["thin_classes"] == ["c"] and absent["report"]["mcc"] is None  # a class with 0 positives too

    y = np.array([0] * 40 + [1] * 30 + [2] * 30)  # every class at the minimum or above
    pred = y.copy()
    pred[:4] = 1
    ok = P.classification(y, pred, np.eye(3)[pred], ["a", "b", "c"], groups, unit="donor", n_boot=50)
    assert ok["summary_withheld"] is None and ok["thin_classes"] == []
    assert ok["report"]["balanced_accuracy"] == pytest.approx((36 / 40 + 1 + 1) / 3)
    assert ok["ci95"]["n_clusters"] == 10 and ok["ci95"]["metrics"]["mcc"]["est"] == pytest.approx(ok["report"]["mcc"])

    few = [[5, 1, 1, 93], [3, 0, 2, 95], [0, 2, 0, 98]]  # 2 views with positives
    b = P.binary_from_counts(few, None, ["x", "y", "z"], unit="acquisition", source="program", n_boot=50)
    assert b["kind"] == "consistency_not_accuracy" and b["positive_views"] == 2 and b["summary_withheld"]
    assert b["dice"] is None and b["mcc"] is None and b["ci95"] is None
    assert b["counts"] == {"tp": 8, "fp": 3, "fn": 3, "tn": 286} and b["prevalence_target"] == pytest.approx(11 / 300)
    many = few * 10
    b = P.binary_from_counts(many, None, [f"g{i % 5}" for i in range(len(many))], unit="acquisition", n_boot=50)
    assert b["positive_views"] == 20 and b["summary_withheld"] and b["dice"] is None
    b = P.binary_from_counts(many, None, [f"g{i % 5}" for i in range(len(many))], unit="acquisition", min_positives=20, n_boot=50)
    assert b["summary_withheld"] is None and b["dice"] == pytest.approx(16 / 22) and b["ci95"]["unit"] == "acquisition"


def test_nested_select_inner_folds_never_see_outer_test_groups():
    g = np.repeat(np.arange(9), 6)
    seen = []

    def evaluate(c, tr, te):
        seen.append((frozenset(g[tr].tolist()), frozenset(g[te].tolist())))
        return {"score": float(c)}

    res = P.nested_select([0, 1], evaluate, g, P.Objective("score"), outer_k=3, inner_k=3, repeats=2)
    assert res["status"] == "ok" and len(res["folds"]) == 6
    calls, i = seen, 0
    # replay the call order: per outer fold, inner calls (candidates x inner folds) then one held-out call
    for f in res["folds"]:
        test = set(int(x) for x in f["test_groups"])
        inner = []
        while not (calls[i][1] == frozenset(test)):
            inner.append(calls[i])
            i += 1
        assert inner, "no inner evaluation before the outer one"
        for tr, te in inner:
            assert not (tr | te) & test, (f["test_groups"], sorted(tr | te))
        assert not calls[i][0] & test  # the outer fit excludes the outer test groups
        i += 1


def test_cases_bench_loads_each_case(bank, tmp_path, monkeypatch):
    from anyzoom.checks import cases_bench as B

    monkeypatch.setenv("ANYZOOM_WORK", str(tmp_path))
    ov = [
        f"data.bank_dir={bank}",
        f"data.manifest={bank / 'manifest.csv.gz'}",
        f"data.case_dir={bank / 'cases'}",
        f"data.sha256sums={bank / 'SHA256SUMS'}",
    ]
    rep = B.run(tmp_path / "out", overrides=ov)
    assert set(rep["cases"]) == set(CS.CASES) and rep["kind"] == "consistency_not_accuracy"
    st = rep["cases"]["stack2d_gaps"]["splits"]["heldout_subject"]
    assert set(st["variants"]) == {"s2", "s4", "s8"} and st["donors"] == ["SChmi53"]
    assert st["variants"]["s4"]["observed_fraction_mean"] == pytest.approx(0.25)
    assert (tmp_path / "out" / "cases_bench.json").exists()


def test_cases_bench_evaluates_a_dense_run(bank, tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    import yaml

    from anyzoom.checks import cases_bench as B
    from anyzoom.checks import unet as U

    monkeypatch.setenv("ANYZOOM_WORK", str(tmp_path))
    cfg = {
        "data": {
            "bank_dir": str(bank),
            "manifest": str(bank / "manifest.csv.gz"),
            "case_dir": str(bank / "cases"),
            "sha256sums": str(bank / "SHA256SUMS"),
            "patch": [16, 32, 32],
            "dense": ["tissue"],
            "norm": "acquisition",
        },
        "model": {"name": "unet3d", "width": 2, "depth": 2, "heads": ["tissue"]},
        "loss": {"source_weights": {}},
    }
    run = tmp_path / "run"
    (run / "checkpoints").mkdir(parents=True)
    (run / "config.yaml").write_text(yaml.safe_dump(cfg))
    torch.manual_seed(0)
    torch.save(dict(step=2, model=U.build(cfg, 7).state_dict()), run / "checkpoints" / "ckpt-0000002.pt")
    rep = B.run(tmp_path / "bench", cases=["vol3d_gaps", "stack2d_gaps", "plane2d"], run_dir=str(run))
    assert rep["model"]["step"] == 2
    s4 = rep["cases"]["stack2d_gaps"]["splits"]["heldout_slab"]["variants"]["s4"]["tissue"]
    assert set(s4) == {"vs_rule", "vs_full", "infill_vs_rule", "infill_vs_full"}
    assert s4["vs_rule"]["kind"] == "consistency_not_accuracy" and s4["vs_full"]["truth_source"] == "model"
    for comp in s4.values():  # 3 views per split: under the 30-positive minimum
        assert comp["summary_withheld"] and comp["dice"] is None and comp["ci95"] is None
        assert sum(comp["counts"].values()) == comp["n_voxels"] > 0
    mid = rep["cases"]["plane2d"]["splits"]["heldout_subject"]["variants"]["mid"]["tissue"]
    assert mid["vs_full"]["n_views"] == rep["cases"]["plane2d"]["splits"]["heldout_subject"]["rows"]
