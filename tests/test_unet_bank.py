"""The networks trained here (issue #12) as the evaluation reads them: the model, a run directory, the rule-made targets on a
synthetic
bank, the scores, and the view normalization the browser shares. CPU only, small widths, no data or GPU."""

import hashlib
import json
import pathlib

import numpy as np
import pytest

from anyzoom.checks import bank as D
from anyzoom.checks import metrics as M
from anyzoom.checks import normalize as N
from anyzoom.checks import snapshot as S
from anyzoom.checks import targets as T
from anyzoom.checks import voxels as DE

torch = pytest.importorskip("torch")
from anyzoom.checks import unet as MD  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "snapshot-bank" / "v1" / "manifest.csv.gz"


def small(**kw):
    a = dict(n_classes=7, width=4, depth=4, max_width=16, heads=("cls", "tissue", "nuclei"), patch=(16, 64, 64))
    a.update(kw)
    return MD.UNet3D(**a).eval()


def test_pool_plan_is_anisotropy_aware():
    # thin z: pooled twice (16 -> 4), y and x four times (64 -> 4); y's 1.44x larger voxel does not stop it
    assert MD.pool_plan((16, 64, 64), 4) == [[2, 2, 2], [2, 2, 2], [1, 2, 2], [1, 2, 2]]
    assert MD.pool_plan((16, 128, 128), 5) == [[2, 2, 2], [2, 2, 2], [1, 2, 2], [1, 2, 2], [1, 2, 2]]
    # a much coarser axis waits until the others catch up (nnU-Net's spacing rule)
    assert MD.pool_plan((32, 32, 32), 2, spacing=(10.0, 2.5, 2.5)) == [[1, 2, 2], [1, 2, 2]]
    assert MD.pool_plan((4, 4, 4), 3) == []  # nothing can be halved: plan stops


def test_unet_heads_and_shapes():
    m = small()
    assert m.multiple == (4, 8, 8) and m.strides == [(2, 2, 2), (2, 2, 2), (1, 2, 2)]
    x, sp = torch.randn(2, 1, 16, 64, 64), torch.zeros(2, 3)
    out = m(x, sp)
    assert set(out) == {"cls", "tissue", "nuclei"}
    assert out["cls"].shape == (2, 7) and out["tissue"].shape == (2, 2, 16, 64, 64)
    assert out["nuclei"].shape == (2, 2, 16, 64, 64)
    # instance norm, leaky ReLU, strided conv down, transposed conv up
    kinds = {type(t).__name__ for t in m.modules()}
    assert {"InstanceNorm3d", "LeakyReLU", "ConvTranspose3d"} <= kinds and "BatchNorm3d" not in kinds


def test_unet_accepts_any_multiple_of_its_strides():
    m = small()
    for shape in ((8, 32, 48), (8, 16, 16), (20, 40, 24)):  # >= 2x multiple: instance norm needs > 1 voxel
        out = m(torch.randn(1, 1, *shape))
        assert out["tissue"].shape[2:] == shape and out["nuclei"].shape[2:] == shape


def test_unet_cls_only_has_no_decoder():
    m = small(heads=("cls",))
    assert len(m.up) == 0 and len(m.out) == 0
    assert set(m(torch.randn(1, 1, 16, 64, 64))) == {"cls"}
    with pytest.raises(ValueError, match="heads"):
        small(heads=("cells",))


def test_spacing_film_starts_as_identity_and_then_conditions():
    torch.manual_seed(0)
    m = small(spacing_input=True, heads=("tissue",))
    x = torch.randn(1, 1, 16, 32, 32)
    a, b = m(x, torch.tensor([[1.3, 1.8, 1.3]]))["tissue"], m(x, torch.tensor([[6.0, 6.5, 6.0]]))["tissue"]
    torch.testing.assert_close(a, b)  # zero-initialised FiLM: identity
    with torch.no_grad():
        for f in m.film:
            f.lin.weight.normal_(0, 0.1)
    a, b = m(x, torch.tensor([[1.3, 1.8, 1.3]]))["tissue"], m(x, torch.tensor([[6.0, 6.5, 6.0]]))["tissue"]
    assert (a - b).abs().max() > 1e-3
    with pytest.raises(ValueError, match="spacing"):
        m(x)


def test_norm_batch_keeps_the_input_level_and_the_module_names():
    """model.norm: instance (default) removes each tile's mean and scale after the bias-free first conv; batch uses
    fixed running statistics at inference, so the absolute level reaches the heads. Module names are shared."""
    torch.manual_seed(0)
    a, b = small(), small(norm="batch")
    ka, kb = set(a.state_dict()), set(b.state_dict())
    extra = kb - ka
    assert ka <= kb and extra and {k.rsplit(".", 1)[1] for k in extra} == {"running_mean", "running_var", "num_batches_tracked"}
    missing, unexpected = b.load_state_dict(a.state_dict(), strict=False)  # instance weights load by name
    assert set(missing) == extra and not unexpected
    assert {type(t).__name__ for t in b.modules()} >= {"BatchNorm3d"} and b.norm == "batch"
    b.train()
    with torch.no_grad():
        for _ in range(3):  # running statistics of some batches
            b(torch.randn(4, 1, 16, 64, 64) * 0.5 + 1.0)
    b.eval()
    x = torch.randn(1, 1, 16, 64, 64) * 0.5 + 1.0
    with torch.no_grad():
        da = max((a(x)[h] - a(1.4 * x)[h]).abs().max().item() for h in ("tissue", "nuclei", "cls"))
        db = max((b(x)[h] - b(1.4 * x)[h]).abs().max().item() for h in ("tissue", "nuclei", "cls"))
        # inference with batch norm treats every sample alone: batch composition does not change a prediction
        pair = b(torch.cat([x, 3 * x]))["tissue"][:1]
    assert da < 1e-3 < 1e-2 < db
    torch.testing.assert_close(pair, b(x)["tissue"], rtol=1e-4, atol=1e-5)
    with pytest.raises(ValueError, match="norm"):
        small(norm="group")


def test_2d_unet_runs_per_plane():
    net2 = MD.UNet3D(width=4, depth=3, heads=("nuclei",), strides=[[1, 2, 2]] * 2, kernel_z=1, norm="batch").eval()
    net3 = MD.UNet3D(width=4, depth=3, heads=("nuclei",), patch=(16, 32, 32))
    assert sum(p.numel() for p in net2.parameters()) < sum(p.numel() for p in net3.parameters())
    x = torch.randn(1, 1, 3, 16, 16)
    with torch.no_grad():
        full = net2(x)["nuclei"]
        one = net2(x[:, :, 1:2])["nuclei"]
    assert torch.allclose(full[:, :, 1:2], one, atol=1e-5)  # planes do not see each other


def test_a_run_is_read_from_its_newest_readable_checkpoint(tmp_path):
    import yaml

    cfg = {
        "data": {"patch": [16, 64, 64]},
        "model": {"name": "unet3d", "width": 4, "depth": 3, "max_width": 8, "heads": ["cls", "tissue"]},
    }
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(cfg))
    with pytest.raises(FileNotFoundError, match="no readable checkpoint"):
        MD.load_run(tmp_path, 7)
    ck = tmp_path / "checkpoints"
    ck.mkdir()
    net = MD.build(cfg, 7).eval()
    torch.save(dict(step=3, model=net.state_dict()), ck / "ckpt-0000003.pt")
    (ck / "ckpt-0000004.pt").write_bytes(b"truncated")
    got, read, path, st = MD.load_run(tmp_path, 7)
    assert read == cfg and path.name == "ckpt-0000003.pt" and st["step"] == 3
    x = torch.randn(1, 1, 16, 32, 32)
    torch.testing.assert_close(got(x)["tissue"], net(x)["tissue"])
    with pytest.raises(Exception):  # noqa: B017 - a named checkpoint that cannot be read is an error, whatever torch raises
        MD.load_run(tmp_path, 7, checkpoint=ck / "ckpt-0000004.pt")


def _blobs(shape, sp, rng, n, amp=3.0, radius_um=3.0, half=64):
    """n Gaussian blobs (physical radius) inside x < half; returns the image and the blob centres."""
    out = np.zeros(shape, np.float32)
    zz, yy, xx = np.indices(shape)
    cs = []
    for _ in range(n):
        c = [rng.integers(2, shape[0] - 2), rng.integers(6, shape[1] - 6), rng.integers(6, half - 6)]
        d2 = sum(((g - ci) * s) ** 2 for g, ci, s in zip((zz, yy, xx), c, sp))
        out += amp * np.exp(-d2 / (2 * radius_um**2))
        cs.append(c)
    return out, cs


@pytest.fixture(scope="module")
def ybank(tmp_path_factory):
    """Real manifest rows of one YO train acquisition and the two YO held-out acquisitions (centre 0 of cortex, edge
    and empty, levels 0-6), with synthetic views: tissue (log intensity ~6) for x < 64, background (~2) beyond, and
    bright blobs in the tissue at levels whose voxel is <= 5.25 um."""
    from anyzoom.checks import snapshot as S

    rows = S.read_manifest_csv_gz(MANIFEST)
    shards = ("shards/shard-0029.npz", "shards/shard-0035.npz", "shards/shard-0032.npz")
    keep = [r for r in rows if r["shard"] in shards and r["center_index"] == "0" and r["tissue"] in ("cortex", "edge", "empty")]
    d = tmp_path_factory.mktemp("ybank")
    rng = np.random.default_rng(0)
    by_shard, nblobs = {}, {}
    for r in keep:
        sp = np.array([float(r["voxel_z_um"]), float(r["voxel_y_um"]), float(r["voxel_x_um"])])
        v = 2.0 + 0.1 * rng.standard_normal((16, 128, 128))
        v[:, :, :64] += 4.0
        if sp[2] <= 5.25:
            b, cs = _blobs((16, 128, 128), sp, rng, 12)
            v += b
            nblobs[r["view_id"]] = len(cs)
        by_shard.setdefault(r["shard"], {})[r["array_key"]] = v.astype(np.float16)
        r["p01"], r["p99"] = "1.8", "7.0"
    sums = []
    for sh, arrs in by_shard.items():
        p = d / sh
        p.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(p, **arrs)
        sums.append(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {sh}")
    (d / "SHA256SUMS").write_text("\n".join(sums) + "\n")
    S.write_manifest_csv_gz(keep, d / "manifest.csv.gz")
    return d, nblobs


def views(ybank, which, **over):
    d, _ = ybank
    s = D.settings(
        None,
        [
            f"data.bank_dir={d}",
            f"data.manifest={d / 'manifest.csv.gz'}",
            f"data.sha256sums={d / 'SHA256SUMS'}",
            *[f"data.{k}={v}" for k, v in over.items()],
        ],
    )
    return D.build(s, which)


def test_rule_targets_on_synthetic_views(ybank):
    ds = views(ybank, "train")
    st = next(iter(ds.acq_stats.values()))
    assert 3.0 < st["threshold"] < 5.5 and abs(st["center"] - 6.0) < 0.5  # Otsu between 2 and 6
    fine = [j for j, r in enumerate(ds.rows) if r["level"] == "0" and r["tissue"] == "cortex"][0]
    arrays, weights = ds.view_targets(fine, instances=True)
    tis = arrays["tissue"].astype(bool)
    assert tis[:, :, :56].mean() > 0.99 and tis[:, :, 72:].mean() < 0.01  # the tissue half
    assert weights == {"w_tissue": pytest.approx(0.1), "w_nuc": pytest.approx(0.1)}  # program weight (policy)
    n = int(arrays["nuc_inst"].max())
    assert 8 <= n <= 14 and not arrays["nuc_fg"][:, :, 72:].any()  # ~12 blobs, none off tissue
    dist = arrays["nuc_dist"].astype(np.float32)
    assert dist.max() == pytest.approx(1.0, abs=1e-3) and dist.min() == 0 and not dist[arrays["nuc_fg"] == 0].any()
    sp = D.spacing_of(ds.rows[fine])
    dec = T.decode_instances(arrays["nuc_fg"].astype(np.float32), dist, sp)
    from anyzoom.checks.truth import instance_agreement

    assert instance_agreement(arrays["nuc_inst"], dec)["f1"] > 0.8  # the decoder inverts the targets
    coarse = [j for j, r in enumerate(ds.rows) if r["level"] == "4"][0]
    assert ds.view_targets(coarse)[1]["w_nuc"] == 0.0  # 39 um voxels: outside the rule


def test_policy_weight_follows_source_confidence_and_excluded_tools():
    from anyzoom.checks.truth import PseudoLabelPolicy

    pol = PseudoLabelPolicy(min_confidence=0.3, exclude_tools=frozenset({"bad"}))
    for prov, w in (
        ({"source": "program", "tool": "t"}, 0.1),
        ({"source": "pseudo", "tool": "cellpose", "confidence": 0.5}, 0.125),
        ({"source": "pseudo", "tool": "x", "confidence": 0.2}, 0.0),
        ({"source": "program", "tool": "bad"}, 0.0),
        ({"source": "human", "annotator": "a"}, 1.0),
    ):
        assert T.policy_weight(prov, pol) == pytest.approx(w), prov


def test_rows_follow_splits_json_and_shards_their_checksums(ybank, tmp_path):
    split = S.load_split()
    for which in ("train", "heldout_subject"):
        assert {S.split_of(r, split) for r in views(ybank, which).rows} == {which}
    # a held-out row whose manifest column was edited to "train" is still held out (splits.json decides)
    rows = S.read_manifest_csv_gz(ybank[0] / "manifest.csv.gz")
    forged = [dict(r, split="train") for r in rows if r["split"] == "heldout_subject"]
    assert forged and not D.select_rows(forged, split, "train")
    bad = tmp_path / "SHA256SUMS"
    bad.write_text("".join(f"{'0' * 64}  {ln.split()[1]}\n" for ln in (ybank[0] / "SHA256SUMS").read_text().splitlines()))
    with pytest.raises(ValueError, match="sha256"):
        views(ybank, "heldout_subject", sha256sums=bad)
    assert len(views(ybank, "heldout_subject", sha256sums=bad, verify_shards="false"))


def test_settings_take_a_run_and_refuse_typos(monkeypatch):
    assert D.settings()["norm"] == "acquisition" and D.settings()["dense"] == ["tissue", "nuclei"]
    old = D.settings(
        {"data": {"patch": [16, 64, 64], "levels": [3]}, "loss": {"source_weights": {"program": 0.2}}}, ["data.levels=[4]"]
    )
    assert old["norm"] == "view" and old["dense"] == [] and old["levels"] == [4] and old["source_weights"] == {"program": 0.2}
    assert "patch" not in old and D.DATA["source_weights"] == {}
    for bad in (
        "data.levls=[3]",
        "levels",
        "data.case=nope",
        "data.norm=none",
        "data.nuclei_rule={kapa: 1}",
        "data.dense=[vessels]",
    ):
        with pytest.raises(ValueError):
            D.settings(None, [bad])
    monkeypatch.delenv("ANYZOOM_WORK", raising=False)
    with pytest.raises(ValueError, match="ANYZOOM_WORK"):
        D.build(D.settings(), "heldout_slab")


def test_dense_metrics_mcc_pr_auc():
    assert DE.mcc(10, 0, 0, 90) == pytest.approx(1.0) and DE.mcc(0, 10, 10, 80) < 0 and DE.mcc(0, 0, 0, 5) is None
    rng = np.random.default_rng(0)
    t = rng.random(20000) < 0.01  # 1% prevalence, as nuclei
    perfect = DE.pr_auc(DE._hist(np.where(t, 0.9, 0.1), t))
    noise = DE.pr_auc(DE._hist(rng.random(t.size), t))
    assert perfect == pytest.approx(1.0) and abs(noise - t.mean()) < 0.01  # chance PR-AUC = prevalence (the floor)
    score = np.clip(t * 0.3 + rng.random(t.size) * 0.7, 0, 1)
    assert DE.pr_auc(DE._hist(score, t)) == pytest.approx(M.average_precision(t, score), abs=0.01)


def test_metrics_perfect_constant_and_imbalanced():
    y = np.array([0] * 90 + [1] * 10)
    perfect = M.classification_report(y, y, np.eye(2)[y], names=["a", "b"])
    assert perfect["balanced_accuracy"] == 1 and perfect["mcc"] == pytest.approx(1) and perfect["macro_pr_auc"] == 1
    const = M.classification_report(y, np.zeros_like(y), np.tile([0.9, 0.1], (100, 1)), names=["a", "b"])
    assert const["accuracy"] == pytest.approx(0.9) == const["majority_accuracy"]  # accuracy looks good ...
    assert const["balanced_accuracy"] == pytest.approx(0.5) == const["chance_balanced_accuracy"]  # ... BA does not
    assert const["mcc"] == 0 and const["per_class"]["b"]["recall"] == 0
    assert const["prevalence"] == {"a": 0.9, "b": 0.1}
    assert const["per_class"]["b"]["pr_auc"] == pytest.approx(0.1) == const["per_class"]["b"]["pr_auc_floor"]
    assert const["accuracy_lift"] == pytest.approx(1.0)  # no lift over majority


def test_average_precision_known_value():
    # ranks: pos, neg, pos -> precision 1 at recall 0.5, 2/3 at recall 1 -> AP = 0.5*1 + 0.5*2/3
    assert M.average_precision([1, 0, 1], [0.9, 0.8, 0.7]) == pytest.approx(0.5 + 1 / 3)
    assert np.isnan(M.average_precision([0, 0], [0.1, 0.2]))


def test_mcc_multiclass_matches_binary_formula():
    cm = np.array([[40, 10], [5, 45]])
    tn, fp, fn, tp = cm.ravel()
    ref = (tp * tn - fp * fn) / np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    assert M.mcc_multiclass(cm) == pytest.approx(ref)


def test_view_stats_match_the_browser_golden():
    """The Python view normalization gives the browser's recorded p01 / p99 (parity golden, also checked in TS)."""
    cases = json.loads((ROOT / "tests/data/view-stats.json").read_text())["viewStats"]
    assert len(cases) >= 5
    for name, c in cases.items():
        st = N.view_stats(np.asarray(c["values"], np.float32))
        if c["stats"] is None:
            assert st is None, name
            continue
        assert abs(st[0] - c["stats"]["center"]) <= 1.5e-4, name
        assert abs(max(st[1] - st[0], N.VIEW_MIN_RANGE) - c["stats"]["scale"]) <= 1.5e-4, name
