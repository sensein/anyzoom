"""Snapshot bank (issue #8): splits, planning, tissue heuristics, thumbnails and an end-to-end run of
scripts/snapshots/snapshot_bank.py (plan -> sample -> assemble) on small synthetic OME-Zarr strips. No network."""

import csv
import gzip
import hashlib
import importlib.util
import json
import pathlib
import zlib

import numpy as np
import pytest

from anyzoom.checks import snapshot as S

ROOT = pathlib.Path(__file__).resolve().parents[1]
ASSETS = S.load_assets()

TEST_CFG = dict(
    heldout_subject="NOBODY",
    heldout_slab=["NOBODY", "0"],
    levels=[0, 1, 2, 3],
    view_shape=[8, 32, 32],
    label_level=1,
    acqs_per_main_stain=2,
    centers_per_tissue_main=2,
    sulci_radius_um=80.0,
    edge_um=40.0,
    empty_um=60.0,
    gm_wm_smooth_um=40.0,
    vessel_tophat_um=60.0,
    seam_margin_um=20.0,
    min_sep_um=40.0,
)


def cli():
    spec = importlib.util.spec_from_file_location("snapshot_bank", ROOT / "scripts" / "snapshots" / "snapshot_bank.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


# ---------------------------------------------------------------------------------------------- synthetic data


def phantom(shape=(32, 112, 192)):
    """Slab in level-0 voxels: exterior background, a tissue block with a bright cortical rim and darker white matter,
    a groove (sulcus) cut in from the top, and a few bright vessels."""
    z, y, x = np.mgrid[0 : shape[0], 0 : shape[1], 0 : shape[2]]
    a = np.full(shape, 20.0)
    tissue = (x >= 30) & (x < 170) & (y >= 10) & (y < 104)
    a[tissue] = 300.0
    rim = tissue & ~((x >= 46) & (x < 154) & (y >= 26) & (y < 88))
    a[rim] = 700.0
    groove = (x >= 94) & (x < 106) & (y >= 10) & (y < 70)
    a[groove] = 20.0
    for yy in (40, 60, 80):
        a[(np.abs(y - yy) < 1) & tissue & ~groove] = 2500.0
    rng = np.random.default_rng(0)
    return np.clip(a * (1 + 0.05 * rng.standard_normal(shape)), 0, 65535).astype(np.uint16)


def write_strip(path, vol, translation_um, spacing_um=(10.0, 10.0, 10.0), nlev=4):
    import zarr

    g = zarr.open_group(str(path), mode="w", zarr_format=2)  # as DANDI:000108: zarr v2, "/" in the chunk names
    ds, v = [], vol.astype(np.float32)
    for l in range(nlev):
        g.create_array(
            str(l),
            data=v.astype(np.uint16)[None, None],
            chunks=(1, 1, 16, 32, 64),
            chunk_key_encoding=dict(name="v2", separator="/"),
        )
        sc = [1.0, 1.0] + [s * 2**l for s in spacing_um]
        ds.append(
            dict(
                path=str(l),
                coordinateTransformations=[
                    dict(type="scale", scale=sc),
                    dict(type="translation", translation=[0, 0, *translation_um]),
                ],
            )
        )
        sh = [d // 2 * 2 for d in v.shape]
        v = v[: sh[0], : sh[1], : sh[2]].reshape(sh[0] // 2, 2, sh[1] // 2, 2, sh[2] // 2, 2).mean((1, 3, 5))
    g.attrs["multiscales"] = [dict(version="0.4", datasets=ds, axes=[dict(name=n) for n in "tczyx"])]


@pytest.fixture
def strips(tmp_path):
    vol = phantom()
    base = tmp_path / "zarr"
    write_strip(base / "stripA", vol[:, :64], (0.0, 0.0, 0.0))  # strips overlap in y by 16 voxels
    write_strip(base / "stripB", vol[:, 48:], (0.0, 480.0, 0.0))
    assets = [
        dict(zarr="stripA", sub="S1", session="20240101", sample="7", stain="YO", chunk=1),
        dict(zarr="stripB", sub="S1", session="20240101", sample="7", stain="YO", chunk=2),
    ]
    return base, assets


# ------------------------------------------------------------------------------------------------------ tests


def test_acquisitions_group_by_subject_stain_sample_session():
    acq = S.acquisitions(ASSETS)
    assert sum(len(d["zarrs"]) for d in acq.values()) == len(ASSETS)
    for d in acq.values():
        assert d["chunks"] == sorted(d["chunks"])
    # slab numbers repeat across subjects: the same sample id must yield separate acquisitions per subject
    by_sample = {}
    for d in acq.values():
        by_sample.setdefault(d["sample"], set()).add(d["sub"])
    assert any(len(s) > 1 for s in by_sample.values())
    assert S.normalize_stain("calretinin") == "CR" and S.normalize_stain("npy") == "NPY"


def test_splits_reserve_heldout_subject_and_slab():
    cfg = S.load_config()
    sp = S.make_splits(ASSETS, cfg)
    assert sp == S.make_splits(ASSETS, cfg)  # deterministic
    hs, (ss, sn) = sp["heldout_subject"], sp["heldout_slab"]
    assert ss != hs
    for k, split in sp["assign"].items():
        sub, _, sample, _ = k.split("|")
        if split == "train":
            assert sub != hs and (sub, sample) != (ss, sn)
        if sub == hs:
            assert split == "heldout_subject"
    assert sp["counts"]["heldout_slab"] >= 3  # all stains of the slab are held out


def test_plan_deterministic_and_stratified():
    cfg = S.load_config()
    p1, _ = S.make_plan(ASSETS, cfg)
    p2, _ = S.make_plan(ASSETS, cfg)
    assert p1["tasks"] == p2["tasks"]
    tr = [t for t in p1["tasks"] if t["split"] == "train"]
    for st in cfg["main_stains"]:
        ts = [t for t in tr if t["stain"] == st]
        assert len(ts) == cfg["acqs_per_main_stain"]
        assert len({t["sub"] for t in ts}) >= 2  # spread over subjects
    assert {t["split"] for t in p1["tasks"]} == {"train", "heldout_subject", "heldout_slab"}
    assert len({t["key"] for t in p1["tasks"]}) == len(p1["tasks"])
    other, _ = S.make_plan(ASSETS, S.load_config(seed=1))
    assert [t["key"] for t in other["tasks"]] != [t["key"] for t in p1["tasks"]]


def test_tissue_masks_on_phantom():
    v = np.log(phantom()[::2, ::2, ::2].astype(np.float32) + 1)
    band = np.zeros(v.shape, bool)
    band[:, 24:32] = True
    m = S.tissue_masks(v, (20.0, 20.0, 20.0), S.load_config(**TEST_CFG), band)
    assert set(m) == set(S.TISSUES)
    for t in S.TISSUES:
        assert m[t].any(), t
    assert m["empty"][:, :, :5].all() and not m["empty"][:, 20:50, 30:80].any()
    assert m["sulci"][:, 10:30, 48:52].mean() > 0.5  # the groove
    assert m["cortex"][:, 8:12, 20:80].mean() > m["cortex"][:, 30:40, 30:70].mean()  # bright rim vs dark interior
    assert m["white_matter"][:, 30:40, 30:70].mean() > 0.5
    assert m["vessels"][:, 19:21, 20:40].mean() > m["vessels"][:, 30:36, 20:40].mean()
    assert not (m["seam"] & ~band).any()


def test_png_is_valid():
    img = (np.arange(12 * 20).reshape(12, 20) % 256).astype(np.uint8)
    b = S.png_bytes(img)
    assert b[:8] == b"\x89PNG\r\n\x1a\n"
    idat = b[b.index(b"IDAT") + 4 : b.index(b"IEND") - 8]
    raw = np.frombuffer(zlib.decompress(idat), np.uint8).reshape(12, 21)
    assert (raw[:, 0] == 0).all() and (raw[:, 1:] == img).all()


def test_pick_centers_respects_separation():
    m = np.ones((4, 30, 30), bool)
    cs = S.pick_centers(m, 5, np.random.default_rng(3), (1.0, 1.0, 1.0), 8.0)
    assert len(cs) == 5
    for i in range(5):
        for j in range(i):
            assert np.linalg.norm(np.subtract(cs[i], cs[j])) >= 8.0
    assert cs == S.pick_centers(m, 5, np.random.default_rng(3), (1.0, 1.0, 1.0), 8.0)
    assert S.pick_centers(np.zeros((3, 3, 3), bool), 2, np.random.default_rng(0), (1, 1, 1), 1.0) == []


def test_end_to_end_plan_sample_assemble(strips, tmp_path):
    base, assets = strips
    (tmp_path / "assets.json").write_text(json.dumps(assets))
    (tmp_path / "cfg.json").write_text(json.dumps(TEST_CFG))
    out, commit = tmp_path / "bank", tmp_path / "commit"
    m = cli()
    m.main(["plan", "--out", str(out), "--config", str(tmp_path / "cfg.json"), "--assets", str(tmp_path / "assets.json")])
    plan = json.loads((out / "plan.json").read_text())
    assert len(plan["tasks"]) == 1 and plan["tasks"][0]["zarrs"] == ["stripA", "stripB"]
    m.main(["sample", "--out", str(out), "--task", "0", "--base", str(base)])
    part = json.loads((out / "parts" / "part-0000.json").read_text())
    assert part["error"] is None, part["error"]
    assert "host" not in part["provenance"] and "command" in part["provenance"]
    rows = part["rows"]
    got = {r["tissue"] for r in rows}
    assert got == set(S.TISSUES), (got, part["missing"])
    assert {r["level"] for r in rows} == {0, 1, 2, 3}
    shard = np.load(out / rows[0]["shard"])
    for r in rows:
        a = shard[r["array_key"]]
        assert a.dtype == np.float16 and "x".join(map(str, a.shape)) == r["shape"]
        assert all(s <= w for s, w in zip(a.shape, TEST_CFG["view_shape"]))
        assert (out / r["thumbnail"]).read_bytes()[:4] == b"\x89PNG"
        assert r["voxel_y_um"] == pytest.approx(10.0 * 2 ** r["level"])
    seam = [r for r in rows if r["tissue"] == "seam"]
    assert all("|" in r["strip"] or r["strip"] in ("1", "2") for r in seam)
    assert any("|" in r["strip"] for r in seam)  # seam centres sit in the strip overlap
    # restart safety: a finished shard is not rebuilt
    mtime = (out / "parts" / "part-0000.json").stat().st_mtime_ns
    m.main(["sample", "--out", str(out), "--task", "0", "--base", str(base)])
    assert (out / "parts" / "part-0000.json").stat().st_mtime_ns == mtime
    m.main(["assemble", "--out", str(out), "--commit-dir", str(commit)])
    with gzip.open(commit / "manifest.csv.gz", "rt") as f:
        man = list(csv.DictReader(f))
    assert len(man) == len(rows)
    for k in (
        "subject",
        "donor",
        "stain",
        "sample",
        "acquisition",
        "strip",
        "level",
        "voxel_z_um",
        "origin_x_um",
        "p50",
        "chunks_missing",
        "thumbnail",
        "tissue",
        "split",
    ):
        assert k in man[0]
    counts = list(csv.DictReader(open(commit / "counts.csv")))
    assert len(counts) == 4 * len(S.TISSUES) and all(int(c["views"]) > 0 for c in counts)
    summ = json.loads((commit / "summary.json").read_text())
    assert summ["views"] == len(rows) and summ["strata_empty"] == 0 and summ["tasks_pending"] == []
    assert "<img" in (out / "contact_sheet.html").read_text()
    assert "data:image/png;base64," in (commit / "contact-sheet-sample.html").read_text()
    ps = np.load(commit / "public-sample.npz")
    meta = json.loads(ps["__manifest__"].tobytes())
    assert len(meta) == 4 * len(S.TISSUES) and ps[meta[0]["view_id"]].dtype == np.uint8
    for line in (commit / "SHA256SUMS").read_text().splitlines():
        h, n = line.split("  ")
        p = commit / n if (commit / n).exists() else out / n
        assert hashlib.sha256(p.read_bytes()).hexdigest() == h
    # identical inputs give an identical manifest (fixed seeds, deterministic gzip)
    before = (commit / "manifest.csv.gz").read_bytes()
    m.main(["sample", "--out", str(out), "--task", "0", "--base", str(base), "--force"])
    m.main(["assemble", "--out", str(out), "--commit-dir", str(commit)])
    assert (commit / "manifest.csv.gz").read_bytes() == before


def test_misplaced_strip_is_detected_and_dropped(strips, tmp_path):
    from anyzoom.checks.stream import StreamedSlab

    base, assets = strips
    write_strip(base / "stripC", phantom()[:, :64], (1.0e5, 1000.0, 0.0))  # bad z translation (seen in real metadata)
    slab = StreamedSlab(["stripA", "stripB", "stripC"], equalize=False, base=str(base))
    assert S.misplaced_strips(slab) == [2]
    assets = assets + [dict(zarr="stripC", sub="S1", session="20240101", sample="7", stain="YO", chunk=3)]
    (tmp_path / "assets.json").write_text(json.dumps(assets))
    (tmp_path / "cfg.json").write_text(json.dumps(dict(TEST_CFG, centers_per_tissue_main=1)))
    out = tmp_path / "bank3"
    m = cli()
    m.main(["plan", "--out", str(out), "--config", str(tmp_path / "cfg.json"), "--assets", str(tmp_path / "assets.json")])
    m.main(["sample", "--out", str(out), "--task", "0", "--base", str(base)])
    part = json.loads((out / "parts" / "part-0000.json").read_text())
    assert part["error"] is None and part["strips_misplaced"] == [3] and part["rows"]


def test_committed_summary_has_no_local_paths(strips, tmp_path):
    base, assets = strips
    (tmp_path / "assets.json").write_text(json.dumps(assets))
    (tmp_path / "cfg.json").write_text(json.dumps(dict(TEST_CFG, centers_per_tissue_main=1)))
    out, commit = tmp_path / "b", tmp_path / "c"
    m = cli()
    m.main(["plan", "--out", str(out), "--config", str(tmp_path / "cfg.json"), "--assets", str(tmp_path / "assets.json")])
    m.main(["sample", "--out", str(out), "--task", "0", "--base", str(base)])
    m.main(["assemble", "--out", str(out), "--commit-dir", str(commit)])
    prov = json.loads((commit / "summary.json").read_text())["provenance"]
    assert "host" not in prov and "command" not in prov and "git_commit" in prov


def test_provenance_names_no_host_or_node(monkeypatch):
    """Issue #78: a part or summary may be committed, so provenance keeps the Slurm job id but no host or node name."""
    import os
    import socket

    for k in [k for k in os.environ if k.startswith("SLURM")]:  # the suite may itself run in a Slurm job
        monkeypatch.delenv(k)
    node, login = "node" + "4321", "login" + "123"  # made up, and built from pieces so the personal-path check passes
    monkeypatch.setenv("SLURM_JOB_ID", "123")
    monkeypatch.setenv("SLURMD_NODENAME", node)
    monkeypatch.setenv("SLURM_JOB_NODELIST", node)
    monkeypatch.setenv("SLURM_SUBMIT_HOST", login)
    prov = S.provenance(argv=["snapshot_bank.py", "sample"])
    assert prov["slurm"] == {"SLURM_JOB_ID": "123"}
    assert "host" not in prov and "hostname" not in prov
    text = json.dumps(prov)
    assert node not in text and login not in text and socket.gethostname() not in text


def test_split_pinned_donors_and_adjacent_slabs():
    cfg = S.load_config()
    assert cfg["heldout_slab"] == ["MITU01", "156"]
    sp = S.make_splits(ASSETS, cfg)
    for k, split in sp["assign"].items():
        sub, _, sample, _ = k.split("|")
        don, num = S.donor_of(sub, cfg), S.slab_number(sample)
        if don == "MITU01" and num in (155, 157):
            assert split == "excluded_adjacent", k  # physically adjacent to the held-out slab
        if don == "MITU01" and num == 156:
            assert split == "heldout_slab", k
    assert S.donor_of("U01hm15x", cfg) == S.donor_of("mEhm", cfg)
    assert S.donor_of("MITU01h3", cfg) == "MITU01"
    # the asset list is part of the plan hash
    p1, _ = S.make_plan(ASSETS, cfg)
    p2, _ = S.make_plan(ASSETS[:-1], cfg)
    assert p1["config_hash"] != p2["config_hash"]


def test_load_split_and_assert_train_only(tmp_path):
    cfg = S.load_config()
    sp = S.make_splits(ASSETS, cfg)
    (tmp_path / "splits.json").write_text(json.dumps(sp))
    split = S.load_split(str(tmp_path / "splits.json"))
    train = [
        dict(zip(("subject", "stain", "sample", "acquisition"), k.split("|"))) for k, v in sp["assign"].items() if v == "train"
    ][:20]
    assert S.assert_train_only(train, split)
    held = dict(
        zip(
            ("subject", "stain", "sample", "acquisition"),
            next(k for k, v in sp["assign"].items() if v == "heldout_slab").split("|"),
        )
    )
    with pytest.raises(ValueError):
        S.assert_train_only(train + [held], split)
    # rows not in the split file are classified by donor / slab number, never defaulted to train
    assert S.split_of(dict(subject="MITU01h3", stain="YO", sample="156R9", acquisition="new"), split) == "heldout_slab"
    assert S.split_of(dict(subject="SChmi53", stain="YO", sample="1", acquisition="new"), split) == "heldout_subject"
    assert S.split_of(dict(subject="MITU01", stain="YO", sample="157", acquisition="new"), split) == "excluded_adjacent"
    assert S.split_of(dict(subject="MITU01", stain="YO", sample="90", acquisition="new"), split) == "unknown"
    (tmp_path / "bad.json").write_text("{}")
    with pytest.raises(ValueError):
        S.load_split(str(tmp_path / "bad.json"))


def test_missing_level_chunks_are_dropped_and_recorded(strips, tmp_path):
    import shutil

    base, assets = strips
    for s in ("stripA", "stripB"):  # level 2 has its .zarray but no chunks
        for f in (base / s / "2").iterdir():
            if not f.name.startswith("."):
                f.unlink() if f.is_file() else shutil.rmtree(f)
    (tmp_path / "assets.json").write_text(json.dumps(assets))
    (tmp_path / "cfg.json").write_text(json.dumps(dict(TEST_CFG, centers_per_tissue_main=1)))
    out = tmp_path / "bankm"
    m = cli()
    m.main(["plan", "--out", str(out), "--config", str(tmp_path / "cfg.json"), "--assets", str(tmp_path / "assets.json")])
    m.main(["sample", "--out", str(out), "--task", "0", "--base", str(base)])
    part = json.loads((out / "parts" / "part-0000.json").read_text())
    assert part["levels_missing_per_strip"] == {"1": [2], "2": [2]}
    assert part["rows"] and all(r["level"] != 2 for r in part["rows"])
    assert part["dropped_views"] and all(d["level"] == 2 and d["chunks_missing"] == d["chunks"] for d in part["dropped_views"])
    assert all(r["chunks_missing"] == 0 for r in part["rows"])
    # a part built under another plan hash is rebuilt, not reused
    plan = json.loads((out / "plan.json").read_text())
    plan["config_hash"] = "different"
    (out / "plan.json").write_text(json.dumps(plan))
    m.main(["sample", "--out", str(out), "--task", "0", "--base", str(base)])
    assert json.loads((out / "parts" / "part-0000.json").read_text())["config_hash"] == "different"


def test_seam_band_lies_inside_strip_overlap(strips):
    from anyzoom.checks.stream import StreamedSlab

    base, _ = strips
    slab = StreamedSlab(["stripA", "stripB"], equalize=False, base=str(base))
    band = S.seam_band(slab, 0, 50.0)
    ys = np.flatnonzero(band.any((0, 2)))
    assert ys.min() >= 48 and ys.max() < 64  # overlap of the two strips is y in [48, 64)
    with pytest.raises(ValueError):
        StreamedSlab([], base=str(base))
