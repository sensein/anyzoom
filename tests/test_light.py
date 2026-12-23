"""Even light for blocks of joined strips: the same as correcting every strip and joining them afterwards."""

import dataclasses
import json
import types

import numpy as np
import pytest
from test_slab import VOXEL, _open, _pitch, _strip, _truth  # noqa: F401  (_pitch is used by every test)

from anyzoom.config import DataConfig
from anyzoom.data import dataset
from anyzoom.data.dataset import _Crops
from anyzoom.sources import light
from anyzoom.sources.light import DONE, NO_SLAB, NO_STRIP, OTHER, Light, build
from anyzoom.sources.slab import Slab

IDS = [f"0000000{i}-0000-0000-0000-000000000000" for i in range(3)]
NAME = "dandi:000108/sub-A/ses-1/micr/sub-A_ses-1_sample-7_stain-LEC_run-1_SPIM.ome.zarr"
WIDTH = 96 * VOXEL[1]


def _layer(strips=3):
    rng = np.random.default_rng(3)
    top = np.cumsum(rng.integers(-2, 3, (5, 6)), 0) + 3
    faces = {"step_um": 100.0, "unit_um": 1.0, "shape": [5, 6],
             "top": np.diff(np.diff(top, axis=0, prepend=0), axis=1, prepend=0).ravel().tolist(),
             "thickness": np.diff(np.diff(top * 0 + 50 + rng.integers(0, 5, (5, 6)), axis=0, prepend=0), axis=1, prepend=0)
             .ravel().tolist()}
    return {"strips": [{"zarr": IDS[i], "origin_um": [100.0, 64 * i * VOXEL[1], 0.0]} for i in range(strips)],
            "width_um": WIDTH, "background": 8.0, "log_reference": 0.02, "clamp": [0.12, 0.9],
            "strip_log": [0.1, -0.2, 0.05][:strips], "rows": (0.3 * np.sin(np.arange(48) / 9)).tolist(),
            "rows_depth": [0.02, -0.05, 0.03, 0.04], "depth": [-0.3, 0.1, 0.15, 0.0, 0.2, -0.1], "faces": faces}


def _gain(layer, i, level, shape):
    """The correction written out voxel by voxel, as the documentation of the tables states it."""
    voxel = np.array(VOXEL) * 2**level
    z, y, x = np.meshgrid(*((np.arange(n) + 0.5) * v for n, v in zip(shape, voxel)), indexing="ij")
    f = layer["faces"]

    def surface(name):
        s = np.cumsum(np.cumsum(np.reshape(f[name], f["shape"]), 0), 1) * f["unit_um"]
        v = np.clip((y + layer["strips"][i]["origin_um"][1]) / f["step_um"], 0, s.shape[0] - 1)
        u = np.clip(x / f["step_um"], 0, s.shape[1] - 1)
        a, b = np.floor(v).astype(int), np.floor(u).astype(int)
        a1, b1 = np.minimum(a + 1, s.shape[0] - 1), np.minimum(b + 1, s.shape[1] - 1)
        v, u = v - a, u - b
        return (s[a, b] * (1 - v) + s[a1, b] * v) * (1 - u) + (s[a, b1] * (1 - v) + s[a1, b1] * v) * u

    def curve(values, t, length):
        return np.interp(t, (np.arange(len(values)) + 0.5) * length / len(values), values)
    deep = np.clip((z - surface("top")) / surface("thickness"), *layer["clamp"])
    rows = np.array(layer["rows"])
    k = round(voxel[1] / (WIDTH / len(rows)))
    rows = rows.reshape(-1, k).mean(1) if k > 1 else rows
    return (layer["strip_log"][i] - layer["log_reference"] + curve(rows, y, WIDTH) + curve(layer["rows_depth"], y, WIDTH) *
            (2 * deep - 1) + curve(layer["depth"], deep, 1.0))


@pytest.fixture
def slab():
    v = _truth() * np.exp(0.4 * np.sin(np.arange(224) / 30))[:, None]
    strips = _open(*(_strip(v, 64 * i, gain=g) for i, g in enumerate((1.0, 1.3, 0.8))))
    return Slab([(g, dataclasses.replace(p, url=f"s3://x/zarr/{i}/")) for (g, p), i in zip(strips, IDS)])


def _file(tmp_path, slab, layers):
    folder = tmp_path / "corrections"
    folder.mkdir(exist_ok=True)
    (folder / "A_1_7_LEC.json").write_text(json.dumps({"layers": layers}))
    asset = types.SimpleNamespace(name=NAME)
    sampler = types.SimpleNamespace(sets=[types.SimpleNamespace(assets=[asset])], pyramid=lambda a: (slab, slab.pyramid))
    (tmp_path / "list.json").write_text("{}")
    out = build(sampler, folder, [NAME], tmp_path / "light.npz", "test", tmp_path / "list.json", log=lambda _: None)
    assert out["slabs"] == 1
    return Light(tmp_path / "light.npz")


def _meta(slab, level, lo, shape):
    return {"asset": NAME, "modality": "lightsheet", "level": level, "origin_vox": list(lo), "shape": list(shape),
            "strips": len(slab.strips), "strips_missing": 0, "positions": slab.positions}


@pytest.mark.parametrize("level, lo, shape", [
    (0, (0, 0, 0), (32, 224, 128)), (1, (2, 5, 3), (9, 90, 40)), (2, (0, 0, 0), (8, 56, 32)),
    (0, (4, 10, 7), (20, 40, 50)), (0, (3, 100, 0), (1, 20, 30)), (0, (0, 60, 0), (5, 41, 9))])
def test_the_result_is_that_of_correcting_the_strips_before_they_are_joined(tmp_path, slab, level, lo, shape):
    hi = [a + n for a, n in zip(lo, shape)]
    block, layer = slab.read(level, lo, hi), _layer()
    # `slab.read` with other strips: corrected, and with the same differences taken out of the overlaps
    even = Slab(slab.strips)
    raw = even._strip

    def corrected(i, lv, a, b):
        v, p, q = raw(i, lv, a, b)
        if v is None:
            return v, p, q
        m = np.exp(-_gain(layer, i, lv, slab.strips[i][1].spatial_shape(lv)))[tuple(slice(s, e) for s, e in zip(p, q))]
        return (m * v + 8.0 * (1 - m)).astype(np.float32), p, q
    even._strip = corrected
    even.corrections = {}
    want = even.read(level, lo, hi).astype(float)
    got = _file(tmp_path, slab, [layer]).apply(block, _meta(slab, level, lo, shape))
    assert got.dtype == block.dtype and np.abs(np.log(want / block)).max() > 0.05
    # the block was rounded once before; the background, 8 of about 2,000 counts, is averaged with the light and not after it
    assert np.abs(got - want).max() <= 2 + 0.002 * want.max()
    assert np.median(np.abs(got - want)) <= 1


def test_no_data_stays_no_data_and_dark_voxels_stay_above_it(tmp_path, slab):
    block = slab.read(0, (0, 0, 0), (8, 90, 30))
    block[2:4], block[5] = 0, 1
    got = _file(tmp_path, slab, [_layer()]).apply(block, _meta(slab, 0, (0, 0, 0), block.shape))
    assert ((got == 0) == (block == 0)).all()


def test_blocks_that_cannot_be_corrected_stay_as_stored(tmp_path, slab):
    lo, shape = (0, 0, 0), (8, 40, 30)
    meta, block = _meta(slab, 0, lo, shape), slab.read(0, lo, shape)
    two = _file(tmp_path, slab, [_layer(strips=2)])
    third = _meta(slab, 0, (0, 150, 0), shape)
    cases = {DONE: meta, NO_STRIP: third, OTHER: {**meta, "strips": 4}, NO_SLAB: {**meta, "asset": "x"}}
    for state, m in cases.items():
        assert two.state(m) == state and (two.apply(block, m) is block) == (state != DONE)
    assert two.state({**meta, "positions": "voxels, corrected"}) == OTHER
    assert _file(tmp_path, slab, [{"error": "too thin"}]).state(meta) == NO_SLAB
    r = two.record([*cases.values(), meta, {"modality": "mri"}])
    assert r["blocks"] == {DONE: 2, NO_STRIP: 1, OTHER: 1, NO_SLAB: 1} and r["source"] == "test" and len(r["sha256"]) == 64


def test_the_loader_corrects_a_block_and_its_context(tmp_path, slab, monkeypatch):
    _file(tmp_path, slab, [_layer()])
    crops = _Crops(DataConfig(even_light=str(tmp_path / "light.npz")), ["lightsheet"], 0, None, None)
    lo, shape = (0, 40, 0), (8, 60, 30)
    block, meta = slab.read(0, lo, [a + n for a, n in zip(lo, shape)]), _meta(slab, 0, lo, shape)
    around, context = slab.read(1, (0, 10, 0), (8, 50, 30)), {"level": 1, "origin_vox": [0, 10, 0], "shape": [8, 40, 30]}
    monkeypatch.setattr(dataset, "decode_block", lambda data, m: around if m is context else block)
    assert np.array_equal(crops.decoded(b"", meta), crops.light.apply(block, meta))
    got = crops.decoded(b"", meta, context)
    assert np.array_equal(got, crops.light.apply(around, {**meta, **context})) and not np.array_equal(got, around)
    assert _Crops(DataConfig(), ["lightsheet"], 0, None, None).decoded(b"", meta) is block


def test_the_tables_may_be_read_in_parts(tmp_path, slab, monkeypatch):
    block = slab.read(0, (0, 0, 0), (32, 224, 128))
    one = _file(tmp_path, slab, [_layer()])
    want = one.apply(block, _meta(slab, 0, (0, 0, 0), block.shape))
    monkeypatch.setattr(light, "_CHUNK", 1)
    assert np.array_equal(one.apply(block, _meta(slab, 0, (0, 0, 0), block.shape)), want)


def test_a_file_for_another_list_stops_the_run(tmp_path, slab):
    file, meta = _file(tmp_path, slab, [_layer()]), _meta(slab, 0, (0, 0, 0), (8, 40, 30))
    file.check(tmp_path / "list.json", [meta, {"modality": "mri", "asset": "b"}, {"modality": "lightsheet", "asset": "single"}])
    with pytest.raises(SystemExit, match="lacks 1 slabs"):
        file.check(tmp_path / "list.json", [meta, {**meta, "asset": "b"}])
    (tmp_path / "other.json").write_text("{ }")
    with pytest.raises(SystemExit, match="another list"):
        file.check(tmp_path / "other.json", [meta])
    sampler = types.SimpleNamespace(sets=[])
    with pytest.raises(SystemExit, match="1 slabs of the list are not among the sources"):
        build(sampler, tmp_path, [NAME], tmp_path / "x.npz", "test", tmp_path / "list.json")
