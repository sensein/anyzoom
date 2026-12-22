"""Several channels, markers, tissue scale and voxel sizes from the config (issue 29)."""

import json
import math

import numpy as np
import pytest
import yaml
import zarr

torch = pytest.importorskip("torch")

from test_context import _at
from test_packing import CONFIG, GEOMS

from anyzoom.config import DataConfig, DatasetConfig, GeometryConfig, ModelConfig, config_from_dict, load_config
from anyzoom.data.dataset import _Crops
from anyzoom.model.build import build_model, load_encoder
from anyzoom.pool.fill import Filler, Sampler, SourceError, SourceSet
from anyzoom.pool.pins import write_pin
from anyzoom.sources.dandi import Asset
from anyzoom.train import loop

MARKERS = ["BRN2", "POPO"]
PATCHES = [g.patch for g in GEOMS]


def model(seed=0, markers=(), **kw):
    torch.manual_seed(seed)
    return build_model(ModelConfig(dim=48, depth=2, heads=2, decoder_dim=32, decoder_depth=1, patch_embed="shared",
                                   markers=list(markers), modality_dropout=0.0, **kw), PATCHES)


def store(channels=2, axis="c", levels=3, shape=(48, 96, 96)):
    """Channel c is linear in position plus 10,000 * c, so that a value says where a voxel is and in which channel."""
    g, sets = zarr.open_group(zarr.storage.MemoryStore(), mode="w", zarr_format=2), []
    for i in range(levels):
        n, v = [s >> i for s in shape], np.array([2.0, 2.0, 2.0]) * 2**i
        x = np.stack([_at((v - 2) / 2, v, n) + 10_000 * c for c in range(channels)]).round().astype(np.uint16)
        g.create_array(str(i), data=x, chunks=(1, 16, 32, 32))
        sets.append({"path": str(i), "coordinateTransformations": [
            {"type": "scale", "scale": [1.0, *v]}, {"type": "translation", "translation": [0.0, *((v - 2) / 2)]}]})
    kind = {"c": "channel", "t": "time"}[axis]
    g.attrs["multiscales"] = [{"version": "0.4", "datasets": sets, "axes": [
        {"name": axis, "type": kind}, *({"name": n, "type": "space", "unit": "micrometer"} for n in "zyx")]}]
    return g


def sampler(monkeypatch, tmp_path, spec, group, path="sub-a/x_stain-NN_SPIM.ome.zarr", geoms=GEOMS):
    from anyzoom.pool import fill
    cfg = load_config()
    cfg.data.geometries, cfg.data.context_prob, cfg.pool.context_share = geoms, 1.0, 1.0
    cfg.pool.tissue_fraction = 0.0
    monkeypatch.setattr(fill, "CachedHTTPStore", lambda url, fetcher: group.store)
    a = Asset("000001", path, "u/", "zarr", "u", 1)
    return Sampler(cfg, [SourceSet("d", "lightsheet", 1.0, [a], "spdx:CC-BY-4.0", spec)], None, tmp_path / "masks"), a


# ----- reading


def test_an_asset_with_channels_needs_a_choice(monkeypatch, tmp_path):
    s, a = sampler(monkeypatch, tmp_path, DatasetConfig(name="d"), store())
    with pytest.raises(SourceError, match="has 2 channels; name those to use"):
        s.sample((0, 0, 0, 0))
    s, a = sampler(monkeypatch, tmp_path, DatasetConfig(name="d", channels={5: "x"}), store())
    with pytest.raises(SourceError, match="names number 5"):
        s.pyramid(a)
    s, a = sampler(monkeypatch, tmp_path, DatasetConfig(name="d"), store(axis="t"))
    with pytest.raises(SourceError, match="axis 't' has 2 entries"):
        s.pyramid(a)
    s, a = sampler(monkeypatch, tmp_path, DatasetConfig(name="d"), store(channels=1))
    assert s.sample((0, 0, 0, 0))[0][0].ndim == 3


def test_channels_are_read_at_the_same_place(monkeypatch, tmp_path):
    s, _ = sampler(monkeypatch, tmp_path, DatasetConfig(name="d", channels={"0": "BRN2", "2": "POPO"}), store(3))
    for i in range(6):
        for block, m in s.sample((0, 0, 0, i)):
            assert m["markers"] == ["BRN2", "POPO"] and block.shape == (2, *m["shape"])
            assert (block[1] - block[0].astype(int) == 20_000).all()
            if m["context"]:
                around = m["context"]["voxels"]
                assert (around[1] - around[0].astype(int) == 20_000).all()
    s, _ = sampler(monkeypatch, tmp_path, DatasetConfig(name="d", channels={1: "POPO"}), store(3))
    block, m = s.sample((0, 0, 0, 0))[0]
    assert block.ndim == 3 and block.min() >= 10_000 and block.max() < 20_000 and m["markers"] == ["POPO"]


def test_markers_from_the_path(monkeypatch, tmp_path):
    s, _ = sampler(monkeypatch, tmp_path, DatasetConfig(name="d", marker="path:_stain-([^_]+)"), store(1))
    assert s.sample((0, 0, 0, 0))[0][1]["markers"] == ["NN"]
    s, _ = sampler(monkeypatch, tmp_path, DatasetConfig(name="d", marker="FA"), store(1))
    assert s.sample((0, 0, 0, 0))[0][1]["markers"] == ["FA"]


def test_directions_are_refused():
    for name in ("V1", "fodf_l2", "dec", "principal direction"):
        with pytest.raises(SourceError, match="directions"):
            SourceSet("d", "dmri", 1.0, [], "", DatasetConfig(name="d", channels={0: name}))
    SourceSet("d", "dmri", 1.0, [], "", DatasetConfig(name="d", channels={0: "FA", 1: "mean_b0", 2: "BRN2"}))


def test_voxel_sizes_from_the_config(monkeypatch, tmp_path):
    spec = DatasetConfig(name="d", voxel_um={"sub-a/*": [1.0, 0.5, 0.5]}, tissue_scale=[4, 4, 4])
    s, a = sampler(monkeypatch, tmp_path, spec, store(1))
    levels = s.pyramid(a)[1].levels
    assert levels[0].voxel_um == (0.25, 0.125, 0.125) and levels[2].voxel_um == (1.0, 0.5, 0.5)
    assert levels[1].translation_um == (0.125, 0.0625, 0.0625)
    m = s.sample((0, 0, 0, 0))[0][1]
    assert m["tissue_scale"] == [4, 4, 4] and m["voxel_from"] == "config"
    with pytest.raises(ValueError, match="three positive numbers"):
        DatasetConfig(name="d", tissue_scale=[4])
    cfg = load_config()
    cfg.sources.datasets = [DatasetConfig(name="d", channels={0: "a"})]
    assert config_from_dict(json.loads(json.dumps(cfg.to_dict()))).sources.datasets[0].channels == {0: "a"}


# ----- samples


def _block(channels=3, scale=None):
    x = _at([100.0, 200.0, 300.0], np.array([2.0, 2.0, 2.0]), [32, 48, 48])
    around = _at([0.0, 100.0, 200.0], np.array([8.0, 8.0, 8.0]), [40, 40, 40])
    meta = {"geometry": "slab", "thin_axis": "z", "dataset": "d", "modality": "lightsheet", "level": 1,
            "voxel_um": [2.0, 2.0, 2.0], "origin_um": [100.0, 200.0, 300.0], "license": "spdx:CC-BY-4.0", "key": [0, 0, 0, 0],
            "markers": ["BRN2", "other", "POPO"][:channels], **({"tissue_scale": scale} if scale else {}),
            "context": {"level": 3, "voxel_um": [8.0] * 3, "origin_um": [0.0, 100.0, 200.0],
                        "voxels": np.stack([around + 10_000 * c for c in range(channels)])}}
    return np.stack([x + 10_000 * c for c in range(channels)]), meta


@pytest.mark.parametrize("batching", ["fixed", "packed"])
def test_crops_of_all_channels_show_the_same_place(batching):
    crops = _Crops(DataConfig(geometries=GEOMS, batching=batching, context_prob=1.0), ["unknown", "lightsheet"], 0, None, None)
    crops.markers = MARKERS
    block, meta = _block()
    rng, sizes, firsts = np.random.default_rng(0), set(), set()
    for _ in range(60):
        t, *_, around, more = crops.sample(block, meta, GEOMS[1], rng)
        first = {1: 0, 0: 1, 2: 2}[more["marker"]]  # BRN2 is channel 0, "other" is unknown, POPO is channel 2
        firsts.add(first)
        sizes.add(1 + len(more["channels"]))
        for (x, _, mark), (c, _) in zip(more["channels"], more["context"]):
            channel = {1: 0, 0: 1, 2: 2}[mark]
            assert channel != first and torch.allclose(x - t, torch.tensor(10_000.0 * (channel - first)), atol=0.1)
            assert torch.equal(c > 0, around[0] > 0)
            assert torch.allclose((c - around[0])[c > 0], x[0, 0, 0] - t[0, 0, 0], atol=0.1)
    assert sizes == {1, 2, 3} and firsts == {0, 1, 2}


def test_scale_of_tissue_has_a_jitter():
    crops = _Crops(DataConfig(geometries=GEOMS, context_prob=1.0, zoom=[1.0, 1.0]), ["unknown", "lightsheet"], 0, None, None)
    for scale, spread in (([4.0, 4.0, 4.0], True), ([1.0, 1.0, 1.0], False), (None, False)):
        block, meta = _block(1, scale)
        rng, f = np.random.default_rng(0), []
        for _ in range(100):
            _, _, vox, *_, around, _ = crops.sample(block, meta, GEOMS[1], rng)
            assert np.allclose(vox / 2, vox[0] / 2) and np.allclose(around[2] / vox, 4)  # one factor for everything
            f.append(vox[0] / 2)
        assert 1 / 1.1 - 1e-9 <= min(f) and max(f) <= 1.1 + 1e-9 and (np.std(f) > 0.03) == spread


# ----- model


def _group(b=2, channels=(), marker=None, seed=0):
    r = torch.Generator().manual_seed(seed)

    def im():
        return torch.rand(b, 1, 8, 32, 32, generator=r)
    g = {"image": im(), "patch": [4, 8, 8], "spacing_um": torch.full((b, 3), 2.0), "level": torch.ones(b),
         "modality": torch.ones(b, dtype=torch.long),
         "context": {"image": im(), "patch": [4, 8, 8], "spacing_um": torch.full((b, 3), 8.0), "level": torch.full((b,), 3.0),
                     "offset_um": torch.full((b, 3), -10.0)}}
    if marker is not None:
        g["marker"] = torch.full((b,), marker)
    if channels:
        g["channels"] = [{"image": im(), "patch": [4, 8, 8], "marker": torch.full((b,), m)} for m in channels]
        g["context"]["channels"] = [{"image": im(), "patch": [4, 8, 8]} for _ in channels]
    return g


def _with_markers(m):
    with torch.no_grad():
        for w in (m.encoder.marker.weight, m.marker.weight):
            w.normal_(generator=torch.Generator().manual_seed(1))
        m.encoder.ada.weight.normal_(std=0.02, generator=torch.Generator().manual_seed(2))
    return m


@torch.no_grad()
def test_one_channel_is_the_model_without_channels():
    plain, m = model().eval(), model(markers=MARKERS).eval()
    old = {k: v for k, v in plain.state_dict().items() if "marker" not in k}
    m2 = model(1).eval()
    m2.load_state_dict(old)  # a checkpoint from before markers
    g = _group()
    want = plain.encoder.features(g)[0][0]
    for enc, extra in ((m.encoder, {}), (m.encoder, {"marker": torch.zeros(2, dtype=torch.long)}), (m2.encoder, {})):
        assert torch.equal(enc.features({**g, **extra})[0][0], want)
    _with_markers(m)
    assert torch.equal(m.encoder.marker(torch.zeros(2, dtype=torch.long)), torch.zeros(2, 1, 48))
    losses = []
    for one in (plain, m2):
        torch.manual_seed(3)
        losses.append(one([g])[0])
    assert torch.equal(*losses)


@torch.no_grad()
@pytest.mark.parametrize("taps", [None, [1, 2]])
def test_the_order_of_channels_does_not_matter(taps):
    enc = _with_markers(model(markers=MARKERS)).eval().encoder
    g = _group(channels=(2, 0), marker=1)
    a, b = g["channels"], g["context"]["channels"]
    last = {**a[1], "image": g["image"], "marker": g["marker"]}
    turned = {**g, "image": a[1]["image"], "marker": a[1]["marker"], "channels": [a[0], last],
              "context": {**g["context"], "image": b[1]["image"], "channels": [b[0], {**b[1], "image": g["context"]["image"]}]}}
    for (x, _), (y, _) in zip(enc.features(g, taps), enc.features(turned, taps)):
        assert torch.allclose(x, y, atol=1e-5)
    other = {**g, "marker": torch.zeros(2, dtype=torch.long)}
    assert not torch.allclose(enc.features(g)[0][0], enc.features(other)[0][0], atol=1e-3)


def test_every_channel_is_masked_and_predicted():
    m = _with_markers(model(markers=MARKERS)).train()
    g = _group(channels=(2,), marker=1)
    torch.manual_seed(0)
    loss, info = m([g, _group(3, seed=5), _group(1, channels=(2, 1), marker=0, seed=6)])
    n = 2 * 16 * 2
    assert info["tokens"] == pytest.approx((2 * 2 * n + 3 * n + 3 * n) / 6, abs=0.1) and info["visible"] < 0.3 * info["tokens"]
    loss.backward()
    assert m.encoder.marker.weight.grad[1:].abs().sum(1).min() > 0 and m.marker.weight.grad[1:].abs().sum(1).min() > 0
    assert not m.encoder.marker.weight.grad[0].any()


def test_other_models_take_one_channel():
    cfg = ModelConfig(name="resenc_l", channels=[8, 16], blocks=[1, 1])
    g = {k: v for k, v in _group(channels=(0,)).items() if k != "context"}
    with pytest.raises(ValueError, match="one input channel"):
        build_model(cfg, [])([g])


@pytest.mark.parametrize("batching", ["fixed", "packed"])
def test_from_the_store_to_a_trained_encoder(monkeypatch, tmp_path, batching):
    """Two channels through the filler, a pinned list and training, together with blocks of one channel."""
    from anyzoom.pool import fill
    geoms = [GeometryConfig(**{**vars(g), "block": b}) for g, b in zip(GEOMS, ([16, 48, 48], [32, 48, 48], [32, 32, 32]))]
    (tmp_path / "c.yaml").write_text(CONFIG.format(root=tmp_path).replace("batching: packed", f"batching: {batching}"))
    over = ["model.markers=[BRN2,POPO]", "data.context_prob=0.5", "train.num_workers=2"]
    cfg = load_config(tmp_path / "c.yaml", over)
    cfg.data.geometries, cfg.pool.context_share, cfg.pool.tissue_fraction, cfg.pool.readers = geoms, 1.0, 0.0, 2
    two, one = store(2), store(1)
    monkeypatch.setattr(fill, "CachedHTTPStore", lambda url, fetcher: (two if "two" in url else one).store)
    monkeypatch.setattr(fill, "resolve_sources", lambda cfg, **_: [
        SourceSet("two", "lightsheet", 1.0, [Asset("1", "p", "two/", "zarr", "a", 1)], "spdx:CC-BY-4.0",
                  DatasetConfig(channels={0: "BRN2", 1: "POPO"})),
        SourceSet("one", "mri", 1.0, [Asset("1", "q", "one/", "zarr", "b", 1)], "spdx:CC-BY-4.0")])
    f = Filler(cfg, None, tmp_path / "pool")
    f.run(max_blocks=60, log=lambda *a: None)
    f.close()
    pin = write_pin(tmp_path / "pool", "p", check=True, workers=1, log=lambda *a, **k: None)
    seen, real = [], loop.inputs
    monkeypatch.setattr(loop, "inputs", lambda b, d: seen.append(real(b, d)) or seen[-1])
    over.append(f"data.shard_list={pin}")
    assert loop.main(str(tmp_path / "c.yaml"), over) == 0
    rd = loop.run_dir(load_config(tmp_path / "c.yaml", over))
    assert all(math.isfinite(json.loads(r)["loss"]) for r in (rd / "metrics.jsonl").read_text().splitlines())
    kinds = {(len(g.get("channels", ())), "context" in g) for groups in seen for g in groups}
    assert {(0, False), (0, True), (1, False), (1, True)} <= kinds
    assert len(load_encoder(rd / "encoder.pt")[0].marker.weight) == 3
    assert yaml.safe_load((rd / "config.yaml").read_text())["model"]["markers"] == MARKERS
