"""A second, coarser crop with the same centre (issue 16)."""

import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from test_packing import CONFIG, GEOMS, _encoder, _groups

from anyzoom.config import DataConfig, load_config
from anyzoom.data.dataset import PinnedBatches, _Crops
from anyzoom.model.mae import MAE
from anyzoom.pool.pins import write_pin
from anyzoom.pool.shards import ShardWriter, block_codec, encode_block
from anyzoom.train import loop

SLOPE = np.array([7.0, 2.0, 1.0])  # intensity per um along z, y, x


def _at(origin_um, voxel, shape):
    """A volume whose intensity is a linear function of the physical position."""
    axes = [o + np.arange(n) * v for o, v, n in zip(origin_um, voxel, shape)]
    z, y, x = np.meshgrid(*axes, indexing="ij")
    return (500 + SLOPE[0] * z + SLOPE[1] * y + SLOPE[2] * x).astype(np.float32)


def _read(i, rng, edge=False):
    """A block, its metadata and its context, as the filler stores them."""
    g = GEOMS[i % 3]
    thin = "zyx"[i % 2] if g.oriented else None
    shape = [[16, 48, 48], [32, 48, 48], [32, 32, 32]][i % 3]
    if thin == "y":
        shape = [shape[1], shape[0], shape[2]]
    voxel = np.array([[2.0, 2.0, 2.0], [2.0, 3.0, 2.0]][i % 2])
    origin = rng.uniform(300, 400, 3)
    block = _at(origin, voxel, shape)
    centre = origin + (np.array(shape) - 1) / 2 * voxel
    size = [14, 40, 40] if edge else [40, 40, 40]
    c_origin = centre - (np.array(size) - 1) / 2 * 4 * voxel + rng.uniform(-2, 2, 3) * voxel  # not on the same grid
    context = {"level": 3, "voxel_um": (4 * voxel).tolist(), "origin_vox": [0, 0, 0], "shape": size,
               "origin_um": c_origin.tolist()}
    meta = {"geometry": g.name, "thin_axis": thin, "dataset": "d", "modality": "mri", "level": 1, "voxel_um": voxel.tolist(),
            "origin_um": origin.tolist(), "shape": shape, "license": "spdx:CC-BY-4.0", "key": [0, 0, 0, i],
            "log_stats": [6.5, 0.5]}
    return block, meta, context, _at(c_origin, 4 * voxel, size)


@pytest.mark.parametrize("batching", ["fixed", "packed"])
def test_both_crops_share_their_centre(batching):
    rng = np.random.default_rng(0)
    crops = _Crops(DataConfig(geometries=GEOMS, batching=batching, context_prob=1.0), ["unknown", "mri"], 0, None, None)
    for i in range(60):
        block, meta, context, around = _read(i, rng)
        g = next(q for q in GEOMS if q.name == meta["geometry"])
        t, _, vox, _, _, _, patch, c, _ = crops.sample(block, {**meta, "context": {**context, "voxels": around}}, g, rng)
        ct, _, c_vox, c_level, offset, c_patch = c
        assert list(ct.shape) == g.crop and c_level == 3 and sorted(c_vox) == sorted(context["voxel_um"])
        assert (ct > 0).all()  # inside the stored context
        middle, c_middle = vox * t.shape / 2, offset + c_vox * ct.shape / 2
        assert (np.abs(middle - c_middle) <= c_vox / 2 + 1e-6).all()
        # the intensities confirm it: their means differ by the slope times the distance of the two centres
        order = {"z": [0, 1, 2], "y": [1, 0, 2]}[meta["thin_axis"] or "z"]
        assert float(ct.mean() - t.mean()) == pytest.approx(SLOPE[order] @ (c_middle - middle), abs=0.6)
        assert all(n % p == 0 for n, p in zip(ct.shape, c_patch))


def test_context_beyond_the_edge_of_its_level_holds_no_data():
    rng = np.random.default_rng(1)
    crops = _Crops(DataConfig(geometries=GEOMS, context_prob=1.0), ["unknown", "mri"], 0, None, None)
    block, meta, context, around = _read(2, rng, edge=True)
    *_, c, _ = crops.sample(block, {**meta, "context": {**context, "voxels": around}}, GEOMS[2], rng)
    assert 0.4 < (c[0] > 0).float().mean() < 0.8


def _with_context(groups, rng):
    """A context for the first and the third group."""
    for g in (groups[0], groups[2]):
        b = len(g["level"])
        g["context"] = {"image": torch.from_numpy(rng.random((b, 1, 8, 16, 16))).float(), "patch": [4, 8, 8],
                        "spacing_um": 4 * g["spacing_um"], "level": g["level"] + 2,
                        "offset_um": torch.from_numpy(rng.uniform(-100, 0, (b, 3))).float()}
    return groups


def _encode(enc, g, i=slice(None), context=True):
    c = {k: v[i] if torch.is_tensor(v) else v for k, v in g["context"].items()} if context and "context" in g else None
    return enc(g["image"][i], g["spacing_um"][i], g["level"][i], g["modality"][i], g["patch"], c)[0]


@pytest.mark.parametrize("attention", ["groups", "mask"])
def test_encoder_with_and_without_context(attention):
    enc = _encoder(attention)
    g = _with_context(_groups(np.random.default_rng(0)), np.random.default_rng(1))[0]
    with torch.no_grad():
        plain = _encode(enc, g, context=False)
        torch.nn.init.normal_(enc.context_mark)  # the only weight that the feature adds
        assert torch.equal(plain, _encode(enc, g, context=False))
        seen = _encode(enc, g)
        assert seen.shape == plain.shape and not torch.allclose(seen, plain, atol=1e-3)
        assert torch.allclose(seen[1:2], _encode(enc, g, slice(1, 2)), atol=1e-5)
        far = {**g, "context": {**g["context"], "offset_um": g["context"]["offset_um"] + 50}}
        assert not torch.allclose(seen, _encode(enc, far), atol=1e-4)  # its place matters
        # each crop is modulated by its own voxel size: a context equal to the crop needs the rows to be kept apart
        level = {**g, "context": {**g["context"], "level": g["context"]["level"] + 3}}
        assert not torch.allclose(seen, _encode(enc, level), atol=1e-5)


def test_both_ways_agree_with_contexts():
    results = []
    for attention in ("groups", "mask"):
        torch.manual_seed(1)
        model = MAE(_encoder(attention), [], 32, 1)
        torch.manual_seed(2)
        loss, info = model(_with_context(_groups(np.random.default_rng(0)), np.random.default_rng(1)))
        loss.backward()
        results.append((loss, torch.cat([p.grad.flatten() for p in model.parameters() if p.grad is not None])))
        assert model.context_mark.grad.abs().sum() > 0 and model.encoder.context_mark.grad.abs().sum() > 0
    assert torch.allclose(results[0][0], results[1][0], atol=1e-5) and torch.allclose(results[0][1], results[1][1], atol=1e-5)


@pytest.mark.parametrize("n,n_context,concentration", [(1024, 1024, 1.0), (64, 1024, 1.0), (1024, 1024, 50.0)])
def test_visible_tokens_are_split_at_random(n, n_context, concentration):
    model = MAE(_encoder("groups"), [], 32, 1, context_concentration=concentration)
    torch.manual_seed(0)
    shown = np.array([[(1 - r) * k for r, k in zip(model.shares(n, n_context, 0.75), (n, n_context))] for _ in range(400)])
    assert np.allclose(shown.sum(1), 0.25 * (n + n_context)) and (shown >= 0).all()
    assert (shown[:, 0] <= 0.95 * n + 1e-6).all() and (shown[:, 1] <= 0.95 * n_context + 1e-6).all()
    share = shown[:, 0] / shown.sum(1)
    if n == n_context:
        assert share.mean() == pytest.approx(0.5, abs=0.05)
        assert (share.std() > 0.2) if concentration == 1 else (share.std() < 0.08)


def _pool(root, n=30):
    codec = block_codec("zstd", 1)
    w = ShardWriter(root / "pool" / "w00", max_bytes=10**9, shard_bytes=400_000, codec=codec)
    rng = np.random.default_rng(0)
    for i in range(n):
        block, meta, context, around = _read(i, rng)
        data, how = encode_block(around, codec)
        w.add_read([(*encode_block(block, codec), meta)], (data, {**context, **how}) if i % 5 else None)
    w.close()


@pytest.mark.parametrize("batching", ["fixed", "packed"])
@pytest.mark.parametrize("prob", [0.0, 0.5, 1.0])
def test_training_with_contexts(tmp_path, monkeypatch, batching, prob):
    _pool(tmp_path)
    (tmp_path / "c.yaml").write_text(CONFIG.format(root=tmp_path).replace("batching: packed", f"batching: {batching}"))
    seen, real = [], loop.inputs
    monkeypatch.setattr(loop, "inputs", lambda b, d: seen.append(real(b, d)) or seen[-1])
    over = [f"data.context_prob={prob}"]
    assert loop.main(str(tmp_path / "c.yaml"), over) == 0
    log = (loop.run_dir(loop.load_config(str(tmp_path / "c.yaml"), over)) / "metrics.jsonl").read_text().splitlines()
    assert len(log) == 4 and all(np.isfinite(json.loads(r)["loss"]) for r in log)
    samples = [("context" in g) for groups in seen for g in groups for _ in range(len(g["level"]))]
    assert len(samples) == 32 and {0.0: sum(samples) == 0, 0.5: 3 < sum(samples) < 24, 1.0: 15 < sum(samples)}[prob]


def test_contexts_do_not_depend_on_the_split(tmp_path):
    _pool(tmp_path)
    data = DataConfig(geometries=GEOMS, crops_per_block=3, shard_list=str(write_pin(tmp_path / "pool", "a")), batching="packed",
                      context_prob=0.7)

    def batches(world, workers):
        parts: dict = {}
        for rank in range(world):
            ds = PinnedBatches(tmp_path / "pool", data, ["unknown", "mri"], 8, 4, seed=5, rank=rank, world=world)
            for s, b in enumerate(loop.micro_batches(torch.utils.data.DataLoader(ds, batch_size=None, num_workers=workers))):
                parts.setdefault(s, []).append(b)
        return [loop.inputs(PinnedBatches.join(p), "cpu") for _, p in sorted(parts.items())]

    n = 0
    for a, b in zip(batches(1, 0), batches(2, 2)):
        assert len(a) == len(b)
        for x, y in zip(a, b):
            assert torch.equal(x["image"], y["image"]) and ("context" in x) == ("context" in y)
            if "context" in x:
                n += 1
                assert all(torch.equal(x["context"][k], y["context"][k]) for k in ("image", "offset_um", "spacing_um", "level"))
    assert n


def test_probability_is_checked():
    with pytest.raises(ValueError, match="context_prob"):
        load_config(overrides=["data.context_prob=1.5"])
