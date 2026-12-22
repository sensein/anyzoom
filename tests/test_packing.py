"""Batches of mixed crop sizes: shapes, shared patch layers, attention within a sample, padding and training (issue 15)."""

import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from anyzoom.config import DataConfig, GeometryConfig, ModelConfig, load_config
from anyzoom.data.dataset import PinnedBatches, _Crops
from anyzoom.data.shapes import crop_shapes, patch_for, spread
from anyzoom.model.mae import MAE, make_mask
from anyzoom.model.vit import SharedPatch, build_encoder, pack, run_blocks, token_centres_um
from anyzoom.pool.pins import write_pin
from anyzoom.pool.shards import ShardWriter
from anyzoom.train import loop


@pytest.mark.parametrize("voxel,depth,want", [
    ((10, 10, 10), 1, [1, 8, 8]), ((10, 10, 10), 4, [4, 8, 8]), ((10, 10, 10), 32, [8, 8, 8]),
    ((20, 5, 5), 32, [2, 8, 8]), ((100, 5, 5), 32, [1, 8, 8]), ((5, 20, 5), 16, [8, 2, 8]),
    ((5.128, 7.25, 5.128), 16, [8, 8, 8]),  # a tie between 4 and 8
])
def test_patch_is_as_isotropic_as_possible(voxel, depth, want):
    assert patch_for(voxel, depth) == want


def test_crop_shapes_cover_the_ranges_of_the_plan():
    data = DataConfig()
    by = {g.name: crop_shapes(g, data.template(g), [10.0, 10.0, 10.0], 1024) for g in data.geometries}
    assert [c[1] for c, _ in by["plane"]] == [64, 96, 128, 192, 256]
    assert {c[0] for c, _ in by["slab"]} == {4, 8, 16, 32} and max(c[1] for c, _ in by["slab"]) == 256
    assert [c[0] for c, _ in by["cube"]] == [32, 48, 64, 80]
    for shapes in by.values():
        for crop, patch in shapes:
            assert all(c % p == 0 for c, p in zip(crop, patch))
            assert np.prod(crop) // np.prod(patch) <= 1024
    slab = data.geometries[1]
    assert all(c[1] <= 96 and c[0] <= 8 for c, _ in crop_shapes(slab, [10, 100, 120], [10.0] * 3, 1024))
    assert [c for c, _ in crop_shapes(data.geometries[2], [20, 40, 40], [10.0] * 3, 1024)] == [[32, 32, 32]]  # padded


def test_spread_gives_every_part_of_a_batch_the_same_shares():
    s = np.array(spread([0.3, 0.5, 0.2], 200))
    for part in (s, s[:100], s[100:], s[40:60]):
        assert np.allclose(np.bincount(part, minlength=3) / len(part), [0.3, 0.5, 0.2], atol=0.06)
    assert set(spread([0.3, 0.5, 0.2], 8)) == {0, 1, 2}


def test_shared_patch_is_the_large_kernel_on_repeated_voxels():
    torch.manual_seed(0)
    e, d = SharedPatch(16), SharedPatch(16, reverse=True)
    x = torch.randn(5, 2, 8, 4)
    big = x.repeat_interleave(4, 1).repeat_interleave(2, 3)
    assert torch.allclose(e(x.flatten(1), [2, 8, 4]), e(big.flatten(1), [8, 8, 8]), atol=1e-4)
    t = torch.randn(5, 16)
    full = d(t, [8, 8, 8]).reshape(5, 8, 8, 8)
    assert torch.allclose(d(t, [2, 8, 4]).reshape(5, 2, 8, 4), full.reshape(5, 2, 4, 8, 4, 2).mean((2, 5)), atol=1e-5)
    with pytest.raises(ValueError, match="1, 2, 4 or 8"):
        e(torch.randn(1, 3), [3, 1, 1])


def test_pack_keeps_rows_within_the_length():
    counts = [100, 900, 300, 20, 700, 1500, 5]
    rows = pack(counts, 1024)
    assert sorted(i for r in rows for i in r) == list(range(7))
    assert max(sum(counts[i] for i in r) for r in rows) == 1500 and len(rows) == 3


def _groups(rng):
    out = []
    for crop, patch, b in (([1, 32, 32], [1, 8, 8], 3), ([8, 16, 16], [4, 8, 8], 2), ([16, 16, 16], [8, 8, 8], 2),
                           ([4, 16, 32], [1, 8, 8], 1), ([16, 16, 32], [4, 8, 8], 2)):
        out.append({"image": torch.from_numpy(rng.random((b, 1, *crop))).float(), "patch": patch,
                    "spacing_um": torch.from_numpy(rng.uniform(1, 100, (b, 3))).float(),
                    "level": torch.arange(b).float(), "modality": torch.arange(b) % 3})
    return out


def _encode(enc, groups):
    from anyzoom.model.vit import patchify
    tokens, pos, mods = [], [], []
    for g in groups:
        raw, grid = patchify(g["image"], g["patch"])
        tokens.append(enc.embed(raw, g["patch"]))
        pos.append(token_centres_um(grid, g["patch"], g["spacing_um"]))
        mods += enc.conditions([g])
    return enc.forward_tokens(tokens, pos, mods)


def _encoder(attention):
    torch.manual_seed(0)
    mc = ModelConfig(dim=48, depth=3, heads=2, patch_embed="shared", attention=attention, pack_tokens=64)
    enc = build_encoder(mc, []).eval()
    for p in (enc.ada.weight, enc.embed.size):  # zero at the start, which would hide a mix-up
        torch.nn.init.normal_(p, std=0.1)
    return enc


@pytest.mark.parametrize("attention", ["groups", "mask"])
def test_packed_samples_equal_the_same_samples_alone(attention):
    enc, groups = _encoder(attention), _groups(np.random.default_rng(0))
    with torch.no_grad():
        together = _encode(enc, groups)
        for g, out in zip(groups, together):
            for i in range(len(g["level"])):
                one = {k: v[i:i + 1] if torch.is_tensor(v) else v for k, v in g.items()}
                alone, _ = enc(one["image"], one["spacing_um"], one["level"], one["modality"], g["patch"])
                assert torch.allclose(out[i], alone[0], atol=1e-5)
        groups[1]["image"][0] += 1.0
        changed = _encode(enc, groups)
    assert not torch.allclose(changed[1][0], together[1][0], atol=1e-3)
    assert torch.allclose(changed[1][1], together[1][1], atol=1e-6)
    assert all(torch.allclose(a, b, atol=1e-6) for i, (a, b) in enumerate(zip(changed, together)) if i != 1)


def test_both_ways_give_the_same_gradients():
    grads = []
    for attention in ("groups", "mask"):
        torch.manual_seed(1)
        model = MAE(_encoder(attention), [], 32, 1)
        torch.manual_seed(2)
        loss, _ = model(_groups(np.random.default_rng(0)))
        loss.backward()
        grads.append(torch.cat([p.grad.flatten() for p in model.parameters() if p.grad is not None]))
    assert grads[0].shape == grads[1].shape and torch.allclose(*grads, atol=1e-5)


def test_loss_counts_samples_equally_and_skips_tokens_without_data():
    model = MAE(_encoder("groups"), [], 32, 1).eval()
    groups = _groups(np.random.default_rng(0))
    alone = []
    for g in groups:
        torch.manual_seed(0)
        alone.append((float(model([g])[0]), len(g["level"])))
    n = sum(b for _, b in alone)
    torch.manual_seed(0)
    first = float(model(groups[:1])[0])
    assert first == pytest.approx(alone[0][0]) and n == 10

    has = torch.zeros(3, 16, dtype=torch.bool)
    has[:2, :8] = True  # the third sample is empty
    g = {**groups[0], "has_data": has}
    keep = make_mask(3, (1, 4, 4), 0.75, "cpu", has)
    assert (keep[:2] < 8).all()  # tokens with data are shown first
    torch.manual_seed(0)
    a = model([g])[0]
    torch.manual_seed(0)
    changed = g["image"].clone()
    changed[2] = 7.0
    changed[:2, :, :, 16:] = 3.0  # the tokens without data
    assert torch.allclose(a, model([{**g, "image": changed}])[0])


GEOMS = [GeometryConfig("plane", 0.3, [1, 32, 32], [1, 8, 8], [1, 16, 16], [1, 32, 32]),
         GeometryConfig("slab", 0.5, [8, 32, 32], [4, 8, 8], [4, 16, 16], [16, 32, 32]),
         GeometryConfig("cube", 0.2, [24, 24, 24], [8, 8, 8], [16, 16, 16], [24, 24, 24])]


def _pool(root):
    w = ShardWriter(root / "pool" / "w00", max_bytes=10**9, shard_bytes=400_000)
    rng = np.random.default_rng(0)
    for i in range(30):
        g = GEOMS[i % 3]
        shape = ((16, 48, 48), (32, 48, 48), (32, 32, 32))[i % 3]
        if i >= 27:
            shape = [max(1, n // 4) if g.name == "cube" else n for n in shape]  # too small, even with padding
        w.add(rng.integers(0, 4000, shape, dtype=np.uint16), {
            "geometry": g.name, "thin_axis": "z" if g.oriented else None, "dataset": "d", "modality": "mri", "level": i % 3,
            "voxel_um": [[50.0, 50.0, 50.0], [50.0, 12.5, 12.5]][i % 2], "license": "spdx:CC-BY-4.0", "key": [0, 0, 0, i]})
    w.close()


CONFIG = """
storage: {{root: {root}, max_bytes: 2GB, cache_bytes: 200MB, pool_bytes: 1GB, runs_reserve_bytes: 500MB, pack_bytes: 8MiB}}
data:
  batching: packed
  geometries:
    - {{name: plane, weight: 0.3, crop: [1, 32, 32], patch: [1, 8, 8], low: [1, 16, 16], high: [1, 32, 32]}}
    - {{name: slab, weight: 0.5, crop: [8, 32, 32], patch: [4, 8, 8], low: [4, 16, 16], high: [16, 32, 32]}}
    - {{name: cube, weight: 0.2, crop: [24, 24, 24], patch: [8, 8, 8], low: [16, 16, 16], high: [24, 24, 24]}}
  crops_per_block: 2
  min_pool_shards: 1
model: {{dim: 48, depth: 1, heads: 2, decoder_dim: 32, decoder_depth: 1, patch_embed: shared}}
train: {{samples: 32, global_batch: 8, num_workers: 0, log_every: 1, warmup_samples: 4, amp: none}}
run: {{root: {root}/runs, name: t}}
"""


@pytest.mark.parametrize("attention", ["groups", "mask"])
def test_training_with_every_geometry_in_each_batch(tmp_path, monkeypatch, attention):
    _pool(tmp_path)
    (tmp_path / "c.yaml").write_text(CONFIG.format(root=tmp_path))
    seen, real = [], loop.inputs

    def spy(batch, device):
        out = real(batch, device)
        seen.append([tuple(g["image"].shape[2:]) for g in out for _ in range(len(g["level"]))])
        return out

    monkeypatch.setattr(loop, "inputs", spy)
    cfg = loop.load_config(str(tmp_path / "c.yaml"), [f"model.attention={attention}"])
    assert loop.main(str(tmp_path / "c.yaml"), [f"model.attention={attention}"]) == 0
    log = [json.loads(x) for x in (loop.run_dir(cfg) / "metrics.jsonl").read_text().splitlines()]
    assert len(log) == 4 and all(np.isfinite(r["loss"]) for r in log)
    for shapes in seen:
        assert len(shapes) == 8
        assert any(s[0] == 1 for s in shapes) and any(s[0] == s[1] for s in shapes) and any(1 < s[0] < s[1] for s in shapes)
    assert len({s for shapes in seen for s in shapes}) > 5


def _pinned(root, world=1, accumulate=1, workers=0, start=0, steps=6):
    write = root / "pool" / "pins" / "a.json"
    if not write.exists():
        write_pin(root / "pool", "a")
    data = DataConfig(geometries=GEOMS, crops_per_block=3, shard_list=str(write), batching="packed")
    parts: dict = {}
    for rank in range(world):
        ds = PinnedBatches(root / "pool", data, ["unknown", "mri"], 8, steps, seed=5, rank=rank, world=world,
                           start_step=start, accumulate=accumulate)
        for i, b in enumerate(loop.micro_batches(torch.utils.data.DataLoader(ds, batch_size=None, num_workers=workers))):
            parts.setdefault(start + i // accumulate, {})[rank * accumulate + i % accumulate] = b
    return {s: PinnedBatches.join([p[j] for j in sorted(p)]) for s, p in parts.items()}


@pytest.mark.parametrize("layout", [dict(world=2), dict(accumulate=4), dict(world=2, workers=3), dict(start=3)])
def test_packed_samples_do_not_depend_on_the_split(tmp_path, layout):
    _pool(tmp_path)
    want, got = _pinned(tmp_path), _pinned(tmp_path, **layout)
    assert set(got) == set(range(layout.get("start", 0), 6))
    for s, b in got.items():
        assert len(b["groups"]) == len(want[s]["groups"])
        for x, y in zip(b["groups"], want[s]["groups"]):
            assert torch.equal(x["block"], y["block"]) and x["patch"].tolist() == y["patch"].tolist()
            assert torch.equal(loop.inputs(x, "cpu")[0]["image"], loop.inputs(y, "cpu")[0]["image"])


def test_a_small_block_is_padded_and_the_padding_is_not_data():
    data = DataConfig(geometries=GEOMS, batching="packed")
    crops = _Crops(data, ["unknown", "mri"], 0, None, None)
    meta = {"geometry": "cube", "thin_axis": None, "voxel_um": [10.0] * 3, "modality": "mri", "level": 0, "key": [0]}
    block = np.full((10, 40, 40), 500, np.uint16)
    assert crops.usable(block.shape, meta) and not crops.usable((7, 40, 40), meta)
    b = crops.collate([crops.sample(block, meta, GEOMS[2], np.random.default_rng(i)) for i in range(4)])
    (g,) = b["groups"]
    assert g["image"].shape[2:] == (16, 16, 16)
    assert ((g["image"] > 0).float().mean((1, 2, 3, 4)) == 10 / 16).all()


def test_packed_needs_the_shared_kernel():
    with pytest.raises(ValueError, match="patch_embed"):
        load_config(overrides=["data.batching=packed"])
    a, b = (load_config(overrides=["data.batching=packed", "model.patch_embed=shared", f"model.attention={x}"])
            for x in ("groups", "mask"))
    assert a.hash() == b.hash()  # only the speed differs


def test_run_blocks_of_one_group_needs_no_packing():
    enc = _encoder("mask")
    x, pos, mod = torch.randn(2, 5, 48), torch.rand(2, 5, 3), torch.randn(2, 6 * 48)
    a = run_blocks(enc.blocks, enc.rope, [x], [pos], [mod], "mask")[0]
    assert torch.equal(a, run_blocks(enc.blocks, enc.rope, [x], [pos], [mod], "groups")[0])


def test_more_shapes_add_few_operations():
    """A GPU starts every operation on its own, so a pass per token count would cost more time to start than to compute."""
    from torch.utils._python_dispatch import TorchDispatchMode

    class Count(TorchDispatchMode):
        n = 0

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            self.n += not func.is_view
            return func(*args, **(kwargs or {}))

    enc = _encoder("groups")
    rng = torch.Generator().manual_seed(0)

    def operations(counts):
        x, pos, mods = ([torch.rand(2, *s, generator=rng) for s in shapes] for shapes in (
            [(n, 48) for n in counts], [(n, 3) for n in counts], [(6 * 48,)] * len(counts)))
        with Count() as c:
            run_blocks(enc.blocks, enc.rope, x, pos, mods)
        return c.n

    assert operations(range(4, 14)) < 3 * operations([4, 5])


def test_compiled_blocks_give_the_same_result():
    from anyzoom.model.vit import Block, compile_blocks
    results, model = [], None
    for compiled in (False, True):
        torch.manual_seed(1)
        model = MAE(_encoder("groups"), [], 32, 1)
        if compiled:
            compile_blocks(model)
            assert all(b.compiled for b in model.modules() if isinstance(b, Block))
        torch.manual_seed(2)
        loss, _ = model(_groups(np.random.default_rng(0)))
        loss.backward()
        results.append((loss, torch.cat([p.grad.flatten() for p in model.parameters() if p.grad is not None])))
    assert torch.allclose(results[0][0], results[1][0], atol=1e-5) and torch.allclose(results[0][1], results[1][1], atol=1e-5)
    alone = _groups(np.random.default_rng(1))[:1]
    assert torch.isfinite(model(alone)[0])
