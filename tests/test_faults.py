"""Blocks without the data that their tissue mask promises, and slabs joined at wrong positions."""

import json

import numpy as np

from anyzoom.config import GeometryConfig, load_config
from anyzoom.pool.faults import find_blank, lacks_data, misplaced, misplaced_strips, strips_apart
from anyzoom.pool.fill import MissingDataError, Sampler, SourceSet
from anyzoom.pool.pins import _scan, check_pool, pins_dir, read_index, write_pin
from anyzoom.pool.shards import ShardWriter, block_codec, encode_block, list_shards
from anyzoom.sources.dandi import Asset
from anyzoom.sources.ngff import read_pyramid
from anyzoom.timing import StageClock


def test_share_of_data_against_tissue():
    assert lacks_data(0.0, {}) and lacks_data(0.0, {"tissue_fraction": None})
    assert lacks_data(0.5, {"tissue_fraction": 0.9}) and not lacks_data(0.8, {"tissue_fraction": 0.9})
    assert not lacks_data(0.3, {"tissue_fraction": 0.1})


def test_acquisitions_with_positions_in_voxels():
    names = misplaced_strips()
    assert len(strips_apart()) == 26 and len(strips_apart() & names) == 9
    assert len(names) == 35 and not any("_chunk-" in n for n in names)
    old = {"asset": f"dandi:000108/{min(names)}"}
    assert misplaced(old) and not misplaced({**old, "positions": "voxels, corrected"}) and not misplaced({"asset": "dandi:1/a"})


def _pool(root, n=40):
    """Blocks of which every fifth is blank and every seventh is half blank."""
    codec, rng = block_codec("zstd", 1), np.random.default_rng(0)
    w = ShardWriter(root / "pool" / "w00", max_bytes=10**9, shard_bytes=60_000, codec=codec)
    for i in range(n):
        x = rng.integers(1, 4000, (16, 48, 48), dtype=np.uint16)
        x[: 16 if i % 5 == 0 else 8 if i % 7 == 0 else 0] = 0
        meta = {"geometry": "slab", "thin_axis": "z", "dataset": "d", "modality": "mri", "level": i % 2, "part": i,
                "voxel_um": [1.0, 1.0, 1.0], "license": "spdx:CC-BY-4.0", "asset": f"a{i % 3}", "tissue_fraction": 0.95}
        w.add_read([(*encode_block(x, codec), meta)], None)
    w.close()
    return {i for i in range(n) if i % 5 == 0 or i % 7 == 0}


def test_a_checked_list_leaves_blank_blocks_out(tmp_path):
    blank = _pool(tmp_path)
    pool = tmp_path / "pool"
    plain, checked = write_pin(pool, "plain"), write_pin(pool, "checked", check=True, workers=2, log=lambda *a, **k: None)

    def used(pin):
        return {m["part"] for *_, m in read_index(pool, pin, lambda s, m: True)["slab"]}
    assert used(plain) == set(range(40)) and used(checked) == set(range(40)) - blank
    assert used(checked) == set(range(40)) - blank  # and from the index kept beside the list
    summary = json.loads(checked.read_text())["check"]
    assert summary["without_data"] == {"d": len(blank)} and summary["completely_blank"] == 8 and summary["blocks"] == {"d": 40}
    assert sum(summary["without_data_by_level"].values()) == len(blank) and summary["assets_without_data"] == 3
    assert sorted(p.name for p in pins_dir(pool).glob("*.json")) == ["checked.json", "plain.json"]
    counts = check_pool(pool, shards=2, workers=1, log=lambda *a, **k: None)
    assert counts["shards"] == 2 and 0 < counts["blocks"]["d"] < 40
    assert len(list_shards(pool)) > 2 and find_blank(pool, _scan(pool, plain)[:1], 1)[1]["blocks"] == {"d": 1}


def test_the_filler_drops_a_read_whose_chunks_are_missing(tmp_path):
    """The store has a coarse level with tissue and no file of the fine one, as 90 images of DANDI:000108."""
    import zarr
    g = zarr.open_group(zarr.storage.MemoryStore(), mode="w", zarr_format=2)
    rng = np.random.default_rng(0)
    fine = rng.integers(3000, 4000, (64, 128, 128), dtype=np.uint16)
    fine[..., 88:] = rng.integers(20, 40, (64, 128, 40))
    full, sets = g.create_array("0", shape=fine.shape, dtype="u2", chunks=(32, 32, 32), fill_value=0), []
    full[:, :64] = fine[:, :64]  # the other half is never written
    g.create_array("1", data=fine[::2, ::2, ::2], chunks=(32, 32, 32))
    for i in range(2):
        sets.append({"path": str(i), "coordinateTransformations": [{"type": "scale", "scale": [2.0**i] * 3}]})
    g.attrs["multiscales"] = [{"version": "0.4", "datasets": sets, "axes": [
        {"name": n, "type": "space", "unit": "micrometer"} for n in "zyx"]}]
    a = Asset("", "x", "u/", "zarr", "", 10)
    cfg = load_config()
    cfg.data.geometries = [GeometryConfig("cube", 1.0, [16, 16, 16], [8, 8, 8], block=[16, 16, 16])]
    cfg.pool.max_level_voxel_um, cfg.pool.tissue_fraction = 1.0, 1.0
    s = Sampler.__new__(Sampler)
    Sampler.__init__(s, cfg, [SourceSet("d", "lightsheet", 1.0, [a])], None, mask_root=tmp_path)
    s.clock = StageClock()
    s._pyramids[a.url] = g, read_pyramid(g)
    good = lost = 0
    for i in range(40):
        try:
            (x, m), = s.sample((0, 0, 0, i))
            good += 1
            assert m["data_fraction"] > 0.8 * m["tissue_fraction"] and np.count_nonzero(x) == round(m["data_fraction"] * x.size)
        except MissingDataError as exc:
            lost += 1
            assert "missing in the archive" in str(exc)
    assert good > 5 and lost > 5
