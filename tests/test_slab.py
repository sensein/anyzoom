"""Strips of one acquisition as one volume (issue 12)."""

import numpy as np
import pytest
import zarr

from anyzoom.config import GeometryConfig, load_config
from anyzoom.pool.fill import Sampler, SourceSet
from anyzoom.sources.dandi import Asset
from anyzoom.sources.ngff import IncompletePyramidError, read_pyramid
from anyzoom.sources.slab import Slab, group_strips
from anyzoom.timing import StageClock

NAME = "sub-A/ses-1/micr/sub-A_ses-1_sample-{}_stain-{}_run-1_chunk-{}_SPIM.ome.zarr"
VOXEL = (2.0, 4.0, 2.0)


@pytest.fixture(autouse=True)
def _pitch(monkeypatch):
    monkeypatch.setattr("anyzoom.sources.slab.PITCH", 64 / 96)  # the strips here overlap more than those of the dandiset


def _truth(shape=(32, 224, 128)):
    """Smooth tissue, bright enough to take part in the comparison of strips."""
    z, y, x = np.meshgrid(*(np.arange(n) for n in shape), indexing="ij")
    return 2000 + 800 * np.sin(y / 17) + 500 * np.cos(x / 11) + 5 * z


def _strip(v, y0, gain=1.0, voxel=VOXEL, levels=3, zero=None, per_um=1.0, z0=100, says=None):
    """A strip store of 96 voxels in y from y0, with levels by averaging, as in DANDI:000108 (five axes)."""
    a = v[:, y0:y0 + 96] * gain
    if zero:
        a = a.copy()
        a[:, zero[0]:zero[1]] = 0
    g = zarr.open_group(zarr.storage.MemoryStore(), mode="w", zarr_format=2)
    sets, says = [], says or voxel
    for i in range(levels):
        g.create_array(str(i), data=np.rint(a).astype(np.uint16)[None, None], chunks=(1, 1, 16, 16, 16))
        tr = [{"type": "scale", "scale": [1, 1, *(s * 2**i for s in says)]},
              {"type": "translation", "translation": [0, 0, z0, y0 * voxel[1] / per_um, 0]}] if voxel else []
        sets.append({"path": str(i), "coordinateTransformations": tr})
        n = [s // 2 * 2 for s in a.shape]
        a = a[: n[0], : n[1], : n[2]].reshape(n[0] // 2, 2, n[1] // 2, 2, n[2] // 2, 2).mean((1, 3, 5))
    g.attrs["multiscales"] = [{"version": "0.4", "datasets": sets, "axes": [
        {"name": "t", "type": "time"}, {"name": "c", "type": "channel"},
        *({"name": n, "type": "space", "unit": "micrometer"} for n in "zyx")]}]
    return g


def _open(*groups):
    return [(g, read_pyramid(g)) for g in groups]


def test_grouping_by_acquisition():
    a = [Asset("000108", NAME.format(s, st, c), f"u{s}{st}{c}/", "zarr", "", 10) for s in (1, 2) for st in ("LEC", "NN")
         for c in (1, 2, 10)]
    out = group_strips(a[1:], empty=a[:1])
    assert [len(g.strips) for g in out] == [2, 3, 3, 3] and out[0].absent == [a[0].path] and out[1].size == 30
    left = group_strips(a, apart={out[1].path})
    assert [getattr(g, "strips", None) is None for g in left] == [False, True, True, True, False, False]
    assert out[0].path == NAME.format(1, "LEC", 0).replace("_chunk-0", "") and len({g.url for g in out}) == 4


def test_strips_are_joined_at_every_level():
    v = _truth()
    s = Slab(_open(_strip(v, 128), _strip(v, 0), _strip(v, 64)))  # overlaps of 32 voxels, in any order
    assert s.pyramid.levels[0].shape == v.shape and s.pyramid.levels[2].shape == (8, 56, 32) and s.dropped == 0
    assert s.covered_share == pytest.approx(224 / 288)
    assert np.abs(s["0"][:].astype(float) - v).max() <= 1
    coarse = v.reshape(8, 4, 56, 4, 32, 4).mean((1, 3, 5))
    assert np.abs(s["2"][:].astype(float) - coarse).max() <= 1
    assert np.array_equal(s["0"][3, 50:120, 5:9], s["0"][:][3, 50:120, 5:9])
    assert s.pyramid.levels[1].translation_um == (101.0, 2.0, 1.0)  # centre of the first voxel of the level
    assert s.seams(0, [0, 60, 0], [8, 140, 8]) == [[4, 36], [68, 80]] and s.seams(0, [0, 100, 0], [8, 120, 8]) == []


@pytest.mark.parametrize("voxel", [(2.0, 4.0, 2.0), (0.4, 0.4, 0.4)])
def test_positions_in_voxels_are_corrected(voxel):
    """35 acquisitions of DANDI:000108 state the positions in voxels and call them micrometers."""
    v = _truth()
    right = Slab(_open(*(_strip(v, y, voxel=voxel) for y in (0, 64, 128))))
    wrong = Slab(_open(*(_strip(v, y, voxel=voxel, per_um=voxel[1]) for y in (0, 64, 128))))
    assert right.positions == "as stated" and wrong.positions == "voxels, corrected" and wrong.dropped == 0
    assert np.array_equal(right["0"][:], wrong["0"][:]) and np.array_equal(right["2"][:], wrong["2"][:])
    for a, b in zip(right.pyramid.levels, wrong.pyramid.levels):
        assert a.shape == b.shape and np.allclose(a.translation_um, b.translation_um)


def test_a_missing_strip_does_not_change_the_unit():
    v = _truth((32, 288, 128))
    for voxel in ((2.0, 4.0, 2.0), (0.4, 0.4, 0.4)):
        for per_um, positions in ((1.0, "as stated"), (voxel[1], "voxels, corrected")):
            s = Slab(_open(*(_strip(v, y, voxel=voxel, per_um=per_um) for y in (0, 128, 192))), missing=1)
            assert s.positions == positions and s.pyramid.levels[0].shape == v.shape


def test_a_strip_with_another_voxel_size_or_depth_is_put_in_place():
    """Six acquisitions of DANDI:000108 have a strip that states 1 um, and ten have strips without the depth of the slab."""
    v = _truth((32, 288, 128))
    y = (0, 64, 128, 192)
    right = Slab(_open(*(_strip(v, k, z0=240_012) for k in y)))
    for per_um in (1.0, VOXEL[1]):
        size = Slab(_open(*(_strip(v, k, per_um=per_um, says=(1.0, 1.0, 1.0) if k == 0 else None) for k in y)))
        assert size.positions.endswith("voxel size of 1 strips") and size.missing == 0 and len(size.strips) == 4
        assert all(np.array_equal(size[str(i)][:], right[str(i)][:]) for i in range(3))
    depth = Slab(_open(*(_strip(v, k, z0=240_012 if k else 8) for k in y)))
    assert depth.positions == "depth of 1 strips" and depth.pyramid.levels[0].translation_um[0] == 240_008
    assert depth.pyramid.levels[0].shape == (34, 288, 128) and depth.pyramid.levels[2].shape[0] in (8, 9)
    assert (depth["0"][2:32, 200:] == right["0"][:30, 200:]).all()


def test_brightness_of_a_strip_is_adjusted_in_the_overlap_only():
    v = _truth()
    s = Slab(_open(_strip(v, 0), _strip(v, 64, gain=1.5)))
    out = s["0"][:].astype(float)
    assert np.abs(out[:, :60] - v[:, :60]).max() <= 1
    assert np.abs(out[:, 100:160] - 1.5 * v[:, 100:160]).max() <= 2  # interiors keep their values
    ratio = (out / v[:, :160]).mean((0, 2))
    assert (np.diff(ratio[60:104]) > -0.02).all() and np.abs(np.diff(ratio)).max() < 0.06  # no edge
    plain = _open(_strip(v, 64, gain=1.5))[0][0]["0"][0, 0]
    assert np.array_equal(s["0"][:, 96:160], plain[:, 32:])  # outside the overlap: the strip itself


def test_no_data_in_one_strip_does_not_darken_the_other():
    v = _truth()
    s = Slab(_open(_strip(v, 0), _strip(v, 64, zero=(0, 16))))
    assert np.abs(s["0"][:].astype(float) - v[:, :160]).max() <= 1


def test_repeated_absent_and_misplaced_strips():
    v = _truth()
    again = Slab(_open(_strip(v, 0), _strip(v, 8), _strip(v, 64)))
    assert again.dropped == 1 and len(again.strips) == 2
    gap = Slab(_open(_strip(v, 0), _strip(v, 128)), missing=1)
    assert (gap["0"][:, 100:120] == 0).all() and gap.missing == 1 and gap.covered_share == 1
    assert gap.seams(0, [0, 90, 0], [8, 140, 8]) == [[6, 38]]
    odd = Slab(_open(_strip(v, 0), _strip(v, 64), _strip(v, 128, voxel=(1.0, 1.0, 1.0))))
    assert odd.missing == 1 and len(odd.strips) == 2
    with pytest.raises(IncompletePyramidError, match="no voxel size"):
        read_pyramid(_strip(v, 0, voxel=None))
    with pytest.raises(IncompletePyramidError, match="no strip"):
        Slab([])


def test_blocks_from_a_slab_cross_strips(tmp_path):
    v = _truth()
    cfg = load_config(overrides=[f"storage.root={tmp_path}", "pool.tissue_fraction=1"])
    cfg.data.geometries = [GeometryConfig("slab", 1.0, [4, 64, 64], [4, 8, 8])]
    strips = [Asset("000108", NAME.format(1, "LEC", c), f"s{c}/", "zarr", "", 5) for c in range(4)]
    slab = group_strips(strips)[0]
    s = Sampler(cfg, [SourceSet("d", "mri", 1.0, [slab], "spdx:CC-BY-4.0")], type("F", (), {"clock": StageClock()})(),
                tmp_path / "masks")
    for c, y0 in enumerate((0, 64, 128)):
        s._pyramids[strips[c].url] = _open(_strip(v, y0))[0]
    s.unusable[strips[3].name] = "broken"
    crossing = 0
    for i in range(12):
        for block, m in s.sample((0, 0, 0, i)):
            assert m["asset"] == slab.name and m["strips"] == 3 and m["strips_missing"] == 1
            if m["level"] == 0:
                at = tuple(slice(o, o + n) for o, n in zip(m["origin_vox"], m["shape"]))
                assert np.abs(block.astype(float) - v[at]).max() <= 1
            crossing += bool(m["seams_y"])
            assert all(0 <= a < b <= m["shape"][1] for a, b in m["seams_y"])
    assert crossing > 3
    assert len(list((tmp_path / "masks").glob("*.npz"))) == 1  # one mask for the slab


def test_verify_tells_rounding_from_a_difference(tmp_path, monkeypatch):
    from anyzoom.pool import verify

    slab = Slab(_open(_strip(_truth(), 0), _strip(_truth(), 64)))["0"][:]
    m = {"asset": "a", "level": 0, "origin_vox": [0, 0, 0], "seams_y": [[64, 96]]}
    monkeypatch.setattr(verify, "Sampler", lambda *a, **k: type("S", (), {
        "sets": [SourceSet("d", "mri", 1.0, [Asset("", "a", "u/", "zarr", "u", 1)])],
        "read": lambda self, asset, level, lo, hi: slab,
        "pyramid": lambda self, asset: (type("Joined", (), {"positions": "as stated"}), None)})())
    monkeypatch.setattr(verify, "resolve_sources", lambda cfg, log=None: [])
    monkeypatch.setattr(verify, "list_shards", lambda root: [tmp_path / "w00" / "shard-000000.tar"])
    for off, seams, kind, more in ((0, [[64, 96]], "equal", {"strips": 2}), (1, [[64, 96]], "rounding", {}),
                                   (2, [[64, 96]], "different", {}), (1, None, "different", {}),
                                   (2, [[64, 96]], "moved", {"strips": 2, "positions": "depth of 1 strips"})):
        have = slab.copy()
        have[0, 70, 5] += off
        monkeypatch.setattr(verify, "read_shard", lambda p, context, x=have, s=seams, e=more: [(x, {**m, "seams_y": s, **e})])
        r = verify.verify_blocks(load_config(), None, tmp_path, blocks=1, log=lambda _: None)
        assert r["fillers"] == {f"w00 {kind}": 1} and r["checked"] == 1 and len(r["examples"]) == (kind == "different")


def test_reads_follow_the_chunks_of_the_strip():
    v = _truth()
    s = Slab(_open(_strip(v, 0), _strip(v, 60), _strip(v, 124)))  # chunk boundaries at 60, 76, ... in the second strip
    region = Sampler.region
    for centre in ([16, 110, 60], [4, 118, 100], [30, 101, 2]):
        lo, hi = region(None, s.pyramid.levels[0].shape, (16, 16, 16), [16, 16, 16], 0, 1, centre, s.grid(0, centre))
        assert (lo[1] - 60) % 16 == 0 and hi[1] - lo[1] == 16 and lo[1] <= centre[1] <= hi[1]
    for y in range(0, 220, 7):  # always inside the level, and large enough
        lo, hi = region(None, (32, 220, 128), (16, 16, 16), [16, 40, 16], 0, 1, [5, y, 5], (0, 60, 0))
        assert 0 <= lo[1] and hi[1] <= 220 and 40 <= hi[1] - lo[1] <= 64
