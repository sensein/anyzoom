"""Evaluation sets: license, provenance and held-out checks, and labels brought to the grid of a view (issue 22)."""

from dataclasses import replace

import numpy as np
import pytest
import yaml
import zarr

from anyzoom.convert import write_ome_zarr
from anyzoom.evalsets import EvalSetError, Volume, load_set, load_sets
from anyzoom.sources.ngff import read_pyramid

BASE = {"title": "t", "source": {"dandiset": "001278"}, "license": "CC-BY-4.0", "license_source": "metadata", "modality": "mri",
        "roles": ["external_test", "label_efficiency"], "provenance": "human", "provenance_note": "drawn by hand",
        "classes": {1: "cortex", 2: "white_matter"},
        "cases": [{"specimen": "Hb1", "image": "x/sub-Hb1/image.ome.zarr", "labels": "x/sub-Hb1/labels.ome.zarr"}]}


def written(tmp_path, **change):
    p = tmp_path / "s.yaml"
    p.write_text(yaml.safe_dump({**BASE, **change}))
    return load_set(p)


def test_every_set_of_the_repository_is_complete():
    sets = load_sets()
    assert len(sets) >= 5
    for s in sets.values():
        assert s.license and s.license_source and s.provenance_note and (s.cases or s.not_loadable)
        assert all(t for t in s.terms.values()) or s.not_loadable
    assert sets["subcortical_nuclei"].report_as == "accuracy" and sets["supersynth"].report_as == "agreement"
    with pytest.raises(EvalSetError, match="must not train"):
        sets["selma3d_2024"].require(training=True)
    with pytest.raises(EvalSetError, match="must not train"):
        sets["oct_vessels"].require(training=True)
    sets["subcortical_nuclei"].require(training=True)


def test_a_set_without_a_license_is_refused(tmp_path):
    s = written(tmp_path, license=None, license_source="not shown on the record")
    for training in (False, True):
        with pytest.raises(EvalSetError, match="no confirmed license"):
            s.open("Hb1", None, tmp_path, training)


@pytest.mark.parametrize("change, message", [
    ({"provenance": "good"}, "provenance"),
    ({"roles": ["train"]}, "roles"),
    ({"classes": {1: "nose"}}, "nose"),
    ({"cases": [{**BASE["cases"][0], "specimen": "Hb2", "image": "x/sub-Hb2/i.zarr"}]}, "heldout"),
])
def test_wrong_statements_are_refused(tmp_path, change, message):
    with pytest.raises(EvalSetError, match=message):
        written(tmp_path, **change)


def volume(tmp_path, spec, image, image_um, labels, labels_um, mask=None):
    """Two arrays that share the outer corner of their first voxel."""
    def store(name, x, um, kind):
        write_ome_zarr(tmp_path / name, x, [um] * 3, [um / 2] * 3, labels=kind)
        g = zarr.open_group(str(tmp_path / name), mode="r")
        return g, read_pyramid(g)
    return Volume(spec, spec.cases[0], store("i", image, image_um, False), store("l", labels, labels_um, True),
                  store("m", mask, labels_um, True) if mask is not None else None)


def test_labels_follow_the_voxels_of_the_view(tmp_path):
    rng = np.random.default_rng(0)
    truth = rng.integers(0, 3, (16, 16, 16)).astype(np.uint8)
    fine = np.kron(truth, np.ones((4, 4, 4), np.uint8))
    s = written(tmp_path)
    coarse = np.asarray(rng.integers(1, 200, (32, 32, 32)), np.uint16)
    v = volume(tmp_path / "a", s, coarse, 20.0, fine, 10.0)  # labels finer than the image
    w = v.view(0, (0, 0, 0), (32, 32, 32))
    assert (w.labels == np.kron(truth, np.ones((2, 2, 2), int))).all() and w.known.all() and (w.image == coarse).all()
    v = volume(tmp_path / "b", s, np.kron(coarse, np.ones((2, 2, 2), np.uint16)), 10.0, truth, 40.0)  # coarser
    w = v.view(0, (8, 4, 0), (8, 16, 32))
    assert (w.labels == fine[8:16, 4:20, :32]).all()
    w = v.view(1, (4, 2, 0), (4, 8, 16))  # the same place, one level up
    assert (w.labels == fine[8:16:2, 4:20:2, :32:2]).all() and w.origin_um[0] == pytest.approx(90)
    w = v.view(0, (-8, 0, 56), (16, 8, 16))  # partly outside
    assert not w.known[:8].any() and not w.known[:, :, 8:].any() and w.known[8:, :, :8].all() and not w.image[:8].any()


def test_a_voxel_gets_the_label_that_covers_most_of_it(tmp_path):
    labels = np.zeros((32, 32, 32), np.uint8)
    labels[:, :, :3] = 1
    v = volume(tmp_path / "a", written(tmp_path), np.ones((8, 8, 8), np.uint8), 40.0, labels, 10.0)
    assert (v.view(0, (0, 0, 0), (8, 8, 8)).labels[..., :2] == [1, 0]).all()
    labels[:, :, 1:3] = 0
    v = volume(tmp_path / "b", written(tmp_path), np.ones((8, 8, 8), np.uint8), 40.0, labels, 10.0)
    assert not v.view(0, (0, 0, 0), (8, 8, 8)).labels.any()


def test_ignored_masked_and_unexplained_values(tmp_path):
    labels = np.zeros((32, 32, 32), np.uint8)
    labels[:8], labels[8:16] = 1, 9
    mask = np.ones_like(labels)
    mask[:, :16] = 0
    image = np.ones((32, 32, 32), np.uint8)
    s = written(tmp_path, ignore=[9])
    w = volume(tmp_path / "a", s, image, 10.0, labels, 10.0, mask).view(0, (0, 0, 0), (32, 32, 32))
    assert not w.known[8:16].any() and not w.known[:, :16].any() and w.known[:8, 16:].all() and w.known[16:, 16:].all()
    with pytest.raises(EvalSetError, match=r"\[9\]"):
        volume(tmp_path / "b", written(tmp_path), image, 10.0, labels, 10.0).view(0, (0, 0, 0), (32, 32, 32))


def test_instances_keep_their_numbers(tmp_path):
    labels = np.zeros((32, 32, 32), np.uint16)
    labels[4:12, 4:12, 4:12], labels[20:28, 4:12, 4:12] = 7, 300
    s = replace(written(tmp_path), classes={"any": "nucleus_soma"})
    w = volume(tmp_path / "a", s, np.ones((16, 16, 16), np.uint8), 20.0, labels, 10.0).view(0, (0, 0, 0), (16, 16, 16))
    assert set(np.unique(w.instances)) == {0, 7, 300} and ((w.instances > 0) == (w.labels == 1)).all()
    assert (w.instances == 7).sum() == 64


def test_a_tilted_label_file_lands_on_its_image(tmp_path):
    """A small label block of a tilted scan: its place along the axes of the image comes from both affines."""
    nib = pytest.importorskip("nibabel")
    from anyzoom.convert import convert
    rng = np.random.default_rng(0)
    c, t = np.cos(np.radians(10)), np.sin(np.radians(10))
    affine = np.eye(4)
    affine[:3, :3] = np.array([[1, 0, 0], [0, c, -t], [0, t, c]]) * 0.12
    affine[:3, 3] = [-20, 30, 5]
    image = rng.integers(1, 1000, (40, 48, 56)).astype(np.int16)  # x, y, z
    corner, size = np.array([5, 12, 20]), (16, 20, 24)
    part = tuple(slice(a, a + n) for a, n in zip(corner, size))
    labels = (1 + image[part] % 2).astype(np.uint8)
    moved = affine.copy()
    moved[:3, 3] += affine[:3, :3] @ corner
    groups = []
    for name, x, a in (("i", image, affine), ("l", labels, moved)):
        im = nib.Nifti1Image(x, a)
        im.header.set_xyzt_units("mm")
        nib.save(im, tmp_path / f"{name}.nii.gz")
        convert(tmp_path / f"{name}.nii.gz", tmp_path / name, labels=name == "l")
        g = zarr.open_group(str(tmp_path / name), mode="r")
        groups.append((g, read_pyramid(g)))
    s = written(tmp_path, zero="unknown")
    v = Volume(s, s.cases[0], *groups)
    w = v.view(0, (0, 0, 0), (56, 48, 40))
    want = np.zeros((40, 48, 56), int)
    want[part] = labels
    assert (w.known == (want.T > 0)).all() and (w.labels[w.known] == want.T[w.known]).all()
    small = v.cached([0], margin_um=240)  # two voxels around the labels
    shape = small.pyramid.spatial_shape(0)
    assert shape == (28, 24, 20)
    u = small.view(0, (0, 0, 0), shape)
    assert (u.image == image.T[18:46, 10:34, 3:23]).all() and u.known.sum() == np.prod(size)
    assert (u.labels[u.known] == labels.T.ravel()).all()


def test_the_unexplained_label_of_a_development_donor_is_ignored():
    s = load_sets()["development_layers"]
    assert s.ignore == (99,) and s.zero == "unknown" and sorted(s.classes) == [1, 2, 3]
