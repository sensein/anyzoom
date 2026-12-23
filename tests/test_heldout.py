"""Held-out tissue reaches neither the pool nor the model (issue 5)."""

import numpy as np
import pytest

from anyzoom.config import load_config
from anyzoom.heldout import HeldOut
from anyzoom.pool import fill
from anyzoom.sources.dandi import Asset

S = "sub-{0}/ses-x/micr/sub-{0}_ses-x_sample-{1}_stain-NN_run-1_chunk-1_SPIM.ome.zarr"
OUT = {
    "000108-SChmi53": ("000108", S.format("SChmi53", "10")),
    "000108-MITU01-156": ("000108", S.format("MITU01", "156")),
    "000108-MITU01-155": ("000108", S.format("MITU01", "155")),
    "000108-MITU01-157": ("000108", S.format("MITU01", "157")),
    "001278-Hb1": ("001278", "sourcedata/raw/sub-Hb1/micr/sub-Hb1_sample-a_XPCT.ome.zarr"),
    "001278-Ha1": ("001278", "sourcedata/raw/sub-Ha1/anat/sub-Ha1_sample-righthemi_acq-FLASH_T2starw.nii.gz"),
    "000026-layers": ("000026", "derivatives/Labels/sub-I48/ses-MRI/anat/sub-I48_ses-MRI_space-EPIC_label-vessels_dseg.nii.gz"),
    "000026-development": ("000026", "derivatives/EPIC/sub-I64/ses-MRI/anat/sub-I64_ses-MRI_flip-1_VFA.nii.gz"),
    "000722-I46": ("000722", "sub-I46/micr/sub-I46_sample-somatosensory_chunk-01_OCT.ome.zarr"),
}
IN = [("000108", S.format("MITU01", "154")), ("000108", S.format("MITU01", "158")), ("000108", S.format("MITU01", "15")),
      ("000108", S.format("MITU01h3", "156")), ("000108", S.format("MITU01h3", "155")), ("000108", S.format("mEhm", "ADO6R2")),
      ("001278", "sourcedata/raw/sub-Hb2/micr/sub-Hb2_sample-a_XPCT.ome.zarr"), ("000243", S.format("SChmi53", "10")),
      ("000026", "sub-I45/ses-SPIM/micr/sub-I45_ses-SPIM_sample-1_SPIM.ome.zarr")]


def test_every_entry_matches_its_tissue_only():
    h = HeldOut.load()
    assert {e.id for e in h.entries} == set(OUT) and len(h.sha256) == 64
    for entry, (dandiset, path) in OUT.items():
        assert h.find(dandiset, path).id == entry
        assert h.find_name(f"dandi:{dandiset}/{path}").id == entry
    for dandiset, path in IN:
        assert h.find(dandiset, path) is None, path


def test_sources_drop_heldout_assets(monkeypatch):
    listing = {d: [Asset(d, p, f"u{i}/", "zarr", "x", 1) for i, (d2, p) in enumerate([*OUT.values(), *IN]) if d2 == d]
               for d in ("000108", "001278")}
    monkeypatch.setattr(fill, "list_assets", lambda d, *a: listing[d])
    monkeypatch.setattr(fill, "dandiset_license", lambda *a: ["spdx:CC-BY-4.0"])
    cfg = load_config(overrides=["sources.datasets=[{dandiset: '000108', include: ['*']}, {dandiset: '001278', include: ['*']}]"])
    messages = []
    sets = fill.resolve_sources(cfg, log=messages.append)
    assert sorted((a.dandiset, a.path) for s in sets for a in s.assets) == sorted(x for x in IN if x[0] in ("000108", "001278"))
    assert len(messages) == sum(d in ("000108", "001278") for d, _ in OUT.values())
    assert all(" 1 assets removed" in m for m in messages)


def test_dandi_urls_must_name_their_dandiset():
    cfg = load_config(overrides=["sources.datasets=[{urls: ['https://dandiarchive.s3.amazonaws.com/zarr/x/'], "
                                 "license: 'spdx:CC-BY-4.0'}]"])
    with pytest.raises(ValueError, match="held-out"):
        fill.resolve_sources(cfg)


def test_a_block_from_slab_155_is_never_cropped(tmp_path):
    pytest.importorskip("torch")
    from anyzoom.config import DataConfig, GeometryConfig
    from anyzoom.data.dataset import PoolBatches
    from anyzoom.pool.shards import ShardWriter

    w = ShardWriter(tmp_path / "pool" / "w00", max_bytes=10**9, shard_bytes=10**9)
    for value, slab in ((155, "155"), (7, "154")):
        w.add(np.full((8, 32, 32), value, np.uint16),
              {"dataset": "d", "modality": "lightsheet", "level": 0, "voxel_um": [1.0, 1.0, 1.0], "geometry": "slab",
               "thin_axis": "z", "asset": f"dandi:000108/{S.format('MITU01', slab)}"})
    w.close()
    data = DataConfig(geometries=[GeometryConfig("slab", 1.0, [8, 32, 32], [4, 8, 8])], crops_per_block=5)
    it = iter(PoolBatches(tmp_path / "pool", data, ["unknown"], batch_size=4, buffer_blocks=4))
    for _ in range(10):
        assert (next(it)["image"] == 7).all()


def test_urls_outside_dandi_are_checked_too():
    base = "https://example.org/bucket/"
    h = HeldOut.load()
    assert h.find_url(f"{base}I58/brain-hemi/15um.ome.zarr/").id == "000026-layers"
    assert h.find_url(f"{base}I74/brain/x.zarr/") is None and h.find_url(f"{base}MITU01/x.zarr/") is None
    assert h.find_name(f"{base}I58/a.zarr/") and h.find_name(f"{base}I74/a.zarr/") is None and h.find_name("") is None

    def sets(url, extra=""):
        spec = f"[{{name: d, urls: ['{url}', '{base}b.zarr/'], license: 'spdx:CC-BY-4.0'{extra}}}]"
        return fill.resolve_sources(load_config(overrides=[f"sources.datasets={spec}"]), log=lambda m: None)
    with pytest.raises(ValueError, match="held-out specimen"):
        sets(f"{base}I58/a.zarr/")
    (s,) = sets(f"{base}a.zarr/", ", url_bytes: 3TB")
    assert s.bytes == 3 * 10**12 and [a.name for a in s.assets] == [f"{base}a.zarr/", f"{base}b.zarr/"]


def test_the_scaleup_selects_no_heldout_specimen_and_states_a_license():
    from pathlib import Path
    cfg = load_config(str(Path(fill.__file__).parents[3] / "configs" / "scaleup.yaml"), ["storage.root=/tmp/x"])
    h = HeldOut.load()
    for d in cfg.sources.datasets:
        assert d.dandiset or d.license == "spdx:CC-BY-4.0"
        assert not any(h.find_url(u) for u in d.urls)
    assert cfg.storage.sizes()["max_bytes"] <= 2 * 10**12


def test_only_development_donors_are_opened_for_development():
    h = HeldOut.load()
    path = "derivatives/Labels/sub-{0}/ses-MRI/anat/sub-{0}_ses-MRI_space-EPIC_label-infrasupra_dseg.nii.gz"
    for donor in ("I55", "I63", "I64", "EXC022"):
        assert h.for_development("000026", path.format(donor)).id == "000026-development"
        assert h.find("000026", path.format(donor)) and h.find_name("dandi:000026/" + path.format(donor))  # not for pretraining
    closed = next(e for e in h.entries if e.id == "000026-layers").subjects
    assert len(closed) == 12
    for donor in (*(s.removeprefix("sub-") for s in closed), "KC001", "I57", "I5", "I555"):
        with pytest.raises(PermissionError):
            h.for_development("000026", path.format(donor))
    for entry, (dandiset, name) in OUT.items():
        if entry != "000026-development":
            with pytest.raises(PermissionError):
                h.for_development(dandiset, name)


def test_the_development_set_and_the_evaluation_set_share_no_donor():
    from anyzoom.evalsets import load_sets
    sets, h = load_sets(), HeldOut.load()
    dev, test = sets["development_layers"], sets["cortical_layers"]
    assert {c.specimen for c in dev.cases} == {"I55", "I63", "I64", "EXC022"} and dev.roles == ("label_efficiency",)
    assert len(test.cases) == 12 and not {c.specimen for c in dev.cases} & {c.specimen for c in test.cases}
    assert dev.classes == test.classes and dev.terms == test.terms and dev.sizes == test.sizes and dev.license == "CC-BY-4.0"
    for c in dev.cases:
        assert f"sub-{c.specimen}_" in c.image and f"sub-{c.specimen}_" in c.labels
        assert h.for_development("000026", c.image) and h.for_development("000026", c.labels)
    for c in test.cases:
        with pytest.raises(PermissionError):
            h.for_development("000026", c.labels)
