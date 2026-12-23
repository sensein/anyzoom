import pytest

from anyzoom.config import load_config
from anyzoom.units import parse_bytes


def test_parse_bytes():
    assert parse_bytes("2TB") == 2 * 10**12
    assert parse_bytes("1.5 TB") == 15 * 10**11
    assert parse_bytes("512MiB") == 512 * 2**20
    assert parse_bytes(10) == 10
    with pytest.raises(ValueError):
        parse_bytes("2 parsecs")


def test_default_budget_fits_2tb():
    cfg = load_config()
    s = cfg.storage.sizes()
    assert s["max_bytes"] == 2 * 10**12
    assert s["cache_bytes"] + s["pool_bytes"] + s["runs_reserve_bytes"] <= s["max_bytes"]


def test_budget_over_cap_is_refused():
    with pytest.raises(ValueError, match="exceeds max_bytes"):
        load_config(overrides=["storage.pool_bytes=1.9TB"])


def test_hash_ignores_locations_but_not_model(tmp_path):
    a = load_config(overrides=["storage.root=/a", "run.root=/x"])
    b = load_config(overrides=["storage.root=/b", "run.root=/y", "train.num_workers=2"])
    c = load_config(overrides=["model.conditioning=false"])
    assert a.hash() == b.hash()
    assert a.hash() != c.hash()


def test_unknown_key_is_an_error():
    with pytest.raises(KeyError):
        load_config(overrides=["model.nonsense=1"])


def test_numbers_without_a_point_are_numbers(tmp_path):
    (tmp_path / "a.yaml").write_text("train: {lr: 3e-4}\n")
    a = load_config(tmp_path / "a.yaml", ["train.samples=3e6", "train.warmup_samples=50_000"])
    b = load_config(None, ["train.lr=0.0003", "train.samples=3000000", "train.warmup_samples=50000"])
    assert (a.train.lr, a.train.samples, a.train.warmup_samples) == (3e-4, 3_000_000, 50_000)
    assert type(a.train.samples) is int and a.hash() == b.hash()
    for wrong in ("train.lr=fast", "train.samples=1e-3", "train.samples=inf"):
        with pytest.raises(ValueError, match=wrong.partition("=")[0]):
            load_config(None, [wrong])


def test_merge_two_files(tmp_path):
    (tmp_path / "a.yaml").write_text("model: {size: vit_b}\ntrain: {samples: 5}\n")
    (tmp_path / "b.yaml").write_text("train: {samples: 7}\n")
    cfg = load_config([tmp_path / "a.yaml", tmp_path / "b.yaml"])
    assert cfg.model.size == "vit_b" and cfg.train.samples == 7


def test_batch_split_and_run_length():
    cfg = load_config(["configs/pilot.yaml", "configs/pilot2_vitb_mae.yaml"], ["storage.root=/x"])
    assert cfg.train.samples == 30_000_000 and cfg.train.steps == 117_188
    assert [cfg.train.split(w) for w in (1, 2, 4)] == [(128, 2), (128, 1), (64, 1)]
    with pytest.raises(ValueError, match="does not divide over 3"):
        cfg.train.split(3)
    other = load_config(["configs/pilot.yaml", "configs/pilot2_vitb_mae.yaml"], ["train.max_batch_per_gpu=32"])
    assert other.hash() == cfg.hash()  # memory does not change what is trained


def test_overrides_may_follow_options(monkeypatch):
    from anyzoom import cli
    seen = {}
    monkeypatch.setattr(cli, "cmd_storage", lambda args: seen.update(o=args.overrides) or 0)
    smoke = ["-c", "configs/smoke.yaml"]
    assert cli.main(["storage", "a.b=1", *smoke, "sources.fetch_mode=direct"]) == 0
    assert seen["o"] == ["a.b=1", "sources.fetch_mode=direct"]
    for wrong in ("--nope", "nope"):
        with pytest.raises(SystemExit):
            cli.main(["storage", "a.b=1", *smoke, wrong])


def test_more_than_2_tb_needs_free_space(tmp_path, monkeypatch):
    import collections

    from anyzoom import storage
    big = [f"storage.root={tmp_path}", "storage.max_bytes=5TB"]
    free = collections.namedtuple("usage", "total used free")
    monkeypatch.setattr(storage.shutil, "disk_usage", lambda p: free(400e12, 385e12, 15e12))
    storage.check_free(load_config(overrides=big[:1]))
    with pytest.raises(storage.FileSystemFullError, match="15.0 TB are free"):
        storage.check_free(load_config(overrides=big))
    monkeypatch.setattr(storage.shutil, "disk_usage", lambda p: free(400e12, 375e12, 25e12))
    storage.check_free(load_config(overrides=big))
    with pytest.raises(ValueError, match="at most"):
        load_config(overrides=["storage.max_bytes=6TB"]).storage.validate()


def test_a_new_key_does_not_change_the_identity_of_earlier_runs():
    """The hash of a small config at `1d8f517`. If a new key makes this fail, add the key with its default to `Config._LATER`:
    otherwise no run that has started can go on. If a default was changed on purpose, put the new hash here."""
    cfg = load_config(overrides=["sources.datasets=[{name: a, modality: mri, dandiset: '000243'}]", "model.size=vit_s"])
    assert cfg.hash() == "63a0cd0e3a074000551136855c84b74aa8ff62a20e9a9d18b56bb2ffc587e7cd"
    with_size = load_config(overrides=["sources.datasets=[{name: a, modality: mri, dandiset: '000243', url_bytes: 1TB}]",
                                       "model.size=vit_s"])
    assert with_size.hash() != cfg.hash()


def test_the_runs_that_choose_the_settings_differ_in_one_thing_only():
    def load(*names, over=()):
        return load_config(["configs/pilot.yaml", "configs/runs/base.yaml", *(f"configs/runs/{n}.yaml" for n in names)],
                           ["storage.root=/x", *over])

    def changed(a, b):
        a, b = a.to_dict(), b.to_dict()
        return {f"{s}.{k}" for s in a if isinstance(a[s], dict) for k in a[s] if a[s][k] != b[s][k]} - {"run.name"}
    base = load()
    assert changed(base, load("a1")) == {"data.sampling"} and changed(load("a1"), load("a2")) == {"data.shares"}
    assert sum(load("a2").data.shares.values()) == 1 and set(load("a2").data.shares) == {d.name for d in base.sources.datasets}
    assert changed(load("a1"), load("a1", "s24")) == {"model.depth"} and changed(load("a1"), load("a1", "b12")) == {"model.size"}
    assert base.data.even_light.endswith("pilot-v2.even-light.npz") and base.data.shard_list.endswith("pilot-v2.json")
    assert base.data.voxel_heights == "measured+inferred" and base.data.crop_offset and base.data.loader_code == "compiled"
    assert base.stability()["mod_limit"] == 3 and base.train.steps == 11719 and base.train.split(1) == (256, 1)
    runs = [load(*n, over=o) for n in ([], ["a1"], ["a2"], ["a1", "s24"], ["a1", "b12"])
            for o in ([], ["train.seed=1"], ["train.lr=3e-4"])]
    assert len({r.hash() for r in runs}) == len(runs)
