"""Score R and the rule by which a setting replaces the reference (docs/pilot-analysis.md)."""

import json

import numpy as np
import pytest

from anyzoom import cli
from anyzoom.compare import read_run, rule, score, stop_reasons, table, text
from anyzoom.sources.light import DONE
from anyzoom.train.validate import FixedCrops

LS, MRI = "dandi-000108", "dandi-000243"


def _two(x):
    return {"0.5": x - 0.01, "0.75": x + 0.01}


def _row(samples=3_000_000, ls=0.4, mri=0.2, level0=0.5, **more):
    return {"step": samples // 256, "samples": samples, "loss_by_dataset": {LS: _two(ls), MRI: _two(mri)},
            "loss_by_dataset_and_octave": {f"{LS}|1": _two(ls - 0.1), f"{LS}|2": _two(ls + 0.1), f"{MRI}|5": _two(mri),
                                           f"{MRI}|8": _two(9.0)},
            "crops_by_dataset_and_octave": {f"{LS}|1": 300, f"{LS}|2": 40, f"{MRI}|5": 41, f"{MRI}|8": 39},
            "scored_by_dataset_and_octave": {f"{LS}|1": 299, f"{LS}|2": 39, f"{MRI}|5": 41, f"{MRI}|8": 39},
            "scored_by_dataset_and_level": {f"{LS}|0": 100, f"{LS}|1": 100, f"{LS}|2": 138},
            "loss_by_dataset_and_level": {f"{LS}|0": _two(level0), f"{LS}|1": _two(0.4), f"{LS}|2": _two(0.3)},
            "crops_by_dataset_and_level": {f"{LS}|0": 100, f"{LS}|1": 100, f"{LS}|2": 140}, **more}


def _light_sheet(ls):
    return {k: {c: v for c, v in x.items() if c.startswith(LS)} if isinstance(x, dict) else x for k, x in _row(ls=ls).items()}


def _step(samples, loss=1.0, **by):
    return {"step": samples // 256, "samples": samples, "loss": loss, "loss_by_dataset": {LS: [loss, 9], MRI: [loss, 1]}, **by}


def _lines(rows):
    return "".join(x if isinstance(x, str) else json.dumps(x) + "\n" for x in rows)


def _run(root, name, seed, *rows, done=True, metrics=(), sha="a", cpu="x", record=None, model=None, data=None, **train):
    d = root / name
    d.mkdir()
    cfg = {"data": {"geometries": [1], "normalization": "x", "sampling": "blocks", "shares": {}, **(data or {})},
           "model": {"size": "vit_s", "norm_pix_loss": True, **(model or {})}, "run": {"name": name},
           "train": {"seed": seed, "lr": 1.5e-4, "samples": 3_000_000, "global_batch": 256, "warmup_samples": 150_000,
                     "num_workers": seed, **train}}
    (d / "config.yaml").write_text(json.dumps(cfg))
    (d / "run.json").write_text(json.dumps({"shard_list_sha256": sha, "device": "g", "cpu": cpu, "commit": "c",
                                             **(record or {})}))
    (d / "validation.jsonl").write_text(_lines(rows))
    (d / "metrics.jsonl").write_text(_lines(metrics))
    if done:
        (d / "DONE.json").write_text("{}")
    return read_run(d)


def _three(root, name="a", spread=0.001, **more):
    return [_run(root, f"{name}{s}", s, _row(ls=0.4 + (s - 1) * spread * 2), **more) for s in range(3)]  # R moves by half of that


def _pair(root, name, *rows, ls=0.3, **more):
    return [_run(root, f"{name}{s}", s, *(rows or [_row(ls=ls)]), **more) for s in range(2)]


def test_every_cell_and_every_dataset_counts_the_same():
    s = score(_row())
    assert s["cells"].keys() == {f"{LS}|1", f"{LS}|2", f"{MRI}|5"}  # 39 crops are too few
    assert s["parts"] == pytest.approx({LS: 0.4, MRI: 0.2}) and s["R"] == pytest.approx(0.3)
    assert s["finest"] == pytest.approx({f"{LS}|0": 0.5, f"{LS}|1": 0.4})
    assert s["too_small"] == {f"{MRI}|8": 39}
    with pytest.raises(ValueError, match="older code"):
        score({"loss": {}})
    few = _row()
    with pytest.raises(ValueError, match="no score R"):
        score({**few, "crops_by_dataset_and_octave": dict.fromkeys(few["crops_by_dataset_and_octave"], 39)})


def test_the_rule_point_by_point(tmp_path):
    ref = _three(tmp_path)  # deviation 0.001, standard error with two seeds 0.001

    def of(name, ls0, ls1, dice=None, **more):
        return rule(ref, [_run(tmp_path, f"{name}{s}", s, _row(ls=x, **more)) for s, x in enumerate((ls0, ls1))], ref, dice)
    good = of("good", 0.37, 0.37)
    assert good["deviation"] == pytest.approx(0.001) and good["standard_error"] == pytest.approx(0.001)
    assert good["seeds"] == [0, 1] and good["detectable"] == 0.01
    assert good["verdict"] == "the setting replaces it" and good["points"]["4 labels"] is None and not good["stops"]
    small = of("small", 0.394, 0.396)  # 0.67 % better
    assert not small["points"]["1 gain"] and small["points"]["2 every seed"] and small["verdict"] == "the reference stays"
    one = of("one", 0.30, 0.41)
    assert one["points"]["1 gain"] and not one["points"]["2 every seed"] and one["verdict"] == "the reference stays"
    part = of("part", 0.30, 0.30, mri=0.204)  # MRI 2 % worse
    assert part["points"]["1 gain"] and not part["points"]["3 nothing worse"] and part["verdict"] == "the reference stays"
    level = of("level", 0.30, 0.30, level0=0.51)
    assert not level["points"]["3 nothing worse"] and level["parts"][f"level {LS}|0"] == pytest.approx(0.02)
    assert of("d", 0.37, 0.37, dice=-0.02)["verdict"] == "inconclusive"
    assert of("e", 0.37, 0.37, dice=-0.005)["verdict"] == "the setting replaces it"
    assert "inconclusive" in text("A1", of("f", 0.37, 0.37, dice=-0.02)) and "WARNING" not in text("A1", good)
    other = rule(ref, _pair(tmp_path, "h", cpu="y"), ref)
    assert other["hardware"] == ["g; x", "g; y"] and "WARNING, different hardware: g; x | g; y" in text("A1", other)


def test_the_text_names_the_runs_the_changes_and_every_cell(tmp_path):
    ref = _three(tmp_path)
    said = text("A1", rule(ref, _pair(tmp_path, "b", ls=0.37, data={"sampling": "tissue"}), ref))
    assert "Runs of the reference: a0, a1, a2" in said and "Runs of the setting: b0, b1" in said
    assert "Runs of the noise: a0, a1, a2" in said and "The setting changes: data.sampling from blocks to tissue" in said
    assert f"| {LS} from 2^1 um | 299 | 0.2990 | 0.2700 | -9.70 % |" in said and "a0: not checked" in said
    assert "Smallest gain that could be detected: 1.00 %" in said


def test_the_spread_of_the_reference_is_judged_against_its_score(tmp_path):
    wide = _three(tmp_path, spread=0.003)  # 1 % of R: only a gain above 2 % counts
    r = rule(wide, _pair(tmp_path, "n", ls=0.386), wide)  # 1.8 % better on the seeds 0 and 1
    assert r["relative"] < -0.01 and r["points"]["2 every seed"] and not r["points"]["1 gain"] and not r["stops"]
    assert r["detectable"] == pytest.approx(0.006 / 0.2985) and "does not mean" in text("A1", r)
    wider = _three(tmp_path, "w", spread=0.005)  # 1.7 % of R, and below the former limit of 0.01
    r = rule(wider, _pair(tmp_path, "m"), wider)
    assert r["verdict"].startswith("no verdict") and "above 1.5 % of its R" in text("A1", r)


def test_a_stop_rule_blocks_the_verdict_and_is_named(tmp_path):
    ref = _three(tmp_path)
    rising = [_row(n * 256_000, ls=x) for n, x in ((1, 0.30), (2, 0.31), (3, 0.32), (4, 0.33))]
    for name, more, said in (
            ("alarm", {"metrics": [_step(256_000, grad_alarm=True), _step(256_000, grad_alarm=False)]}, "gradient alarm"),
            ("nan", {"metrics": [_step(256_000, float("nan")), _step(256_000)]}, "loss not finite"),
            ("rise", {"rows": [*rising, _row(ls=0.3)]}, "R rose at three validations in a row"),
            ("again", {"rows": [*rising, _row(2 * 256_000, ls=0.3), _row(ls=0.3)]}, "R rose at three validations in a row")):
        rows = more.pop("rows", ())
        r = rule(ref, _pair(tmp_path, name, *rows, **more), ref)
        assert r["verdict"].startswith("no verdict") and f"- STOP: {name}0: {said}" in text("A1", r)
    bad = [*ref[:2], _run(tmp_path, "bad", 2, _row(), metrics=[_step(256_000, grad_alarm=True)])]
    assert rule(bad, _pair(tmp_path, "x"), bad)["stops"] == ["bad: gradient alarm"]  # also in the noise
    nan = [*ref[:2], _run(tmp_path, "none", 2, _row(ls=float("nan")))]
    with pytest.raises(ValueError, match="none: R is not a number"):
        rule(ref, _pair(tmp_path, "y"), nan)


def test_the_noise_has_to_match_the_reference(tmp_path):
    ref = _three(tmp_path)
    good = _pair(tmp_path, "g")
    for name, more, said in (("other", {"sha": "b"}, "shard list"), ("open", {"done": False}, "not finished"),
                             ("size", {"model": {"size": "vit_b"}}, "noise and the reference differ in model.size")):
        with pytest.raises(ValueError, match=said):
            rule(ref, good, _three(tmp_path, name, **more))
    a1 = _pair(tmp_path, "a1-", ls=0.37, data={"sampling": "tissue"})
    a2 = _pair(tmp_path, "a2-", ls=0.3, data={"sampling": "tissue", "shares": {LS: 1}})
    with pytest.raises(ValueError, match="with --noise"):
        rule(a1, a2, a1)
    other = _three(tmp_path, "a1n-", data={"sampling": "tissue"})  # three seeds of A1 do not give the noise
    for old in (ref, a1, other):
        with pytest.raises(ValueError, match="present sampling"):
            rule(old, a2, other)
    r = rule(a1, a2, ref)
    assert r["verdict"] == "the setting replaces it" and "noise differ from the reference in data.sampling" in text("A2", r)
    long = {"samples": 10_000_000}
    old = [_run(tmp_path, f"old{s}", s, _row(10_000_000, ls=0.37), **long) for s in range(3)]
    new = _pair(tmp_path, "new", *(_row(n, ls=0.3) for n in (5_000_000, 10_000_000)), model={"size": "vit_b"},
                metrics=[_step(5_000_000, 0.9), _step(10_000_000, 0.8)], **long)
    with pytest.raises(ValueError, match="3,000,000 crops; give them with --noise"):
        rule(old, new, old)
    assert rule(old, new, ref)["verdict"] == "the setting replaces it"


def test_the_seeds_are_fixed_in_advance(tmp_path):
    ref = _three(tmp_path)
    for seeds in ((0,), (0, 1, 2), (0, 2), (0, 0)):
        runs = [_run(tmp_path, f"{seeds}{i}", s, _row(ls=0.3)) for i, s in enumerate(seeds)]
        with pytest.raises(ValueError, match="the setting has the seeds"):
            rule(ref, runs, ref)


def test_runs_that_do_not_match_are_refused(tmp_path):
    ref = _three(tmp_path)
    less = _row(ls=0.3)
    less["scored_by_dataset_and_octave"] = {**less["scored_by_dataset_and_octave"], f"{LS}|1": 298}
    lower = _row(ls=0.3)
    lower["crops_by_dataset_and_level"] = {**lower["crops_by_dataset_and_level"], f"{LS}|2": 139}
    absent = _row(ls=0.3)
    absent["scored_by_dataset_and_level"] = {**absent["scored_by_dataset_and_level"], f"{LS}|0": 0}
    for i, (rows, more, said) in enumerate((
            ((), {"sha": "b"}, "shard list"), ((), {"record": {"loader_code": "compiled"}}, "loader code"),
            ((), {"record": {"even_light_sha256": "c"}}, "even light"),
            ((), {"record": {"voxel_heights_sha256": "d"}}, "voxel height table"),
            ((), {"model": {"norm_pix_loss": False}}, "model.norm_pix_loss"),
            ([less], {}, "crops of the cells"), ([lower], {}, "crops of the levels"),
            ([absent], {}, "no loss for dandi-000108.0"),
            ([_row(4_000_000)], {"samples": 4_000_000}, "train.samples"), ((), {"done": False}, "not finished"),
            ([_row(2_750_000, ls=0.3)], {}, "last validation is before the end"))):
        with pytest.raises(ValueError, match=said):
            rule(ref, _pair(tmp_path, f"{i}-", *rows, **more), ref)
    mixed = [_run(tmp_path, "m0", 0, _row(ls=0.3)), _run(tmp_path, "m1", 1, _row(ls=0.3), lr=3e-4)]
    with pytest.raises(ValueError, match="both in the setting but differ in train.lr"):
        rule(ref, mixed, ref)


def test_a_config_without_distort_has_the_distortions_off(tmp_path):
    ref = _three(tmp_path)  # configs as older code wrote them: no data.distort

    def pair(name, *datas):
        return [_run(tmp_path, f"{name}{s}", s, _row(ls=0.3), data=d) for s, d in enumerate(datas)]
    off = {"distort": {}}
    for i, setting in enumerate((pair("new", off, off), pair("mixed", off, {}))):
        assert rule(ref, setting, ref)["verdict"] == "the setting replaces it", i
    on = {"distort": {"rotate": 0.5}}
    for i, datas in enumerate((({}, on), (off, on), (on, {}))):
        with pytest.raises(ValueError, match="both in the setting but differ in .*data.distort"):
            rule(ref, pair(f"on{i}-", *datas), ref)
    with pytest.raises(ValueError, match="both in the setting but differ in data.voxel_heights"):
        rule(ref, pair("other", off, {"voxel_heights": "measured"}), ref)


def test_a_change_of_the_loss_needs_the_labels(tmp_path):
    ref = _three(tmp_path)
    runs = [_run(tmp_path, f"m{s}", s, *(_row(n, ls=0.3) for n in (1_500_160, 3_000_064)), model={"mask_ratio": 0.6},
                 metrics=[_step(1_500_160), _step(3_000_064)], val_every=250_000 * (s + 1)) for s in range(2)]
    with pytest.raises(ValueError, match="model.mask_ratio changes the loss itself"):
        rule(ref, runs, ref)
    r = rule(ref, runs, ref, 0.02)
    assert r["verdict"] == "the setting replaces it" and "mean Dice on the development donors: +0.0200" in text("M", r)
    assert "different train.val_every" in text("M", r)


def test_every_run_of_pilot_v2_has_the_same_input(tmp_path):
    def groups(name, light="e", loader="compiled", **data):
        more = {"data": {"shard_list": "/x/pilot-v2.json", "voxel_heights": "measured+inferred", "crop_offset": True, **data},
                "record": {"even_light_sha256": light, "loader_code": loader}}
        return _three(tmp_path, f"{name}-ref", **more), _pair(tmp_path, f"{name}-new", **more)
    ref, new = groups("good")
    assert rule(ref, new, ref)["verdict"] == "the setting replaces it"
    for i, (more, said) in enumerate((({"light": ""}, "even light"), ({"voxel_heights": ""}, "data.voxel_heights"),
                                      ({"crop_offset": False}, "data.crop_offset"), ({"loader": "torch"}, "loader code"))):
        old, other = groups(str(i), **more)
        with pytest.raises(ValueError, match=f"has not the input .* gets: {said}"):  # all runs without it
            rule(old, other, old)
        with pytest.raises(ValueError, match=said):  # some runs without it
            rule(ref, other, ref)
    _, other = groups("measured", voxel_heights="measured")
    with pytest.raises(ValueError, match="data.voxel_heights differ"):
        rule(ref, other, ref)


def test_overfitting_drops_a_size(tmp_path):
    ref = _three(tmp_path, "ref")

    def rows(*mri):
        return [_row(n, ls=0.3, mri=x) for n, x in zip((1_000_192, 2_000_128, 3_000_064), mri)]

    def train(*loss):
        return [_step(n, x) for n, x in zip((500_224, 1_000_192, 1_500_160, 2_000_128, 2_500_096, 3_000_064), loss)]
    falls, flat = train(1, 0.9, 0.8, 0.7, 0.6, 0.5), train(1, 0.9, 0.8, 0.7, 0.8, 0.8)
    big = {"model": {"size": "vit_b"}}
    r = rule(ref, _pair(tmp_path, "a", *rows(0.1, 0.09, 0.12), metrics=falls, **big), ref)
    assert r["overfitting"]["a0"] == [MRI] and r["points"]["5 no overfitting"] is False and r["verdict"] == "the reference stays"
    assert f"a0: {MRI}" in text("B", r)
    for name, mri, metrics in (("b", (0.1, 0.09, 0.0905), falls), ("c", (0.1, 0.09, 0.12), flat)):
        r = rule(ref, _pair(tmp_path, name, *rows(*mri), metrics=metrics, **big), ref)
        assert r["overfitting"][f"{name}0"] == [] and r["verdict"] == "the setting replaces it"
    r = rule(ref, _pair(tmp_path, "d", *rows(0.1, 0.09, 0.12), metrics=falls), ref)  # not another size: reported only
    assert r["overfitting"]["d0"] == [MRI] and r["verdict"] == "the setting replaces it"
    r = rule(ref, _pair(tmp_path, "e", **big), ref)
    assert r["verdict"] == "no verdict, overfitting could not be checked"
    assert r["points"]["5 no overfitting"] is None and "5 no overfitting: not checked" in text("B", r)


def test_stop_reasons():
    def rows(*ls, start=200_000):
        return [_row(start + i * 100_000, ls=x) for i, x in enumerate(ls)]
    assert stop_reasons(rows(0.5, 0.4, 0.41, 0.42), [{"loss": 1.0}], 150_000) == []  # two rises
    assert stop_reasons(rows(0.4, 0.41, 0.42, 0.43), [], 150_000) == ["R rose at three validations in a row"]
    assert stop_reasons(rows(0.4, 0.41, 0.42, 0.43, start=0), [], 150_000) == []  # during the warm-up
    bad = [{"loss": 1.0, "grad_alarm": True}, {"loss": float("nan")}]
    assert stop_reasons([], bad, 0) == ["gradient alarm", "loss not finite"]


def test_a_row_that_was_cut_off_does_not_take_the_next_one_with_it(tmp_path):
    whole = json.dumps(_row(2_000_128))
    r = _run(tmp_path, "r", 0, whole[:200], _row(ls=0.3), metrics=[json.dumps(_step(256))[:30], _step(512, float("nan"))])
    assert r["finished"] and r["samples"] == 3_000_000 and r["stop"] == ["loss not finite"]


def test_listed_and_scored_crops_are_counted():
    crops = FixedCrops.__new__(FixedCrops)
    meta = {"dataset": LS, "level": 0, "geometry": "slab", "thin_axis": 0, "voxel_um": [2.0, 2.0, 2.0], "modality": "lightsheet"}
    crops.crops, crops.light = [{"crop": [16] * 3, "region": [16] * 3, "meta": meta}] * 3, None
    crops.losses = lambda *_: (np.array([[1.0, 3.0, 0.0]] * 2), np.array([[1.0, 1.0, 0.0], [1.0, 1.0, 1.0]]))
    assert "even_light_only" not in crops.score(None, None, None)
    crops.light = type("Light", (), {"state": lambda self, m: next(self.states), "states": iter([DONE, "as stored", DONE])})()
    row = crops.score(None, None, None)
    assert row["scored_by_dataset_and_octave"] == {f"{LS}|1": 2} and row["scored_by_dataset_and_level"] == {f"{LS}|0": 2}
    assert row["crops_by_dataset_and_octave"] == {f"{LS}|1": 3} and row["crops_by_dataset_and_level"] == {f"{LS}|0": 3}
    even = row["even_light_only"]
    assert even["scored_by_dataset_and_octave"] == {f"{LS}|1": 1} and even["loss_by_dataset_and_octave"][f"{LS}|1"]["0.75"] == 0.5
    assert row["loss_by_dataset_and_octave"][f"{LS}|1"]["0.5"] == 2.0 and row["crops"] == 3


def test_the_table_and_the_last_row_of_a_step(tmp_path):
    first = _row(ls=0.9)
    r = _run(tmp_path, "r", 0, first, _row(ls=0.4, heldout_region=_row(ls=0.44, mri=0.2)), done=False)
    assert r["R"] == pytest.approx(0.3)  # the step was repeated after a restart
    assert r["region"]["difference"] == pytest.approx(0.08 / 3) and r["region"]["octaves"] == 3
    even = _run(tmp_path, "even", 0, _row(even_light_only=_light_sheet(0.4), heldout_region={
        **_light_sheet(0.5), "even_light_only": _light_sheet(0.42)}))
    assert "| 0.4000 | 0.5000 | +0.1000 | +0.0200 (2 octaves) |" in table([even])
    assert "| 0.4000 | 0.4400 | +0.0400 |  |" in table([_run(tmp_path, "ls", 0, _row(ls=0.4, heldout_region=_light_sheet(0.44)))])
    assert "r (running)" in table([r]) and "+0.0267" in table([r])
    assert "fewer than 40 crops: dandi-000243 from 2^8 um (39)" in table([r])


def test_a_cell_with_few_blocks_is_shown_over_time(tmp_path):
    def row(samples, x):
        r = _row(samples)
        r["loss_by_dataset_and_octave"][f"{MRI}|7"] = {"0.5": x, "0.75": x}
        r["crops_by_dataset_and_octave"][f"{MRI}|7"] = r["scored_by_dataset_and_octave"][f"{MRI}|7"] = 40
        return r
    r = _run(tmp_path, "r", 0, row(0, 0.9), row(256_000, 0.3), row(512_000, 0.35))
    assert r["over_time"] == {f"{MRI}|7": [(0, 0.9), (256_000, 0.3), (512_000, 0.35)]}
    assert "- r: 0.9000 at 0, 0.3000 at 256,000, 0.3500 at 512,000; now +0.0500 against its lowest" in table([r])
    assert "repeated often" not in table([_run(tmp_path, "without", 0, _row())])


def test_the_command(tmp_path, capsys):
    _three(tmp_path)
    for s in range(2):
        _run(tmp_path, f"b{s}", s, _row(ls=0.37))
    old, new = [str(tmp_path / f"a{s}") for s in range(3)], [str(tmp_path / f"b{s}") for s in range(2)]
    assert cli.main(["compare", *old]) == 0 and "| a2 | 2 |" in capsys.readouterr().out
    assert cli.main(["compare", "--reference", *old, "--setting", *new, "--name", "A1"]) == 0
    assert "**A1: the setting replaces it.** Seeds 0, 1." in capsys.readouterr().out
    with pytest.raises(SystemExit, match="belong together"):
        cli.main(["compare", "--setting", *new])
    with pytest.raises(SystemExit, match="no verdict: the setting has the seeds"):
        cli.main(["compare", "--reference", *old, "--setting", new[0]])
