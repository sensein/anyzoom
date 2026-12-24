"""Steps whose gradient is not finite (train/guard.py)."""

import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from test_train import SMOKE, _pool

from anyzoom.pool.shards import ShardWriter
from anyzoom.train import checkpoint, guard, loop

SHALLOW = "model: {dim: 48, depth: 1, heads: 2, decoder_dim: 32, decoder_depth: 1}"


def _config(tmp_path, samples=40, name="t", extra="", model=SHALLOW):
    text = SMOKE.format(root=tmp_path, samples=samples).replace(SHALLOW, model)
    path = tmp_path / f"{name}.yaml"
    path.write_text(text.replace("name: t}", f"name: {name}}}").replace("log_every: 2", "log_every: 4") + extra)
    return path


def _run(path, *overrides):
    assert loop.main(str(path), list(overrides)) == 0
    return loop.run_dir(loop.load_config(str(path), list(overrides)))


def _rows(file):
    return [json.loads(x) for x in file.read_text().splitlines()]


def _weights(rd):
    return torch.load(rd / "encoder.pt", map_location="cpu", weights_only=False)["encoder"]


def _same(a, b):
    return a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


def _spoil(monkeypatch, steps):
    """The gradient norm of these steps (counted from 1) is not a number."""
    real, n = torch.nn.utils.clip_grad_norm_, [0]

    def clip(params, max_norm, *a, **k):
        params = list(params)
        n[0] += 1
        if n[0] in steps:
            for p in params:
                if p.grad is not None:
                    p.grad.fill_(float("nan"))
        return real(params, max_norm, *a, **k)
    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", clip)


def test_finite_steps_are_as_without_the_guard(tmp_path, monkeypatch):
    _pool(tmp_path)
    with_guard = _run(_config(tmp_path, name="a"))

    class Before(guard.StepGuard):  # what the trainer did before: every step is taken
        def __call__(self, grad_norm):
            return True

    monkeypatch.setattr(loop, "StepGuard", Before)
    without = _run(_config(tmp_path, name="b"))
    assert _same(_weights(with_guard), _weights(without))
    rows = _rows(with_guard / "metrics.jsonl")
    assert all(r["skipped"] == 0 and r["grad_norm_max"] >= r["grad_norm"] > 0 for r in rows)
    assert json.loads((with_guard / "DONE.json").read_text())["skipped"] == 0
    assert not (with_guard / "skipped.jsonl").exists()


@pytest.mark.parametrize("distill", ["", "distill: {patch: 1.0, pooled: 1.0, prototypes: 32, hidden: 48, bottleneck: 16}\n"])
def test_a_bad_step_changes_no_weights(tmp_path, monkeypatch, distill):
    """With `distill`, also the teacher of a student with it is left as it is."""
    _pool(tmp_path)
    saved = {}
    real = checkpoint.save

    def keep(rd, step, model, opt, extra, sharded=False):
        saved[step] = {k: v.detach().clone() for k, v in model.state_dict().items() if "center" not in k}
        real(rd, step, model, opt, extra, sharded)

    monkeypatch.setattr(checkpoint, "save", keep)
    _spoil(monkeypatch, {3})
    rd = _run(_config(tmp_path, extra=distill))
    assert _same(saved[3], saved[2]) and not _same(saved[4], saved[3])
    row, = _rows(rd / "skipped.jsonl")
    assert row["step"] == 3 and row["grad_norm"] == "nan" and len(row["blocks"]) == 4
    assert json.loads((rd / "DONE.json").read_text()) | {"time": 0} == {"step": 10, "time": 0, "skipped": 1}
    assert _rows(rd / "metrics.jsonl")[0]["skipped"] == 1
    assert json.loads((rd / "run.json").read_text())["skipped_steps"] == 1
    assert "not finite: 1." in (rd / "MODEL_CARD.md").read_text()


def test_the_count_survives_a_restart(tmp_path, monkeypatch):
    _pool(tmp_path)
    path = _config(tmp_path)
    rd = loop.run_dir(loop.load_config(str(path)))
    rd.mkdir(parents=True)
    (rd / "STOP").touch()
    _spoil(monkeypatch, {1})
    assert loop.main(str(path), []) == loop.EXIT_REQUEUE
    assert loop.main(str(path), []) == 0
    assert json.loads((rd / "DONE.json").read_text())["skipped"] == 1


def test_too_many_in_a_row_stop_the_run(tmp_path, monkeypatch):
    _pool(tmp_path)
    _spoil(monkeypatch, set(range(1, 100)))
    path = _config(tmp_path, samples=120)
    with pytest.raises(SystemExit, match="20 steps in a row"):
        loop.main(str(path), [])
    rd = loop.run_dir(loop.load_config(str(path)))
    assert json.loads((rd / "ABORTED.json").read_text())["skipped"] == 20
    assert not (rd / "DONE.json").exists() and not (rd / "encoder.pt").exists()


def test_the_share_that_stops_a_run():
    g = guard.StepGuard()
    for step in range(1, 2001):
        finite = g(float("inf") if step % 100 == 0 or step == 5 else 1.0)
        assert finite == (step % 100 != 0 and step != 5)
        if problem := g.problem(step):
            break
    assert step == 1001 and "11 of 1001" in problem  # ten skipped steps of 1,000 are not looked at before step 1,001
    g = guard.StepGuard()
    assert g(2.0) and g(3.0) and g(1.0) and g.window() == 3.0 and g.window() == 0.0


def _blank_pool(root, n=12):
    """Blocks that are blank but for a few voxels, as a slab outside the tissue."""
    w = ShardWriter(root / "pool" / "w00", max_bytes=10**9, shard_bytes=200_000)
    for i in range(n):
        x = np.full((16, 48, 48), 12, np.uint16)  # not zero: a block of zeros counts as one without data, and is not used
        x[:, 16, 16] = 14  # every crop of 32 x 32 has it
        w.add(x, {"geometry": ("plane", "slab")[i % 2], "thin_axis": "z", "dataset": "d", "modality": "mri", "level": 0,
                  "voxel_um": [50.0, 50.0, 50.0], "log_stats": [7.4, 0.8], "license": "spdx:CC-BY-4.0"})
    w.close()


def test_a_nearly_blank_crop_overflows_an_untrained_model(tmp_path):
    """A real overflow, not a patched one. Such a step is skipped, so no weight becomes NaN."""
    _blank_pool(tmp_path)
    deep = ("model: {dim: 48, depth: 48, heads: 2, decoder_dim: 32, decoder_depth: 1, cond_norm: true, mod_limit: 3.0, "
            "qk_norm: true}")
    rd = _run(_config(tmp_path, model=deep))
    skipped = _rows(rd / "skipped.jsonl")
    assert skipped[0]["step"] == 1 and skipped[0]["grad_norm"] in ("nan", "inf") and np.isfinite(float(skipped[0]["loss"]))
    assert json.loads((rd / "DONE.json").read_text())["skipped"] == len(skipped)
    assert all(torch.isfinite(v).all() for v in _weights(rd).values())
