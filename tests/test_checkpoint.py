"""Checkpoints that all processes write, and activation checkpointing (issue 31)."""

import json

import pytest

torch = pytest.importorskip("torch")

from test_context import _pool as mixed_pool
from test_distill import groups, model
from test_elastic import CONFIG, _run, pool  # noqa: F401

from anyzoom.config import load_config
from anyzoom.model.vit import recompute_blocks
from anyzoom.train import checkpoint, loop

SHARDED = CONFIG.replace("ckpt_every_s: 1000", "ckpt_every_s: 1000, ckpt_format: sharded")


def _losses(cfg):
    rows = (loop.run_dir(load_config(str(cfg))) / "metrics.jsonl").read_text().splitlines()
    return [json.loads(r)["loss"] for r in rows]


def _write(pool, name, text=SHARDED, more=""):  # noqa: F811
    cfg = pool / f"{name}.yaml"
    cfg.write_text(text.format(root=pool, runs=f"runs-{name}").replace("samples: 64", "samples: 64" + more))
    return cfg


def test_interrupted_run_equals_uninterrupted_run(pool):  # noqa: F811
    a, b = _write(pool, "a", CONFIG), _write(pool, "b")
    assert _run(a) == 0
    assert _run(b, stop_after=1) == loop.EXIT_REQUEUE
    rd = loop.run_dir(load_config(str(b)))
    assert [p.name for p in checkpoint.checkpoints(rd)] == ["ckpt-00000001.dcp"]
    assert _run(b) == 0
    assert _losses(a) == _losses(b)
    finals = [torch.load(loop.run_dir(load_config(str(c))) / "encoder.pt", weights_only=True)["encoder"] for c in (a, b)]
    assert all(torch.equal(finals[0][k], finals[1][k]) for k in finals[0])


@pytest.mark.parametrize("first,then", [(2, 1), (1, 2)])
def test_another_number_of_processes_goes_on_with_the_same_loss(pool, first, then):  # noqa: F811
    """Two processes take four samples each; one process takes them in two passes, so that the masks are the same."""
    whole, parts = _write(pool, "whole", CONFIG, ", max_batch_per_gpu: 4"), _write(pool, "parts", more=", max_batch_per_gpu: 4")
    assert _run(whole) == 0
    code = _run(parts, world=first, stop_after=1)
    assert code == loop.EXIT_REQUEUE
    rd = loop.run_dir(load_config(str(parts)))
    files = {p.name for p in checkpoint.checkpoints(rd)[0].glob("*.distcp")}
    assert len(files) == first  # every process wrote a part
    assert _run(parts, world=then) == 0
    # the log of two processes has the loss of rank 0 only, so compare the weights
    a, b = (torch.load(loop.run_dir(load_config(str(c))) / "encoder.pt", weights_only=True)["encoder"] for c in (whole, parts))
    assert all(torch.allclose(a[k], b[k], atol=1e-5) for k in a)
    assert [json.loads(x)["world_size"] for x in (rd / "starts.jsonl").read_text().splitlines()] == [first, then]


def test_a_damaged_checkpoint_is_passed_over(tmp_path):
    m = model(patch=1.0, pooled=1.0)
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=1e-3)
    (tmp_path / "checkpoints").mkdir()
    data = groups(1)
    states = []
    for step, sharded in ((1, False), (2, True), (3, True)):
        opt.zero_grad(set_to_none=True)
        m(data)[0].backward()
        opt.step()
        m.after_step()
        checkpoint.save(tmp_path, step, m, opt, {"step": step}, sharded)
        states.append(({k: v.clone() for k, v in m.state_dict().items()}, [v["exp_avg"].clone() for v in opt.state.values()]))
    (tmp_path / "checkpoints" / "ckpt-00000004.tmp").mkdir()  # a job that was killed while writing
    names = [p.name for p in checkpoint.checkpoints(tmp_path)]
    assert names == ["ckpt-00000001.pt", "ckpt-00000002.dcp", "ckpt-00000003.dcp"]

    def fresh():
        n = model(1, patch=1.0, pooled=1.0)
        return n, torch.optim.AdamW([p for p in n.parameters() if p.requires_grad], lr=1.0)
    said = []
    for want in (3, 2, 1):
        n, o = fresh()
        extra = checkpoint.load_latest(tmp_path, n, o, said.append)
        assert extra == {"step": want} and o.param_groups[0]["lr"] == 1e-3 and len(o.state) == len(states[want - 1][1])
        assert all(torch.equal(v, n.state_dict()[k]) for k, v in states[want - 1][0].items())
        assert all(torch.equal(a, s["exp_avg"]) for a, s in zip(states[want - 1][1], o.state.values()))
        newest = checkpoint.checkpoints(tmp_path)[-1]
        if want > 1:
            next(newest.glob("*.distcp")).unlink()
            assert len(said) == 3 - want
            n, o = fresh()
            assert checkpoint.load_latest(tmp_path, n, o, said.append)["step"] == want - 1 and "unreadable" in said[-1]
            checkpoint.remove(newest)


def test_recomputed_activations_give_the_same_gradients():
    data = groups(1) + groups(2, prob=0.0)
    got = []
    for again in (False, True):
        m = model(patch=1.0, pooled=1.0)
        if again:
            recompute_blocks(m)
        torch.manual_seed(5)
        loss, _ = m(data)
        loss.backward()
        got.append((loss.detach(), {n: p.grad for n, p in m.named_parameters() if p.grad is not None}))
    assert torch.equal(got[0][0], got[1][0]) and got[0][1].keys() == got[1][1].keys()
    assert all(torch.allclose(v, got[1][1][k], atol=1e-7) for k, v in got[0][1].items())


def test_training_with_recomputation_and_compiled_blocks(tmp_path):
    from test_packing import CONFIG as PACKED
    mixed_pool(tmp_path)
    (tmp_path / "c.yaml").write_text(PACKED.format(root=tmp_path))
    losses = []
    for name, over in (("a", []), ("b", ["train.recompute=true"])):
        over = [*over, f"run.id={name}", "data.context_prob=0.5"]
        assert loop.main(str(tmp_path / "c.yaml"), over) == 0
        rows = (loop.run_dir(load_config(tmp_path / "c.yaml", over)) / "metrics.jsonl").read_text().splitlines()
        losses.append([json.loads(r)["loss"] for r in rows])
    assert losses[0] == pytest.approx(losses[1], rel=1e-5)
    with pytest.raises(ValueError, match="single or sharded"):
        load_config(overrides=["train.ckpt_format=x"])
