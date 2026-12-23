"""Self-distillation between levels (issue 28)."""

import json
import math
import subprocess
import sys

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from test_context import _pool, _read
from test_packing import CONFIG, GEOMS

from anyzoom.config import DataConfig, DistillConfig, ModelConfig, load_config
from anyzoom.data.dataset import _Crops
from anyzoom.model.build import build_model, load_encoder
from anyzoom.model.distill import Distill, coverage, effective_rank, sinkhorn
from anyzoom.model.mae import _Part
from anyzoom.train import loop

SMALL = dict(prototypes=32, hidden=48, bottleneck=16)
PATCHES = [g.patch for g in GEOMS]


def model(seed=0, **kw):
    torch.manual_seed(seed)
    cfg = ModelConfig(dim=48, depth=2, heads=2, decoder_dim=32, decoder_depth=1, patch_embed="shared")
    return build_model(cfg, PATCHES, DistillConfig(**{**SMALL, **kw}))


def groups(kind=1, n=6, prob=1.0, seed=0, batching="fixed"):
    """Samples of one geometry whose intensity is a linear function of position, with and without a context."""
    rng = np.random.default_rng(seed)
    crops = _Crops(DataConfig(geometries=GEOMS, batching=batching, context_prob=prob), ["unknown", "mri"], 0, None, None)
    crops.second_view = True
    out = []
    for i in range(n):
        block, meta, context, around = _read(kind + 3 * i, rng)
        out.append(crops.sample(block, {**meta, "context": {**context, "voxels": around}}, GEOMS[kind], rng))
    return loop.inputs(crops.collate(out, GEOMS[kind]), "cpu")


def test_weights_of_zero_give_the_mae():
    """Same modules, same random numbers, same loss, and switched on the part of the loss that is MAE stays the same."""
    plain, both = model(), model(patch=1.0, pooled=1.0)
    assert not isinstance(plain, Distill) and isinstance(both, Distill)
    mine = both.mae.state_dict()
    assert all(torch.equal(v, mine[k]) for k, v in plain.state_dict().items())
    g = groups()
    torch.manual_seed(1)
    want, _ = plain(g)
    torch.manual_seed(1)
    loss, info = both(g)
    assert torch.equal(info["loss_mae"], want) and loss > want
    assert {"loss_patch", "loss_pooled", "teacher_entropy", "prototype_use", "feature_rank"} <= set(info)


def test_each_loss_can_be_switched_off():
    g = groups()
    for patch, pooled in ((1.0, 0.0), (0.0, 1.0)):
        _, info = model(patch=patch, pooled=pooled)(g)
        assert ("loss_patch" in info, "loss_pooled" in info) == (patch > 0, pooled > 0)


@pytest.mark.parametrize("kind", [0, 1, 2])
def test_tokens_are_matched_by_position(kind):
    """On a volume whose intensity is linear in position, the mean of the coarse tokens in the box of the fine crop is the
    intensity at its center."""
    rng = np.random.default_rng(0)
    for i in range(12):
        block, meta, context, around = _read(kind + 3 * i, rng)
        crops = _Crops(DataConfig(geometries=GEOMS, context_prob=1.0), ["unknown", "mri"], 0, None, None)
        crops.augmented = False
        b = crops._stack([crops.sample(block, {**meta, "context": {**context, "voxels": around}}, GEOMS[kind], rng)], "x")
        patch = b["patch"].tolist()
        c = b["context"]
        p = _Part({"image": c["image"].float(), "patch": patch, "spacing_um": c["spacing_um"]})
        side = c["spacing_um"] * torch.tensor(patch)
        low = -c["offset_um"]
        high = low + b["spacing_um"] * torch.tensor(b["image"].shape[2:])
        for tolerance in (0.0, 1.0):  # widening is symmetric and does not move the mean
            w = coverage(p.pos, side, low - tolerance * c["spacing_um"], high + tolerance * c["spacing_um"])
            assert 0 < (w > 0).sum() < p.n or kind == 2
            got = float((p.raw.mean(-1) * w).sum() / w.sum())
            here, slope = float(b["image"].float().mean()), 7.0 * float(side.max())
            assert abs(got - here) < 0.12 * slope, (got, here, slope)  # an eighth of a token along the steepest axis
        far = coverage(p.pos, side, low + 1e6, high + 1e6)
        assert far.sum() == 0


def test_coverage():
    pos = torch.tensor([[[0.5, 0.5, 0.5], [0.5, 0.5, 1.5], [0.5, 0.5, 2.5]]])
    w = coverage(pos, torch.ones(1, 3), torch.tensor([[0.0, 0.0, 0.5]]), torch.tensor([[1.0, 0.5, 2.0]]))
    assert w.tolist() == [[0.25, 0.5, 0.0]]


@pytest.mark.parametrize("prob", [0.0, 1.0])
def test_fine_view(prob):
    m, (g, *_) = model(pooled=1.0, local_keep=0.5), groups(1, prob=prob)
    p, idx, low, high = m.local(g)
    grid = torch.tensor(p.grid)
    whole = p.n if prob else int(((grid + 1) // 2).clamp_min(1).prod())
    assert idx.shape == (6, round(whole / 2)) and all(len(set(r.tolist())) == idx.shape[1] for r in idx)
    centers = torch.gather(p.pos, 1, idx[..., None].expand(-1, -1, 3))
    assert (centers > low[:, None]).all() and (centers < high[:, None]).all()
    extent = g["spacing_um"] * torch.tensor(g["image"].shape[2:])
    assert (low >= 0).all() and (high <= extent + 1e-3).all()
    assert torch.equal(p.raw, _Part({**g, "image": g["image_local"]}).raw) and not torch.equal(g["image"], g["image_local"])


def test_assignments_use_all_prototypes():
    s = torch.randn(200, 16) + torch.linspace(0, 3, 16)
    q = sinkhorn(s / 10, 0.05, 20)
    assert torch.allclose(q.sum(1), torch.ones(200), atol=1e-5)
    assert torch.allclose(q.sum(0), torch.full((16,), 200 / 16), rtol=0.02)
    assert torch.isfinite(sinkhorn(s, 0.01)).all()  # scores of 300 before the exponential


def test_measures_of_collapse():
    x = torch.randn(64, 8)
    assert effective_rank(x) > 7 and effective_rank(x[:1].expand(64, -1) + x[:, :1] * torch.ones(8)) < 1.01
    m = model(pooled=1.0, balance="center")
    spread = m.assign(torch.eye(32), torch.zeros(32))[1]
    same = m.assign(torch.eye(32)[:1].expand(32, -1), torch.zeros(32))[1]
    assert spread["prototype_use"] > 0.99 and same["prototype_use"] < 0.01


def test_teacher_follows_the_student():
    m = model(patch=1.0, momentum=0.9)
    first = [p.clone() for p in m.teacher.parameters()]
    with torch.no_grad():
        for p in m.encoder.parameters():
            p.add_(1.0)
    m.after_step()
    assert all(torch.allclose(a + 0.1, b, atol=1e-5) for a, b in zip(first, m.teacher.parameters()))
    m.progress = 1.0
    before = [p.clone() for p in m.teacher.parameters()]
    m.after_step()
    assert all(torch.equal(a, b) for a, b in zip(before, m.teacher.parameters()))
    m.restart_teacher()
    assert all(torch.equal(a, b) for a, b in zip(m.encoder.parameters(), m.teacher.parameters()))
    assert not any(p.requires_grad for p in m.teacher.parameters())
    m.train()
    assert m.encoder.training and not m.teacher.training
    m.cfg.teacher_temperature, m.progress = [0.04, 0.07], 0.05
    assert math.isclose(m.temperature, 0.055)


@pytest.mark.parametrize("balance", ["sinkhorn", "center"])
def test_every_part_of_the_student_is_trained(balance):
    m, g = model(patch=1.0, pooled=1.0, balance=balance), groups(2, prob=0.5) + groups(0, prob=0.5)
    loss, _ = m(g)
    loss.backward()
    without = [n for n, p in m.named_parameters() if p.requires_grad and (p.grad is None or not p.grad.any())]
    # the conditioning starts at zero, so nothing reaches what lies before it at the first step
    assert all("cond" in n or "marker" in n for n in without), without
    assert (balance == "center") == bool(m.center_patch.any())


def test_samples_without_data():
    g, = groups(1)
    for k in ("image", "image_local"):
        g[k][:3] = 0
    g["has_data"][:3] = False
    g["context"]["image"][1:4] = 0
    g["context"]["has_data"][1:4] = False
    loss, info = model(patch=1.0, pooled=1.0)([g])
    assert torch.isfinite(loss)
    for k in ("image", "image_local"):
        g[k][:] = 0
        g["context"]["image"][:] = 0
    g["has_data"][:] = g["context"]["has_data"][:] = False
    for balance in ("sinkhorn", "center"):
        loss, info = model(patch=1.0, pooled=1.0, balance=balance)([g])
        assert loss == 0 and torch.isfinite(loss)


@pytest.mark.parametrize("batching", ["fixed", "packed"])
def test_training_stops_and_goes_on_with_the_same_loss(tmp_path, batching):
    _pool(tmp_path)
    from anyzoom.pool.pins import write_pin
    pin = write_pin(tmp_path / "pool", "p")
    (tmp_path / "c.yaml").write_text(CONFIG.format(root=tmp_path).replace("batching: packed", f"batching: {batching}")
                                     + "distill: {patch: 1.0, pooled: 1.0, prototypes: 32, hidden: 48, bottleneck: 16}\n")
    logs = []
    for name in ("a", "b"):
        over = ["data.context_prob=0.7", f"data.shard_list={pin}", f"run.id={name}", "train.compile=false"]
        cfg = load_config(tmp_path / "c.yaml", over)
        rd = loop.run_dir(cfg)
        if name == "b":
            rd.mkdir(parents=True)
            (rd / "STOP").touch()
            assert loop.main(str(tmp_path / "c.yaml"), over) == loop.EXIT_REQUEUE
        assert loop.main(str(tmp_path / "c.yaml"), over) == 0
        logs.append([json.loads(x) for x in (rd / "metrics.jsonl").read_text().splitlines()])
    for a, b in zip(*logs, strict=True):
        for k in ("loss", "loss_mae", "loss_patch", "loss_pooled", "teacher_entropy", "feature_rank"):
            assert math.isfinite(a[k]) and math.isclose(a[k], b[k], rel_tol=1e-4), k
    student, teacher = (load_encoder(rd / f"{n}.pt")[0].state_dict() for n in ("encoder", "teacher"))
    assert student.keys() == teacher.keys() and any(not torch.equal(student[k], teacher[k]) for k in student)


def test_only_for_the_transformer():
    with pytest.raises(ValueError, match="needs a vit"):
        build_model(ModelConfig(name="hier", channels=[8, 16], blocks=[1, 1]), [], DistillConfig(patch=1.0))
    with pytest.raises(ValueError, match="sinkhorn or center"):
        load_config(overrides=["distill.balance=none"]).distill.validate()


SPLIT = """
import sys, torch, torch.distributed as dist
from anyzoom.model.distill import sinkhorn
rank = int(sys.argv[1])
dist.init_process_group("gloo", init_method=f"file://{sys.argv[2]}/store", rank=rank, world_size=2)
s = torch.randn(30, 8, generator=torch.Generator().manual_seed(0))
part = slice(0, 22) if rank == 0 else slice(22, 30)
torch.save(sinkhorn(s[part], 0.1), f"{sys.argv[2]}/{rank}.pt")
dist.destroy_process_group()  # otherwise its threads can still run when Python ends, which aborts the process
"""


def test_assignments_of_two_processes_are_those_of_one(tmp_path):
    ps = [subprocess.Popen([sys.executable, "-c", SPLIT, str(r), str(tmp_path)]) for r in range(2)]
    assert [p.wait(timeout=100) for p in ps] == [0, 0]
    s = torch.randn(30, 8, generator=torch.Generator().manual_seed(0))
    both = torch.cat([torch.load(tmp_path / f"{r}.pt", weights_only=True) for r in range(2)])
    assert torch.allclose(both, sinkhorn(s, 0.1), atol=1e-5)


def test_training_on_two_processes(tmp_path):
    from test_elastic import _run
    _pool(tmp_path)
    cfg = tmp_path / "c.yaml"
    cfg.write_text(CONFIG.format(root=tmp_path).replace("  crops_per_block: 2", "  crops_per_block: 2\n  context_prob: 0.7")
                   + "distill: {patch: 1.0, pooled: 1.0, prototypes: 32, hidden: 48, bottleneck: 16}\n")
    assert _run(cfg, world=2) == 0
    last = json.loads((loop.run_dir(load_config(cfg)) / "metrics.jsonl").read_text().splitlines()[-1])
    assert all(math.isfinite(last[k]) for k in ("loss", "loss_patch", "loss_pooled"))


def test_the_student_learns_the_assignments():
    """A few steps on fixed samples: the loss falls below that of equal guesses, and the assignments stay apart."""
    m = model(patch=1.0, pooled=1.0, momentum=0.9, local_keep=1.0)
    data = [groups(k, n=12, seed=k) for k in range(3)]
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=2e-3)
    for i in range(150):
        loss, info = m(data[i % 3])
        opt.zero_grad()
        loss.backward()
        opt.step()
        m.after_step()
    assert info["loss_patch"] < 0.8 * math.log(32) and info["loss_pooled"] < 0.8 * math.log(32)
    assert info["teacher_entropy"] < 0.9 and info["prototype_use"] > 0.3 and info["feature_rank"] > 2, info
