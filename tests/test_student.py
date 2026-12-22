"""A small encoder learns the features of a large one (issue 32)."""

import copy
import json

import pytest

torch = pytest.importorskip("torch")

from test_validation import CONFIG, GEOMS, QUIET, _pool

from anyzoom import release
from anyzoom.config import DataConfig, load_config
from anyzoom.model import build_encoder, load_encoder
from anyzoom.model.build import build_model
from anyzoom.model.student import Student, onto, taps
from anyzoom.pool.pins import file_sha256, write_pin
from anyzoom.train import checkpoint, loop

PATCHES = [[4, 8, 8]]


def _encoder(**kw):
    cfg = load_config(overrides=[f"model.{k}={v}" for k, v in kw.items()]).model
    return build_encoder(cfg, PATCHES)


def _group(b=2, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.rand(b, 1, 8, 32, 32, generator=g)
    has = torch.ones(b, 2 * 4 * 4, dtype=torch.bool)
    has[0, :7] = False
    return {"image": x, "patch": [4, 8, 8], "spacing_um": torch.full((b, 3), 5.0), "level": torch.zeros(b, dtype=torch.long),
            "modality": torch.ones(b, dtype=torch.long), "has_data": has}


@pytest.mark.parametrize("small", [{"dim": 48, "depth": 4, "heads": 2},
                                   {"name": "hier", "channels": "[8,16,32,32]", "blocks": "[1,1,1,1]"}])
def test_the_features_of_the_teacher_are_learned(small):
    torch.manual_seed(0)
    teacher = _encoder(dim=96, depth=8, heads=2)
    cfg = load_config().student
    s = Student(_encoder(**small), cfg, teacher)
    before = copy.deepcopy(teacher.state_dict())
    opt = torch.optim.AdamW([p for p in s.parameters() if p.requires_grad], 3e-3)
    first = None
    for _ in range(25):
        loss, info = s([_group()])
        opt.zero_grad()
        loss.backward()
        opt.step()
        first = first or float(loss)
    assert float(loss) < 0.5 * first and 0 <= float(loss) <= 2
    assert {"tokens", "each", "loss_depth_1", "loss_depth_4"} <= info.keys() and len(info["each"][0][0]) == 2
    assert all(torch.equal(a, b) for a, b in zip(before.values(), teacher.state_dict().values()))
    assert not any("teacher" in k for k in s.state_dict()) and len(list(s.parameters())) < len(list(s.encoder.parameters())) + 20


def test_a_copy_has_the_loss_zero_and_tokens_without_data_do_not_count():
    torch.manual_seed(0)
    enc = _encoder(dim=48, depth=4, heads=2, modality_dropout=0).eval()
    s = Student(enc, load_config().student, copy.deepcopy(enc))
    for m in s.maps:  # the features themselves; the teacher's are normalized once more, which does not turn them
        torch.nn.init.dirac_(m.weight)
        torch.nn.init.zeros_(m.bias)
    g = _group()
    assert float(s([g])[0]) < 0.02
    torch.nn.init.normal_(s.maps[0].weight)
    a = s([g])[1]["each"][0][0]
    other = {**g, "has_data": torch.zeros_like(g["has_data"])}
    loss, info = s([other])
    assert float(loss) == 0 and not info["each"][0][1].any() and (a > 0).all()
    assert taps(enc, 4) == ([1, 2, 3, 4], [48] * 4) and taps(enc, 2)[0] == [2, 4]
    assert onto(torch.arange(8.0).reshape(1, 1, 2, 2, 2), (1, 1, 1)).item() == 3.5


def test_a_run_with_a_teacher_says_what_the_teacher_was_made_of(tmp_path):
    write_pin(_pool(tmp_path), "a", data=DataConfig(geometries=GEOMS), crops=12, **QUIET)
    (tmp_path / "c.yaml").write_text(CONFIG.format(root=tmp_path) + """
sources: {datasets: [{name: ls, dandiset: "000108", modality: lightsheet}, {name: mri, modality: mri, urls: ["https://a.org/x"]}]}
""")
    base = str(tmp_path / "c.yaml")
    assert loop.main(base, []) == 0
    teacher = loop.run_dir(load_config(base)) / "encoder.pt"
    over = [f"student.teacher={teacher}", "student.depths=1", "model.dim=24", "run.name=student"]
    assert loop.main(base, over) == 0
    rd = loop.run_dir(load_config(base, over))
    record = json.loads((rd / "run.json").read_text())["teacher"]
    assert record["sha256"] == file_sha256(teacher) and record["data"].keys() == {"ls", "mri"}
    small, _ = load_encoder(rd / "encoder.pt")
    assert small.dim == 24
    val = [json.loads(x) for x in (rd / "validation.jsonl").read_text().splitlines()]
    assert val[-1]["loss"]["0.75"] < val[0]["loss"]["0.75"]
    saved = torch.load(checkpoint.checkpoints(rd)[-1], weights_only=False)
    assert not any("teacher" in k for k in saved["model"])
    assert len(release.check([rd])["inputs"]) == 4 and "## Teacher" in release.card(rd, [], cite=lambda d, v: "c")
    record["data"]["ls"]["licenses"] = ["CC-BY-NC-4.0"]
    run = json.loads((rd / "run.json").read_text())
    (rd / "run.json").write_text(json.dumps({**run, "teacher": record}))
    assert "teacher" in release.check([rd])["problems"][0]


def test_settings_that_do_not_fit_are_refused(tmp_path):
    cfg = load_config(overrides=["model.dim=48", "model.depth=2", "model.heads=2", "student.teacher=x", "distill.patch=1"])
    with pytest.raises(ValueError, match="not both"):
        build_model(cfg.model, PATCHES, cfg.distill, cfg.student)
    with pytest.raises(ValueError, match="depths"):
        Student(_encoder(dim=48, depth=2, heads=2), load_config().student, _encoder(dim=48, depth=4, heads=2))
