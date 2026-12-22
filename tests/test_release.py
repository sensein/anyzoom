"""License check and model card of finished runs (issue 33)."""

import json

import pytest

pytest.importorskip("torch")

from test_validation import CONFIG, GEOMS, QUIET, _pool

from anyzoom import release
from anyzoom.cli import main
from anyzoom.config import DataConfig, load_config
from anyzoom.pool.pins import file_sha256, write_pin
from anyzoom.train import loop


@pytest.fixture
def run(tmp_path):
    write_pin(_pool(tmp_path), "a", data=DataConfig(geometries=GEOMS), crops=12, **QUIET)
    (tmp_path / "c.yaml").write_text(CONFIG.format(root=tmp_path) + """
sources: {datasets: [{name: ls, dandiset: "000108", modality: lightsheet}, {name: mri, modality: mri, urls: ["https://a.org/x"]}]}
""")
    assert loop.main(str(tmp_path / "c.yaml"), []) == 0
    return loop.run_dir(load_config(str(tmp_path / "c.yaml")))


def _result(run, **kw):
    acquisition = {"acquisition": "x", "mean_dice": 0.7, "classes": {"cortex": {"dice": 0.7, "prevalence": 0.1}}}
    return {"set": "supersynth", "arm": "mae", "mode": "frozen", "fraction": 1.0, "true_fraction": 1.0,
            "seed": 0, "test_donor": "d1", "unit": "section",
            "plan": {"section_um": 1600}, "train_units": 3, "provenance": "human", "report_as": "accuracy", "init": None,
            "rule_for_view": {"cortex": "outline"}, "encoder_sha256": file_sha256(run / "encoder.pt"),
            "test": {"mean_dice": 0.7, "acquisitions": [acquisition]}, **kw}


def test_a_card_is_made_from_the_records(run, tmp_path):
    text = release.card(run, [_result(run)], cite=lambda d, v: f"cited {d} {v}")
    data = json.loads((run / "run.json").read_text())["data"]
    for words in ("- ls: cited 000108 draft", "- mri: https://a.org/x", f"| {data['ls']['blocks']:,} | CC-BY-4.0 |", "| 0.700 |",
                  "SChmi53", "#### Mean Dice", "Random. No published weights", ", ".join(s[4:] for s in data["ls"]["specimens"])):
        assert words in text, words
    assert "has not been evaluated yet" in release.card(run, [], cite=lambda d, v: "c")
    with pytest.raises(ValueError, match="not made with the encoder"):
        release.card(run, [_result(run, encoder_sha256="0")], cite=lambda d, v: "c")
    (run / "DONE.json").unlink()
    with pytest.raises(ValueError, match="not finished"):
        release.card(run, [], cite=lambda d, v: "c")


def test_inputs_that_are_not_free_or_not_stated_are_problems(run, tmp_path, capsys):
    out = tmp_path / "licenses.json"
    assert main(["licenses", str(run), "--out", str(out)]) == 0
    assert json.loads(out.read_text())["problems"] == [] and len(json.loads(out.read_text())["inputs"]) == 2
    record = json.loads((run / "run.json").read_text())

    def problems(**kw):
        (run / "run.json").write_text(json.dumps({**record, **kw}))
        return release.check([run])["problems"]
    nc = {**record["data"], "ls": {**record["data"]["ls"], "licenses": ["spdx:CC-BY-4.0", "spdx:CC-BY-NC-4.0"]}}
    assert len(problems(data=nc)) == 1 and "CC-BY-NC-4.0" in problems(data=nc)[0]
    assert "no license stated" in problems(data={})[0]
    assert problems(init={"url": "u", "license": "CC-BY-SA-4.0"}) == [f"{run.name}: weights u: CC-BY-SA-4.0"]
    assert main(["licenses", str(run)]) == 1
    with pytest.raises(ValueError, match="CC-BY-SA-4.0"):
        release.card(run, [])
    results = tmp_path / "results"
    results.mkdir()
    (results / "a.json").write_text(json.dumps(_result(run, set="selma3d_2024")))
    assert "selma3d_2024" in release.check([results])["problems"][0]
    with pytest.raises(FileNotFoundError, match="neither"):
        release.check([tmp_path])


def test_a_draft_is_cited_without_its_placeholder(monkeypatch):
    text = "A; B (2023) Title (Version draft) [Data set]. DANDI archive. https://doi.org/10.80507/dandi.123456/0.123456.1234"
    monkeypatch.setattr(release.http, "fetch", lambda url: json.dumps({"citation": text}).encode())
    cited = release.citation("000108", "draft")
    assert "123456" not in cited and "DANDI archive. https://dandiarchive.org/dandiset/000108/draft, read on 2" in cited
    monkeypatch.setattr(release.http, "fetch", lambda url: json.dumps({"citation": "C. https://doi.org/10.48324/dandi.1/0.1"}).encode())
    assert release.citation("000001", "0.1").endswith("https://doi.org/10.48324/dandi.1/0.1. https://dandiarchive.org/dandiset/000001/0.1")
