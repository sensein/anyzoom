"""The records of experiments, results and decisions, and the website made from them."""

import importlib.util
import json
import re
import shutil
from html.parser import HTMLParser
from pathlib import Path

import pytest
import yaml

from anyzoom.cli import main
from anyzoom.records import check, forbidden, load, read_run, reconstruction, strings, write_runs

ROOT = Path(__file__).parents[1]
SHA = "a" * 64
COMMIT = "b" * 40


@pytest.fixture
def copy(tmp_path):
    shutil.copytree(ROOT / "records", tmp_path / "records")
    for r in load(ROOT)["results"].values():
        if r.get("figure"):
            (tmp_path / r["figure"]).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(ROOT / r["figure"], tmp_path / r["figure"])
    return tmp_path


@pytest.fixture
def run(tmp_path):
    """A made-up run directory with everything in it that a public record must not have."""
    rd = tmp_path / "runs" / "made-up-s0"
    rd.mkdir(parents=True)
    place = {"host": "node1234", "slurm_job": "12345678", "partition": "mit_somewhere", "user": "someone"}
    (rd / "run.json").write_text(json.dumps({
        "commit": COMMIT, "dirty": False, "config_hash": SHA, "shard_list_sha256": SHA, "device": "NVIDIA L40S", "world_size": 1,
        "cpu": "AMD EPYC", "torch": "2.9", "encoder_params": 5, "root": "/data/someone/root", **place,
        "data": {"000001": {"modality": "MRI", "blocks": 3, "specimens": ["a"], "path": "/scratch/pool"}}}))
    (rd / "config.yaml").write_text(json.dumps({
        "model": {"name": "vit"}, "train": {"seed": 0, "samples": 100, "lr": 1e-4, "out": "/scratch/out"},
        "data": {"shard_list": "/scratch/pins/list-1.json", "root": "/scratch/pool"}}))
    (rd / "starts.jsonl").write_text(json.dumps({"time": 1e9, **place}) + "\n{cut off")
    (rd / "validation.jsonl").write_text(json.dumps({
        "samples": 100, "loss_by_dataset": {"x": {"0.5": 0.4, "0.75": 0.6}, "y": {"0.5": 0.8, "0.75": 1.0}}, **place}) + "\n")
    return rd


def test_records_are_valid():
    assert check(ROOT) == []


@pytest.mark.parametrize("text,kind", [
    ("it ran on node1234", "host name"), ("ssh login-7", "host name"), ("on mit_somewhere", "partition"),
    ("job 12345678", "job id"), ("SLURM_JOB_ID=12345678", "job id"), ("see /data/someone/x", "absolute path"),
    ("see " + "/".join(["", "home", "someone", "x"]), "absolute path"),  # in parts: the scan before a push looks for such paths
    ("in /scratch/x", "absolute path"), ("~/runs", "home directory"), ("a.b@example.org", "email address"),
    ("ghp_" + "0" * 20, "token")])
def test_forbidden(text, kind):
    assert any(f.startswith(kind) for f in forbidden(text))


@pytest.mark.parametrize("text", [
    "12,000,000 crops at 1.5e-4", "2 x NVIDIA L40S, AMD EPYC 9474F", "docs/orcd-bringup.md", "https://sensein.group/anyzoom/",
    "https://github.com/sensein/anyzoom/issues/26#issuecomment-7953271380", SHA, "light/dark", "2026-12-22 13:45"])
def test_allowed(text):
    assert forbidden(text) == []


@pytest.mark.parametrize("kind,name,change,message", [
    ("results", "lr-sweep", {"experiment": "nothing"}, "no experiment `nothing`"),
    ("decisions", "default-learning-rate", {"based_on": ["nothing"]}, "no result or decision `nothing`"),
    ("decisions", "default-learning-rate", {"based_on": []}, "names the result"),
    ("decisions", "default-learning-rate", {"status": "replaced"}, "go together"),
    ("experiments", "lr-sweep", {"status": "fine"}, "is none of"),
    ("experiments", "lr-sweep", {"question": ""}, "`question` is missing"),
    ("experiments", "lr-sweep", {"where": "node1234"}, "host name"),
    ("experiments", "lr-sweep", {"where": "x"}, "unknown field"),
    ("results", "three-inputs", {"floor": ""}, "needs `floor`"),
    ("results", "three-inputs", {"figure": "docs/figures/nothing.png"}, "not in the repository"),
    ("results", "lr-sweep", {"links": [{"text": "x", "url": "https://github.com/sensein/anyzoom/blob/main/README.md"}]},
     "use the full commit")])
def test_check_finds(copy, kind, name, change, message):
    assert check(copy) == []
    path = copy / "records" / kind / f"{name}.yaml"
    path.write_text(yaml.safe_dump(yaml.safe_load(path.read_text()) | change))
    assert any(message in b for b in check(copy)), check(copy)


def test_run_is_recorded_without_places(run):
    r = read_run(run)
    assert not re.search("node1234|12345678|mit_somewhere|someone|/scratch|/data", json.dumps(r))
    assert (r["commit"], r["config_hash"], r["data"]["sha256"], r["seed"]) == (COMMIT, SHA, SHA, 0)
    assert r["data"]["list"] == "list-1" and r["data"]["datasets"]["000001"]["blocks"] == 3
    assert r["state"] == "not finished" and r["hardware"]["gpu"] == "NVIDIA L40S"
    assert reconstruction(run) == {"run": "made-up-s0", "samples": 100, "mean": 0.7, "x": 0.5, "y": 0.9}


def test_run_with_a_place_in_a_field_is_refused(run):
    d = json.loads((run / "run.json").read_text()) | {"device": "GPU of node1234"}
    (run / "run.json").write_text(json.dumps(d))
    with pytest.raises(ValueError, match="host name"):
        read_run(run)


def test_write_runs(run, tmp_path):
    assert main(["record", str(run), "--id", "new", "--root", str(tmp_path)]) == 1  # the TODOs of a new file are to be filled in
    path = tmp_path / "records" / "experiments" / "new.yaml"
    assert "TODO" in path.read_text() and len(yaml.safe_load(path.read_text())["runs"]) == 1
    (run / "encoder.pt").write_bytes(b"weights")
    (run / "DONE.json").write_text(json.dumps({"time": 1.1e9}))
    write_runs([run], "new", tmp_path)
    (r,) = yaml.safe_load(path.read_text())["runs"]
    assert r["state"] == "finished" and re.fullmatch("[0-9a-f]{64}", r["encoder"]["sha256"])
    (run / "encoder.pt").write_bytes(b"other weights")
    with pytest.raises(ValueError, match="recorded as finished"):
        write_runs([run], "new", tmp_path)


class Page(HTMLParser):
    def __init__(self, text: str):
        super().__init__()
        self.ids, self.links, self.text = [], [], []
        self.feed(text)

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        self.ids += [a["id"]] if "id" in a else []
        self.links += [a[k] for k in ("href", "src") if k in a]

    def handle_data(self, data):
        self.text.append(data)


def test_site(tmp_path):
    spec = importlib.util.spec_from_file_location("build_site", ROOT / "scripts" / "site" / "build.py")
    site = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(site)
    site.Site(ROOT, COMMIT).write(tmp_path)
    pages = {p: Page(p.read_text()) for p in tmp_path.rglob("*.html")}
    records = load(ROOT)
    assert len(pages) == 6 + len(records["experiments"])
    for p, page in pages.items():
        assert len(page.ids) == len(set(page.ids)), p
        assert not [f for s in page.text for f in forbidden(s)], p
        for u in page.links:
            if not u.startswith(("https://", "http://")):
                path, _, anchor = u.partition("#")
                target = (p.parent / path).resolve() if path else p
                assert target.is_file(), (p, u)
                assert not anchor or anchor in pages[target].ids, (p, u)
    for kind in ("results", "decisions", "tips"):
        assert set(records[kind]) <= set(pages[tmp_path / f"{kind}.html"].ids)
    shown = " ".join(pages[tmp_path / "results.html"].text)
    assert all(s in shown for r in records["results"].values() for row in (r.get("table") or {"rows": []})["rows"]
               for s in strings(row))
