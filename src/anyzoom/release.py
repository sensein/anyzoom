"""Before weights are released: the license check of everything they were made from (`anyzoom licenses`), and their model card
(`anyzoom card`), both from the records of the runs (issue 33).

A run directory holds `run.json`, `config.yaml` and, for runs on a pinned list, what the blocks came from. A directory of
`anyzoom finetune` holds one JSON file per result. Nothing is taken from memory: a run that does not say what it was trained on
fails the check.
"""

from __future__ import annotations

import datetime
import json
import re
from pathlib import Path

from .cache import http
from .config import Config, config_from_dict
from .evalsets import load_sets
from .heldout import DEVELOPMENT, HeldOut
from .pool.pins import file_sha256
from .sources.dandi import S3_BASE
from .train.card import stability

# no non-commercial, no-derivatives or share-alike terms: data, published weights and code
FREE = ("CC0-1.0", "PDDL-1.0", "CC-BY-4.0", "Apache-2.0", "MIT", "BSD-3-Clause")
PLACEHOLDER = re.compile(r"\s*https://doi\.org/10\.80507/dandi\.123456\S*")  # what the archive puts in place of a missing DOI


def _runs(paths: list[Path]) -> tuple[list[Path], list[Path]]:
    """Directories of runs, and the result files of `anyzoom finetune`."""
    runs, results = [], []
    for p in paths:
        if (p / "run.json").is_file():
            runs.append(p)
        elif found := [f for f in sorted(p.glob("*.json")) if {"set", "arm", "test"} <= json.loads(f.read_text()).keys()]:
            results += found
        else:
            raise FileNotFoundError(f"{p} holds neither run.json nor results of anyzoom finetune")
    return runs, results


def _free(license_: str) -> bool:
    return license_.removeprefix("spdx:") in FREE


def _inputs(rd: Path) -> list[dict]:
    """Everything that went into the weights of a run: its data, the weights that it started from, and the same of its teacher."""
    return _of(json.loads((rd / "run.json").read_text()))


def _of(run: dict) -> list[dict]:
    out = []
    for name, d in run.get("data", {}).items():
        out.append({"kind": "data", "name": name, "licenses": d["licenses"], "blocks": d["blocks"]})
    if not run.get("data"):
        out.append({"kind": "data", "name": "not recorded by this run", "licenses": []})
    if init := run.get("init"):
        out.append({"kind": "weights", "name": init.get("url") or init.get("name", "initial weights"),
                    "licenses": [init["license"]] if init.get("license") else []})
    if teacher := run.get("teacher"):
        out += [{**i, "name": f"{i['name']} (teacher {teacher['run']})"} for i in _of(teacher)]
    return out


def check(paths: list[Path]) -> dict:
    """The inputs of runs and of decoders with their licenses, and `problems`: those that are not free or not stated."""
    runs, results = _runs(paths)
    rows = [{"run": rd.name, **i} for rd in runs for i in _inputs(rd)]
    sets, seen = load_sets() if results else {}, set()
    for f in results:
        r = json.loads(f.read_text())
        s = sets.get(r["set"])
        if (r["set"], f.parent) not in seen:
            seen.add((r["set"], f.parent))
            rows.append({"run": f.parent.name, "kind": "labels", "name": r["set"],
                         "licenses": [s.license] if s and s.license else []})
        init = r.get("init")
        if init and (r["arm"], f.parent) not in seen:
            seen.add((r["arm"], f.parent))
            rows.append({"run": f.parent.name, "kind": "weights", "name": init.get("url") or r["arm"],
                         "licenses": [init["license"]] if init.get("license") else []})
    for row in rows:
        row["free"] = bool(row["licenses"]) and all(map(_free, row["licenses"]))
    return {"allowed": list(FREE), "inputs": rows, "problems": [
        f"{r['run']}: {r['kind']} {r['name']}: {', '.join(r['licenses']) or 'no license stated'}" for r in rows if not r["free"]]}


def citation(dandiset: str, version: str, s3_base: str = S3_BASE) -> str:
    """How the dandiset asks to be cited, with its address. A draft has no DOI, so the day it was read is added."""
    data = http.fetch(f"{s3_base}/dandisets/{dandiset}/{version}/dandiset.jsonld")
    if data is None:
        raise FileNotFoundError(f"no metadata for dandiset {dandiset}/{version}")
    text, given = PLACEHOLDER.subn("", json.loads(data)["citation"])
    text = f"{text.rstrip(' .')}. https://dandiarchive.org/dandiset/{dandiset}/{version}"
    return text + (f", read on {datetime.date.today()}" if given or version == "draft" else "")


def _table(head: list[str], rows: list[list]) -> list[str]:
    return ["| " + " | ".join(head) + " |", "| " + " | ".join(["---"] * len(head)) + " |",
            *("| " + " | ".join(str(c) for c in r) + " |" for r in rows), ""]


def _training_data(cfg: Config, run: dict, cite) -> list[str]:
    specs = {d.name: d for d in cfg.sources.datasets}
    rows, sources = [], []
    for name, d in run["data"].items():
        spec = specs.get(name)
        rows.append([name, d["modality"], ", ".join(s.removeprefix("sub-") for s in d["specimens"]) or "not in the paths",
                     f"{d['assets']:,}", f"{d['blocks']:,}", ", ".join(x.removeprefix("spdx:") for x in d["licenses"])])
        if spec and spec.dandiset:
            sources.append(f"- {name}: {cite(spec.dandiset, spec.version)}")
        elif spec and spec.urls:
            sources.append(f"- {name}: {', '.join(spec.urls)}")
        else:
            raise ValueError(f"the config of the run does not say where dataset {name!r} comes from")
    return [*_table(["Dataset", "Modality", "Specimens", "Images", "Blocks", "License"], rows), "Attribution:", "", *sources, ""]


def card(rd: Path, results: list[dict], cite=citation) -> str:
    """The model card of a finished run. `results` are those of `anyzoom finetune` with its encoder. Raises ValueError if the
    license check of the run fails, if the run has not finished, or if the results are of another encoder."""
    from .finetune import report
    if problems := check([rd])["problems"]:
        raise ValueError("no card for weights with these inputs: " + "; ".join(problems))
    run, cfg = json.loads((rd / "run.json").read_text()), config_from_dict(json.loads((rd / "config.yaml").read_text()))
    if not (rd / "DONE.json").exists():
        raise ValueError(f"{rd} has not finished")
    mine = {file_sha256(f) for n in ("encoder.pt", "teacher.pt") if (f := rd / n).is_file()}
    if other := sorted({r["set"] for r in results} - {r["set"] for r in results if r.get("encoder_sha256") in mine}):
        raise ValueError(f"the results for {other} were not made with the encoder of {rd.name}")
    held = HeldOut.load()
    size = cfg.model.size if cfg.model.name == "vit" and not cfg.model.dim else cfg.model.name
    shapes = ", ".join(f"{g.name} {' x '.join(map(str, g.crop))}" for g in cfg.data.geometries if g.weight > 0)
    lines = [f"# {cfg.run.name}", "",
             f"An encoder for images of brain tissue at any voxel size, from [anyzoom](https://github.com/sensein/anyzoom): "
             f"`{size}` with {run['encoder_params'] / 1e6:.1f} M parameters, pretrained without labels on {run['samples']:,} "
             "crops.", "",
             "## Use", "",
             "Input: a crop of one channel, its voxel size in micrometers along each axis, its pyramid level, and its modality "
             f"({', '.join(m for m in cfg.model.modalities if m != 'unknown')}). Crops in training: {shapes} voxels. "
             "Output: feature maps, for a decoder that is trained on labels. The weights are for research on images of tissue "
             "and of brains. They are not a medical device and must not be used for diagnosis.", "",
             "## Training data", "", *_training_data(cfg, run, cite)]
    if teacher := run.get("teacher"):
        lines += ["## Teacher", "",
                  f"This encoder was trained to have the features of a larger one, `{teacher['run']}` (SHA-256 "
                  f"`{teacher['sha256']}`), which was trained on:", "", *_training_data(cfg, teacher, cite)]
    init = run.get("init")
    lines += stability(cfg)
    lines += ["## Initialization", "", *([init["attribution"], "", f"Source: {init['url']}, SHA-256 `{init['sha256']}`, license "
                                          f"{init['license']}. This attribution has to stay with the weights and with everything "
                                          "derived from them."] if init else ["Random. No published weights were used."]), "",
              "## Specimens that were held out", "",
              f"None of these entered training, tuning, or the choice of a model (`configs/heldout.yaml`, SHA-256 "
              f"`{run['heldout_sha256'][:12]}`"
              + (")." if held.sha256 == run["heldout_sha256"] else "; the list below is a later one)."), "",
              *_table(["Dandiset", "Specimen", "Extent"], sorted({(e.dandiset, e.donor or e.id, e.unit) for e in held.entries
                                                                       if e.id != DEVELOPMENT})),
              *(f"Development donors, not in the training data, on whose labels settings could be compared: {e.donor} "
                f"(DANDI:{e.dandiset}). They are no test of new donors.\n" for e in held.entries if e.id == DEVELOPMENT),
              "## Results", ""]
    for name in sorted({r["set"] for r in results}):
        text = report([r for r in results if r["set"] == name])
        lines += [re.sub(r"(?m)^(#+)", r"\1##", text).rstrip(), ""]
    if not results:
        lines += ["The encoder has not been evaluated yet.", ""]
    few = [n for n, d in run["data"].items() if len(d["specimens"]) == 1]
    lines += ["## Limits", "",
              "- Trained on tissue of the donors in the table only. Few donors do not represent the variation between people, "
              "and ages, diseases, and preparations that are not in the table are untested.",
              *([f"- {', '.join(few)}: one specimen each, so scores on this modality say little about others."] if few else []),
              "- Scores hold for the evaluation sets above, at the voxel sizes stated there.",
              "- The features do not say whether a structure can be seen at a voxel size; a decoder can still give a confident, "
              "wrong outline.", "",
              "## Record", "", *_table(["", ""], [["Code", f"`{run.get('commit', '')[:12]}`"
                                                   + (" with uncommitted changes" if run.get("dirty") else "")],
                                                  ["Configuration", f"`{run['config_hash']}`"],
                                                  ["Shard list, SHA-256", f"`{run['shard_list_sha256'][:12]}`"],
                                                  ["Seed", cfg.train.seed]])]
    return "\n".join(lines).rstrip() + "\n"
