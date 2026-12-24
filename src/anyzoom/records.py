"""Records of experiments, results, decisions and tips in `records/`, and the check that CI runs over them.

One YAML file per record, linked by id (the name of the file). `scripts/site/build.py` makes the website from them.
`anyzoom record` writes the runs of an experiment from run directories. It takes over the fields named here and no others, so
that host names, job ids and paths stay out.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import re
from pathlib import Path

import yaml

from .compare import RATIOS

STATUS = {
    "experiments": ("planned", "running", "done", "stopped"),
    "decisions": ("valid", "replaced"),
    "results": ("valid", "replaced"),
    "tips": ("measured", "experience"),
}
NEEDS = {
    "experiments": {"title", "status", "date", "question", "rule", "links"},
    "results": {"title", "status", "date", "experiment", "kind", "short", "limits", "links"},
    "decisions": {"title", "status", "date", "by", "timing", "what", "why", "links"},
    "tips": {"title", "status", "group", "do", "why", "applies", "links"},
}
MAY = {
    "experiments": {"summary", "configs", "code", "data", "hardware", "encoder", "runs", "notes", "started_from"},
    "results": {
        "table",
        "tables",
        "floor",
        "ceiling",
        "prevalence",
        "figure",
        "figure_text",
        "shows",
        "follows",
        "front",
        "notes",
        "replaced_by",
    },
    "decisions": {"alternatives", "based_on", "about", "replaced_by", "notes"},
    "tips": {"records", "notes"},
}
KINDS = {
    "labels": "score on labels drawn by people",
    "reconstruction": "loss on hidden patches, not a score on labels",
    "check by a person": "a person judged random places",
    "speed": "speed",
    "diagnosis": "a look inside the model",
}
TIMING = {
    "before": "before results of the experiments it is about",
    "after": "after the results it is based on were seen",
    "no result": "does not rest on a result",
}
GROUPS = ("Data", "Loading and speed", "Training", "Evaluation", "Cluster jobs")

# What must not be in a public record. Words with a prefix of a partition are caught by its form, not by a list of names.
FORBIDDEN = {
    "absolute path": r"(?<![\w.:/}])/(?:orcd|home|Users|scratch|data|mnt|nfs|pool|tmp|net|dev|om2?|nese)\b",
    "home directory": r"(?<!\w)~/",
    "host name": r"\b(?:node|eofe|login)-?\d+\b",
    "partition": r"\b(?:mit|pi|ou|sched)_[a-z]\w*",
    "job id": r"(?i)\b(?:job|slurm)\w*[ :=#]*\d{6,}|(?<![\w./#-])3[34]\d{6}(?![\w.])",
    "email address": r"[\w.+-]+@[\w-]+\.[a-z]{2,}",
    "token": r"\b(?:gh[pousr]_|github_pat_|hf_|sk-)\w{8,}",
}
REPO = "https://github.com/sensein/anyzoom"
SETTINGS = (
    "model.name",
    "model.size",
    "model.depth",
    "model.conditioning",
    "model.cond_norm",
    "model.mod_limit",
    "model.qk_norm",
    "model.mask_ratio",
    "model.init",
    "data.sampling",
    "data.shares",
    "data.normalization",
    "data.voxel_heights",
    "data.crop_offset",
    "data.loader_code",
    "train.lr",
    "train.warmup_samples",
    "train.global_batch",
    "train.weight_decay",
    "train.clip_grad",
    "train.amp",
    "train.compile",
)


class _Dumper(yaml.SafeDumper):
    pass


_Dumper.add_representer(str, lambda d, s: d.represent_scalar("tag:yaml.org,2002:str", s, style="|" if "\n" in s else None))


def dump(record: dict) -> str:
    return yaml.dump(record, Dumper=_Dumper, sort_keys=False, allow_unicode=True, width=120)


def forbidden(text: str) -> list[str]:
    """What in `text` must not be public, as `kind: match`."""
    return [f"{kind}: {m.group(0).strip()}" for kind, pattern in FORBIDDEN.items() for m in re.finditer(pattern, text)]


def load(root: Path) -> dict[str, dict[str, dict]]:
    """All records by kind and id, and the credits."""
    out = {
        kind: {p.stem: yaml.safe_load(p.read_text()) for p in sorted((root / "records" / kind).glob("*.yaml"))} for kind in STATUS
    }
    credits = root / "records" / "credits.yaml"
    out["credits"] = yaml.safe_load(credits.read_text()) if credits.exists() else {}
    return out


def strings(x) -> list[str]:
    if isinstance(x, dict):
        return [s for k, v in x.items() for s in (str(k), *strings(v))]
    return [s for v in x for s in strings(v)] if isinstance(x, list) else [str(x)]


def check(root: Path) -> list[str]:
    """Everything that is wrong with the records below `root`, one line each."""
    records, bad = load(root), []
    for p in sorted((root / "records").rglob("*")):
        if p.is_file():
            bad += [f"{p.relative_to(root)}: {f}" for f in forbidden(p.read_text())]
            if p.suffix != ".yaml" or (p.parent.name not in STATUS and p.name != "credits.yaml"):
                bad.append(f"{p.relative_to(root)}: not a record")

    def ids(where: str, names, *kinds: str) -> None:
        bad.extend(
            f"{where}: no {' or '.join(k[:-1] for k in kinds)} `{n}`"
            for n in names or []
            if not any(n in records[k] for k in kinds)
        )

    for kind, status in STATUS.items():
        for name, r in records[kind].items():
            at = f"{kind}/{name}"
            if not isinstance(r, dict):
                bad.append(f"{at}: is empty")
                continue
            if not re.fullmatch(r"[a-z0-9][a-z0-9.-]*", name):
                bad.append(f"{at}: use small letters, digits and hyphens in the name")
            bad += [f"{at}: `{k}` is missing" for k in sorted(NEEDS[kind]) if not r.get(k)]
            bad += [f"{at}: unknown field `{k}`" for k in sorted(set(r) - NEEDS[kind] - MAY[kind])]
            if r.get("status") not in status:
                bad.append(f"{at}: status `{r.get('status')}` is none of {', '.join(status)}")
            if "date" in NEEDS[kind] and not re.fullmatch(r"\d{4}-\d\d-\d\d( \d\d:\d\d)?", str(r.get("date"))):
                bad.append(f"{at}: `date` is no date")
            if any("TODO" in s for s in strings(r)):
                bad.append(f"{at}: a TODO is left")
            for link in r.get("links") or []:
                if not isinstance(link, dict) or set(link) != {"text", "url"} or not str(link["url"]).startswith("https://"):
                    bad.append(f"{at}: a link needs `text` and `url` (https)")
            for u in re.findall(rf"{REPO}/(?:blob|tree)/([^/\s]+)/", " ".join(strings(r))):
                if not re.fullmatch("[0-9a-f]{40}", u):
                    bad.append(f"{at}: link to a file at `{u}`; use the full commit, because a branch changes")
            if (r.get("status") == "replaced") != bool(r.get("replaced_by")):
                bad.append(f"{at}: `status: replaced` and `replaced_by` go together")
            ids(at, [r["replaced_by"]] if r.get("replaced_by") else [], kind)
    for name, r in records["experiments"].items():
        for run in r.get("runs") or []:
            for key, n in (("commit", 40), ("config_hash", 64)):
                if not re.fullmatch(f"[0-9a-f]{{{n}}}", str(run.get(key))):
                    bad.append(f"experiments/{name}: run {run.get('name')}: `{key}` is not a full hash")
            if not re.fullmatch("[0-9a-f]{64}", str((run.get("data") or {}).get("sha256"))):
                bad.append(f"experiments/{name}: run {run.get('name')}: the data list has no SHA-256")
        if not isinstance(r.get("rule"), dict) or not {"text", "fixed", "url"} <= set(r["rule"]):
            bad.append(f"experiments/{name}: `rule` needs `text`, `fixed` (when, and before what) and `url`")
    for name, r in records["results"].items():
        at = f"results/{name}"
        ids(at, [r.get("experiment")], "experiments")
        if r.get("kind") not in KINDS:
            bad.append(f"{at}: kind `{r.get('kind')}` is none of {', '.join(KINDS)}")
        if r.get("kind") == "labels":
            bad += [
                f"{at}: a score on labels needs `{k}` (or say that it is not known)"
                for k in ("floor", "ceiling", "prevalence")
                if not r.get(k)
            ]
        if r.get("figure") and not ((root / r["figure"]).is_file() and r.get("figure_text")):
            bad.append(f"{at}: the figure is not in the repository, or `figure_text` does not say what it shows")
        for t in [*([r["table"]] if r.get("table") else []), *(r.get("tables") or [])]:
            if any(len(row) != len(t["columns"]) for row in t["rows"]):
                bad.append(f"{at}: a row of the table has another length than its columns")
    for name, r in records["decisions"].items():
        at = f"decisions/{name}"
        ids(at, r.get("based_on"), "results", "decisions")
        ids(at, r.get("about"), "experiments")
        if r.get("timing") not in TIMING:
            bad.append(f"{at}: timing `{r.get('timing')}` is none of {', '.join(TIMING)}")
        if r.get("timing") == "after" and not any(b in records["results"] for b in r.get("based_on") or []):
            bad.append(f"{at}: made after a result, so `based_on` names the result")
    for name, r in records["tips"].items():
        ids(f"tips/{name}", r.get("records"), "experiments", "results", "decisions")
        if r.get("group") not in GROUPS:
            bad.append(f"tips/{name}: group `{r.get('group')}` is none of {', '.join(GROUPS)}")
    return bad


def _utc(t: float) -> str:
    return dt.datetime.fromtimestamp(t, dt.UTC).strftime("%Y-%m-%d %H:%M")


def _jsonl(path: Path) -> list[dict]:
    out = []
    for line in path.read_text().splitlines() if path.exists() else []:
        try:
            out.append(json.loads(line))
        except ValueError:  # cut off when a job was killed
            continue
    return out


def read_run(rd: Path) -> dict:
    """What a public record says of a run. Every field is named here; nothing is copied because it happens to be in a file."""
    run, cfg = json.loads((rd / "run.json").read_text()), json.loads((rd / "config.yaml").read_text())
    starts, rows = _jsonl(rd / "starts.jsonl"), _jsonl(rd / "validation.jsonl")
    done = json.loads((rd / "DONE.json").read_text()) if (rd / "DONE.json").exists() else None
    settings = {}
    for name in SETTINGS:
        section, key = name.split(".")
        value = cfg.get(section, {}).get(key)
        if value not in (None, "", 0, [], {}):
            settings[name] = value
    data = json.loads((rd / "data.json").read_text()) if (rd / "data.json").exists() else run.get("data") or {}
    out = {
        "name": rd.name,
        "state": "finished" if done else "not finished",
        "started": _utc(starts[0]["time"]) if starts else None,
        "finished": _utc(done["time"]) if done else None,
        "starts": len(starts) or None,
        "commit": run["commit"],
        "uncommitted_changes": bool(run.get("dirty")),
        "config_hash": run["config_hash"],
        "seed": cfg["train"]["seed"],
        "samples_planned": cfg["train"]["samples"],
        "samples_at_last_validation": rows[-1]["samples"] if rows else None,
        "settings": settings,
        "data": {
            "list": Path(cfg["data"].get("shard_list") or "").stem or None,
            "sha256": run.get("shard_list_sha256"),
            "heldout_sha256": run.get("heldout_sha256"),
            "validation_sha256": run.get("validation_sha256"),
            "even_light_sha256": run.get("even_light_sha256"),
            "voxel_heights_sha256": run.get("voxel_heights_sha256"),
            "datasets": {
                d: {k: v[k] for k in ("modality", "blocks", "specimens", "licenses") if k in v} for d, v in data.items()
            },
        },
        "hardware": {"gpu": run.get("device"), "gpus": run.get("world_size"), "cpu": run.get("cpu"), "torch": run.get("torch")},
        "encoder": {"parameters": run.get("encoder_params")},
    }
    if (rd / "encoder.pt").exists() and done:
        out["encoder"]["sha256"] = hashlib.sha256((rd / "encoder.pt").read_bytes()).hexdigest()

    def known(x: dict) -> dict:
        return {k: known(v) if isinstance(v, dict) else v for k, v in x.items() if v is not None}

    out = known(out)
    if found := [f for s in strings(out) for f in forbidden(s)]:
        raise ValueError(f"{rd.name}: must not be in a public record: {'; '.join(found)}")
    return out


def write_runs(dirs: list[Path], name: str, root: Path) -> Path:
    """Add the runs to `records/experiments/<name>.yaml`. A new file gets TODOs, which `check` refuses. A run that is there and
    had finished is not changed."""
    path = root / "records" / "experiments" / f"{name}.yaml"
    record = (
        yaml.safe_load(path.read_text())
        if path.exists()
        else {
            "title": "TODO",
            "status": "running",
            "date": dt.datetime.now(dt.UTC).date(),
            "question": "TODO",
            "rule": {"text": "TODO", "fixed": "TODO: when, and before which result", "url": "TODO"},
            "links": [{"text": "TODO", "url": "TODO"}],
        }
    )
    runs = {r["name"]: r for r in record.pop("runs", None) or []}
    for rd in dirs:
        new = read_run(rd)
        old = runs.get(new["name"])
        if old and old != new and old["state"] == "finished":
            raise ValueError(f"{new['name']} is recorded as finished and differs now; add a dated note in place of changing it")
        runs[new["name"]] = new
    record["runs"] = list(runs.values())
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(dump(record))
    return path


def reconstruction(rd: Path) -> dict:
    """The last validation of a run as a row for a result: the loss of each dataset (mean of the mask ratios), and their mean."""
    row = _jsonl(rd / "validation.jsonl")[-1]
    if "loss_by_dataset_and_octave" in row:
        raise ValueError(f"{rd.name}: runs on this list are judged by score R; use `anyzoom compare`")
    parts = {d: sum(v[r] for r in RATIOS) / len(RATIOS) for d, v in row["loss_by_dataset"].items()}
    return {
        "run": rd.name,
        "samples": row["samples"],
        "mean": round(sum(parts.values()) / len(parts), 4),
        **{d: round(v, 4) for d, v in parts.items()},
    }
