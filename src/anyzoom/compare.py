"""Score R of finished runs, and the rule by which a setting replaces the reference
(docs/pilot-analysis.md).

The numbers come from `validation.jsonl` and `metrics.jsonl`. This file changes only together with that document.
"""

from __future__ import annotations

import json
import math
import statistics
from pathlib import Path

from .config import Config

RATIOS = ("0.5", "0.75")
LEAST = 40  # crops of the list in a cell (dataset and octave of voxel size) that counts
GAIN = 0.01  # least relative gain, and largest relative loss of a part
SPREAD = 0.015  # standard deviation of the reference, as a part of its R, above which no setting is judged
DICE = 0.01  # largest loss of mean Dice on the development donors
REFERENCE_SEEDS, SEEDS = (0, 1, 2), (0, 1)  # fixed in advance: no seed is added after a result is seen
NOISE_CROPS = 3_000_000  # length of the runs that give the noise
FINEST = ("dandi-000108|0", "dandi-000108|1")  # light-sheet levels that must not get worse
FEW = ("dandi-000243|7",)  # cells whose training blocks are repeated thousands of times: shown by themselves and over time
SAME = ("data.geometries", "data.normalization", "data.voxel_heights", "data.crop_offset", "model.norm_pix_loss", "train.samples",
        "train.global_batch")
# The noise is measured once, with the present sampling at 3 M crops and one learning rate. Runs that choose a size have another
# length, and can have another sampling and the rate that was chosen for them. The text names what differs.
NOISE_MAY_DIFFER = {"train.samples", "train.lr", "data.sampling", "data.shares", "data.max_views"}


LOSS = {"model.mask_ratio"}  # changes the loss itself, so R alone does not judge it
# Lists whose runs all get the same input ("One input for all runs"): what `same` has to hold. None: any
# value but none. Which light and which voxel sizes is in configs/runs/base.yaml, and equal in all runs that are compared.
INPUT = {"pilot-v2": {"even light": None, "data.voxel_heights": None, "data.crop_offset": True, "loader code": "compiled"}}


def _mean(by_ratio: dict) -> float:
    return statistics.fmean(by_ratio[r] for r in RATIOS)


def _cells(row: dict) -> dict:
    """The loss of every cell with enough crops in the list, of which some had anything to predict."""
    return {c: _mean(v) for c, v in row["loss_by_dataset_and_octave"].items()
            if row["crops_by_dataset_and_octave"][c] >= LEAST and row["scored_by_dataset_and_octave"][c]}


def score(row: dict) -> dict:
    """R of a row of `validation.jsonl`, the part of each dataset, and the cells that count and do not count."""
    if "loss_by_dataset_and_octave" not in row:
        raise ValueError("the row has no loss by dataset and octave; it was written by older code")
    cells = _cells(row)
    if not cells:
        raise ValueError(f"no dataset has {LEAST} crops in an octave of voxel size, so there is no score R for this list")
    parts = {d: statistics.fmean(x for c, x in cells.items() if c.rpartition("|")[0] == d)
             for d in sorted({c.rpartition("|")[0] for c in cells})}
    return {"R": statistics.fmean(parts.values()), "parts": parts, "cells": cells,
            "too_small": {c: n for c, n in row["crops_by_dataset_and_octave"].items() if n < LEAST},
            "finest": {c: _mean(v) for c, v in row["loss_by_dataset_and_level"].items()
                       if c in FINEST and row["scored_by_dataset_and_level"][c]}}


def region(row: dict) -> dict | None:
    """The loss in the region held out within a donor against the validation crops, over the octaves that both have."""
    if not row or not row.get("heldout_region"):
        return None
    a, b = _cells(row["heldout_region"]), _cells(row)
    both = sorted(a.keys() & b.keys())
    if not both:
        return None
    x, y = statistics.fmean(a[c] for c in both), statistics.fmean(b[c] for c in both)
    return {"region": x, "validation": y, "difference": x - y, "octaves": len(both)}


def _even(row: dict) -> dict | None:
    """The row with only the light-sheet crops that got even light, in both sets. Slabs without a correction stay as stored, and
    the held-out region has more of them than the validation."""
    a, b = row.get("even_light_only"), (row.get("heldout_region") or {}).get("even_light_only")
    return {**a, "heldout_region": b} if a and b else None


def _rows(path: Path) -> list[dict]:
    """All rows of a log in the order of the file. A step that was repeated after a restart comes again. A row that was cut off
    when the job was killed has no line end, so the next row follows on the same line and is taken from there."""
    out = []
    for line in path.read_text().splitlines() if path.exists() else []:
        at = 0
        while at >= 0:
            try:
                out.append(json.loads(line[at:]))
                break
            except ValueError:
                at = line.find('{"step":', at + 1)
    return out


def _last(rows: list[dict]) -> list[dict]:
    """One row for each step, in the order of the steps. Of a repeated step the last row holds."""
    out = {r["step"]: r for r in rows}
    return [out[s] for s in sorted(out)]


def _settings(cfg: dict) -> dict:
    """The values of a config that change a result, by their full names, without the seed."""
    out = {}

    def walk(x: dict, name: str) -> None:
        for k, v in x.items():
            if isinstance(v, dict) and v:
                walk(v, f"{name}{k}.")
            else:
                out[name + k] = v
    walk({s: {k: v for k, v in x.items() if k not in (Config._UNHASHED.get(s) or ())} if isinstance(x, dict) else x
          for s, x in cfg.items() if Config._UNHASHED.get(s, ()) is not None}, "")
    out.pop("train.seed", None)
    if not any(k.startswith("data.distort.") for k in out):
        out["data.distort"] = {}  # empty is off; code from before the distortions did not write the key and had none
    return out


def read_run(rd: Path) -> dict:
    cfg, record = (json.loads((rd / n).read_text()) for n in ("config.yaml", "run.json"))
    log = rd / "starts.jsonl"
    starts = [json.loads(x) for x in log.read_text().splitlines()] if log.exists() else [record]
    everything, metrics = _rows(rd / "validation.jsonl"), _rows(rd / "metrics.jsonl")
    rows = _last(everything)
    if not rows:
        raise ValueError(f"{rd.name}: no validation yet")
    train, settings, last = cfg["train"], _settings(cfg), score(rows[-1])
    done = rd / "DONE.json"
    ended = json.loads(done.read_text()) if done.exists() else {}
    skipped = ended.get("skipped", metrics[-1].get("skipped") if metrics else None)  # not in runs from before the guard
    return {"name": rd.name, "seed": train["seed"], "lr": train["lr"], "skipped": skipped,
            "finished": (rd / "DONE.json").exists() and rows[-1]["samples"] >= train["samples"],
            "same": {"shard list": record["shard_list_sha256"], "even light": record.get("even_light_sha256", ""),
                     "voxel height table": record.get("voxel_heights_sha256", ""),
                     "loader code": record.get("loader_code", "torch"), **{k: settings.get(k) for k in SAME},
                     "crops of the cells": [rows[-1][f"{k}_by_dataset_and_octave"] for k in ("crops", "scored")],
                     "crops of the levels": [rows[-1][f"{k}_by_dataset_and_level"] for k in ("crops", "scored")]},
            "list": Path(cfg["data"].get("shard_list") or "").stem, "val_every": train.get("val_every"),
            "settings": settings, "crops": rows[-1]["scored_by_dataset_and_octave"],
            "hardware": sorted({f"{r.get('device', 'unknown')}; {r.get('cpu', 'CPU unknown')}" for r in starts}),
            "code": sorted({f"{r.get('commit') or 'unknown'}{' with changes' if r.get('dirty') else ''}" for r in starts}),
            "samples": rows[-1]["samples"], **last, "region": region(rows[-1]),
            "region_even": region(_even(rows[-1])),
            "over_time": {c: [(r["samples"], score(r)["cells"][c]) for r in rows] for c in FEW if c in last["cells"]},
            "stop": stop_reasons(everything, metrics, train["warmup_samples"]),
            "overfitting": overfitting(rows, _last(metrics), train["warmup_samples"])}


def stop_reasons(validation: list[dict], metrics: list[dict], warmup: int) -> list[str]:
    """The stop rules of a single run that apply, in all rows of the logs, also in those that a restart repeated."""
    out = []
    if any(r.get("grad_alarm") for r in metrics):
        out.append("gradient alarm")
    if any(not math.isfinite(r["loss"]) for r in metrics) or any(not math.isfinite(score(r)["R"]) for r in validation):
        out.append("loss not finite")
    late: list[tuple[int, float]] = []  # what the run had seen until a row was written
    for r in validation:
        late = [x for x in late if x[0] < r["samples"]]
        if r["samples"] > warmup:
            late.append((r["samples"], score(r)["R"]))
        a = [x for _, x in late[-4:]]
        if len(a) == 4 and a[0] < a[1] < a[2] < a[3]:
            out.append("R rose at three validations in a row")
            break
    return out


def overfitting(validation: list[dict], metrics: list[dict], warmup: int) -> list[str] | None:
    """The datasets whose validation loss ends more than 1 % above its lowest value after the warm-up, while the training loss
    fell from there to the end. The training loss at a validation is the mean since the one before. None if it was not logged."""
    late = [r for r in validation if r["samples"] > warmup]
    if len(late) < 2 or not any("loss_by_dataset" in r for r in metrics):
        return None
    starts = [max([v["samples"] for v in validation if v["samples"] < r["samples"]], default=0) for r in late]
    out = []
    for d in sorted(late[-1]["loss_by_dataset"]):
        held = [_mean(r["loss_by_dataset"][d]) for r in late]
        low = min(range(len(held)), key=held.__getitem__)
        train = []
        for i in (low, -1):
            seen = [r["loss_by_dataset"][d] for r in metrics
                    if starts[i] < r["samples"] <= late[i]["samples"] and d in r.get("loss_by_dataset", {})]
            train.append(sum(x * n for x, n in seen) / max(sum(n for _, n in seen), 1) if seen else None)
        if None in train:
            return None
        if held[-1] > held[low] * (1 + GAIN) and train[1] < train[0]:
            out.append(d)
    return out


def deviation(noise: list[dict]) -> float:
    return statistics.stdev(r["R"] for r in noise)


def _change(new: list[dict], old: list[dict], of) -> float:
    a, b = statistics.fmean(map(of, new)), statistics.fmean(map(of, old))
    return a / b - 1


def _differ(a: dict, b: dict) -> list[str]:
    return sorted(k for k in a.keys() | b.keys() if a.get(k) != b.get(k))


def _check(reference: list[dict], setting: list[dict], noise: list[dict]) -> None:
    """Refuse groups that cannot be judged, with the reason."""
    for name, runs, allowed in (("reference", reference, (SEEDS, REFERENCE_SEEDS)), ("setting", setting, (SEEDS,)),
                                ("noise", noise, (REFERENCE_SEEDS,))):
        seeds = tuple(sorted(r["seed"] for r in runs))
        if seeds not in allowed:
            raise ValueError(f"the {name} has the seeds {seeds}, but {' or '.join(map(str, allowed))} were fixed in advance"
                             + (". Give the three reference runs of 3 M crops with --noise" if name == "noise" else ""))
        for r in runs:
            if differ := _differ(r["settings"], runs[0]["settings"]):
                raise ValueError(f"{r['name']} and {runs[0]['name']} are both in the {name} but differ in {', '.join(differ)}")
    first = reference[0]
    for r in (*reference, *setting, *noise):
        if not r["finished"]:
            raise ValueError(f"{r['name']} has not finished: no DONE.json, or its last validation is before the end")
        if not math.isfinite(r["R"]):
            raise ValueError(f"{r['name']}: R is not a number ({', '.join(r['stop'])})")
        if wrong := [k for k, v in INPUT.get(r["list"], {}).items() if not r["same"][k] or v not in (None, r["same"][k])]:
            raise ValueError(f"{r['name']} has not the input that every run of {r['list']} gets: {', '.join(wrong)}")
        if missing := [c for c in FINEST if c not in r["finest"]]:
            raise ValueError(f"{r['name']} has no loss for {', '.join(missing)}, which must not get worse")
        length = {"train.samples"} if any(r is n for n in noise) else set()
        if differ := [k for k in _differ(r["same"], first["same"]) if k not in length]:
            raise ValueError(f"{r['name']} and {first['name']} cannot be compared: {', '.join(differ)} differ")
    if differ := set(_differ(noise[0]["settings"], first["settings"])) - NOISE_MAY_DIFFER:
        raise ValueError(f"the noise and the reference differ in {', '.join(sorted(differ))}")
    if noise[0]["settings"].get("data.sampling", "blocks") != "blocks":
        raise ValueError("the noise comes from runs of the present sampling, data.sampling: blocks; give them with --noise")
    if noise[0]["same"]["train.samples"] != NOISE_CROPS:
        raise ValueError(f"the noise comes from runs of {NOISE_CROPS:,} crops; give them with --noise")


def rule(reference: list[dict], setting: list[dict], noise: list[dict], dice: float | None = None) -> dict:
    """Whether a setting replaces the reference. Runs are paired by their seeds. `noise`: the three runs of the present sampling
    at 3 M crops. `dice`: change of the mean Dice of the frozen probe on the development donors, or None if it cannot be used."""
    _check(reference, setting, noise)
    a, b = ({r["seed"]: r for r in x} for x in (reference, setting))
    old, new = [a[s] for s in SEEDS], [b[s] for s in SEEDS]
    s, usual = deviation(noise), statistics.fmean(r["R"] for r in noise)
    error = s * math.sqrt(2 / len(SEEDS))
    each = [n["R"] - o["R"] for n, o in zip(new, old)]
    difference = statistics.fmean(each)
    R = [statistics.fmean(r["R"] for r in x) for x in (old, new)]
    relative = R[1] / R[0] - 1
    parts = {d: _change(new, old, lambda r, d=d: r["parts"][d]) for d in old[0]["parts"]}
    parts |= {f"level {c}": _change(new, old, lambda r, c=c: r["finest"][c]) for c in FINEST}
    cells = {c: (*(statistics.fmean(r["cells"][c] for r in x) for x in (old, new)), old[0]["crops"][c]) for c in old[0]["cells"]}
    points = {"1 gain": relative <= -GAIN and -difference > 2 * error, "2 every seed": all(x < 0 for x in each),
              "3 nothing worse": all(x <= GAIN for x in parts.values()), "4 labels": None if dice is None else dice >= -DICE}
    used = list({r["name"]: r for r in (*reference, *setting, *noise)}.values())
    changed = _differ(old[0]["settings"], new[0]["settings"])
    if dice is None and (loss := LOSS & set(changed)):
        raise ValueError(f"{', '.join(loss)} changes the loss itself, so the labels have to decide too: give --dice")
    size = any(k.startswith("model.") for k in changed)
    stops = [f"{r['name']}: {x}" for r in used for x in r["stop"]]
    if s > SPREAD * usual:
        stops.append(f"the standard deviation of the reference is above {100 * SPREAD:g} % of its R")
    fits = {r["name"]: r["overfitting"] for r in used}
    if size:  # the plan drops a size for this; for other settings it is reported
        now = [fits[r["name"]] for r in new]
        points["5 no overfitting"] = False if any(now) else None if None in now else True
    if stops:
        verdict = "no verdict, a stop rule applies"
    elif not all(points[k] for k in ("1 gain", "2 every seed", "3 nothing worse")) or points.get("5 no overfitting") is False:
        verdict = "the reference stays"
    elif points.get("5 no overfitting", True) is None:
        verdict = "no verdict, overfitting could not be checked"
    else:
        verdict = "inconclusive" if points["4 labels"] is False else "the setting replaces it"
    return {"seeds": list(SEEDS), "R": R, "difference": difference, "relative": relative, "standard_error": error,
            "deviation": s, "spread": s / usual, "detectable": max(GAIN, 2 * error / R[0]), "by_seed": each, "parts": parts,
            "cells": cells, "points": points, "verdict": verdict, "stops": stops, "overfitting": fits, "dice": dice,
            "val_every": sorted({str(r["val_every"]) for r in used}),
            "runs": {k: [r["name"] for r in x] for k, x in (("reference", reference), ("setting", setting), ("noise", noise))},
            "changed": {k: (old[0]["settings"].get(k), new[0]["settings"].get(k)) for k in changed},
            "noise_changed": _differ(noise[0]["settings"], old[0]["settings"]),
            "hardware": sorted({h for r in used for h in r["hardware"]}), "code": sorted({h for r in used for h in r["code"]})}


def _name(cell: str) -> str:
    return cell.replace("|", " from 2^") + " um"


def table(runs: list[dict]) -> str:
    sets = sorted({d for r in runs for d in r["parts"]})
    head = ["Run", "Seed", "Rate", "Crops", "R", *sets,
            "Validation, same octaves", "Held-out region", "Region minus validation",
            "The same, crops with even light only", "Skipped steps", "Stop"]
    rows = ["| " + " | ".join(head) + " |", "|" + " --- |" * len(head)]
    for r in runs:
        rows.append("| " + " | ".join([
            r["name"] + ("" if r["finished"] else " (running)"), str(r["seed"]), f"{r['lr']:g}", f"{r['samples']:,}",
            f"{r['R']:.4f}",
            *(f"{r['parts'][d]:.4f}" if d in r["parts"] else "" for d in sets),
            *((f"{r['region']['validation']:.4f}", f"{r['region']['region']:.4f}", f"{r['region']['difference']:+.4f}")
              if r["region"] else ("", "", "")),
            f"{r['region_even']['difference']:+.4f} ({r['region_even']['octaves']} octaves)" if r["region_even"] else "",
            "not recorded" if r["skipped"] is None else str(r["skipped"]),
            ", ".join(r["stop"]) or "no"]) + " |")
    rows += ["", "The held-out region is light-sheet only, so these columns compare light sheet with light sheet."] if any(
        r["region"] for r in runs) else []
    for c in FEW:
        if shown := [r for r in runs if c in r["over_time"]]:
            rows += ["", f"{_name(c)}: few blocks, repeated often. A loss that rises again "
                     "can mean that they are learned by heart.", ""]
            rows += [f"- {r['name']}: " + ", ".join(f"{x:.4f} at {n:,}" for n, x in r["over_time"][c])
                     + f"; now {r['over_time'][c][-1][1] - min(x for _, x in r['over_time'][c]):+.4f} against its lowest"
                     for r in shown]
    if small := {c: n for r in runs for c, n in r["too_small"].items()}:
        rows += ["", f"Not in R, with fewer than {LEAST} crops: " + ", ".join(
            f"{_name(c)} ({n})" for c, n in sorted(small.items()))]
    return "\n".join(rows)


def text(name: str, r: dict) -> str:
    def percent(x: float) -> str:
        return f"{100 * x:+.2f} %"
    lines = [f"**{name}: {r['verdict']}.** Seeds {', '.join(map(str, r['seeds']))}."]
    lines += [f"- STOP: {x}" for x in r["stops"]]
    lines += [f"- Runs of the {k}: {', '.join(x)}" for k, x in r["runs"].items()]
    changed = ", ".join(f"{k} from {a} to {b}" for k, (a, b) in r["changed"].items())
    lines.append(f"- The setting changes: {changed or 'nothing'}")
    if r["noise_changed"]:
        lines.append(f"- The runs of the noise differ from the reference in {', '.join(r['noise_changed'])}")
    lines += [f"- R {r['R'][0]:.4f} to {r['R'][1]:.4f} ({percent(r['relative'])}), difference {r['difference']:+.4f}, "
              f"standard error {r['standard_error']:.4f} (standard deviation of the reference {r['deviation']:.4f}, "
              f"{100 * r['spread']:.2f} % of its R)",
              f"- Smallest gain that could be detected: {100 * r['detectable']:.2f} %"]
    if r["detectable"] > GAIN:
        lines[-1] += '. A gain of 1 % cannot be detected, so "no difference found" does not mean "no difference"'
    lines += ["- By seed: " + ", ".join(f"{x:+.4f}" for x in r["by_seed"]),
              "- Parts: " + ", ".join(f"{k} {percent(v)}" for k, v in r["parts"].items())]
    said = {True: "holds", False: "fails", None: "not used"}
    lines.append("- Points: " + ", ".join(f"{k}: {'not checked' if v is None and k[0] == '5' else said[v]}"
                                          for k, v in r["points"].items()))
    if r["dice"] is not None:
        lines.append(f"- Change of the mean Dice on the development donors: {r['dice']:+.4f} (not below {-DICE})")
    lines.append("- Overfitting (training loss falls, validation loss rises): " + "; ".join(
        f"{k}: {'not checked' if v is None else ', '.join(v) or 'no'}" for k, v in r["overfitting"].items()))
    if len(r["hardware"]) > 1:
        lines.append("- WARNING, different hardware: " + " | ".join(r["hardware"]))
    if len(r["val_every"]) > 1:
        lines.append("- WARNING, different train.val_every, so R was seen at different intervals: " + " | ".join(r["val_every"]))
    if len(r["code"]) > 1:
        lines.append("- WARNING, different versions of the code: " + " | ".join(r["code"]))
    lines += ["", "| Cell | Scored crops | Reference | Setting | Change |", "| --- | --- | --- | --- | --- |"]
    lines += [f"| {_name(c)} | {n} | {a:.4f} | {b:.4f} | {percent(b / a - 1)} |" for c, (a, b, n) in r["cells"].items()]
    return "\n".join(lines)
