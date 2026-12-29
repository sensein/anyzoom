"""Snapshot bank (issue #8): stratified multi-zoom views streamed from DANDI 000108. See src/anyzoom/checks/snapshot.py.

  plan      python scripts/snapshots/snapshot_bank.py plan --out OUT [--config cfg.json] [--assets assets.json.gz]
  sample    python scripts/snapshots/snapshot_bank.py sample --out OUT --task N [--stride S]   (Slurm array task; restart safe)
  assemble  python scripts/snapshots/snapshot_bank.py assemble --out OUT [--commit-dir snapshot-bank/v1]

One command for the whole bank on ORCD: ``bash scripts/snapshots/snapshot_bank.sh [OUT]`` (plan, Slurm array, assemble).
"""

import argparse
import base64
import json
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))
from anyzoom.checks import snapshot as S  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def cmd_plan(a):
    cfg = S.load_config(a.config)
    assets = S.load_assets(a.assets)
    plan, splits = S.make_plan(assets, cfg)
    os.makedirs(a.out, exist_ok=True)
    plan["provenance"] = S.provenance()
    for name, obj in (("plan.json", plan), ("splits.json", splits)):
        with open(os.path.join(a.out, name), "w") as f:
            json.dump(obj, f, indent=1)
    print(len(plan["tasks"]))  # the launcher sizes the Slurm array from this line
    print(
        f"tasks={len(plan['tasks'])} heldout_subject={plan['heldout_subject']} heldout_slab={plan['heldout_slab']}",
        file=sys.stderr,
    )


def cmd_sample(a):
    with open(os.path.join(a.out, "plan.json")) as f:
        plan = json.load(f)
    tasks = plan["tasks"]
    ids = range(a.task, len(tasks), a.stride) if a.stride else [a.task]
    for i in ids:
        S.sample_task(tasks[i], plan["config"], a.out, base=a.base, force=a.force, plan_hash=plan["config_hash"])


def natural_prevalence(parts):
    """Voxel share of each heuristic tissue mask at the label level, summed over the sampled acquisitions (masks overlap,
    so shares do not add to 1). This is what the data look like; bank proportions are equal by design."""
    tot, n = Counter(), 0
    for p in parts:
        n += p.get("present_voxels", 0)
        for k, v in p.get("mask_voxels", {}).items():
            tot[k] += v
    return {k: round(tot[k] / max(n, 1), 4) for k in S.TISSUES}


def cmd_assemble(a):
    with open(os.path.join(a.out, "plan.json")) as f:
        plan = json.load(f)
    keys = {t["task"]: t["key"] for t in plan["tasks"]}
    allparts = S.load_parts(a.out)  # only parts built for this plan (key + plan hash) count
    parts = [p for p in allparts if keys.get(p["task"]) == p["key"] and p.get("config_hash") == plan["config_hash"]]
    stale = sorted(p["task"] for p in allparts if p not in parts)
    rows = [r for p in parts for r in p["rows"]]
    rows.sort(key=lambda r: r["view_id"])
    done = {p["task"] for p in parts}
    pending = [t["task"] for t in plan["tasks"] if t["task"] not in done]
    errors = [dict(task=p["task"], key=p["key"], error=p["error"]) for p in parts if p.get("error")]
    missing = [dict(task=p["task"], key=p["key"], **m) for p in parts for m in p.get("missing", [])]
    counts = S.stratum_counts(rows, plan)
    full = os.path.join(a.out, "manifest.csv.gz")
    S.write_manifest_csv_gz(rows, full)
    with open(os.path.join(a.out, "counts.json"), "w") as f:
        json.dump(counts, f, indent=0)
    S.contact_sheet(
        rows, counts, os.path.join(a.out, "contact_sheet.html"), f"Snapshot bank {plan['version']} (config {plan['config_hash']})"
    )
    summary = dict(
        version=plan["version"],
        config_hash=plan["config_hash"],
        views=len(rows),
        centres=len({r["view_id"].rsplit("-L", 1)[0] for r in rows}),
        tasks=len(plan["tasks"]),
        tasks_done=len(done),
        tasks_pending=pending,
        errors=errors,
        centres_missing=missing,
        strata_total=len(counts),
        strata_empty=sum(c["views"] == 0 for c in counts),
        strata_empty_list=[f"{c['stain']}/L{c['level']}/{c['tissue']}" for c in counts if c["views"] == 0],
        heldout_subject=plan["heldout_subject"],
        heldout_slab=plan["heldout_slab"],
        by_split={s: sum(r["split"] == s for r in rows) for s in sorted({r["split"] for r in rows})},
        stale_parts=stale,
        views_dropped_no_data=sum(len(p.get("dropped_views", [])) for p in parts),
        views_dropped_by_level=dict(sorted(Counter(d["level"] for p in parts for d in p.get("dropped_views", [])).items())),
        views_with_some_chunks_missing=sum(int(r.get("chunks_missing") or 0) > 0 for r in rows),
        strips_misplaced={p["key"]: p["strips_misplaced"] for p in parts if p.get("strips_misplaced")},
        levels_missing={
            p["key"]: {s: l for s, l in p.get("levels_missing_per_strip", {}).items() if l}
            for p in parts
            if any(p.get("levels_missing_per_strip", {}).values())
        },
        natural_prevalence=natural_prevalence(parts),
        donors=sorted({r["donor"] for r in rows}),
        subjects=sorted({r["subject"] for r in rows}),
        provenance=S.provenance(),
    )
    with open(os.path.join(a.out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    print(json.dumps({k: v for k, v in summary.items() if k not in ("centres_missing", "provenance")}, indent=1))
    if not a.commit_dir:
        return
    c = a.commit_dir
    os.makedirs(c, exist_ok=True)
    S.write_manifest_csv_gz(rows, os.path.join(c, "manifest.csv.gz"))
    with open(os.path.join(c, "counts.csv"), "w") as f:
        f.write("stain,level,tissue,views,train_views\n")
        f.writelines(f"{x['stain']},{x['level']},{x['tissue']},{x['views']},{x['train_views']}\n" for x in counts)
    with open(os.path.join(c, "config.json"), "w") as f:
        json.dump(plan["config"], f, indent=1)
    with open(os.path.join(a.out, "splits.json")) as f:
        splits = json.load(f)
    with open(os.path.join(c, "splits.json"), "w") as f:
        json.dump(splits, f, indent=0)
    public = dict(
        summary,
        provenance={
            k: summary["provenance"][k]
            for k in ("git_commit", "git_dirty", "time_utc", "python", "numpy", "zarr")  # no host names or local paths
        },
    )
    with open(os.path.join(c, "summary.json"), "w") as f:
        json.dump(public, f, indent=1)
    meta = S.public_sample(rows, a.out, os.path.join(c, "public-sample.npz"))
    pick = {m["view_id"] for m in meta}
    sub = [r for r in rows if r["view_id"] in pick]
    S.contact_sheet(
        sub,
        S.stratum_counts(sub, plan),
        os.path.join(c, "contact-sheet-sample.html"),
        f"Snapshot bank {plan['version']}: public sample (one view per main stain x tissue x level)",
        thumb_src=lambda r: (
            "data:image/png;base64," + base64.b64encode(open(os.path.join(a.out, r["thumbnail"]), "rb").read()).decode()
        ),
    )
    names = [
        "manifest.csv.gz",
        "counts.csv",
        "config.json",
        "splits.json",
        "summary.json",
        "public-sample.npz",
        "contact-sheet-sample.html",
    ]
    with open(os.path.join(c, "SHA256SUMS"), "w") as f:
        for n in names:
            f.write(f"{S.sha256_file(os.path.join(c, n))}  {n}\n")
        for p in sorted(parts, key=lambda p: p["task"]):  # shard checksums (shards themselves live on scratch)
            if p.get("shard_sha256"):
                f.write(f"{p['shard_sha256']}  shards/shard-{p['task']:04d}.npz\n")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("plan")
    p.add_argument("--out", required=True)
    p.add_argument("--config")
    p.add_argument("--assets", default=os.path.join(ROOT, "snapshot-bank", "v1", "assets.json.gz"))
    p = sp.add_parser("sample")
    p.add_argument("--out", required=True)
    p.add_argument("--task", type=int, required=True)
    p.add_argument("--stride", type=int, default=0, help="also run task+stride, task+2*stride, ... (fewer array jobs)")
    p.add_argument("--base", default="https://dandiarchive.s3.amazonaws.com/zarr/")
    p.add_argument("--force", action="store_true")
    p = sp.add_parser("assemble")
    p.add_argument("--out", required=True)
    p.add_argument("--commit-dir")
    a = ap.parse_args(argv)
    dict(plan=cmd_plan, sample=cmd_sample, assemble=cmd_assemble)[a.cmd](a)


if __name__ == "__main__":
    main()
