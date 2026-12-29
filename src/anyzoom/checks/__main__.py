"""Command line: ``python -m anyzoom.checks {run,render,gate} ...``.

  # consistency on the committed public sample (no data download, seconds)
  python -m anyzoom.checks run --model builtin:otsu-tissue --public-sample --out OUT

  # a training run (``anyzoom.checks.unet``) on the held-out splits of the snapshot bank (ORCD), with a reference model
  python -m anyzoom.checks run --model torch-run:$ANYZOOM_WORK/runs/smoke-xxxx --bank-dir $ANYZOOM_WORK/snapshot-bank/v1 \\
      --reference onnx:other.onnx --out OUT

  # accuracy, once people have labeled views (truth files, see anyzoom.checks.truth)
  python -m anyzoom.checks run --model onnx:model.onnx --bank-dir ... --truth gold/ --truth-set regions --out OUT

  # re-render HTML / Markdown from a report; map a report to the gate file of allineate
  python -m anyzoom.checks render OUT/report.json
  python -m anyzoom.checks gate OUT/report.json --content CONTENT.json --model-id my_model
"""

from __future__ import annotations

import argparse
import json
import os
import sys

from . import accuracy as A
from . import consistency as K
from . import instances as IN
from . import models as M
from . import report as R
from . import views as V

FAMILIES = ("scale", "contrast", "empty", "reference", "strata", "accuracy")


def _levels(s):
    if not s:
        return None
    out = []
    for part in s.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b) + 1)) if b else [int(a)]
    return out


def _csv(s):
    return [x for x in (s or "").split(",") if x]


def _map(s):
    return dict(kv.split("=", 1) for kv in _csv(s))


def _truths(paths):
    """The truth files at each path: the file itself, or every .npz of a folder."""
    out = []
    for p in paths or []:
        out += sorted(os.path.join(p, f) for f in os.listdir(p) if f.endswith(".npz")) if os.path.isdir(p) else [p]
    return out


def load_views(a):
    if a.synthetic:
        vs = []
        for s in range(a.synthetic):
            vs += V.synthetic_stack(
                levels=tuple(_levels(a.levels) or (0, 1, 2)),
                seed=s,
                subject=f"syn{s}",
                center_um=(1000.0, 5000.0 + 3000 * s, 5000.0),
                edge_offset_um=-100.0,
            )
        return vs, "synthetic scene (anyzoom.checks.views.synthetic_stack)", {}
    if a.bank_dir:
        manifest = a.manifest or os.path.join(V.BANK, "manifest.csv.gz")
        splits = a.splits_file or os.path.join(V.BANK, "splits.json")
        vs = V.load_bank(
            a.bank_dir,
            manifest,
            splits,
            splits=tuple(_csv(a.split)) or ("heldout_subject", "heldout_slab"),
            stains=_csv(a.stains),
            levels=_levels(a.levels) or (),
            tissues=_csv(a.tissues),
            max_stacks=a.max_stacks,
            verify=not a.no_verify,
        )
        source = f"snapshot bank v1 shards ({a.split or 'heldout_subject,heldout_slab'})"
        return vs, source, dict(manifest=manifest, splits=splits)
    path = a.public_sample if isinstance(a.public_sample, str) else V.PUBLIC_SAMPLE
    vs = V.load_public_sample(path)
    lv, st, ti = _levels(a.levels), _csv(a.stains), _csv(a.tissues)
    vs = [v for v in vs if (not lv or v.level in lv) and (not st or v.meta["stain"] in st) and (not ti or v.meta["tissue"] in ti)]
    return vs, "public-sample.npz (bank v1, train split, middle planes as uint8)", dict(public_sample=path)


def cmd_run(a):
    fams = _csv(a.families) or list(FAMILIES)
    bad = [f for f in fams if f not in FAMILIES]
    if bad:
        sys.exit(f"unknown families {bad}: choose from {FAMILIES}")
    if a.gate_content and not a.gate_model_id:  # before any evaluation, which can take hours on the bank
        sys.exit("--gate-content needs --gate-model-id")
    model = M.resolve(a.model, classes=_csv(a.classes) or None, device=a.device)
    if a.name:
        model.name = a.name
    views, source, files = load_views(a)
    if not views:
        sys.exit("no views selected")
    print(f"{model.name}: {len(views)} views from {source}", flush=True)
    gates = R.load_gates(a.registry)
    run = K.Runner(model)
    kw = dict(unit=a.ci_unit, n_boot=a.n_boot, seed=a.seed)
    lv = _levels(a.levels)
    fam = {}
    if "scale" in fams:
        fam["scale"] = K.scale_consistency(
            run,
            V.zoom_stacks(views),
            levels=lv,
            ratio_range=tuple(gates["levels"]["density_ratio"]),
            min_common_vox=a.min_common_vox,
            **kw,
        )
        print("scale:", fam["scale"]["status"], flush=True)
    if "contrast" in fams:
        fam["contrast"] = K.contrast_consistency(
            run,
            views,
            min_iou=gates["intensity"]["min_iou"],
            ratio_range=tuple(gates["intensity"]["density_ratio"]),
            max_views=a.max_views,
            **kw,
        )
        print("contrast:", fam["contrast"]["status"], flush=True)
    if "empty" in fams:
        fam["empty"] = K.empty_behavior(run, views, max_fg=gates["empty"]["max_foreground_fraction"], max_views=a.max_views, **kw)
        print("empty:", fam["empty"]["status"], flush=True)
    if "reference" in fams:
        refs = [K.Runner(M.resolve(s, device=a.device)) for s in a.reference or []]
        fam["reference"] = K.reference_agreement(run, refs, views, class_map=_map(a.class_map), max_views=a.max_views, **kw)
        print("reference:", fam["reference"]["status"], flush=True)
    if "strata" in fams:
        fam["strata"] = K.strata_agreement(run, views, **kw)
        print("strata:", fam["strata"]["status"], flush=True)
    if "accuracy" in fams:
        by = {v.id: v for v in views}
        try:  # a file it cannot use
            items = A.truth_items(_truths(a.truth), by, a.truth_set, split=a.truth_split) if a.truth else []
            tune = A.truth_items(_truths(a.tune_truth), by, a.truth_set, split="tune") if a.tune_truth else None
        except (KeyError, OSError, ValueError) as e:
            sys.exit(f"accuracy: truth labels: {e}")
        try:
            shape = A.ShapeOptions(
                iou_thresholds=tuple(float(t) for t in _csv(a.iou_thresholds)),
                centroid_max_um=a.centroid_max_um,
                boundary_tol_um=a.boundary_tol_um,
                split_merge_fraction=a.split_merge_fraction,
                connectivity=a.instance_connectivity,
            )
            fam["accuracy"] = A.accuracy(
                model,
                items,
                tune_items=tune,
                class_map=_map(a.truth_class_map),
                objective=a.objective,
                unit=a.accuracy_ci_unit,
                n_boot=a.n_boot,
                min_positives=a.min_positives,
                seed=a.seed,
                shape=shape,
            )
        except ValueError as e:  # e.g. the tuning set overlaps the evaluated items
            sys.exit(f"accuracy: {e}")
        print("accuracy:", fam["accuracy"]["status"], flush=True)
    fam["overview"] = K.overview(run, views, **kw)
    settings = {k: v for k, v in vars(a).items() if k != "func"}
    rep = R.build(model, R.data_summary(views, source, files), fam, settings=settings)
    try:
        rep["gates"] = R.gate_content(rep, gates)
    except ValueError as e:
        rep["gates"], gate_error = None, str(e)
        print(f"gate mapping skipped: {e}", flush=True)
    paths = R.write(rep, a.out)
    if a.gate_content:
        if not rep["gates"]:  # asked for, not written: fail instead of exiting 0
            sys.exit(f"--gate-content: {gate_error}; {a.gate_content} not changed")
        R.merge_gate_content(a.gate_content, a.gate_model_id, rep["gates"])
        print(f"wrote {a.gate_content}[{a.gate_model_id}]")
    for k, p in paths.items():
        print(f"{k}: {p}")
    return 0


def cmd_render(a):
    with open(a.report) as f:
        rep = json.load(f)
    out = a.out or os.path.dirname(os.path.abspath(a.report))
    for k, p in R.write(rep, out).items():
        print(f"{k}: {p}")
    return 0


def cmd_gate(a):
    with open(a.report) as f:
        rep = json.load(f)
    entry = R.gate_content(rep, R.load_gates(a.registry))
    R.merge_gate_content(a.content, a.model_id, entry)
    print(json.dumps({k: v["pass"] for k, v in entry["gates"].items()}), "->", "pass" if entry["pass"] else "fail")
    return 0


def parser():
    ap = argparse.ArgumentParser(
        prog="python -m anyzoom.checks", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="evaluate a model and write report.json, report.html, card-section.md")
    r.add_argument("--model", required=True, help="builtin:NAME | torch-run:DIR_OR_CKPT | onnx:PATH | python:mod:factory")
    r.add_argument("--classes", help="comma-separated class names (ONNX / torch runs without a tissue task)")
    r.add_argument("--name", help="model name in the report")
    r.add_argument("--device", default="cpu")
    src = r.add_mutually_exclusive_group()
    src.add_argument("--public-sample", nargs="?", const=True, help="use snapshot-bank/v1/public-sample.npz (default)")
    src.add_argument("--bank-dir", help="snapshot-bank directory holding shards/ (e.g. $ANYZOOM_WORK/snapshot-bank/v1)")
    src.add_argument("--synthetic", type=int, default=0, help="N synthetic zoom stacks (self-check)")
    r.add_argument("--manifest")
    r.add_argument("--splits-file")
    r.add_argument("--split", default="", help="bank splits to use (default heldout_subject,heldout_slab)")
    r.add_argument("--no-verify", action="store_true", help="skip the SHA256SUMS check of shards")
    r.add_argument("--stains", default="")
    r.add_argument("--levels", default="", help="e.g. 0-2 or 0,1,4")
    r.add_argument("--tissues", default="")
    r.add_argument("--max-stacks", type=int, default=0, help="first N zoom stacks per split (bank)")
    r.add_argument("--max-views", type=int, default=0, help="subsample views for contrast / empty / reference")
    r.add_argument("--min-common-vox", type=int, default=8)
    r.add_argument("--families", default=",".join(FAMILIES))
    r.add_argument("--reference", action="append", help="reference model spec (repeatable)")
    r.add_argument("--class-map", default="", help="model=reference class pairs for reference agreement")
    r.add_argument("--truth", action="append", help="folder of truth files, or one file (checks/truth.py)")
    r.add_argument("--truth-split", default="gold")
    r.add_argument("--tune-truth", action="append", help="truth files from training subjects, used only for cutoffs")
    r.add_argument("--truth-set", default="regions", help="label set that the files must hold")
    r.add_argument("--truth-class-map", default="", help="truth=model class pairs")
    r.add_argument("--objective", default="mcc", choices=A.OBJECTIVES)
    r.add_argument("--ci-unit", default="acquisition", choices=("acquisition", "donor", "subject", "view"))
    r.add_argument(
        "--accuracy-ci-unit",
        default="donor",
        choices=A.CI_UNITS,
        help="what accuracy CIs resample (falls back to acquisition with fewer than 2; never views)",
    )
    r.add_argument(
        "--min-positives",
        type=int,
        default=30,
        help="positives (instances or views) per foreground class needed to summarize a split or stratum",
    )
    r.add_argument(
        "--iou-thresholds",
        default=",".join(f"{t:.2f}" for t in IN.IOU_THRESHOLDS),
        help="IoU thresholds for instance detection; the first is the headline threshold (default 0.50-0.90)",
    )
    r.add_argument(
        "--centroid-max-um",
        type=float,
        default=5.0,
        help="largest centroid distance (um) for matching point-like instances (cells)",
    )
    r.add_argument("--boundary-tol-um", type=float, default=50.0, help="tolerance (um) of the boundary F-score")
    r.add_argument(
        "--split-merge-fraction",
        type=float,
        default=0.5,
        help="an instance counts toward a split or merge when more than this share of it lies in another (0.5-1)",
    )
    r.add_argument(
        "--instance-connectivity",
        default="full",
        choices=("full", "face"),
        help="connected components for predicted instances, and for truth instances and positives without ids",
    )
    r.add_argument("--n-boot", type=int, default=1000)
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--registry", help="JSON file with thresholds under `gates` (default: checks/gates.json)")
    r.add_argument("--gate-content", help="also write the gate mapping into this content.json")
    r.add_argument("--gate-model-id")
    r.add_argument("--out", required=True)
    r.set_defaults(func=cmd_run)
    g = sub.add_parser("render", help="re-render report.html and card-section.md from report.json")
    g.add_argument("report")
    g.add_argument("--out")
    g.set_defaults(func=cmd_render)
    t = sub.add_parser("gate", help="map a report to the gate file of allineate")
    t.add_argument("report")
    t.add_argument("--content", required=True)
    t.add_argument("--model-id", required=True)
    t.add_argument("--registry")
    t.set_defaults(func=cmd_gate)
    return ap


def main(argv=None):
    a = parser().parse_args(argv)
    return a.func(a)


if __name__ == "__main__":
    sys.exit(main())
