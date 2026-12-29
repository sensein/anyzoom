"""Use-case benchmark (issue #155): load each case's held-out views and, optionally, evaluate a dense model on them.

For every case (``anyzoom.checks.cases``) and held-out split (held-out donor, held-out slab) the views are built from the
snapshot-bank shards with the case recipe applied (``data.case``). With a
model (a training run, ``anyzoom.checks.unet``), each view is predicted twice, as the case presents it and as the whole 3-D
view, and three comparisons are made per dense output (tissue, nuclei foreground):

- ``vs_rule``: the case prediction against the rule-made targets on the kept voxels with data. Consistency with a
  heuristic, **not accuracy**;
- ``vs_full``: the case prediction against the same model's whole-view prediction (thresholded at 0.5) on the kept
  voxels. How much the geometry alone changes the answer (consistency);
- ``infill_vs_full`` / ``infill_vs_rule``: the same on the missing voxels (masked layout only): what the model says
  where the case has no data.

No case has known truth on 000108 yet, so every number here is ``consistency_not_accuracy``. Intervals resample
acquisitions (each held-out split has a single donor), with views of one acquisition kept together
(``protocol.binary_from_counts``).

``python -m anyzoom.checks.cases_bench --out DIR [--run RUN_DIR] [--cases ...] [--max-views N]``"""

from __future__ import annotations

import argparse
import json
import os
import time
from collections import defaultdict

import numpy as np

from . import bank as D
from . import cases as CS
from . import protocol as P
from . import voxels as DE

OUTPUTS = (("tissue", "tissue", None), ("nuclei", "nuc_fg", "w_nuc"))


def case_config(case, base=None, overrides=(), layout="masked"):
    """The settings of the views (``bank.settings``; ``base``: the configuration of a run) with ``data.case`` set (targets on
    every
    voxel: the benchmark masks explicitly)."""
    return D.settings(base, [f"data.case={case}", f"data.case_layout={layout}", "data.case_targets=all", *overrides])


def load_case(case, cfg_base=None, overrides=(), layout="masked", splits=CS.BENCH_SPLITS):
    """{split: BankViews} of one case's held-out rows."""
    cfg = case_config(case, cfg_base, overrides, layout)
    return {s: D.build(cfg, s) for s in splits}, cfg


def load_net(run_dir, device="cpu"):
    from . import snapshot as S
    from .unet import load_run  # needs torch

    net, cfg, _, st = load_run(run_dir, len(S.TISSUES), device)
    return (
        net,
        cfg,
        dict(run_dir=os.path.basename(os.path.normpath(run_dir)), step=st.get("step"), config_hash=st.get("config_hash")),
    )


def _acq(r):
    return "|".join(str(r.get(k)) for k in ("subject", "stain", "sample", "acquisition"))


def evaluate_split(ds, net=None, device=None, max_views=0, full_cache=None):
    """Per-variant reports for one split's BankViews (``ds``, built with ``data.case``)."""
    idx = DE.pick(ds, max_views)
    acc = defaultdict(lambda: defaultdict(lambda: dict(counts=[], hists=[], groups=[])))
    load = defaultdict(lambda: dict(views=0, observed_fraction=[], planes=set(), spacing_z_um=set()))
    full_cache = {} if full_cache is None else full_cache
    for j in idx:
        r = ds.rows[j]
        c = r["case"]
        var = c["variant"]
        v = ds.view(j)
        arrays, weights = ds.view_targets(j, v) if net is not None else (None, {})
        vc, ac, spc, obs = ds.apply_case(j, v, arrays)
        lr = load[var]
        lr["views"] += 1
        lr["observed_fraction"].append(float(obs.mean()))
        lr["planes"].add(int(vc.shape[0]))
        lr["spacing_z_um"].add(round(float(spc[0]), 4))
        if net is None:
            continue
        key = r["view_id"]
        if key not in full_cache:
            full_cache[key] = DE.predict(net, ds.normalize(v, r), D.spacing_of(r), device)
        pf = full_cache[key]
        pc = DE.predict(net, ds.normalize(vc, r), spc, device)
        planes = np.asarray(CS._planes(c["kept_planes"])) if vc.shape[0] != v.shape[0] else np.arange(v.shape[0])
        present = ac["present"] > 0
        kept, miss = present & obs, present & ~obs
        g = _acq(r)
        for name, key_t, wkey in OUTPUTS:
            if key_t not in pc or key_t not in ac or (wkey and weights.get(wkey, 0) <= 0):
                continue
            p, t, f = pc[key_t], ac[key_t] > 0, pf[key_t][planes] > 0.5
            for comp, mask, target in (
                ("vs_rule", kept, t),
                ("vs_full", kept, f),
                ("infill_vs_rule", miss, t),
                ("infill_vs_full", miss, f),
            ):
                if not mask.any():
                    continue
                a = acc[(var, name)][comp]
                a["counts"].append(DE._counts(p[mask] > 0.5, target[mask]))
                a["hists"].append(DE._hist(p[mask], target[mask]))
                a["groups"].append(g)
    out = {}
    for var, lr in sorted(load.items()):
        out[var] = dict(
            views=lr["views"],
            observed_fraction_mean=float(np.mean(lr["observed_fraction"])),
            planes=sorted(lr["planes"]),
            spacing_z_um=sorted(lr["spacing_z_um"]),
        )
    for (var, name), comps in sorted(acc.items()):
        sec = out[var].setdefault(name, {})
        for comp, a in comps.items():
            src = "program" if comp.endswith("rule") else "model"
            sec[comp] = P.binary_from_counts(a["counts"], a["hists"], a["groups"], unit="acquisition", source=src, n_boot=500)
    return out


def run(out_dir, cases=CS.CASES, run_dir=None, max_views=0, overrides=(), layout="masked"):
    os.makedirs(out_dir, exist_ok=True)
    net = info = device = None
    base = None
    if run_dir:
        import torch

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        net, base, info = load_net(run_dir, device)
    rep = dict(
        issue=155,
        kind="consistency_not_accuracy",
        model=info,
        layout=layout,
        max_views=max_views,
        note=__doc__.split("\n\n")[1],
        cases={},
    )
    full_cache = {}
    for case in cases:
        t0 = time.time()
        lay = layout if layout == "masked" or case != "vol3d_gaps" else "masked"
        dsets, cfg = load_case(case, base, overrides, lay)
        rep["cases"][case] = dict(description=CS.CASE_INFO[case], layout=lay, splits={})
        for s, ds in dsets.items():
            rep["cases"][case]["splits"][s] = dict(
                rows=len(ds.rows),
                donors=sorted({r["donor"] for r in ds.rows}),
                variants=evaluate_split(ds, net, device, max_views, full_cache),
            )
        rep["cases"][case]["seconds"] = round(time.time() - t0, 1)
        print(f"{case}: " + ", ".join(f"{s} {d['rows']} rows" for s, d in rep["cases"][case]["splits"].items()), flush=True)
    with open(os.path.join(out_dir, "cases_bench.json"), "w") as f:
        json.dump(rep, f, indent=1, default=lambda o: sorted(o) if isinstance(o, set) else str(o))
    return rep


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m anyzoom.checks.cases_bench", description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--run", help="directory of a training run (omit to only load the benchmark)")
    ap.add_argument("--cases", nargs="*", default=list(CS.CASES))
    ap.add_argument("--max-views", type=int, default=0, help="per split, stratified over stain x level (0: all)")
    ap.add_argument("--layout", default="masked", choices=CS.LAYOUTS)
    ap.add_argument("overrides", nargs="*", help="config overrides key=value (e.g. data.sha256sums=...)")
    a = ap.parse_args(argv)
    run(a.out, a.cases, a.run, a.max_views, a.overrides, a.layout)


if __name__ == "__main__":
    main()
