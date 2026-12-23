"""Output of the shared modulation layer (`ada`) of the encoder for every voxel size, level and modality that occurs in the
validation crops, for given checkpoints: the largest absolute scale (c1, c2), shift (s1) and gate (g1, g2) of block 0 and the
number of crops per combination. Shows whether large values come from rare conditioning values or from all of them.

usage:  python scripts/orcd_tools/diagnose_modulation.py RUN_DIR OUT.json CKPT [CKPT ...]
needs:  one GPU and the run's pool, as diagnose_stats.py."""
import json, sys, collections
from pathlib import Path
import numpy as np, torch
import torch.nn.functional as F
from anyzoom.config import config_from_dict, resolve_path
from anyzoom.model.build import build_model
from anyzoom.storage import Layout
from anyzoom.train.loop import inputs
from anyzoom.train.validate import FixedCrops

rd, out, ckpts = Path(sys.argv[1]), sys.argv[2], [Path(c) for c in sys.argv[3:]]
dev = "cuda"
cfg = config_from_dict(json.loads((rd / "config.yaml").read_text()))
val = json.loads(resolve_path(cfg.data.shard_list).read_text())["validation"]
fixed = FixedCrops(Layout.from_config(cfg).pool, val, cfg.data, cfg.model.modalities, cfg.model.markers, cfg.sources.allowed_licenses)
print("crops", len(fixed.crops), flush=True)
rows = []  # (dataset, geometry, level, modality, spacing)
conds = []
for j, b in fixed.batches:
    for g in inputs(b, dev):
        sp = g["spacing_um"].float().cpu(); lv = g["level"].cpu(); md = g["modality"].cpu()
        conds.append((sp, lv, md))
meta = {i: c["meta"] for i, c in enumerate(fixed.crops)}
results = []
for path in ckpts:
    state = torch.load(path, map_location="cpu", weights_only=False)
    m = build_model(cfg.model, [g.patch for g in cfg.data.geometries], cfg.distill).to(dev)
    m.load_state_dict(state["model"]); enc = m.encoder
    per = collections.defaultdict(lambda: {"n": 0, "c1": 0.0, "c2": 0.0, "s1": 0.0, "g1": 0.0, "g2": 0.0, "c1m": 0.0})
    with torch.no_grad():
        for sp, lv, md in conds:
            mod = enc.ada(F.silu(enc.cond(sp.to(dev), lv.to(dev), md.to(dev)))) + enc.blocks[0].ada_bias
            s1, c1, g1, s2, c2, g2 = mod.float().chunk(6, -1)
            for k in range(len(sp)):
                key = (tuple(round(float(x), 2) for x in sp[k]), int(lv[k]), int(md[k]))
                p = per[key]; p["n"] += 1
                p["c1"] = max(p["c1"], float(c1[k].abs().max())); p["c2"] = max(p["c2"], float(c2[k].abs().max()))
                p["s1"] = max(p["s1"], float(s1[k].abs().max())); p["g1"] = max(p["g1"], float(g1[k].abs().max())); p["g2"] = max(p["g2"], float(g2[k].abs().max()))
                p["c1m"] += float(c1[k].abs().mean())
    rows = [{"spacing_um": list(k[0]), "level": k[1], "modality": k[2], "n": v["n"], "c1_absmax": v["c1"], "c2_absmax": v["c2"],
             "s1_absmax": v["s1"], "g1_absmax": v["g1"], "g2_absmax": v["g2"], "c1_absmean": v["c1m"] / v["n"]} for k, v in per.items()]
    results.append({"step": state["step"], "combos": sorted(rows, key=lambda r: -r["c2_absmax"])})
    print(state["step"], len(rows), flush=True)
Path(out).write_text(json.dumps(results, indent=1))
