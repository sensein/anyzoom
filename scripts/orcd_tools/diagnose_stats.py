"""Compare checkpoints of one run on the same 256 validation crops (every 7th of the validation set).

Per checkpoint, in bf16 autocast and in float32: the largest and 99th-percentile attention logit, attention entropy
(over log of the token count), norms of queries, keys, the residual stream and the attention and MLP outputs, the
modulation values (scale, shift, gate) of the shared adaLN layer, weight norms, the gradient norm per block and per part,
and the second moments of the optimizer. Written for issue 26, where a run's modulation grew without bound.

usage:  python scripts/orcd_tools/diagnose_stats.py RUN_DIR OUT.json CKPT [CKPT ...]
needs:  one GPU, the run's pinned list and pool (ANYZOOM_ROOT), anyzoom importable (PYTHONPATH=<checkout>/src to use a
        checkout other than the installed one). Takes about a minute per checkpoint on an H100. Run it in a Slurm job."""
import json, sys, math, re, collections, itertools
from pathlib import Path
import numpy as np, torch
import torch.nn.functional as F
from anyzoom.config import config_from_dict, resolve_path
from anyzoom.model.build import build_model
from anyzoom.storage import Layout
from anyzoom.train import checkpoint
from anyzoom.train.loop import inputs
from anyzoom.train.validate import FixedCrops

rd, out, ckpts = Path(sys.argv[1]), sys.argv[2], [Path(c) for c in sys.argv[3:]]
dev = "cuda"
cfg = config_from_dict(json.loads((rd / "config.yaml").read_text()))
val = json.loads(resolve_path(cfg.data.shard_list).read_text())["validation"]
step_ = max(1, len(val) // 256)
crops = val[::step_][:256]
fixed = FixedCrops(Layout.from_config(cfg).pool, crops, cfg.data, cfg.model.modalities, cfg.model.markers, cfg.sources.allowed_licenses)
print("crops", len(fixed.crops), "batches", len(fixed.batches), flush=True)
batches = [(j, inputs(b, dev)) for j, b in fixed.batches]

REAL_SDPA = F.scaled_dot_product_attention
STAT = {"on": False, "i": 0, "d": collections.defaultdict(lambda: collections.defaultdict(list))}

def sdpa(q, k, v, *a, **kw):
    if STAT["on"] and not q.requires_grad or STAT["on"] and STAT["grad"] is False:
        pass
    if STAT["on"]:
        i = STAT["i"]; STAT["i"] += 1
        d = STAT["d"][i]
        with torch.no_grad():
            qf, kf = q.detach().float(), k.detach().float()
            hd = q.shape[-1]; scale = hd ** -0.5
            d["qn"].append(qf.norm(dim=-1).flatten()[::7].cpu()); d["kn"].append(kf.norm(dim=-1).flatten()[::7].cpu())
            B = q.shape[0]; n = q.shape[2]; chunk = max(1, int(1.5e8 // max(1, q.shape[1] * n * n)))
            for s in range(0, B, chunk):
                lg = torch.einsum("bhqd,bhkd->bhqk", qf[s:s + chunk], kf[s:s + chunk]) * scale
                d["max"].append(lg.max().item())
                flat = lg.flatten(); d["samp"].append(flat[torch.randint(0, flat.numel(), (200000,), device=flat.device)].cpu())
                p = torch.softmax(lg, -1); ent = -(p * torch.log(p.clamp_min(1e-30))).sum(-1)
                d["ent"].append(ent.flatten()[::5].cpu()); d["logn"].append(math.log(n))
                del lg, p
    return REAL_SDPA(q, k, v, *a, **kw)
F.scaled_dot_product_attention = sdpa

def build():
    m = build_model(cfg.model, [g.patch for g in cfg.data.geometries], cfg.distill)
    return m.to(dev)

def hooks(model):
    enc = model.encoder; R = collections.defaultdict(lambda: collections.defaultdict(list)); hs = []
    def rec(name, i):
        def f(m, a, o):
            if STAT["on"]:
                o = o[0] if isinstance(o, tuple) else o
                R[i][name].append(o.detach().float().norm(dim=-1).flatten()[::5].cpu())
        return f
    def pre(i):
        def f(m, args, kwargs):
            if not STAT["on"]: return
            x = args[0]; mod = args[2] if len(args) > 2 else kwargs.get("mod")
            R[i]["resid_in"].append(x.detach().float().norm(dim=-1).flatten()[::5].cpu())
            if mod is not None and hasattr(m, "ada_bias"):
                for nm, c in zip(("s1", "c1", "g1", "s2", "c2", "g2"), (mod + m.ada_bias).detach().float().chunk(6, -1)):
                    R[i]["mod_" + nm + "_absmax"].append(c.abs().max().reshape(1).cpu()); R[i]["mod_" + nm + "_absmean"].append(c.abs().mean().reshape(1).cpu())
        return f
    for i, b in enumerate(enc.blocks):
        hs.append(b.register_forward_pre_hook(pre(i), with_kwargs=True))
        hs += [b.register_forward_hook(rec("resid", i)), b.attn.register_forward_hook(rec("attn_out", i)), b.mlp.register_forward_hook(rec("mlp_out", i))]
    return R, hs

def group_name(n):
    m = re.match(r"(.*?blocks\.\d+)\.(attn\.qkv|attn\.proj|mlp|ada_bias|norm\d)", n)
    if m: return m.group(1) + "." + m.group(2)
    return ".".join(n.split(".")[:2])

def blocknum(n):
    m = re.search(r"encoder\.blocks\.(\d+)\.", n); return int(m.group(1)) if m else None

def pass_stats(model, amp, grad):
    core = getattr(model, "mae", model)
    for k in list(STAT["d"]): del STAT["d"][k]
    R, hs = hooks(core if hasattr(core, "encoder") else model)
    model.zero_grad(set_to_none=True); model.eval(); STAT["on"] = True; STAT["grad"] = grad
    losses = []
    for j, groups in batches:
        STAT["i"] = 0
        torch.manual_seed(1_000_003 * (j + 1) + 1)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            if grad:
                loss, info = core(groups, mask_ratio=0.75)
            else:
                with torch.no_grad():
                    loss, info = core(groups, mask_ratio=0.75)
        losses.append(float(loss))
        if grad: (loss / len(batches)).backward()
    STAT["on"] = False
    for h in hs: h.remove()
    res = {"loss": float(np.mean(losses)), "blocks": {}}
    for i, d in sorted(STAT["d"].items()):
        s = torch.cat([x.float() for x in d["samp"]]); s = s[torch.randperm(len(s))[:4000000]]; e = torch.cat([x.float() for x in d["ent"]]); qn = torch.cat(d["qn"]); kn = torch.cat(d["kn"])
        res["blocks"][i] = {"logit_max": max(d["max"]), "logit_p99": float(s.quantile(0.99)), "logit_p999": float(s.quantile(0.999)),
                            "entropy_mean": float(e.mean()), "entropy_over_logn": float(e.mean() / np.mean(d["logn"])),
                            "q_norm_mean": float(qn.mean()), "q_norm_max": float(qn.max()), "k_norm_mean": float(kn.mean()), "k_norm_max": float(kn.max())}
    for i, d in R.items():
        for k, v in d.items():
            v = torch.cat(v); res["blocks"].setdefault(i, {}).update({f"{k}_mean": float(v.mean()), f"{k}_max": float(v.max())})
    if grad:
        g = collections.defaultdict(float)
        for n, p in model.named_parameters():
            if p.grad is not None: g[group_name(n)] += float(p.grad.float().pow(2).sum())
        res["grad_norm_groups"] = {k: math.sqrt(v) for k, v in g.items()}
        res["grad_norm_total"] = math.sqrt(sum(g.values()))
        bn = collections.defaultdict(float)
        for n, p in model.named_parameters():
            b = blocknum(n)
            if b is not None and p.grad is not None: bn[b] += float(p.grad.float().pow(2).sum())
        res["grad_norm_block"] = {b: math.sqrt(v) for b, v in sorted(bn.items())}
    model.zero_grad(set_to_none=True)
    return res

results = []
for path in ckpts:
    state = torch.load(path, map_location="cpu", weights_only=False)
    model = build(); model.load_state_dict(state["model"]); step = state["step"]
    r = {"step": step, "samples": step * cfg.train.global_batch}
    # weight norms
    wn = collections.defaultdict(float)
    for n, p in model.named_parameters(): wn[group_name(n)] += float(p.detach().float().pow(2).sum())
    r["weight_norm_groups"] = {k: math.sqrt(v) for k, v in wn.items()}
    qk = {}
    for i, b in enumerate(model.encoder.blocks):
        W = b.attn.qkv.weight.detach().float(); d = W.shape[0] // 3
        qk[i] = {"q": float(W[:d].norm()), "k": float(W[d:2 * d].norm()), "v": float(W[2 * d:].norm())}
    r["qkv_weight_norm"] = qk
    # optimizer second moments, in the order of the optimizer's groups
    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    dec = lambda n, p: p.ndim >= 2 and "encoder.cond.modality" not in n and "marker.weight" not in n
    order = [n for n, p in named if dec(n, p)] + [n for n, p in named if not dec(n, p)]
    st = state["opt"]["state"]; v2 = collections.defaultdict(list); m1 = collections.defaultdict(float)
    for idx, n in enumerate(order):
        if idx in st:
            s = st[idx]; g = group_name(n)
            v2[g].append(s["exp_avg_sq"].float().flatten()); 
    r["second_moment_sqrt_rms"] = {g: float(torch.cat(v).mean().sqrt()) for g, v in v2.items()}
    r["second_moment_sqrt_max"] = {g: float(torch.cat(v).max().sqrt()) for g, v in v2.items()}
    r["opt_step"] = float(next(iter(st.values()))["step"]) if st else None
    for amp in (True, False):
        key = "bf16" if amp else "fp32"
        r[key] = {"no_grad": pass_stats(model, amp, False), "grad": pass_stats(model, amp, True)}
        print(step, key, r[key]["no_grad"]["loss"], r[key]["grad"]["grad_norm_total"], flush=True)
    results.append(r)
    del model, state; torch.cuda.empty_cache()
Path(out).write_text(json.dumps(results, indent=1, default=float))
