"""Table of runs: validation loss (mean over the three datasets with equal weight, and over mask ratios 0.5
and 0.75) at the last row, per dataset, and the curve. usage: run_table.py RUNS_DIR [--png out.png]
Runs are the folders RUNS_DIR/sw-* (sweep runs: name them with run.name=sw-...); each needs validation.jsonl."""
import glob, json, os, sys
runs = sys.argv[1]; png = sys.argv[sys.argv.index("--png") + 1] if "--png" in sys.argv else None
rows = []
for d in sorted(glob.glob(os.path.join(runs, "sw-*"))):
    f = os.path.join(d, "validation.jsonl")
    if not os.path.exists(f): continue
    v = [json.loads(l) for l in open(f) if l.strip()]
    cfg = open(os.path.join(d, "config.yaml")).read() if os.path.exists(os.path.join(d, "config.yaml")) else ""
    def score(r):
        per = {k: sum(x.values()) / len(x) for k, x in r["loss_by_dataset"].items()}
        return sum(per.values()) / len(per), per, r["samples"]
    s, per, n = score(v[-1])
    rows.append((os.path.basename(d).rsplit("-", 1)[0], n, s, per, [score(r)[0] for r in v], [r["samples"] for r in v],
                 os.path.exists(os.path.join(d, "DONE.json"))))
print("| run | samples | validation (equal weight over datasets, mean of ratios) | per dataset | done |")
print("| --- | --- | --- | --- | --- |")
for name, n, s, per, _, _, done in rows:
    print(f"| {name} | {n:,} | {s:.4f} | " + ", ".join(f"{k} {x:.4f}" for k, x in per.items()) + f" | {'yes' if done else 'no'} |")
if png:
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for name, n, s, per, curve, xs, done in rows: ax.plot(xs, curve, marker="o", ms=3, label=name)
    ax.set_xlabel("samples"); ax.set_ylabel("validation loss"); ax.legend(fontsize=7); fig.tight_layout(); fig.savefig(png, dpi=130)
