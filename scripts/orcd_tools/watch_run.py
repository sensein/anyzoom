"""Watch a training run and report when to stop it.

Rules (each gives a reason; the first that fires ends the watch):
  * `grad_alarm` set in one of the last 20 metrics rows (the trainer sets it when grad_norm stays above 10 times its median);
  * validation rose: after 1 M samples, the score is more than 2 % above the best so far;
  * worse than a reference run: from 3 M samples on, more than 1 % above the reference at the same sample count (half-million
    steps; give --reference to use it);
  * the target number of samples is reached;
  * no job of the run is left in the queue (checked six times in a row).
The validation score is the mean over the mask ratios and then over the datasets with equal weight, as in run_table.py.

usage:  python scripts/orcd_tools/watch_run.py RUN_GLOB TARGET_M_SAMPLES [--reference RUN_DIR] [--jobname PATTERN] [--hours 1.9]
        RUN_GLOB is relative to $ANYZOOM_ROOT/runs, e.g. 'pilot1-vits-mae-stable-*'; --jobname is a grep -E pattern for squeue.
        It polls the run's files every three minutes, not GitHub. Stop with Ctrl-C."""
import argparse, glob, json, os, subprocess, sys, time


def score(v: dict) -> float:
    d = v["loss_by_dataset"]
    return sum(sum(x.values()) / len(x) for x in d.values()) / len(d)


def rows(path: str) -> list[dict]:
    out = []
    for line in open(path) if os.path.exists(path) else []:
        try:
            out.append(json.loads(line))
        except ValueError:  # a line being written
            pass
    return out


def stop_reason(val: list[dict], metrics: list[dict], reference: dict[int, float] | None, target: float) -> str | None:
    """Why to stop, or None. `reference` maps samples in half millions to the reference score."""
    if any(m.get("grad_alarm") for m in metrics[-20:]):
        return "GRAD ALARM"
    why = None
    if val:
        n, s = val[-1]["samples"], score(val[-1])
        k = round(n / 5e5)
        if reference and n >= 3e6 and k in reference and s > reference[k] * 1.01:
            why = f"WORSE than the reference by more than 1 % at {n / 1e6:.1f} M"
        best = min(score(v) for v in val)
        if n > 1e6 and s > best * 1.02:
            why = f"validation rose at {n / 1e6:.1f} M: {s:.4f} against {best:.4f}"
        if n >= target:
            why = why or f"reached {n / 1e6:.1f} M"
    return why


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("run_glob")
    ap.add_argument("target_m", type=float)
    ap.add_argument("--reference", help="run directory of a reference run")
    ap.add_argument("--jobname", default="anyzoom")
    ap.add_argument("--hours", type=float, default=1.9)
    a = ap.parse_args()
    runs = os.path.join(os.environ["ANYZOOM_ROOT"], "runs")
    ref = {round(v["samples"] / 5e5): score(v) for v in rows(os.path.join(a.reference, "validation.jsonl"))} if a.reference else None
    end, gone = time.time() + a.hours * 3600, 0
    while time.time() < end:
        found = sorted(glob.glob(os.path.join(runs, a.run_glob)), key=os.path.getmtime)
        queue = subprocess.run(f"squeue -h -u $USER -t R,PD -o '%i %j %T' | grep -E '{a.jobname}'", shell=True, capture_output=True, text=True).stdout
        gone = gone + 1 if not queue.strip() else 0
        if found:
            val, met = rows(found[-1] + "/validation.jsonl"), rows(found[-1] + "/metrics.jsonl")
            why = stop_reason(val, met, ref, a.target_m * 1e6)
            if why:
                print(why)
                for v in val[-7:]:
                    print(f"{v['samples'] / 1e6:.1f} M  {score(v):.4f}  reference {(ref or {}).get(round(v['samples'] / 5e5), float('nan')):.4f}")
                print({k: round(x, 3) for k, x in met[-1].items() if isinstance(x, (int, float)) and (k.startswith(("mod_", "grad_")) or k in ("samples", "samples_per_s", "data_wait", "loss"))})
                return 0
        if gone >= 6:
            print("no job of the run in the queue")
            return 0
        time.sleep(180)
    print("watch time is over; no problem so far")
    return 0


if __name__ == "__main__":
    sys.exit(main())
