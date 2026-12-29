"""Report assembly and output: ``report.json`` (schema ``anyzoom.checks.report``), a self-contained ``report.html`` (no
CDN, no scripts: inline CSS and SVG) and ``card-section.md`` (a Markdown section to paste into, or append to, a model
card), plus :func:`gate_content`, which maps a report to the per-model format of the gate file of sensein/allineate, whose
``scripts/model_gates/report.py`` can gate a trained model with the rules of the registry.

Mapping to the registry gates (thresholds in ``gates.json``):

| gate | harness source | pass when |
|---|---|---|
| detects_something | overview: views of the cortex and white-matter strata | every one has a non-empty result |
| empty | empty family, synthetic kinds in ``gates.empty.views`` | worst foreground fraction <= max_foreground_fraction |
| intensity | contrast family, transforms in ``gates.intensity.transforms`` | min IoU >= min_iou and every ratio in range |
| levels | scale family, adjacent level pairs | every ratio of the gate quantity in ``gates.levels.density_ratio`` |

The gate quantity is the object density of the model's first object class (cells) or the foreground fraction (vessels,
regions; ``EvalModel.gate_quantity``); pairs or transforms where both sides are empty are left out (they are vacuous), and listed.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import html as H
import json
import math
import os
import platform
import re
import subprocess
import sys

import numpy as np

from . import CONSISTENCY_NOTE, SCHEMA, SCHEMA_VERSION
from . import stats as ST
from .views import ROOT

FAMILY_TITLES = {
    "scale": "1. Scale consistency",
    "contrast": "2. Contrast consistency",
    "empty": "3. Empty-view behavior",
    "reference": "4a. Agreement with reference models",
    "strata": "4b. Agreement with the bank's heuristic strata",
    "accuracy": "5. Accuracy against human annotation",
}


# ------------------------------------------------------------------------------------------------ JSON


def clean(x):
    """JSON-ready copy: numpy scalars and arrays to Python, NaN / inf to None, tuples to lists."""
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, np.ndarray):
        return clean(x.tolist())
    if isinstance(x, (np.bool_, bool)):
        return bool(x)
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, (np.floating, float)):
        x = float(x)
        return x if math.isfinite(x) else None
    return x


def provenance() -> dict:
    """Commit, time, Slurm job and package versions. No host name and no command line: reports get shared, and the
    settings already hold every option (with paths made relative by :func:`scrub_paths`)."""

    def git(*a):
        try:
            return subprocess.run(["git", "-C", ROOT, *a], capture_output=True, text=True, timeout=20).stdout.strip()
        except Exception:
            return ""

    versions = {"python": platform.python_version(), "numpy": np.__version__}
    for mod in ("scipy", "torch", "onnxruntime"):
        m = sys.modules.get(mod)
        if m is not None:
            versions[mod] = getattr(m, "__version__", "?")
    return dict(
        git_commit=git("rev-parse", "HEAD") or None,
        git_dirty=bool(git("status", "--porcelain")),
        time=_dt.datetime.now(_dt.UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z"),
        command="python -m anyzoom.checks",
        slurm_job=os.environ.get("SLURM_JOB_ID"),
        versions=versions,
    )


# an absolute path inside a string: at the start, or after a space, ':', '=', quote, comma or '(' (so 'p01/p99',
# 'um/px' and URLs are left alone), with at least two segments
_ABS_PATH = re.compile(r"(?<![\w.~$/)\]])/(?:[^\s:,;'\"()\[\]{}<>|/]+/)+[^\s:,;'\"()\[\]{}<>|/]*")


def rel_path(p: str) -> str:
    """A shareable form of an absolute path: relative to the repository, else ``$ANYZOOM_WORK/...``, else ``~/...``,
    else ``.../`` and its last two components."""
    p = os.path.normpath(p)
    for base, label in ((ROOT, None), (os.environ.get("ANYZOOM_WORK"), "$ANYZOOM_WORK"), (os.path.expanduser("~"), "~")):
        if base and (p == base or p.startswith(base.rstrip("/") + "/")):
            r = os.path.relpath(p, base)
            return r if label is None else f"{label}/{r}"
    return ".../" + "/".join(p.split("/")[-2:])


def scrub_paths(x):
    """Copy of a JSON-ready object with every absolute path in its strings replaced by :func:`rel_path`."""
    if isinstance(x, dict):
        return {k: scrub_paths(v) for k, v in x.items()}
    if isinstance(x, list):
        return [scrub_paths(v) for v in x]
    if isinstance(x, str):
        return _ABS_PATH.sub(lambda m: rel_path(m.group(0)), x)
    return x


def sha256_file(path) -> str | None:
    if not path or not os.path.exists(path):
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def data_summary(views, source, files=None) -> dict:
    """What was evaluated: counts per split / stain / level / stratum, acquisitions, donors, train views used."""
    from collections import Counter

    from .views import zoom_stacks

    m = [v.meta for v in views]
    stacks = [s for s in zoom_stacks(views) if len(s["levels"]) > 1]
    return dict(
        source=source,
        files={
            k: dict(path=rel_path(os.path.abspath(p)), sha256=sha256_file(p))
            for k, p in (files or {}).items()
            if isinstance(p, str)
        },
        n_views=len(views),
        n_stacks=len(stacks),
        n_acquisitions=len({v.group("acquisition") for v in views}),
        n_donors=len({v.group("donor") for v in views}),
        splits=dict(Counter(str(x.get("split")) for x in m)),
        stains=dict(Counter(str(x.get("stain")) for x in m)),
        levels=dict(Counter(str(v.level) for v in views)),
        tissues=dict(Counter(str(x.get("tissue")) for x in m)),
        train_views=sum(x.get("split") == "train" for x in m),
    )


def build(model, data, families, settings=None, notes=()) -> dict:
    rep = dict(
        schema=SCHEMA,
        schema_version=SCHEMA_VERSION,
        model=model.describe(),
        data=data,
        settings=settings or {},
        families=families,
        provenance=provenance(),
        consistency_note=CONSISTENCY_NOTE,
        notes=list(notes) + default_notes(data, families),
    )
    return scrub_paths(clean(rep))


def default_notes(data, families) -> list[str]:
    n = []
    if data.get("train_views"):
        n.append(
            f"{data['train_views']} of the {data['n_views']} views are from the train split: a model trained on the "
            "bank has seen them. Use the held-out splits for numbers that describe new data."
        )
    if data.get("n_acquisitions", 0) < 6:
        n.append(
            f"Only {data.get('n_acquisitions')} acquisitions: intervals over fewer than {ST.MIN_CI_CLUSTERS} clusters are "
            "withheld (estimates only), and bootstrap CIs over a few more under-cover; read them as optimistic."
        )
    if data.get("n_donors", 0) < 3:
        nd = data.get("n_donors")
        n.append(f"{nd} donor{'s' if nd != 1 else ''}: CIs describe variation between acquisitions, not between people.")
    if "public-sample" in str(data.get("source")):
        n.append(
            "The public sample holds single middle planes (1 x 128 x 128) as uint8 with a per-plane contrast stretch, "
            "not the 16-plane float views: 3-D models see one plane, and object densities are per mm^2."
        )
    if families.get("strata", {}).get("status") == "ok":
        n.append("Bank strata are heuristic labels (Otsu, distance and top-hat rules on a ~100 um grid), not annotations.")
    acc = families.get("accuracy", {})
    if acc.get("status") != "ok":
        n.append("No accuracy is reported: " + str(acc.get("reason", "the accuracy family was not run")) + ".")
    return n


def write(report, out_dir) -> dict:
    os.makedirs(out_dir, exist_ok=True)
    paths = dict(
        json=os.path.join(out_dir, "report.json"),
        html=os.path.join(out_dir, "report.html"),
        card=os.path.join(out_dir, "card-section.md"),
    )
    with open(paths["json"], "w") as f:
        json.dump(report, f, indent=1, allow_nan=False)
        f.write("\n")
    with open(paths["html"], "w") as f:
        f.write(render_html(report))
    with open(paths["card"], "w") as f:
        f.write(render_card(report))
    return paths


# ------------------------------------------------------------------------------------------------ formatting


def fmt(x, nd=3):
    if x is None:
        return "-"
    if isinstance(x, bool):
        return "yes" if x else "no"
    if isinstance(x, int):
        return str(x)
    if isinstance(x, float):
        if x != 0 and (abs(x) >= 1e4 or abs(x) < 1e-3):
            return f"{x:.{nd - 1}e}"
        return f"{x:.{nd}f}"
    return str(x)


def ci(s, nd=3):
    """'est [lo, hi]' for a stats.summary / share / bootstrap_metric dict; without an interval, why: the clusters
    (and, when fewer than the split's, how many of them inform the metric)."""
    if not s or s.get("est") is None:
        return "-"
    if s.get("lo") is None:
        n, tot = s.get("n_clusters"), s.get("n_clusters_total")
        if n is not None and tot is not None and n < tot:
            return f"{fmt(s['est'], nd)} (no CI: {n} of {_clusters(tot)} inform it)"
        return f"{fmt(s['est'], nd)} (no CI{': ' + _clusters(n) if n else ''})"
    return f"{fmt(s['est'], nd)} [{fmt(s['lo'], nd)}, {fmt(s['hi'], nd)}]"


def _ap(d):
    """The detection score ``ap_dsb`` of a detection or CI dict (``map`` in reports written before it was renamed)."""
    return d.get("ap_dsb", d.get("map"))


def _clusters(n):
    return f"{n} cluster{'s' if n != 1 else ''}"


def ci_units_text(report) -> str:
    """One sentence naming what the intervals actually resample, read from the families (consistency settings and,
    for accuracy, the unit each split used after any fallback)."""
    f = report["families"]
    cons = sorted(
        {
            x["settings"]["ci_unit"]
            for k, x in f.items()
            if k not in ("accuracy", "overview") and x.get("status") == "ok" and x.get("settings", {}).get("ci_unit")
        }
    )
    parts = []
    if cons:
        parts.append("consistency families resample " + " / ".join(f"{u}s" for u in cons))
    acc = f.get("accuracy", {})
    if acc.get("status") == "ok":
        for name, s in acc["splits"].items():
            u, req = s.get("ci_unit"), s.get("ci_unit_requested", s.get("ci_unit"))
            parts.append(
                f"accuracy ({name}) has no CI (fewer than 2 {req}s and 2 acquisitions)"
                if u is None
                else f"accuracy ({name}) resamples {u}s" + (f" (fewer than 2 {req}s)" if u != req else "")
            )
    if not parts:
        return "No bootstrap intervals."
    return "Intervals are 95 % bootstrap CIs over whole clusters, not voxels: " + "; ".join(parts) + "."


def headline(report) -> list[dict]:
    """The few numbers a card shows: family, quantity, value with CI, n."""
    f, rows = report["families"], []
    m = report["model"]
    sc = f.get("scale", {})
    if sc.get("status") == "ok" and sc.get("adjacent"):
        a = sc["adjacent"]
        if "same_top" in a:
            rows.append(
                dict(
                    family="scale",
                    what="adjacent levels: same predicted class at the same center (share)",
                    value=ci(a["same_top"]),
                    n=f"{a['n']} pairs ({_clusters(a['n_clusters'])})",
                )
            )
        else:
            q = sc["settings"]["gate_quantity"]
            qn = f"{q[1]} density" if q[0] == "density" else "foreground fraction"
            rows.append(
                dict(
                    family="scale",
                    what=f"adjacent levels: log2 ratio of {qn} (median; 0 = same)",
                    value=ci(a["log2_ratio"]),
                    n=f"{a['n']} pairs ({_clusters(a['n_clusters'])})",
                )
            )
            rows.append(
                dict(
                    family="scale",
                    what=f"adjacent levels: ratio inside {sc['settings']['ratio_range']} (share)",
                    value=ci(a["in_range"]),
                    n=f"{a['n'] - a['both_empty']} non-empty pairs",
                )
            )
            for c, s in a["iou"].items():
                rows.append(
                    dict(
                        family="scale",
                        what=f"adjacent levels: IoU of {c} after resampling (median)",
                        value=ci(s),
                        n=f"{a['n']} pairs",
                    )
                )
    co = f.get("contrast", {})
    if co.get("status") == "ok":
        worst = None
        for name, t in co["transforms"].items():
            s = (
                t.get("same_top")
                if "same_top" in t
                else (min(t["iou"].values(), key=lambda z: z["est"] if z["est"] is not None else 2) if t["iou"] else None)
            )
            if s and s.get("est") is not None and (worst is None or s["est"] < worst[1]["est"]):
                worst = (name, s)
        if worst:
            what = "same class" if "same_top" in co["transforms"][worst[0]] else "IoU (median, worst class)"
            rows.append(
                dict(
                    family="contrast",
                    what=f"worst transform ({worst[0]}): {what}",
                    value=ci(worst[1]),
                    n=f"{co['n_views']} views",
                )
            )
    em = f.get("empty", {})
    if em.get("status") == "ok":
        n_syn = sum(r["source"] == "synthetic" for r in em["rows"])
        rows.append(
            dict(
                family="empty",
                what="worst foreground fraction on synthetic empty views",
                value=fmt(em.get("worst_synthetic_fg"), 4),
                n=f"{n_syn} views",
            )
        )
        real = [k for k in em["empties"] if k.startswith("stratum:")]
        for k in real:
            rows.append(
                dict(
                    family="empty",
                    what=f"foreground fraction on the bank's heuristic {k[8:]} stratum (median)",
                    value=ci(em["empties"][k]["fg"], 4),
                    n=f"{em['empties'][k]['n']} views",
                )
            )
    rf = f.get("reference", {})
    for name, r in (rf.get("references") or {}).items():
        if r.get("status") == "not run":
            continue
        if "fg_dice" in r:
            rows.append(
                dict(family="reference", what=f"{name}: foreground Dice (median)", value=ci(r["fg_dice"]), n=f"{r['n']} views")
            )
            for k, o in (r.get("objects") or {}).items():
                rows.append(
                    dict(
                        family="reference",
                        what=f"{name}: object F1 at IoU 0.5, {k} (median)",
                        value=ci(o["f1"]),
                        n=f"{r['n']} views",
                    )
                )
        elif "same_top" in r:
            rows.append(
                dict(family="reference", what=f"{name}: same class (share)", value=ci(r["same_top"]), n=f"{r['n']} views")
            )
    st = f.get("strata", {})
    if st.get("status") == "ok":
        rows.append(
            dict(
                family="strata",
                what=f"balanced accuracy against heuristic strata (chance {fmt(st['report']['chance_balanced_accuracy'])})",
                value=ci(st["ci"]["metrics"]["balanced_accuracy"]),
                n=f"{st['n']} views",
            )
        )
    for r in rows:
        r["model"] = m["name"]
    return rows


# ------------------------------------------------------------------------------------------------ Markdown card section


def render_card(report) -> str:
    d, p, f = report["data"], report["provenance"], report["families"]
    commit = (p.get("git_commit") or "unknown")[:10] + (" (dirty)" if p.get("git_dirty") else "")
    L = [
        "## Evaluation (anyzoom.checks)",
        "",
        f"Harness `{report['schema']}` {report['schema_version']}, commit `{commit}`, {p['time']}. "
        f"Data: {d['source']}; {d['n_views']} views ({', '.join(f'{k} {v}' for k, v in d['splits'].items())}), "
        f"{d['n_stacks']} zoom stacks, {d['n_acquisitions']} acquisitions, "
        f"{d['n_donors']} donor{'s' if d['n_donors'] != 1 else ''}. "
        f"{ci_units_text(report)}",
        "",
        "### Consistency, not accuracy",
        "",
        report["consistency_note"],
        "",
    ]
    rows = headline(report)
    if rows:
        L += ["| family | quantity | value [95 % CI] | n |", "|---|---|---|---|"]
        L += [f"| {r['family']} | {r['what']} | {r['value']} | {r['n']} |" for r in rows]
    else:
        L.append("No consistency family was run.")
    for k in ("scale", "contrast", "empty", "reference", "strata"):
        if f.get(k, {}).get("status") == "not run":
            L.append(f"- {FAMILY_TITLES[k]}: not run ({f[k].get('reason')}).")
    L += ["", "### Accuracy against human annotation", ""]
    acc = f.get("accuracy", {})
    if acc.get("status") != "ok":
        L.append(f"Not run: {acc.get('reason', 'the family was not requested')}.")
    else:
        L += [
            "| split | items (clusters) | balanced accuracy | macro-F1 | MCC | macro PR-AUC (floor) | macro ROC-AUC (chance 0.5) "
            "| foreground FP rate on background |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for name, s in acc["splits"].items():
            if s.get("status") == "not run":
                L.append(f"| {name} | {s['n_items']} | not run: {s['reason']} | | | | | |")
                continue
            c, r = s["ci"]["metrics"], s["report"]
            fp = ci(c.get("foreground_fp_rate"), 4)
            n = f"{s['n_items']} ({s['n_clusters']} {s['ci_unit']}s)" if s.get("ci_unit") else f"{s['n_items']} (no CI)"
            if s.get("summary", "ok") != "ok":
                L.append(f"| {name} | {n} | {s.get('summary_note', s['summary'])} | | | | | {fp} |")
                continue
            L.append(
                f"| {name} | {n} | {ci(c['balanced_accuracy'])} | {ci(c['macro_f1'])} | {ci(c['mcc'])} | "
                f"{ci(c.get('macro_pr_auc'))} ({fmt(r.get('macro_pr_auc_floor'))}) | {ci(c.get('macro_roc_auc'))} | {fp} |"
            )
        L.append("")
        L += _card_shape(acc)
        for name, s in acc["splits"].items():
            L += [f"- **Warning**, {name}: {w}" for w in s.get("warnings", ())]
            if s.get("ci_note"):
                L.append(f"- {name}: {s['ci_note']}.")
            st = [v.get("summary", "ok") for v in (s.get("strata") or {}).values()]
            if st:
                L.append(
                    f"- {name}: {len(st)} strata; {st.count('ok')} summarized, {st.count('below minimum')} below "
                    f"{acc['settings']['min_positives']} positives (per-class numbers only), {st.count('no positives')} "
                    "with no positives (false positives only)."
                )
        L.append(
            f"- Cutoffs: objective `{acc['settings']['objective']}`, chosen by nested group-wise CV "
            f"({'on a separate tuning set' if acc.get('tuning') else 'within each split, outer-fold numbers only'})."
        )
        L.append(
            "- ROC-AUC ignores prevalence; the report gives, per class, the partial ROC-AUC up to the FPR at "
            "which false positives equal the positives."
        )
    L += ["", "### Limits of this evaluation", ""] + [f"- {n}" for n in report.get("notes", [])]
    L += ["", "Full report: `report.html` / `report.json` next to this file.", ""]
    return "\n".join(L)


def _card_shape(acc) -> list[str]:
    """Card tables for instance detection and boundary error (per split and class), when the splits have them."""
    L = []
    det = [(n, s) for n, s in acc["splits"].items() if s.get("detection")]
    if det:
        h = _det_head(det[0][1]["detection"])
        L += [
            "Instance detection (one-to-one matching; AP(t) = TP / (TP + FP + FN) per IoU threshold t, averaged as "
            "AP_DSB, the fixed-threshold Data Science Bowl score, not a ranked mAP):",
            "",
            f"| split | class | true / predicted | {h[4]} | {h[5]} | splits / merges | count ratio | centroid F1 |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for n, s in det:
            for c, d in s["detection"].items():
                k = d.get("ci", {})
                L.append(
                    f"| {n} | {c} | {d['n_true']} / {d['n_pred']}{' (below minimum)' if d.get('below_minimum') else ''} | "
                    f"{ci(k.get('f1'))} | {ci(_ap(k))} | {d['splits']} / {d['merges']} | {ci(k.get('count_ratio'))} | "
                    f"{ci(k.get('centroid_f1')) if 'centroid' in d else '-'} |"
                )
        L.append("")
    bnd = [(n, s) for n, s in acc["splits"].items() if s.get("boundary")]
    if bnd:
        tol = next(iter(bnd[0][1]["boundary"].values()))["tol_um"]
        L += [
            f"Boundary error in micrometers (boundary F at {fmt(tol, 1)} um):",
            "",
            "| split | class | views with a boundary | ASSD (um) | HD95 (um) | boundary F |",
            "|---|---|---|---|---|---|",
        ]
        for n, s in bnd:
            for c, b in s["boundary"].items():
                k = b.get("ci", {})
                L.append(
                    f"| {n} | {c} | {b['n_used']} of {b['n_views']} ({b['one_sided']} one-sided) | {ci(k.get('assd_um'), 1)} | "
                    f"{ci(k.get('hd95_um'), 1)} | {ci(k.get('bf'))} |"
                )
        L.append("")
    if det or bnd:
        L += [
            "Inter-annotator agreement for these numbers (the ceiling a model is compared with) is not shown yet: it "
            "comes from the agreement step of issue #25.",
            "",
        ]
    return L


# ------------------------------------------------------------------------------------------------ HTML

CSS = """
.viz-root{color-scheme:light;--surface-1:#ffffff;--text-primary:#191919;--text-secondary:#666666;--grid:#e7e7e7;
--axis:#c2c2c2;--series-1:#257de0;--band:rgba(37,125,224,.08);--row:#f6f6f6;font:14px/1.45 system-ui,-apple-system,
"Segoe UI",sans-serif;background:var(--surface-1);color:var(--text-primary);margin:0;padding:24px 32px;max-width:1100px}
@media (prefers-color-scheme:dark){:root:where(:not([data-theme="light"])) .viz-root{color-scheme:dark;--surface-1:#191919;
--text-primary:#efefef;--text-secondary:#9c9c9c;--grid:#303030;--axis:#474747;--series-1:#338ced;--band:rgba(51,140,237,.12);
--row:#222222}}
:root[data-theme="dark"] .viz-root{color-scheme:dark;--surface-1:#191919;--text-primary:#efefef;--text-secondary:#9c9c9c;
--grid:#303030;--axis:#474747;--series-1:#338ced;--band:rgba(51,140,237,.12);--row:#222222}
html,body{margin:0;background:var(--surface-1)}
h1{font-size:22px;margin:0 0 4px}h2{font-size:18px;margin:28px 0 6px;border-bottom:1px solid var(--grid);padding-bottom:4px}
h3{font-size:15px;margin:18px 0 6px}h4{font-size:14px;margin:14px 0 4px}.sub,.note,figcaption{color:var(--text-secondary)}
.callout{border-left:3px solid var(--axis);padding:6px 12px;margin:10px 0;color:var(--text-secondary)}
table{border-collapse:collapse;margin:8px 0 12px;font-variant-numeric:tabular-nums}
th,td{border-bottom:1px solid var(--grid);padding:4px 10px;text-align:left;vertical-align:top}
th{color:var(--text-secondary);font-weight:600}tbody tr:nth-child(even){background:var(--row)}
code{font-size:12.5px}details{margin:6px 0}summary{cursor:pointer;color:var(--text-secondary)}
svg text{fill:var(--text-secondary);font-size:12px}svg .lbl{fill:var(--text-primary)}
"""


def _e(x):
    return H.escape(str(x))


def _table(head, rows):
    out = ["<table><thead><tr>" + "".join(f"<th>{_e(h)}</th>" for h in head) + "</tr></thead><tbody>"]
    for r in rows:
        out.append("<tr>" + "".join(f"<td>{_e(c)}</td>" for c in r) + "</tr>")
    return "".join(out) + "</tbody></table>"


def dot_interval_svg(items, lo, hi, refs=(), xlabel="", width=680):
    """Horizontal dot-and-interval chart (one series): items = [(label, est, ci_lo, ci_hi, tooltip)]. Reference lines
    (name, x) are dashed, in the secondary ink. Each mark carries a native tooltip; the table next to it is the table
    view."""
    items = [it for it in items if it[1] is not None]
    if not items:
        return ""
    left, right, top, rowh = 170, 24, 10, 26
    h = top + rowh * len(items) + 44
    pw = width - left - right

    def x(v):
        v = min(max(v, lo), hi)
        return left + (v - lo) / (hi - lo) * pw

    s = [f'<svg role="img" viewBox="0 0 {width} {h}" width="{width}" height="{h}" aria-label="{_e(xlabel)}">']
    ticks = np.linspace(lo, hi, 5)
    for t in ticks:
        s.append(f'<line x1="{x(t):.1f}" x2="{x(t):.1f}" y1="{top}" y2="{h - 34}" stroke="var(--grid)" stroke-width="1"/>')
        s.append(f'<text x="{x(t):.1f}" y="{h - 20}" text-anchor="middle">{fmt(float(t), 2)}</text>')
    s.append(f'<line x1="{left}" x2="{width - right}" y1="{h - 34}" y2="{h - 34}" stroke="var(--axis)" stroke-width="1"/>')
    s.append(f'<text x="{left + pw / 2:.1f}" y="{h - 4}" text-anchor="middle">{_e(xlabel)}</text>')
    for name, rv in refs:
        if lo <= rv <= hi:
            s.append(
                f'<line x1="{x(rv):.1f}" x2="{x(rv):.1f}" y1="{top}" y2="{h - 34}" stroke="var(--text-secondary)" '
                f'stroke-width="1.5" stroke-dasharray="6 4"><title>{_e(name)}: {fmt(rv, 2)}</title></line>'
            )
    for i, (label, est, clo, chi, tip) in enumerate(items):
        y = top + rowh * i + rowh / 2
        s.append(f'<text class="lbl" x="{left - 10}" y="{y + 4:.1f}" text-anchor="end">{_e(label)}</text>')
        g = [
            f"<g><title>{_e(tip)}</title>",
            f'<rect x="{left}" y="{y - rowh / 2:.1f}" width="{pw}" height="{rowh}" fill="transparent"/>',
        ]
        if clo is not None and chi is not None:
            g.append(
                f'<line x1="{x(clo):.1f}" x2="{x(chi):.1f}" y1="{y:.1f}" y2="{y:.1f}" stroke="var(--series-1)" '
                'stroke-width="2" stroke-linecap="round"/>'
            )
        g.append(
            f'<circle cx="{x(est):.1f}" cy="{y:.1f}" r="5" fill="var(--series-1)" stroke="var(--surface-1)" stroke-width="2"/>'
        )
        s.append("".join(g) + "</g>")
    s.append("</svg>")
    return "".join(s)


def _scale_html(sc, model):
    if sc.get("status") != "ok":
        return f"<p>Not run: {_e(sc.get('reason'))}</p>"
    out = [
        f"<p>{sc['n_stacks']} zoom stacks, {sc['n_pairs']} level pairs compared in their common physical region "
        f"(CI unit: {_e(sc['settings']['ci_unit'])}).</p>"
    ]
    pairs = sc["pairs"]
    if "same_top" in next(iter(pairs.values())):
        rows = [[k, p["n"], ci(p["same_top"]), ci(p["tv"])] for k, p in pairs.items()]
        out.append(_table(["levels", "pairs", "same class (share)", "TV distance (median)"], rows))
        return "".join(out)
    q = sc["settings"]["gate_quantity"]
    qn = f"{q[1]} density" if q[0] == "density" else "foreground fraction"
    lo_r, hi_r = sc["settings"]["ratio_range"]
    items = [
        (
            f"levels {k}",
            p["log2_ratio"]["est"],
            p["log2_ratio"]["lo"],
            p["log2_ratio"]["hi"],
            f"levels {k}: median log2 ratio {ci(p['log2_ratio'])}; {p['n']} pairs",
        )
        for k, p in pairs.items()
        if int(k.split("-")[1]) - int(k.split("-")[0]) == 1
    ]
    refs = [("ratio " + fmt(lo_r, 2), math.log2(lo_r)), ("same", 0.0), ("ratio " + fmt(hi_r, 2), math.log2(hi_r))]
    svg = dot_interval_svg(items, -3, 3, refs, f"log2 ratio of {qn}, coarser / finer level (median, 95 % CI)")
    out.append(
        f"<figure>{svg}<figcaption>Adjacent level pairs. Dashed lines: no change and the registry's levels-gate "
        "range.</figcaption></figure>"
    )
    rows = []
    for k, p in pairs.items():
        ious = "; ".join(f"{c} {ci(s)}" for c, s in p["iou"].items())
        dens = "; ".join(f"{c} {ci(s)}" for c, s in (p.get("density_log2_ratio") or {}).items()) or "-"
        diffs = "; ".join(f"{c} {ci(s)}" for c, s in p["abs_fraction_diff"].items())
        rows.append([k, p["n"], ci(p["log2_ratio"]), ci(p["in_range"]), p["both_empty"], p["no_ratio"], ious, diffs, dens])
    out.append(
        _table(
            [
                "levels",
                "pairs",
                f"log2 ratio of {qn}",
                f"in [{lo_r}, {hi_r}]",
                "both empty",
                "no ratio",
                "IoU after resampling",
                "|fraction difference|",
                "log2 density ratio",
            ],
            rows,
        )
    )
    return "".join(out)


def _contrast_html(co):
    if co.get("status") != "ok":
        return f"<p>Not run: {_e(co.get('reason'))}</p>"
    t = co["transforms"]
    out = [f"<p>{co['n_views']} views; each transform compared with the untransformed prediction over data voxels.</p>"]
    if "same_top" in next(iter(t.values())):
        out.append(
            _table(
                ["transform", "views", "same class (share)", "TV distance (median)"],
                [[k, a["n"], ci(a["same_top"]), ci(a["tv"])] for k, a in t.items()],
            )
        )
        return "".join(out)
    items = []
    for k, a in t.items():
        worst = min(a["iou"].items(), key=lambda kv: kv[1]["est"] if kv[1]["est"] is not None else 2) if a["iou"] else None
        if worst:
            items.append((k, worst[1]["est"], worst[1]["lo"], worst[1]["hi"], f"{k}: IoU of {worst[0]} {ci(worst[1])}"))
    mi = co["settings"]["min_iou"]
    svg = dot_interval_svg(
        items, 0, 1, [("min IoU " + fmt(mi, 2), mi)], "IoU with the untransformed prediction, worst class (median, 95 % CI)"
    )
    out.append(f"<figure>{svg}<figcaption>Dashed line: the registry's intensity-gate IoU floor.</figcaption></figure>")
    rows = [
        [
            k,
            a["n"],
            "; ".join(f"{c} {ci(s)}" for c, s in a["iou"].items()),
            fmt(a["gate_iou_min"]),
            ci(a["share_iou_ok"]),
            ci(a["changed"]),
            ci(a["log2_ratio"]),
            "-" if not a["ratio_range"] else f"{fmt(a['ratio_range'][0])} - {fmt(a['ratio_range'][1])}",
            ci(a["in_range"]),
        ]
        for k, a in t.items()
    ]
    out.append(
        _table(
            [
                "transform",
                "views",
                "IoU (median)",
                "min IoU",
                f"IoU >= {mi} (share)",
                "labels changed",
                "log2 ratio",
                "ratio range",
                "ratio in range",
            ],
            rows,
        )
    )
    return "".join(out)


def _empty_html(em):
    if em.get("status") != "ok":
        return f"<p>Not run: {_e(em.get('reason'))}</p>"
    rows = []
    for k, a in em["empties"].items():
        extra = (
            a.get("max_objects", "")
            if "max_objects" in a
            else ", ".join(f"{c}: {n}" for c, n in a.get("top_classes", {}).items())
        )
        rows.append([k, a["n"], fmt(a["worst_fg"], 4), ci(a["fg"], 4), ci(a["share_over"]), extra])
    return _table(
        [
            "empty view",
            "views",
            "worst foreground fraction",
            "median",
            f"share > {em['settings']['max_fg']}",
            "max objects / predicted classes",
        ],
        rows,
    )


def _reference_html(rf):
    if rf.get("status") != "ok":
        return f"<p>Not run: {_e(rf.get('reason'))}</p>"
    out = []
    for name, r in rf["references"].items():
        out.append(f"<h3>{_e(name)}</h3>")
        if r.get("status") == "not run":
            out.append(f"<p>Not run: {_e(r['reason'])}</p>")
            continue
        out.append(f"<p>{r['n']} views; class pairs {_e(r['class_pairs'])}.</p>")
        if "same_top" in r:
            out.append(_table(["quantity", "value"], [["same class (share)", ci(r["same_top"])]]))
            continue
        rows = [
            ["foreground Dice", ci(r["fg_dice"])],
            ["foreground IoU", ci(r["fg_iou"])],
            ["foreground kappa", ci(r["fg_kappa"])],
            ["views where both are empty", r["both_empty"]],
        ]
        rows += [[f"Dice {k}", ci(s)] for k, s in r["dice"].items()]
        for k, o in (r.get("objects") or {}).items():
            rows += [[f"object F1 {k}", ci(o["f1"])], [f"log2 object count ratio {k}", ci(o["log2_count_ratio"])]]
        out.append(_table(["quantity (median)", "value [95 % CI]"], rows))
    return "".join(out)


def _report_table(rep):
    roc = any("roc_auc" in s for s in rep["per_class"].values())
    rows = [
        [
            c,
            s["support"],
            fmt(s["prevalence"]),
            fmt(s["precision"]),
            fmt(s["recall"]),
            fmt(s["f1"]),
            fmt(s.get("pr_auc")),
            fmt(s.get("pr_auc_floor")),
        ]
        + ([fmt(s.get("roc_auc")), fmt(s.get("roc_pauc_std")), fmt(s.get("roc_fpr_max"))] if roc else [])
        for c, s in rep["per_class"].items()
    ]
    head = ["class", "support", "prevalence", "precision", "recall", "F1", "PR-AUC", "PR-AUC floor"]
    if roc:
        head += ["ROC-AUC (chance 0.5)", "partial ROC-AUC, standardized", "up to FPR"]
    return _table(head, rows)


DET_NOTE = (
    "Instances are matched one to one: by IoU (masks; greedy at IoU >= 0.5, which is optimal there) and, for "
    "point-like classes, by centroid distance. AP(t) is TP / (TP + FP + FN) at IoU threshold t (Data Science "
    "Bowl 2018, Cellpose, StarDist), averaged over the thresholds as AP_DSB (ap_dsb in report.json); predicted "
    "instances have no score, so it is a fixed-threshold score, not COCO's ranked AP or mAP. A split is a true "
    "instance holding most of two or more predicted ones; a "
    "merge is a predicted instance holding most of two or more true ones."
)
BND_NOTE = (
    "Boundaries are voxels of a class with a face neighbor that is annotated and of another class, so they are "
    "measured only where the annotation covers both sides. ASSD pools the distances of all boundary voxels; "
    "HD95 is the larger directed 95th percentile per view, averaged over views; the boundary F-score counts "
    "boundary voxels within the tolerance. A view where only one side has a boundary counts with the view's "
    "diagonal as its distance."
)


def _detection_rows(det):
    rows = []
    for c, d in (det or {}).items():
        k = d.get("ci", {})
        cen = d.get("centroid")
        rows.append(
            [
                c,
                f"{d['n_true']} / {d['n_pred']}" + (" (below minimum)" if d.get("below_minimum") else ""),
                ci(k.get("precision")),
                ci(k.get("recall")),
                ci(k.get("f1")),
                ci(_ap(k)),
                f"{d['splits']} / {d['merges']}",
                ci(k.get("count_ratio")),
                "-"
                if not d.get("density_unit")
                else f"{fmt(d['density_true'], 4)} / {fmt(d['density_pred'], 4)} {d['density_unit']}",
                "-" if not cen else f"{ci(k.get('centroid_f1'))} (mean distance {fmt(cen['mean_dist_um'], 2)} um)",
            ]
        )
    return rows


def _det_head(det):
    d = next(iter(det.values()))
    t, ts = fmt(d["threshold"], 2), d["thresholds"]
    rng = f"IoU {fmt(ts[0], 2)}-{fmt(ts[-1], 2)}" if len(ts) > 1 else f"IoU {fmt(ts[0], 2)}"
    return [
        "class",
        "true / predicted instances",
        f"precision at IoU {t}",
        f"recall at IoU {t}",
        f"F1 at IoU {t}",
        f"AP_DSB (mean AP over {rng})",
        "splits / merges",
        "count ratio (predicted / true)",
        "density true / predicted",
        "centroid F1",
    ]


def _boundary_rows(bnd):
    rows = []
    for c, b in (bnd or {}).items():
        k = b.get("ci", {})
        rows.append(
            [
                c,
                f"{b['n_used']} of {b['n_views']}",
                b["one_sided"],
                ci(k.get("assd_um"), 1),
                ci(k.get("hd95_um"), 1),
                ci(k.get("bf")),
                fmt(b.get("tol_um"), 1),
            ]
        )
    return rows


BND_HEAD = [
    "class",
    "views with a boundary",
    "one-sided views",
    "ASSD (um)",
    "HD95 (um, mean over views)",
    "boundary F",
    "tolerance (um)",
]


def _roc_rows(roc):
    rows = []
    for c, r in ((roc or {}).get("per_class") or {}).items():
        k = r.get("ci", {})
        name = c + (" (below minimum)" if r.get("below_minimum") else "")
        rows.append(
            [
                name,
                fmt(r["prevalence"], 4),
                f"{r['n_pos']} / {r['n_neg']}",
                ci(k.get("pr_auc")),
                fmt(r["pr_auc_floor"], 4),
                ci(k.get("roc_auc")),
                ci(k.get("pauc_std")),
                fmt(r["fpr_max"], 4),
            ]
        )
    return rows


ROC_HEAD = [
    "class",
    "prevalence",
    "positive / negative voxels",
    "PR-AUC",
    "PR-AUC floor",
    "ROC-AUC (chance 0.5)",
    "partial ROC-AUC, standardized (chance 0.5)",
    "up to FPR (false positives = positives)",
]


def _strata_html(st):
    if st.get("status") != "ok":
        return f"<p>Not run: {_e(st.get('reason'))}</p>"
    r, c = st["report"], st["ci"]["metrics"]
    out = [
        f"<p>{st['n']} views. Lenient agreement (any stratum flagged at the center): {ci(st['lenient_agreement'])}.</p>",
        _table(
            ["quantity", "value [95 % CI]", "floor"],
            [
                ["balanced accuracy", ci(c["balanced_accuracy"]), fmt(r["chance_balanced_accuracy"])],
                ["macro-F1", ci(c["macro_f1"]), "-"],
                ["MCC", ci(c["mcc"]), "0"],
                ["accuracy", fmt(r["accuracy"]), fmt(r["majority_accuracy"])],
            ],
        ),
        _report_table(r),
    ]
    return "".join(out)


def _fp_text(fp):
    if not fp:
        return "-"
    return (
        f"{fmt(fp['foreground_fp_rate'], 4)} of {fp['background_voxels']} background voxels; "
        f"{fp['views_with_fp']} of {fp['n_views']} views with any"
    )


def _shape_text(v):
    """Detection and boundary point estimates of one stratum, as one cell of text."""
    parts = [
        f"{c}: F1 {fmt(d.get('f1'))}, AP_DSB {fmt(_ap(d))}, splits {d.get('splits')}, merges {d.get('merges')}"
        for c, d in (v.get("detection") or {}).items()
    ]
    parts += [
        f"{c}: ASSD {fmt(b.get('assd_um'), 1)} um, HD95 {fmt(b.get('hd95_um'), 1)} um, BF {fmt(b.get('bf'))}"
        for c, b in (v.get("boundary") or {}).items()
        if b.get("n_used")
    ]
    return "; ".join(parts) or "-"


def _positives_text(pos):
    return ", ".join(f"{c} {v['n']} {v['unit']}" for c, v in (pos or {}).items()) or "-"


def _accuracy_html(acc):
    if acc.get("status") != "ok":
        return f"<p>Not run: {_e(acc.get('reason'))}</p>"
    st = acc["settings"]
    out = [
        f"<p>Truth: {acc['truth']['n_items']} label documents (human / consensus only). Objective for cutoffs: "
        f"<code>{_e(st['objective'])}</code>. A split or stratum is summarized as a single number only when every "
        f"foreground class has at least {st['min_positives']} positives (instances for cells and vessels, views for "
        "regions and layers); otherwise it gets per-class numbers only.</p>"
    ]
    if st.get("merged_background"):
        out.append(f"<p class='note'>Background classes merged for evaluation: {_e(', '.join(st['merged_background']))}.</p>")
    if acc["truth"].get("excluded_voxels_by_class_id"):
        out.append(
            f"<p class='note'>Voxels of truth classes the model does not predict (excluded): "
            f"{_e(acc['truth']['excluded_voxels_by_class_id'])}</p>"
        )
    for name, s in acc["splits"].items():
        out.append(f"<h3>split: {_e(name)}</h3>")
        if s.get("status") == "not run":
            out.append(f"<p>Not run: {_e(s['reason'])}</p>")
            continue
        r, c = s["report"], s["ci"]["metrics"]
        n_u = f"{s['n_clusters']} {_e(s['ci_unit'])}{'s' if s['n_clusters'] != 1 else ''}"
        unit = "no CI" if not s.get("ci_unit") else (f"no CI ({n_u})" if s["ci"].get("ci_withheld") else f"CI over {n_u}")
        out.append(
            f"<p>{s['n_items']} views, {s['n_voxels']} evaluated voxels, {unit}"
            f"{'. ' + _e(s['ci_note']) if s.get('ci_note') else ''}. Positives: {_e(_positives_text(s.get('positives')))}.</p>"
        )
        out += [f"<div class='callout'>Warning. {_e(w)}</div>" for w in s.get("warnings", ())]
        rows = []
        if s.get("summary", "ok") == "ok":
            rows += [
                ["balanced accuracy", ci(c["balanced_accuracy"]), fmt(r["chance_balanced_accuracy"])],
                ["macro-F1", ci(c["macro_f1"]), "-"],
                ["MCC", ci(c["mcc"]), "0"],
            ]
            if "macro_pr_auc" in c:
                rows.append(["macro PR-AUC", ci(c["macro_pr_auc"]), fmt(r.get("macro_pr_auc_floor"))])
            if "macro_roc_auc" in c:
                rows.append(["macro ROC-AUC (ignores prevalence, read with PR-AUC)", ci(c["macro_roc_auc"]), "0.5"])
            rows.append(["accuracy", fmt(r["accuracy"]), fmt(r["majority_accuracy"])])
        else:
            out.append(f"<div class='callout'>{_e(s.get('summary_note'))}.</div>")
        if "foreground_fp_rate" in c:
            rows.append(["foreground false-positive rate on background voxels", ci(c["foreground_fp_rate"], 4), "0"])
        if rows:
            out.append(_table(["quantity", "value [95 % CI]", "floor"], rows))
        if s.get("false_positives"):
            out.append(
                f"<p class='note'>False positives: {_e(_fp_text(s['false_positives']))}; predicted foreground "
                f"fraction {fmt(s['false_positives']['predicted_foreground_fraction'], 4)}.</p>"
            )
        out.append(_report_table(r))
        if s.get("roc"):
            out.append(
                "<h4>ROC-AUC next to PR-AUC</h4><p class='note'>"
                + _e(s["roc"]["note"])
                + "</p>"
                + _table(ROC_HEAD, _roc_rows(s["roc"]))
            )
        if s.get("detection"):
            out.append(
                "<h4>Instance detection</h4><p class='note'>"
                + _e(DET_NOTE)
                + "</p>"
                + _table(_det_head(s["detection"]), _detection_rows(s["detection"]))
            )
        if s.get("boundary"):
            out.append(
                "<h4>Boundary error</h4><p class='note'>"
                + _e(BND_NOTE)
                + "</p>"
                + _table(BND_HEAD, _boundary_rows(s["boundary"]))
            )
        if s.get("per_class_overlap"):
            out.append(
                _table(
                    ["class", "IoU", "MCC (one vs rest)"],
                    [[c, fmt(o["iou"]), fmt(o["mcc_one_vs_rest"])] for c, o in s["per_class_overlap"].items()],
                )
            )
        cut = s.get("cutoffs", {})
        if cut.get("status") == "not run":
            out.append(f"<p>Cutoffs: not run ({_e(cut['reason'])}).</p>")
        else:
            rows = []
            for cname, cr in cut.items():
                if cr.get("status") != "ok":
                    rows.append([cname, "not run", cr.get("reason", ""), "", "", ""])
                elif "metrics" in cr:
                    m = cr["metrics"]
                    rows.append(
                        [cname, fmt(cr["cutoff"], 2), cr["how"], fmt(m["mcc"]), fmt(m["f1"]), fmt(m["balanced_accuracy"])]
                    )
                else:
                    m = cr["held_out_pooled"]
                    rows.append(
                        [
                            cname,
                            fmt(cr["final_cutoff"], 2) + " (folds: " + ", ".join(fmt(f["cutoff"], 2) for f in cr["folds"]) + ")",
                            cr["how"],
                            fmt(m["mcc"]),
                            fmt(m["f1"]),
                            fmt(m["balanced_accuracy"]),
                        ]
                    )
            out.append(_table(["class", "cutoff", "how", "MCC", "F1", "balanced accuracy"], rows))
        if s.get("strata"):
            rows = []
            for k, v in s["strata"].items():
                ok = v.get("summary", "ok") == "ok"
                rows.append(
                    [
                        k,
                        v["n_items"],
                        v["n_voxels"],
                        v.get("summary", "ok"),
                        fmt(v.get("balanced_accuracy")) if ok else "-",
                        fmt(v.get("macro_f1")) if ok else "-",
                        fmt(v.get("mcc")) if ok else "-",
                        _positives_text(v.get("positives")),
                        _fp_text(v.get("false_positives")),
                        _shape_text(v),
                    ]
                )
            out.append(
                "<details><summary>per stratum</summary>"
                + _table(
                    [
                        "stratum",
                        "views",
                        "voxels",
                        "summary",
                        "balanced accuracy",
                        "macro-F1",
                        "MCC",
                        "positives",
                        "foreground FP on background",
                        "detection / boundary",
                    ],
                    rows,
                )
                + "</details>"
            )
    return "".join(out)


def _overview_html(ov):
    if not ov or ov.get("status") != "ok":
        return ""
    rows = [
        [lv, a["n"], ci(a["fg"], 4), ci(a["nonempty"])]
        + ["; ".join(f"{c} {ci(s, 1)}" for c, s in (a.get("density") or {}).items())]
        for lv, a in ov["by_level"].items()
    ]
    t = ov["timing"]
    return (
        "<h2>Model output overview</h2>"
        + _table(["level", "views", "foreground fraction (median)", "non-empty (share)", "object density (median)"], rows)
        + f"<p class='note'>{t['calls']} model calls, median {fmt(t['median_seconds'])} s per call. "
        f"Views of the {' / '.join(ov['detects_something']['strata'])} strata with an empty result: "
        f"{ov['detects_something']['empty_results']} of {ov['detects_something']['views']}.</p>"
    )


def render_html(report) -> str:
    m, d, p, f = report["model"], report["data"], report["provenance"], report["families"]
    title = f"Evaluation report: {m['name']}"
    body = [
        f"<h1>{_e(title)}</h1>",
        f"<p class='sub'>{_e(report['schema'])} {_e(report['schema_version'])} &middot; commit "
        f"{_e((p.get('git_commit') or 'unknown')[:10])}{' (dirty)' if p.get('git_dirty') else ''} &middot; {_e(p['time'])}</p>",
        f"<p class='sub'>{_e(ci_units_text(report))}</p>",
        _table(
            ["model", "classes", "foreground", "object classes"],
            [[m["name"], ", ".join(m["classes"]), ", ".join(m["foreground"]), ", ".join(m["object_classes"]) or "-"]],
        ),
        f"<p>Data: {_e(d['source'])}; {d['n_views']} views, {d['n_stacks']} zoom stacks, {d['n_acquisitions']} acquisitions, "
        f"{d['n_donors']} donors. Splits: {_e(d['splits'])}. Levels: {_e(d['levels'])}.</p>",
        f"<div class='callout'>{_e(report['consistency_note'])}</div>",
        "<h2>Summary</h2>",
    ]
    rows = headline(report)
    body.append(
        _table(["family", "quantity", "value [95 % CI]", "n"], [[r["family"], r["what"], r["value"], r["n"]] for r in rows])
        if rows
        else "<p>No consistency family was run.</p>"
    )
    body.append(_overview_html(f.get("overview")))
    sections = {
        "scale": lambda x: _scale_html(x, m),
        "contrast": _contrast_html,
        "empty": _empty_html,
        "reference": _reference_html,
        "strata": _strata_html,
        "accuracy": _accuracy_html,
    }
    for k, fn in sections.items():
        if k in f:
            tag = "" if k == "accuracy" else " <span class='sub'>(consistency, not accuracy)</span>"
            body.append(f"<h2>{_e(FAMILY_TITLES[k])}{tag}</h2>")
            doc = {
                "scale": "Same physical center at several pyramid levels, compared in the region both views cover.",
                "contrast": "Monotone intensity maps on raw intensity (uint16-quantized) and added noise.",
                "empty": "Synthetic views with nothing to find, and the bank's heuristic empty stratum.",
                "reference": "Agreement with other pipelines. They share failure modes; agreement is not validation.",
                "strata": "Agreement with the bank's heuristic tissue strata (rules on a ~100 um grid, not annotations).",
                "accuracy": "Human or consensus labels only; cutoffs never chosen on the data they are reported on.",
            }[k]
            body.append(f"<p class='note'>{_e(doc)}</p>" + fn(f[k]))
    gates = report.get("gates")
    if gates:
        body.append("<h2>Registry gates (from this report)</h2>")
        body.append(
            _table(
                ["gate", "result", "numbers"],
                [
                    [k, "pass" if g.get("pass") else "fail", json.dumps({a: b for a, b in g.items() if a != "pass"})[:300]]
                    for k, g in gates.get("gates", {}).items()
                ],
            )
        )
    body.append("<h2>Limits</h2><ul>" + "".join(f"<li>{_e(n)}</li>" for n in report.get("notes", [])) + "</ul>")
    body.append(
        "<h2>Provenance and settings</h2><details><summary>JSON</summary><pre>"
        + _e(json.dumps(dict(provenance=p, settings=report.get("settings"), data=d, model=m), indent=1))
        + "</pre></details>"
    )
    return (
        "<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'><meta name='viewport' "
        "content='width=device-width,initial-scale=1'>"
        f"<title>{_e(title)}</title><style>{CSS}</style></head><body class='viz-root'>" + "".join(body) + "</body></html>\n"
    )


# ------------------------------------------------------------------------------------------------ registry gates


def load_gates(registry=None) -> dict:
    """Thresholds; by default those that allineate had for its models on December 29, 2026."""
    with open(registry or os.path.join(os.path.dirname(os.path.abspath(__file__)), "gates.json")) as f:
        g = json.load(f)
    return g.get("gates", g)


def gate_content(report, gates=None) -> dict:
    """The report in the per-model format of the gate file of allineate (see the module docstring)."""
    gates = gates or load_gates()
    f = report["families"]
    if any(f.get(k, {}).get("status") != "ok" for k in ("overview", "empty", "contrast", "scale")):
        missing = [k for k in ("overview", "empty", "contrast", "scale") if f.get(k, {}).get("status") != "ok"]
        raise ValueError(f"gate content needs the overview, empty, contrast and scale families (missing: {missing})")
    if "same_top" in (f["scale"].get("adjacent") or {}):
        raise ValueError("the registry gates are defined for dense outputs, not view classifiers")
    ov, em, co, sc = f["overview"], f["empty"], f["contrast"], f["scale"]
    ds = ov["detects_something"]
    nonempty = ds["views"] > 0 and ds["empty_results"] == 0
    kinds = gates["empty"].get("views", ["zeros", "flat", "dark", "saturated"])
    e_rows = [r for r in em["rows"] if r["source"] == "synthetic" and r["empty"] in kinds]
    e_max = max((r["fg"] for r in e_rows), default=None)
    names = gates["intensity"].get("transforms", list(co["transforms"]))
    c_rows = [r for r in co["rows"] if r["transform"] in names]
    ious = [r["gate_iou"] for r in c_rows if r.get("gate_iou") is not None]
    drs = [r["ratio"] for r in c_rows if not r["both_empty"]]
    lo, hi = gates["intensity"]["density_ratio"]
    l_rows = [r for r in sc["rows"] if r["adjacent"] and not r["both_empty"]]
    lrs = [r["ratio"] for r in l_rows]
    llo, lhi = gates["levels"]["density_ratio"]
    fin = [d for d in drs if d is not None]
    g = {
        "detects_something": {
            "pass": nonempty,
            "detail": f"{ds['views'] - ds['empty_results']} of {ds['views']} views of the "
            f"{' / '.join(ds['strata'])} strata have a non-empty result (anyzoom.checks)",
        },
        "empty": {
            "pass": e_max is not None and e_max <= gates["empty"]["max_foreground_fraction"],
            "worst_foreground_fraction": e_max,
            "threshold": gates["empty"]["max_foreground_fraction"],
            "views": len(e_rows),
        },
        "intensity": {
            "pass": bool(
                nonempty
                and ious
                and min(ious) >= gates["intensity"]["min_iou"]
                and all(d is not None and lo <= d <= hi for d in drs)
            ),
            "min_iou": min(ious) if ious else None,
            "density_ratio_range": [min(fin), max(fin)] if fin else None,
            "thresholds": {"min_iou": gates["intensity"]["min_iou"], "density_ratio": [lo, hi]},
            "excluded_both_empty": sum(r["both_empty"] for r in c_rows),
        },
        "levels": {
            "pass": bool(nonempty and lrs and all(r is not None and llo <= r <= lhi for r in lrs)),
            "ratios": lrs,
            "threshold": [llo, lhi],
            "pairs": [[r["a"], r["b"]] for r in l_rows],
            "excluded_both_empty": sum(r["adjacent"] and r["both_empty"] for r in sc["rows"]),
        },
    }
    d = report["data"]
    return clean(
        {
            "strip": f"anyzoom.checks on {d['source']} ({d['n_views']} views, {d['n_acquisitions']} acquisitions)",
            "views": [],
            "gates": g,
            "cpu_seconds_per_view_python": ov["timing"]["median_seconds"],
            "pass": all(x["pass"] for x in g.values()),
            "source": "anyzoom.checks",
            "report_schema": f"{report['schema']} {report['schema_version']}",
            "git_commit": report["provenance"].get("git_commit"),
        }
    )


def merge_gate_content(path, model_id, entry) -> None:
    """Write ``entry`` as ``content.json[model_id]`` (other models untouched)."""
    data = {}
    if os.path.exists(path):
        with open(path) as f:
            data = json.load(f)
    data[model_id] = entry
    with open(path, "w") as f:
        f.write(json.dumps(data, indent=1, default=float) + "\n")
