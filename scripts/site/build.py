"""The website of records/ as plain HTML: `uv run python scripts/site/build.py --out _site`.

It shows the records and adds nothing: every number on a page comes from a record. Needs only the base install.
"""

# ruff: noqa: E501  (HTML is easier to read in long lines)
from __future__ import annotations

import argparse
import re
import shutil
import subprocess
from html import escape
from pathlib import Path

from anyzoom.records import GROUPS, KINDS, REPO, TIMING, check, load

HERE = Path(__file__).parent
ROOT = HERE.parents[1]
PAGES = (
    ("index", "Overview"),
    ("experiments", "Experiments"),
    ("results", "Results"),
    ("decisions", "Decisions"),
    ("tips", "Tips and tricks"),
    ("credits", "Credits"),
)
MEANING = {
    "planned": "no start is reported in the issues yet",
    "running": "started, no outcome is recorded yet",
    "done": "finished",
    "stopped": "ended before its planned length",
}


def t(x) -> str:
    """Text with `code` and nothing else."""
    return re.sub(r"`([^`]+)`", r"<code>\1</code>", escape(str(x)))


def items(xs, cls: str = "") -> str:
    xs = list(xs)
    return f'<ul class="{cls}">' + "".join(f"<li>{x}</li>" for x in xs) + "</ul>" if xs else ""


def link(x: dict) -> str:
    return f'<a href="{escape(x["url"])}">{t(x["text"])}</a>'


def badge(status: str) -> str:
    return f'<span class="badge {escape(status)}">{escape(status)}</span>'


def cell(html: str) -> str:
    return f'<td class="date">{html}</td>' if re.match(r"\d{4}-\d\d-\d\d", html) else f"<td>{html}</td>"


def table(columns: list, rows: list[list[str]], attrs: str = "") -> str:
    """Cells are HTML already. The first column heads its row."""
    head = "".join(f'<th scope="col">{c}</th>' for c in columns)
    body = "".join(f'<tr{r[0]}><th scope="row">{r[1]}</th>' + "".join(cell(c) for c in r[2:]) + "</tr>" for r in rows)
    return f'<div class="wide"><table{attrs}><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def facts(pairs) -> str:
    return '<dl class="facts">' + "".join(f"<dt>{k}</dt><dd>{v}</dd>" for k, v in pairs if v) + "</dl>"


def number(x) -> str:
    return f"{x:,}" if isinstance(x, int) else str(x)


class Site:
    def __init__(self, root: Path, commit: str):
        self.root, self.commit, r = root, commit, load(root)
        self.exp, self.res, self.dec, self.tips, self.credits = (
            r[k] for k in ("experiments", "results", "decisions", "tips", "credits")
        )

    # links between records
    def e(self, i: str, up: str) -> str:
        return f'<a href="{up}experiments/{i}.html">{t(self.exp[i]["title"])}</a>'

    def r(self, i: str, up: str) -> str:
        return f'<a href="{up}results.html#{i}">{t(self.res[i]["title"])}</a>'

    def d(self, i: str, up: str) -> str:
        return f'<a href="{up}decisions.html#{i}">{t(self.dec[i]["title"])}</a>'

    def any(self, i: str, up: str) -> str:
        return next(f(i, up) for known, f in ((self.res, self.r), (self.exp, self.e), (self.dec, self.d)) if i in known)

    def newest(self, records: dict) -> list[str]:
        return sorted(sorted(records), key=lambda i: str(records[i]["date"]), reverse=True)

    def source(self, kind: str, i: str) -> str:
        return f'<a href="{REPO}/blob/{self.commit}/records/{kind}/{i}.yaml">Record</a>'

    def page(self, name: str, title: str, body: str, up: str = "") -> str:
        nav = "".join(f'<a href="{up}{p}.html"{" aria-current=page" if p == name else ""}>{label}</a>' for p, label in PAGES)
        return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="light dark">
<title>{escape(title)} | anyzoom</title>
<link rel="stylesheet" href="{up}style.css">
<script src="{up}filter.js" defer></script>
</head>
<body>
<a class="skip" href="#main">Skip to the text</a>
<header><div class="in"><a class="brand" href="{up}index.html">anyzoom</a><nav aria-label="Pages">{nav}</nav></div></header>
<main id="main" class="in">
<h1>{escape(title)}</h1>
{body}
</main>
<footer><div class="in">Made from the files in <a href="{REPO}/tree/{self.commit}/records">records/</a> of
<a href="{REPO}">sensein/anyzoom</a> at commit <code>{self.commit[:8]}</code>. The files are the source. Times are UTC.</div></footer>
</body>
</html>
"""

    # pieces
    def result(self, i: str, up: str, h: int = 2) -> str:
        """All of one result: numbers, what they show, their limits, and the way back and on."""
        r = self.res[i]
        tables = [x for x in [r.get("table"), *(r.get("tables") or [])] if x]
        scale = facts(
            [
                ("Floor", t(r.get("floor") or "")),
                ("Ceiling", t(r.get("ceiling") or "")),
                ("Prevalence", t(r.get("prevalence") or "")),
            ]
        )
        fig = ""
        if r.get("figure"):
            src = up + "figures/" + Path(r["figure"]).name
            fig = (
                f'<figure><a href="{src}"><img src="{src}" alt="{escape(r["figure_text"])}" loading="lazy"></a>'
                f"<figcaption>{t(r['figure_text'])}</figcaption></figure>"
            )
        after = [d for d in self.newest(self.dec) if i in (self.dec[d].get("based_on") or [])]
        gone = f'<p class="note">Replaced by {self.r(r["replaced_by"], up)}.</p>' if r.get("replaced_by") else ""
        return f"""<article class="card" id="{i}">
<h{h}>{t(r["title"])}</h{h}>
<p class="meta">{r["date"]} · {t(KINDS[r["kind"]])} · {badge(r["status"])}</p>{gone}
<p>{t(r["short"])}</p>
{"".join(table([t(c) for c in x["columns"]], [["", *map(t, row)] for row in x["rows"]]) for x in tables)}
{"".join(f'<p class="note">{t(n)}</p>' for n in r.get("notes") or [])}
{scale if r["kind"] == "labels" else ""}{fig}
{f"<h{h + 1}>What it shows</h{h + 1}>" + items(map(t, r["shows"])) if r.get("shows") else ""}
<h{h + 1}>Limits</h{h + 1}>{items(map(t, r["limits"]))}
{
            facts(
                [
                    ("Experiment", self.e(r["experiment"], up)),
                    ("What the rule says", t(r.get("follows") or "")),
                    ("Decisions that followed", items([self.d(d, up) for d in after]) or "none recorded"),
                    ("Sources", items(map(link, r["links"]), "row") + self.source("results", i)),
                ]
            )
        }
</article>"""

    def runs(self, runs: list[dict]) -> str:
        """The runs of an experiment: what is equal in all of them once, what differs in a table, every hash in full."""

        def flat(r: dict) -> dict:
            d, h, enc = r["data"], r["hardware"], r["encoder"]
            return {
                **{k: v for k, v in r["settings"].items()},
                "seed": r["seed"],
                "crops planned": r["samples_planned"],
                "commit": r["commit"],
                "uncommitted changes": r["uncommitted_changes"],
                "GPU": f"{h.get('gpus', 1)} x {h.get('gpu', 'not recorded')}",
                "CPU": h.get("cpu", "not recorded"),
                "PyTorch": h.get("torch", "not recorded"),
                "encoder parameters": enc.get("parameters"),
                "data list": d["list"],
                "data list, SHA-256": d["sha256"],
                **{
                    k.replace("_", " ").replace(" sha256", ", SHA-256"): v
                    for k, v in d.items()
                    if k not in ("list", "sha256", "datasets")
                },
                "data": "; ".join(
                    f"{n} ({v['modality']}): {v['blocks']:,} blocks of {', '.join(v['specimens'])}"
                    for n, v in d["datasets"].items()
                ),
            }

        def show(k: str, v) -> str:
            if k == "commit":
                return f'<a href="{REPO}/tree/{v}"><code>{v}</code></a>'
            v = {True: "yes", False: "no", None: "not recorded"}.get(v, v) if isinstance(v, bool | None) else v
            return f"<code>{v}</code>" if "SHA" in k else t(number(v))

        rows = [flat(r) for r in runs]
        keys = list(dict.fromkeys(k for r in rows for k in r))
        differ = [k for k in keys if len({repr(r.get(k)) for r in rows}) > 1]
        out = []
        for r, f in zip(runs, rows):
            long = facts(
                [
                    ("Config hash", f"<code>{r['config_hash']}</code>"),
                    (
                        "Encoder, SHA-256",
                        f"<code>{r['encoder']['sha256']}</code>" if "sha256" in r["encoder"] else "no final encoder",
                    ),
                ]
            )
            out.append(
                [
                    "",
                    f"<code>{t(r['name'])}</code>",
                    *(show(k, f.get(k)) for k in differ),
                    t(r["state"]),
                    number(r.get("samples_at_last_validation", "none")),
                    r.get("started", ""),
                    r.get("finished", ""),
                    str(r.get("starts", "")),
                    f"<details><summary>Hashes</summary>{long}</details>",
                ]
            )
        same = facts([(t(k), show(k, rows[0][k])) for k in keys if k not in differ])
        what = "The run" if len(runs) == 1 else f"The {len(runs)} runs"
        return (
            f"<h2>{what}</h2>"
            + table(["Run", *map(t, differ), "State", "Crops at the last validation", "Started", "Finished", "Starts", ""], out)
            + ("<h3>Settings, code, data and hardware</h3>" if len(runs) == 1 else "<h3>The same in all runs</h3>")
            + same
        )

    def experiment(self, i: str) -> str:
        x, up = self.exp[i], "../"
        res = [r for r in reversed(self.newest(self.res)) if self.res[r]["experiment"] == i]
        dec = [d for d in reversed(self.newest(self.dec)) if i in (self.dec[d].get("about") or []) or set(res) & set(self.dec[d].get("based_on") or [])]
        rule = x["rule"]
        about = facts(
            [
                (
                    "Config",
                    items(
                        [
                            f'<a href="{REPO}/blob/{self.commit}/{c}"><code>{c}</code></a>'
                            if (self.root / c).is_file()
                            else f"<code>{escape(c)}</code>"
                            for c in x.get("configs") or []
                        ]
                    ),
                ),
                ("Code", re.sub(r"\b([0-9a-f]{40})\b", rf'<a href="{REPO}/tree/\1"><code>\1</code></a>', t(x.get("code") or ""))),
                ("Data", t(x.get("data") or "")),
                ("Hardware", t(x.get("hardware") or "")),
                ("Encoder", t(x.get("encoder") or "")),
                ("Builds on", items([self.e(e, up) for e in x.get("started_from") or []])),
            ]
        )
        body = f"""<p class="meta">{badge(x["status"])} {MEANING[x["status"]]} · {x["date"]} · {self.source("experiments", i)}</p>
<p class="lead">{t(x.get("summary") or "")}</p>
<h2>Question</h2><p>{t(x["question"])}</p>
<h2>Rule fixed before the run</h2><p>{t(rule["text"])}</p>
<p class="meta">Fixed: {t(rule["fixed"])}. <a href="{escape(rule["url"])}">Where it is written</a></p>
<h2>{"Results" if len(res) != 1 else "Result"}</h2>
{"".join(self.result(r, up, 3) for r in res) or "<p>No result is recorded yet.</p>"}
<h2>Decisions about it</h2>{items([f'{self.d(d, up)} <span class="meta">{self.dec[d]["date"]}, {TIMING[self.dec[d]["timing"]]}</span>' for d in dec]) or "<p>None recorded.</p>"}
<h2>Set-up</h2>{about}
{self.runs(x["runs"]) if x.get("runs") else ""}
{"<h2>Notes</h2>" + items(map(t, x["notes"])) if x.get("notes") else ""}
<h2>Sources</h2>{items(map(link, x["links"]))}"""
        return self.page("experiments", x["title"], body, up)

    def decision(self, i: str) -> str:
        d = self.dec[i]
        old = [o for o in self.dec if self.dec[o].get("replaced_by") == i]
        return f"""<article class="card" id="{i}" data-status="{d["status"]}">
<h2>{t(d["title"])}</h2>
<p class="meta">{d["date"]} · {t(d["by"])} · {badge(d["status"])}{
            " by " + self.d(d["replaced_by"], "") if d.get("replaced_by") else ""
        }</p>
{
            facts(
                [
                    ("What", t(d["what"])),
                    ("Why", t(d["why"])),
                    ("Alternatives", t(d.get("alternatives") or "none in the public record")),
                    ("Made", TIMING[d["timing"]]),
                    ("Based on", items([self.any(b, "") for b in d.get("based_on") or []])),
                    ("About", items([self.e(e, "") for e in d.get("about") or []])),
                    ("Replaces", items([self.d(o, "") for o in old])),
                    ("Note", items(map(t, d.get("notes") or []))),
                    ("Sources", items(map(link, d["links"]), "row") + self.source("decisions", i)),
                ]
            )
        }
</article>"""

    # pages
    def index(self) -> str:
        front = [i for i in self.newest(self.res) if self.res[i].get("front") and self.res[i]["status"] == "valid"]
        by = {s: [i for i in self.exp if self.exp[i]["status"] == s] for s in MEANING}
        row = lambda i: f'{self.e(i, "")}<br><span class="meta">{t(self.exp[i].get("summary") or "")}</span>'  # noqa: E731
        body = f"""<p class="lead">anyzoom works toward a model that labels brain structures in an image from any sample and any imaging method, at any zoom.
The current experiments train it on light-sheet, MRI and HiP-CT images and test whether this training helps when few labels exist.</p>
<p>This site keeps the record: what was asked, which rule was fixed before, what was run on which code and data, what came out, and what was decided.</p>
<h2>What is known now</h2>
{items([f'{t(self.res[i]["short"])} <a href="results.html#{i}">Numbers and limits</a>' for i in front], "known")}
<h2>What is not known</h2>
{items([f'{t(self.exp[i]["question"])} <span class="meta">{self.e(i, "")}, {self.exp[i]["status"]}</span>' for i in ("gate-a",) if i in self.exp])}
<h2>What is running</h2>{items(map(row, by["running"])) or "<p>Nothing is recorded as running.</p>"}
<h2>What is planned</h2>{items([self.e(i, "") for i in by["planned"]]) or "<p>Nothing.</p>"}
<h2>Latest decisions</h2>
{items([f'{self.d(i, "")} <span class="meta">{self.dec[i]["date"]}</span>' for i in self.newest(self.dec)[:6]])}
<p><a href="decisions.html">All {len(self.dec)} decisions</a></p>"""
        return self.page("index", "anyzoom: what we ran, found and decided", body)

    def experiments(self) -> str:
        order = {s: n for n, s in enumerate(("running", "planned", "done", "stopped"))}
        rows = []
        for i in sorted(self.newest(self.exp), key=lambda i: order[self.exp[i]["status"]]):
            x = self.exp[i]
            res = [r for r in self.res if self.res[r]["experiment"] == i]
            rows.append(
                [
                    f' data-status="{x["status"]}"',
                    self.e(i, ""),
                    badge(x["status"]),
                    t(x["question"]),
                    items([self.r(r, "") for r in res]) or "none yet",
                    str(len(x.get("runs") or [])) if x.get("runs") else "",
                    str(x["date"])[:10],
                ]
            )
        words = "; ".join(f"<b>{s}</b>: {m}" for s, m in MEANING.items())
        return self.page(
            "experiments",
            "Experiments",
            f"<p>Failed and stopped runs are here too. {words}.</p>"
            + table(["Experiment", "Status", "Question", "Results", "Runs recorded", "Date"], rows, ' data-filter="experiments"'),
        )

    def results(self) -> str:
        rows = [
            ["", self.r(i, ""), t(self.res[i]["short"]), t(KINDS[self.res[i]["kind"]]), str(self.res[i]["date"])[:10]]
            for i in self.newest(self.res)
        ]
        return self.page(
            "results",
            "Results",
            "<p>Every result names its limits. A lower loss on hidden patches is not a score on labels. "
            "Agreement between two methods is not shown as accuracy.</p>"
            + table(["Result", "In short", "Kind", "Date"], rows)
            + "".join(self.result(i, "") for i in self.newest(self.res)),
        )

    def decisions(self) -> str:
        return self.page(
            "decisions",
            "Decisions",
            "<p>Newest first. A decision is never rewritten. If it changes, a new one replaces it.</p>"
            f'<div data-filter="decisions">{"".join(map(self.decision, self.newest(self.dec)))}</div>',
        )

    def tricks(self) -> str:
        out = [
            "<p>Short lessons from this project. <b>Measured</b>: a number shows it. <b>Experience</b>: it went wrong once, or a review found it, "
            "and nobody has measured how much it matters.</p>",
            '<p class="row">' + " · ".join(f'<a href="#{g.lower().replace(" ", "-")}">{g}</a>' for g in GROUPS) + "</p>",
        ]
        for g in GROUPS:
            out.append(f'<h2 id="{g.lower().replace(" ", "-")}">{g}</h2>')
            for i in (i for i in self.tips if self.tips[i]["group"] == g):
                x = self.tips[i]
                out.append(f"""<article class="card" id="{i}"><h3>{t(x["title"])}</h3><p class="meta">{badge(x["status"])}</p>
{facts([("Do", t(x["do"])), ("Why", t(x["why"])), ("When", t(x["applies"])), ("Shown by", items([*(self.any(r, "") for r in x.get("records") or []), *map(link, x["links"])]))])}
</article>""")
        return self.page("tips", "Tips and tricks", "\n".join(out))

    def thanks(self) -> str:
        c = self.credits
        out = [f'<p class="meta">Checked on {t(c["checked"])}</p>', "<h2>Data</h2>"]
        for g in c["data"]:
            out.append(f"<h3>{t(g['group'])}</h3>")
            for s in g["sets"]:
                who = s["contributors"]
                names = (
                    "; ".join(map(t, who))
                    if len(who) <= 10
                    else (
                        f"<details><summary>{'; '.join(map(t, who[:3]))} and {len(who) - 3} more</summary>{'; '.join(map(t, who))}</details>"
                    )
                )
                out.append(f"""<article class="card"><h4><a href="{escape(s["url"])}">{t(s["name"])}</a></h4>
{
                    facts(
                        [
                            ("Used for", t(s["used_for"])),
                            ("License", t(s["license"])),
                            ("Contributors", names or f'<a href="{escape(s["url"])}">See the dataset</a>'),
                            ("How to cite", f"<details><summary>Citation</summary>{t(s['cite'])}</details>"),
                            ("Paper", link(s["paper"]) if s.get("paper") else ""),
                            (
                                "Funding it names",
                                items(map(t, s.get("funding") or ["none in its public record"]))
                                if len(s.get("funding") or []) <= 4
                                else f"<details><summary>{len(s['funding'])} funders</summary>{items(map(t, s['funding']))}</details>",
                            ),
                        ]
                    )
                }</article>""")
        out.append("<h2>Software, models and methods</h2>")
        for g in c["software"]:
            out += [
                f"<h3>{t(g['group'])}</h3>",
                table(
                    ["Name", "Used for", "License", "How to cite"],
                    [
                        [
                            "",
                            f'<a href="{escape(s["url"])}">{t(s["name"])}</a>'
                            + (f' <span class="meta">{t(s["version"])}</span>' if s.get("version") else ""),
                            t(s["used_for"]),
                            t(s["license"]),
                            f'<a href="{escape(s["cite_url"])}">{t(s["cite"])}</a>' if s.get("cite_url") else t(s["cite"]),
                        ]
                        for s in g["items"]
                    ],
                ),
            ]
        p = c["people"]
        out += [
            f"<h2>People</h2><p>{t(p['note'])}</p>",
            items(
                [
                    f'<b>{t(x["name"])}</b> (<a href="https://github.com/{escape(x["github"])}">{t(x["github"])}</a>): {t(x["did"])}'
                    if x.get("name")
                    else f'<a href="https://github.com/{escape(x["github"])}">{t(x["github"])}</a>: {t(x["did"])}'
                    for x in p["list"]
                ]
            ),
            f"<h2>Funding</h2><p>{t(c['funding']['text'])}</p>",
            table(
                ["Project", "Title", "Award", "Institute"],
                [
                    ["", t(x["name"]), t(x["title"]), f'<a href="{escape(x["url"])}">{t(x["award"])}</a>', t(x["institute"])]
                    for x in c["funding"]["list"]
                ],
            ),
            f"<h2>AI assistance</h2><p>{t(c['ai'])}</p>",
            f"<h2>How to cite anyzoom</h2><p>{t(c['cite']['text'])}</p>"
            + facts(
                [("Citation", f'<a href="{REPO}/blob/{self.commit}/CITATION.cff"><code>CITATION.cff</code></a>'), ("Repository", f'<a href="{c["cite"]["url"]}">{c["cite"]["url"]}</a>'), ("License", t(c["cite"]["license"]))]
            ),
        ]
        return self.page("credits", "Credits", "\n".join(out))

    def write(self, out: Path) -> None:
        (out / "experiments").mkdir(parents=True, exist_ok=True)
        (out / "figures").mkdir(exist_ok=True)
        for name, make in (
            ("index", self.index),
            ("experiments", self.experiments),
            ("results", self.results),
            ("decisions", self.decisions),
            ("tips", self.tricks),
            ("credits", self.thanks),
        ):
            (out / f"{name}.html").write_text(make())
        for i in self.exp:
            (out / "experiments" / f"{i}.html").write_text(self.experiment(i))
        for f in ("style.css", "filter.js"):
            shutil.copy(HERE / f, out / f)
        for r in self.res.values():
            if r.get("figure"):
                shutil.copy(self.root / r["figure"], out / "figures")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", type=Path, default=Path("_site"))
    args = p.parse_args()
    if bad := check(ROOT):
        raise SystemExit("\n".join(bad))
    commit = subprocess.run(
        ["git", "-C", str(ROOT), "rev-parse", "HEAD"], check=True, capture_output=True, text=True
    ).stdout.strip()
    if args.out.exists():
        if any(args.out.iterdir()) and not (args.out / "filter.js").exists():
            raise SystemExit(f"{args.out} holds something else; name another directory")
        shutil.rmtree(args.out)
    Site(ROOT, commit).write(args.out)
    print(f"{args.out}: {sum(1 for _ in args.out.rglob('*.html'))} pages")


if __name__ == "__main__":
    main()
