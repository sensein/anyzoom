"""Draw by hand: allineate driven through a browser, with places given in the image and not in pixels of the screen.

    with Annotator(site="build/site") as a:
        a.open(sample="105", stain="YO")
        a.go(z, y, x, um_per_px=20)              # um from the first voxel of the slab
        a.look("wide.png")
        a.label("dentate gyrus granule cell layer", "UBERON:0005381")
        shape = a.draw([(y, x), ...], kind="polygon")
        a.move_vertex(shape, 3, (y, x)); a.undo()
        a.export("labels.json"); a.save("project.json")

`site` is an assembled site of sensein/allineate (its scripts/assemble_pages.sh); an address works as well. Shapes are drawn
with the mouse, as a person draws them, and read back from the page: `draw` fails if a vertex landed farther than a pixel and a
half from where it was meant to. Their author is "AI agent". Nothing is uploaded; the page only reads from the archive. Needs
the Python package playwright and a Chromium for it.
"""

# ruff: noqa: E501  (the code that runs in the page)
from __future__ import annotations

import functools
import http.server
import json
import re
import threading
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np

from ..heldout import HeldOut

AUTHOR = "AI agent"
FLAGS = ["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"]
AXES = ("z", "y", "x")
# The painted classes of allineate for terms of an ontology: its label set and class. Everything else is `unknown` there, and its name and
# term say what it is. A class must never be a guess: it goes into every export.
CLASSES = {
    "UBERON:0000479": ("tissue", 4),
    "UBERON:0000956": ("regions", 5),
    "UBERON:0002316": ("regions", 6),
    "UBERON:0005390": ("layers", 7),
    "UBERON:0005391": ("layers", 8),
    "UBERON:0005392": ("layers", 9),
    "UBERON:0005393": ("layers", 10),
    "UBERON:0005394": ("layers", 11),
    "UBERON:0005395": ("layers", 12),
}
UNKNOWN_CLASS = ("regions", 254)
UUID = "[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}"
UI_KEYS = set(
    "sub stain sample session mode strip even seams alpha model exp depth diam auto app annotate ch".split()
)  # what allineate writes into a link about its controls; `image`, an image of another dandiset, is left out

# In the frame of the viewer: the matrix from pixels around the middle of the panel to x, y, z in voxels of level 0.
_PANEL = """() => { const v = window.viewer, p = [...v.display.panels].filter((q) => q.sliceView && q.element.getBoundingClientRect().width > 100)[0];
  if (!p) return null; const b = p.element.getBoundingClientRect(), q = p.sliceView.projectionParameters.value, s = v.navigationState.pose.displayDimensions.value;
  const names = Array.from(v.coordinateSpace.value.names); return { box: [b.left, b.top, b.width, b.height], m: Array.from(q.invViewMatrix), dims: Array.from(s.displayDimensionIndices).map((i) => names[i]) }; }"""


def _texts(v):
    """Every text in decoded JSON, keys included."""
    if isinstance(v, dict):
        for k, q in v.items():
            yield k
            yield from _texts(q)
    elif isinstance(v, list):
        for q in v:
            yield from _texts(q)
    elif isinstance(v, str):
        yield v


class _Quiet(http.server.SimpleHTTPRequestHandler):
    extensions_map = {
        **http.server.SimpleHTTPRequestHandler.extensions_map,
        ".js": "text/javascript",
        ".mjs": "text/javascript",
        ".wasm": "application/wasm",
        ".json": "application/json",
    }

    def log_message(self, *args):
        pass


class Annotator:
    def __init__(self, site: str, chromium: str | None = None, size=(2544, 1100), timeout_s: float = 180):
        self.site, self.chromium, self.size, self.ms = str(site), chromium, size, timeout_s * 1000
        self.problems: list[str] = []
        self._label: dict | None = None

    def __enter__(self) -> Annotator:
        from playwright.sync_api import sync_playwright

        self.server = None
        if not self.site.startswith("http"):
            handler = functools.partial(_Quiet, directory=self.site)
            self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
            threading.Thread(target=self.server.serve_forever, daemon=True).start()
            self.site = f"http://127.0.0.1:{self.server.server_port}/"
        self._pw = sync_playwright().start()
        self.browser = self._pw.chromium.launch(headless=True, args=FLAGS, executable_path=self.chromium)
        self.page = self.browser.new_page(viewport={"width": self.size[0], "height": self.size[1]}, accept_downloads=True)
        self.page.set_default_timeout(self.ms)
        self.page.on("pageerror", lambda e: self.problems.append(str(e)[:300]))
        self.page.on("dialog", lambda d: d.accept())
        return self

    def __exit__(self, *exc) -> None:
        self.browser.close()
        self._pw.stop()
        if self.server:
            self.server.shutdown()

    # --- the page
    @property
    def frame(self):
        return next(f for f in self.page.frames if "/ng/index.html" in f.url)

    def _trace(self, code: str, arg=None):
        return self.page.evaluate("(a) => { const t = window.__shell.hook().trace; " + code + " }", arg)

    def _until(self, code: str, arg=None, seconds: float = 120) -> None:
        self.page.wait_for_function(
            "(a) => { const t = window.__shell.hook().trace; " + code + " }", arg=arg, timeout=seconds * 1000
        )

    def _set(self, selector: str, value) -> None:
        self.page.wait_for_function("(s) => { const e = document.querySelector(s); return e && !e.disabled; }", arg=selector)
        self.page.evaluate(
            """([s, v]) => { const e = document.querySelector(s); if (e.type === 'checkbox') e.checked = !!v; else e.value = String(v);
          for (const t of ['input', 'change']) e.dispatchEvent(new Event(t, { bubbles: true })); }""",
            [selector, value],
        )

    def _assets(self) -> dict[str, dict]:
        """The strips that the site lists, by zarr id: subject, sample and stain of each."""
        with urllib.request.urlopen(urllib.parse.urljoin(self.site, "assets.json"), timeout=60) as f:
            return {a["zarr"]: a for a in json.load(f)}

    @staticmethod
    def _allowed(sub: str, sample: str, stain: str = "YO") -> None:
        for v in (sub, sample, stain):
            if not isinstance(v, (str, int)) or not re.fullmatch(r"[A-Za-z0-9]+", str(v)):
                raise ValueError(f"not a name of a subject, sample or stain: {v!r}")
        path = f"sub-{sub}/ses-1/micr/sub-{sub}_ses-1_sample-{sample}_stain-{stain}_run-1_SPIM.ome.zarr"
        if entry := HeldOut.load().find("000108", path):
            raise PermissionError(f"sub-{sub} sample {sample} is held out ({entry.id}: {entry.reason})")

    def check_link(self, link: str) -> str:
        """The link, if it has the narrow form of one that this site copies. Everything else is refused, also what the page might take.

        It is the address of the site, with `app` at most before the `#`, and one `s=` after it: JSON without repeated keys, that names
        a slab, and whose layers read strips of that slab or hold outlines.
        """
        head, _, state = link.partition("#")
        if not re.fullmatch(re.escape(self.site) + r"(index\.html)?(\?app=[a-z]+)?", head):
            raise ValueError(
                f"a link must lead to {self.site}, with nothing but `app` before the #: open a slab by its name instead"
            )
        if not re.fullmatch(r"s=(?:[A-Za-z0-9\-_.!~*'(),:;@$/?\[\]{}]|%[0-9A-Fa-f]{2})+", state):
            raise ValueError("a link must hold one part after the #, `s=` and the encoded view")

        def once(pairs):
            if len({k for k, _ in pairs}) != len(pairs):
                raise ValueError("a key appears twice in the link")
            return dict(pairs)

        view = json.loads(urllib.parse.unquote(state[2:], errors="strict"), object_pairs_hook=once)
        if (
            not isinstance(view, dict)
            or set(view) - {"v", "ui", "ng"}
            or not all(isinstance(view.get(k), dict) for k in ("ui", "ng"))
        ):
            raise ValueError("the link does not hold a view of a slab")
        ui, ng = view["ui"], view["ng"]
        if extra := set(ui) - UI_KEYS:
            raise ValueError(f"unknown choices in the link: {sorted(extra)}")
        self._allowed(ui.get("sub"), ui.get("sample"), ui.get("stain"))
        layers = ng.get("layers")
        if not isinstance(layers, list) or not all(
            isinstance(q, dict) and q.get("type") in ("image", "annotation") for q in layers
        ):
            raise ValueError("only images and outlines may be in a link")
        virtual = re.compile("precomputed://" + re.escape(self.site) + rf"virtual/(?:[0-9a-f]{{32}}/)?slab/({UUID}(?:\+{UUID})*)")
        strip = re.compile(rf"zarr://https://dandiarchive\.s3\.amazonaws\.com/zarr/({UUID})/")
        ids = set()
        for text in _texts(view):
            if m := virtual.fullmatch(text) or strip.fullmatch(text) or re.fullmatch(f"({UUID})", text):
                ids |= set(m[1].split("+"))
            elif text != "local://annotations" and ("://" in text or re.search(UUID, text, re.I)):
                raise ValueError(f"a source that is not a strip of a slab: {text[:80]}")
        listed = self._assets()
        for i in ids:
            if i not in listed:
                raise ValueError(f"the site does not list {i}")
            a = listed[i]
            self._allowed(a["sub"], a["sample"])
            if (a["sub"], str(a["sample"])) != (ui["sub"], str(ui["sample"])):
                raise ValueError(f"the link names sample {ui['sample']} and reads sample {a['sample']}")
        return link

    def open(self, sample: str = "", stain: str = "", sub: str = "MITU01", link: str | None = None) -> None:
        """A slab by its name, or a link that this site copied. Held-out tissue is refused before the page loads."""
        if link:
            url = self.check_link(link)
        else:
            self._allowed(sub, sample, stain)
            url = f"{self.site}?app=workbench&sub={sub}&stain={stain}&sample={sample}"
        self.page.goto(url)
        self.page.wait_for_function(
            "() => { const h = window.__shell && window.__shell.hook(); return !!(h && h.ready && h.trace); }"
        )
        self.frame.wait_for_function("() => (window.viewer.state.toJSON().layers || []).some((l) => l.type === 'image')")
        at = self.page.evaluate("() => (window.__shell.current || {}).at || {}")
        self._allowed(at.get("sub", ""), at.get("sample", ""))
        if not link and (at["sub"], at["sample"], at["stain"]) != (
            sub,
            str(sample),
            stain,
        ):  # the page falls back to another slab
            raise LookupError(f"the site has no sub-{sub} sample {sample} {stain}, and showed {at['sample']} {at['stain']}")
        self.page.wait_for_timeout(1500)
        self._one_panel()
        self._set("#trace-annotator", AUTHOR)
        self._set("#trace-on", True)
        self.voxel = self._voxel()

    def _one_panel(self) -> None:
        """One view along z that stays. The page may put its own layout of four views back, also a moment after a shape is drawn, and
        a place on the screen is wrong from then on."""
        still = 0
        for _ in range(40):
            if self.frame.evaluate("() => [...window.viewer.display.panels].filter((p) => p.sliceView).length") == 1:
                still += 1
                if still == 3:
                    return
            else:
                still = 0
                self.frame.evaluate(
                    "() => { window.viewer.layout.restoreState('xy'); window.viewer.showAxisLines.restoreState(false); }"
                )
            self.page.wait_for_timeout(250)
        raise RuntimeError("the viewer did not stay at one view")

    def _voxel(self) -> np.ndarray:
        """Size of a voxel of level 0 (z, y, x) in um, from the coordinate space of the viewer."""
        d = self.frame.evaluate("() => window.viewer.state.toJSON().dimensions")
        return np.array([d[a][0] * (1e6 if d[a][1] == "m" else 1.0) for a in AXES])

    def go(self, z: float, y: float, x: float, um_per_px: float | None = None) -> None:
        """Middle of the view in um from the first voxel of the slab; `um_per_px` sets the zoom."""
        self._one_panel()
        at = np.array([z, y, x]) / self.voxel
        self.frame.evaluate(
            """([p, s]) => { const v = window.viewer, n = Array.from(v.coordinateSpace.value.names);
          v.position.restoreState(n.map((k) => p[k])); if (s) v.crossSectionScale.restoreState(s); }""",
            [dict(zip(AXES, at.tolist())), None],
        )
        if um_per_px:
            for _ in range(3):  # the unit of the scale depends on the axes, so it is measured
                now = self.frame.evaluate("() => window.viewer.crossSectionScale.value")
                have = self._um_per_px()
                self.frame.evaluate("(s) => window.viewer.crossSectionScale.restoreState(s)", now * um_per_px / have)
                self.page.wait_for_timeout(100)

    def _panel(self) -> dict:
        p = self.frame.evaluate(_PANEL)
        frame = self.page.query_selector("#ng").bounding_box()
        m = np.array(p["m"]).reshape(4, 4).T
        order = [p["dims"].index(a) for a in AXES]
        middle = np.array([frame["x"] + p["box"][0] + p["box"][2] / 2, frame["y"] + p["box"][1] + p["box"][3] / 2])
        return {"m": m[order, :2], "at": m[order, 3], "middle": middle, "box": p["box"], "frame": frame}

    def _um_per_px(self) -> float:
        return float(np.linalg.norm(self._panel()["m"][:, 0] * self.voxel))

    def view(self) -> dict:
        """What is on screen: middle (z, y, x) in um, um per pixel, and height and width of the panel in um."""
        p, s = self._panel(), self._um_per_px()
        return {"middle_um": (p["at"] * self.voxel).tolist(), "um_per_px": s, "size_um": [p["box"][3] * s, p["box"][2] * s]}

    def to_screen(self, points_um) -> np.ndarray:
        """Pixels of the page for points (y, x) in um on the plane in view."""
        p = self._panel()
        d = np.atleast_2d(np.asarray(points_um, float)) / self.voxel[1:] - p["at"][1:]
        return p["middle"] + d @ np.linalg.inv(p["m"][1:]).T

    def to_image(self, points_px) -> np.ndarray:
        p = self._panel()
        return (p["at"][1:] + (np.atleast_2d(np.asarray(points_px, float)) - p["middle"]) @ p["m"][1:].T) * self.voxel[1:]

    def settle(self, seconds: float = 60) -> None:
        """Wait until the chunks in view are loaded."""
        try:
            self.frame.wait_for_function(
                "() => { const v = window.viewer; return !v.isReady || v.isReady(); }", timeout=seconds * 1000
            )
        except Exception as e:  # a slow network leaves a coarser picture, which is still a picture
            self.problems.append(f"view not complete after {seconds} s: {type(e).__name__}")
        self.page.wait_for_timeout(500)

    def look(self, path: str | Path | None = None, whole_page: bool = False) -> bytes:
        self._one_panel()
        self.settle()
        if whole_page:
            return self.page.screenshot(path=path)
        p = self._panel()
        f, b = p["frame"], p["box"]
        return self.page.screenshot(path=path, clip={"x": f["x"] + b[0], "y": f["y"] + b[1], "width": b[2], "height": b[3]})

    def window(self, lo: float, hi: float, layer: int = 0) -> None:
        """The intensities shown as black and white, in the image's own units. Only the controls of this one layer change: a new
        state for the whole viewer breaks its layout once a shape is drawn."""
        done = self.frame.evaluate(
            """([lo, hi, k]) => { const m = window.viewer.layerManager.managedLayers.filter((q) => q.layer && q.layer.toJSON().type === 'image')[k];
          const c = m && m.layer.shaderControlState; if (!c) return null; const log = (v) => Math.log(v + 1);
          c.restoreState({ ...(c.toJSON() || {}), lo: log(lo), hi: log(hi) }); return c.toJSON() || {}; }""",
            [lo, hi, layer],
        )
        if done is None:
            raise LookupError(f"no image layer {layer} with a window")

    # --- labels and shapes
    def label(self, name: str, term: str | None = None, task: str | None = None, cls: int | None = None) -> None:
        """What the next shapes are: a term of an ontology, or plain text. The painted class follows from the term where
        allineate has one, and is `unknown` otherwise. Give `task` and `cls` together to choose it."""
        if (task is None) != (cls is None):
            raise ValueError("give `task` and `cls` together")
        task, cls = CLASSES.get(term, UNKNOWN_CLASS) if cls is None else (task, cls)
        self._set("#trace-task", task)
        self._set("#trace-cls", cls)
        lab = {"source": "text", "text": name, "class": cls}
        if term:
            lab |= {
                "source": "ontology",
                "term": term,
                "ontology": term.split(":")[0].lower(),
                "iri": "http://purl.obolibrary.org/obo/" + term.replace(":", "_"),
            }
        self._label = lab
        self._trace("t.set({ label: a });", lab)
        if (self._trace("return t.options().label;") or {}).get("text") != name:
            raise ValueError(f"the page refused the label {lab}")

    def draw(self, points_um, kind: str = "polygon", fill: bool = False, tolerance_px: float = 1.5) -> str:
        """A shape through points (y, x) in um on the plane in view; the id of the shape."""
        if self._label is None:
            raise ValueError("say what it is first: `label`")
        if fill and self._label["class"] == UNKNOWN_CLASS[1]:
            raise ValueError(f"allineate has no class for {self._label['text']}: draw it without a fill, or give a class")
        self._set("#trace-simplify", 0)
        self._set("#trace-fill", fill)
        self._set("#trace-tool", kind)
        self._until("const o = t.options(); return o.on && o.tool === a;", kind, 10)
        self._one_panel()
        px = self.to_screen(points_um)
        b, f = self._panel()["box"], self._panel()["frame"]
        lo = np.array([f["x"] + b[0], f["y"] + b[1]])
        if (px < lo + 2).any() or (px > lo + [b[2], b[3]] - 2).any():
            raise ValueError("a point lies outside the view: move or zoom out first")
        self._trace("t.set({ label: a });", self._label)  # a control of the page puts its own label back when it changes
        before = self._trace("return { rev: t.rev, ids: t.shapes().map((s) => s.id) };")
        mouse = self.page.mouse
        if kind == "freehand":
            mouse.move(*px[0])
            mouse.down()
            for p in px[1:]:
                mouse.move(*p, steps=3)
            mouse.up()
        else:
            for i, p in enumerate(px):
                mouse.click(*p)
                self._until("return t.info().placing >= a;", i + 1, 10)
            self.page.keyboard.press("Enter")
        self._until("return t.rev > a;", before["rev"], 180)
        new = [s for s in self.shapes() if s["id"] not in before["ids"]]
        if len(new) != 1:
            raise RuntimeError(f"expected one new shape, found {len(new)}: {self._trace('return t.status;')}")
        if (new[0]["label"]["text"], new[0]["cls"]) != (self._label["text"], self._label["class"]):
            self.undo()
            raise RuntimeError(f"the shape got the label {new[0]['label']} and the class {new[0]['cls']}")
        got, want = self.vertices(new[0]), np.asarray(points_um, float)
        if kind != "freehand":
            off = np.linalg.norm(got - want, axis=1).max() / self._um_per_px() if len(got) == len(want) else np.inf
            if off > tolerance_px:
                self.undo()
                raise RuntimeError(f"the shape landed {off:.1f} pixels from where it was meant to")
        return new[0]["id"]

    def shapes(self) -> list[dict]:
        return self._trace("return t.shapes();")

    def vertices(self, shape: dict | str) -> np.ndarray:
        """Vertices (y, x) of a shape in um."""
        s = shape if isinstance(shape, dict) else next(q for q in self.shapes() if q["id"] == shape)
        g = self._trace("const g = t.info().grid; return { off: g.off, vs: g.vs };")
        return (np.asarray(s["vertices"], float) + 0.5) * np.array(g["vs"])[1:] + np.array(g["off"])[1:] * self.voxel[1:]

    def select(self, shape: str) -> None:
        self._set("#trace-tool", "edit")
        self._trace("t.select(a);", shape)

    def move_vertex(self, shape: str, index: int, to_um) -> None:
        """Drag a vertex, as a person does."""
        self.select(shape)
        a, b = self.to_screen([self.vertices(shape)[index], to_um])
        rev = self._trace("return t.rev;")
        self.page.mouse.move(*a)
        self.page.mouse.down()
        self.page.mouse.move(*b, steps=6)
        self.page.mouse.up()
        self._until("return t.rev > a;", rev, 60)

    def undo(self) -> bool:
        return self._trace("return t.undo();")

    def redo(self) -> bool:
        return self._trace("return t.redo();")

    def load(self, path: str | Path) -> dict:
        """Labels from a file, as a reference. The page does not let anyone edit them: see `redraw`."""
        return self._trace("return t.loadJson(a);", Path(path).read_text())

    def redraw(self, path: str | Path) -> list[str]:
        """The shapes of a label file drawn again as shapes of this session, which can be edited. They must lie in the view."""
        out = []
        for a in json.loads(Path(path).read_text())["annotations"]:
            g = a.get("geometry", {})
            points = g.get("vertices_um") or [p[-2:] for p in g.get("points_um", [])]
            if not points:
                continue
            lab = a["label"]
            self.label(lab["text"], lab.get("term"))
            out.append(self.draw(points, a["properties"]["kind"], a["properties"].get("fill", False)))
        return out

    def export(self, path: str | Path) -> dict:
        """The labels as a file of allineate (docs/labels/SCHEMA.md there), with every shape and its label."""
        text = self._trace("const m = t.mark(); return t.exportJson().then((x) => { t.saved(m); return x; });")
        Path(path).write_text(text)
        return json.loads(text)

    def save(self, path: str | Path) -> None:
        """The whole session as a project file."""
        with self.page.expect_download(timeout=self.ms) as got:
            self.page.evaluate("() => document.querySelector('#proj-save').click()")
            for _ in range(20):  # the page may first show what the file will hold
                self.page.wait_for_timeout(500)
                self.page.evaluate("""() => { const b = [...document.querySelectorAll('button')].find((e) => e.offsetParent && /^(Save|Export|Download)\\b.*(name|project|AI agent)/i.test(e.textContent)
                  && e.id !== 'proj-save'); if (b) b.click(); }""")
                break
        got.value.save_as(path)
