"""Draw by hand: allineate driven through a browser, with places given in the image and not in pixels of the screen.

    with Annotator(site="build/site") as a:
        a.open(sample="105", stain="YO")
        a.go(z, y, x, um_per_px=20)              # um from the first voxel of the slab
        a.look("wide.png")
        a.label("dentate gyrus granule cell layer", "UBERON:0005381")
        shape = a.draw([(y, x), ...], kind="polygon")
        a.move_vertex(shape, 3, (y, x)); a.undo()
        a.export("labels.json"); a.save("project.json")

`site` is an assembled site of sensein/allineate (its scripts/assemble_pages.sh); an address works as well. Shapes are drawn with
the mouse, as a person draws them, and read back from the page: `draw` fails if a vertex landed farther than a pixel and a half
from where it was meant to. Their author is "AI agent". Nothing is uploaded; the page only reads from the archive.
Needs the Python package playwright and a Chromium for it.
"""

# ruff: noqa: E501  (the code that runs in the page)
from __future__ import annotations

import functools
import http.server
import json
import threading
from pathlib import Path

import numpy as np

AUTHOR = "AI agent"
FLAGS = ["--no-sandbox", "--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"]
AXES = ("z", "y", "x")

# In the frame of the viewer: the matrix from pixels around the middle of the panel to x, y, z in voxels of level 0.
_PANEL = """() => { const v = window.viewer, p = [...v.display.panels].filter((q) => q.sliceView && q.element.getBoundingClientRect().width > 100)[0];
  if (!p) return null; const b = p.element.getBoundingClientRect(), q = p.sliceView.projectionParameters.value, s = v.navigationState.pose.displayDimensions.value;
  const names = Array.from(v.coordinateSpace.value.names); return { box: [b.left, b.top, b.width, b.height], m: Array.from(q.invViewMatrix), dims: Array.from(s.displayDimensionIndices).map((i) => names[i]) }; }"""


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

    def open(self, sample: str, stain: str, sub: str = "MITU01", link: str | None = None) -> None:
        """A slab by its name, or any link that the page copied."""
        self.page.goto(link or f"{self.site}?app=workbench&sub={sub}&stain={stain}&sample={sample}")
        self.page.wait_for_function(
            "() => { const h = window.__shell && window.__shell.hook(); return !!(h && h.ready && h.trace); }"
        )
        self.frame.wait_for_function("() => (window.viewer.state.toJSON().layers || []).some((l) => l.type === 'image')")
        self.page.wait_for_timeout(1500)
        self._one_panel()
        self._set("#trace-annotator", AUTHOR)
        self._set("#trace-on", True)
        self.voxel = self._voxel()

    def _one_panel(self) -> None:
        """One view along z. The page may put its own layout of four views back, also a while after it started."""
        for _ in range(20):
            if self.frame.evaluate("() => [...window.viewer.display.panels].filter((p) => p.sliceView).length") == 1:
                return
            self.frame.evaluate(
                "() => { window.viewer.layout.restoreState('xy'); window.viewer.showAxisLines.restoreState(false); }"
            )
            self.page.wait_for_timeout(500)
        raise RuntimeError("the viewer did not change to one view")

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
        """The intensities shown as black and white, in the image's own units."""
        self.frame.evaluate(
            """([lo, hi, k]) => { const v = window.viewer, s = v.state.toJSON(), l = s.layers.filter((q) => q.type === 'image')[k];
          l.shaderControls = { ...(l.shaderControls || {}) }; const n = Object.keys(l.shaderControls).find((q) => l.shaderControls[q] && l.shaderControls[q].range) || 'normalized';
          l.shaderControls[n] = { ...(l.shaderControls[n] || {}), range: [lo, hi] }; v.state.restoreState(s); }""",
            [lo, hi, layer],
        )

    # --- labels and shapes
    def label(self, name: str, term: str | None = None, color: str | None = None, task: str = "regions", cls: int = 5) -> None:
        """What the next shapes are: a term of an ontology, or plain text. `task` and `cls` choose the painted class."""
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
        self._one_panel()
        px = self.to_screen(points_um)
        b, f = self._panel()["box"], self._panel()["frame"]
        lo = np.array([f["x"] + b[0], f["y"] + b[1]])
        if (px < lo + 2).any() or (px > lo + [b[2], b[3]] - 2).any():
            raise ValueError("a point lies outside the view: move or zoom out first")
        self._set("#trace-simplify", 0)
        self._set("#trace-fill", fill)
        self._set("#trace-tool", kind)
        self._until("const o = t.options(); return o.on && o.tool === a;", kind, 10)
        if self._label:  # the controls of the page put their own label back whenever one of them changes
            self._trace("t.set({ label: a });", self._label)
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
        if self._label and new[0]["label"]["text"] != self._label["text"]:
            self.undo()
            raise RuntimeError(f"the shape got the label {new[0]['label']}")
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
            self.label(lab["text"], lab.get("term"), cls=lab.get("class", 5))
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
