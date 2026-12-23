"""Write labels as a review set of allineate, so that a person who knows the anatomy can judge, rename and correct them in the
full image.

The form is `allineate.review-set` 1.0 (sensein/allineate#288). Positions count from the corner of the first voxel of level 0
of the joined slab or of the file, in um, in the order z, y, x. A structure can have several versions, and the page shows the
last. What the maker thinks of its own label goes into `hidden`: the page shows it only after the person has answered. Titles
say nothing about what is there.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..heldout import HeldOut

AXES = "zyx"


def label_of(text: str, term: str | None = None, version: str = "") -> dict:
    """A label record: a term of an ontology with its own name, or free text."""
    if not term:
        return {"source": "text", "text": text}
    name = term.split(":")[0].lower()
    iri = "http://purl.obolibrary.org/obo/" + term.replace(":", "_")
    return {
        "source": "ontology",
        "text": text,
        "term": term,
        "iri": iri,
        "ontology": name,
        **({"version": version} if version else {}),
    }


def rings_of(mask: np.ndarray, voxel, origin=(0.0, 0.0), tolerance: float = 0.6, least: int = 4) -> list[list[list[float]]]:
    """The outlines of a mask, holes included (even-odd rule). `voxel` and `origin` are those of its two axes; `tolerance` and
    `least`, the smallest number of pixels of a part, are in pixels."""
    from scipy.ndimage import label

    parts, n = label(mask)
    size = np.bincount(parts.ravel(), minlength=n + 1)
    size[0] = 0
    m = np.pad((size >= least)[parts], 1).astype(np.int8)
    # edges between a pixel inside and one outside, with the inside on the left, joined end to end
    step: dict[tuple, list] = {}
    for axis, sign in ((0, 1), (0, -1), (1, 1), (1, -1)):
        for r, c in np.argwhere((m == 1) & (np.roll(m, -sign, axis) == 0)):
            a, b = {(0, 1): ((1, 1), (1, 0)), (0, -1): ((0, 0), (0, 1)), (1, 1): ((0, 1), (1, 1)), (1, -1): ((1, 0), (0, 0))}[
                axis, sign
            ]
            step.setdefault((r + a[0], c + a[1]), []).append((r + b[0], c + b[1]))
    out = []
    while step:
        start = at = next(iter(step))
        ring, before = [], None
        while True:
            ways = step[at]
            i = 0
            if len(ways) > 1 and before:  # two parts touch at a corner: turn so that each keeps its own ring
                d = (at[0] - before[0], at[1] - before[1])
                i = next((k for k, w in enumerate(ways) if d[0] * (w[1] - at[1]) - d[1] * (w[0] - at[0]) > 0), 0)
            to = ways.pop(i)
            if not ways:
                del step[at]
            ring.append(at)
            before, at = at, to
            if at == start:
                break
        p = np.array(ring, float)
        if tolerance:  # through the middle of the pixel edges, so that a slanted border is no staircase
            p = _thin((p + np.roll(p, -1, 0)) / 2, tolerance)
        if len(p) >= 3:
            out.append(np.round((p - 1) * np.asarray(voxel, float) + np.asarray(origin, float), 1).tolist())
    return out


def _thin(ring: np.ndarray, tolerance: float) -> np.ndarray:
    """A closed ring with fewer points, none of the left-out ones farther than `tolerance` from it (Douglas and Peucker)."""
    far = int(np.argmax(np.linalg.norm(ring - ring[0], axis=1)))
    p = np.concatenate([ring, ring[:1]])
    keep = {0, far, len(ring)}
    todo = [(0, far), (far, len(ring))]
    while todo:
        a, b = todo.pop()
        if b - a < 2:
            continue
        ab, q = p[b] - p[a], p[a + 1 : b] - p[a]
        n = np.linalg.norm(ab)
        d = np.abs(ab[0] * q[:, 1] - ab[1] * q[:, 0]) / n if n else np.linalg.norm(q, axis=1)
        k = int(np.argmax(d))
        if d[k] > tolerance:
            keep.add(a + 1 + k)
            todo += [(a, a + 1 + k), (a + 1 + k, b)]
    return p[sorted(keep - {len(ring)})]


@dataclass
class ReviewSet:
    id: str
    title: str
    note: str
    created: str
    set_version: int = 1
    license: str = "CC-BY-4.0"
    makers: dict = field(default_factory=dict)
    images: dict = field(default_factory=dict)
    places: list = field(default_factory=list)
    structures: list = field(default_factory=list)
    hidden: dict = field(default_factory=dict)

    def slab(self, key: str, title: str, path: str, stains: dict[str, list[str]], voxel) -> None:
        """A slab of DANDI:000108 by the path of one of its stains, with the zarr ids of the strips of each stain. Held-out ones
        are refused."""
        if entry := HeldOut.load().find("000108", path):
            raise PermissionError(f"{path} is held out ({entry.id})")
        got = {k: re.search(rf"_{k}-([A-Za-z0-9]+)", "_" + path.rsplit("/", 1)[-1])[1] for k in ("sub", "ses", "sample")}
        self.images[key] = {
            "kind": "slab",
            "title": title,
            "dandiset": "000108",
            "subject": got["sub"],
            "session": got["ses"],
            "sample": got["sample"],
            "stains": stains,
            "unit": "um",
            "voxel": [float(v) for v in voxel],
        }

    def volume(self, key: str, title: str, dandiset: str, path: str, zarr: str, voxel) -> None:
        if entry := HeldOut.load().find(dandiset, path):
            raise PermissionError(f"{path} is held out ({entry.id})")
        self.images[key] = {
            "kind": "zarr",
            "title": title,
            "dandiset": dandiset,
            "path": path,
            "zarr": zarr,
            "unit": "um",
            "voxel": [float(v) for v in voxel],
        }

    def place(
        self,
        id: str,
        image: str,
        position: float,
        center,
        field,
        axis: str = "z",
        stain: str = "",
        windows=None,
        look_at: str = "",
    ) -> None:
        p = {
            "id": id,
            "title": f"Place {id}",
            "image": image,
            "axis": axis,
            "position": round(float(position), 2),
            "center": [round(float(v), 1) for v in center],
            "field": [round(float(v), 1) for v in field],
        }
        if stain:
            p["stain"] = stain
        if windows:
            p["windows"] = {k: [float(q) for q in v] for k, v in windows.items()}
        if look_at:
            p["look_at"] = look_at
        self.places.append(p)

    def structure(
        self,
        id: str,
        place: str,
        label: dict,
        maker: str,
        origin: str,
        versions: list[dict],
        color: str,
        coverage: str = "whole",
        coverage_note: str = "",
        confidence: float | None = None,
        evidence: str = "",
        doubts: str = "",
        other_names=(),
    ) -> None:
        """`versions`: dictionaries with `made`, `made_with` and `shapes`, oldest first."""
        if maker not in self.makers:
            raise ValueError(f"no maker {maker}")
        if not any(p["id"] == place for p in self.places):
            raise ValueError(f"no place {place}")
        if any(q["id"] == id for q in self.structures):
            raise ValueError(f"{id} is there already")
        versions = [{"version": i + 1, **v} for i, v in enumerate(versions)]
        if not versions or not all(v["shapes"] for v in versions):
            raise ValueError(f"{id} has a version without an outline")
        s = {"id": id, "place": place, "label": label, "maker": maker, "origin": origin, "coverage": coverage}
        if coverage_note:
            s["coverage_note"] = coverage_note
        self.structures.append({**s, "color": color, "versions": versions})
        notes = {"confidence": confidence, "evidence": evidence, "doubts": doubts, "other_names": list(other_names)}
        self.hidden[id] = {k: v for k, v in notes.items() if v not in (None, "", [])}

    def write(self, path: str | Path) -> Path:
        head = {"schema": "allineate.review-set", "schema_version": "1.0.0"}
        body = {
            k: getattr(self, k)
            for k in (
                "id",
                "set_version",
                "title",
                "created",
                "license",
                "note",
                "makers",
                "images",
                "places",
                "structures",
                "hidden",
            )
        }
        path = Path(path)
        path.write_text(json.dumps({**head, **body}, separators=(",", ":"), ensure_ascii=False))
        return path


def shape(position: float, rings, shown=None, axis: str = "z", closed: bool = True) -> dict:
    """An outline on a plane, and the range of planes in which it may be shown."""
    s = {"axis": axis, "position": round(float(position), 2), "closed": closed, "rings": rings}
    if shown is not None:
        s["shown"] = [round(float(v), 2) for v in shown]
    return s
