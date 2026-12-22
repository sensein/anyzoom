"""The structures to label (configs/ontology.yaml): their identifiers, sizes and hierarchy, what a view can show of them, and
what a label of one structure says about the others."""

from __future__ import annotations

import importlib.resources
import math
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml

BACKGROUND = -1  # looked at, and none of the classes that the source annotates
UNKNOWN = -2  # not annotated, undecided or excluded
MIN_VOXELS = {"ball": 3.0, "string": 1.5, "sheet": 1.5}  # an outline needs a structure of at least this many voxels across


@dataclass(frozen=True)
class Class:
    name: str
    term: str
    label: str
    size_um: tuple[float, float | None]
    source: str
    parent: str = ""
    derived: str = ""
    also: str = ""
    countable: bool = False
    shape: str = "ball"
    seen_to_um: dict[str, float] = field(default_factory=dict)  # modality -> largest voxel with an outline, in place of the rule

    @property
    def iri(self) -> str:
        return "http://purl.obolibrary.org/obo/" + self.term.replace(":", "_")

    @property
    def typical_um(self) -> float:
        """The middle of the size range on a log scale, or its lower end when the range is open."""
        lo, hi = self.size_um
        return lo if hi is None else math.sqrt(lo * hi)

    def outlined_to_um(self, modality: str = "") -> float:
        """The largest voxel at which the structure still has an outline."""
        return self.seen_to_um.get(modality, self.typical_um / MIN_VOXELS[self.shape])


@dataclass
class Ontology:
    classes: list[Class]
    index: dict[str, int] = field(init=False)

    def __post_init__(self) -> None:
        self.index = {c.name: i for i, c in enumerate(self.classes)}
        if len(self.index) != len(self.classes):
            raise ValueError("class names must be unique")
        for c in self.classes:
            lo, hi = c.size_um
            if not lo > 0 or (hi is not None and hi < lo):
                raise ValueError(f"class {c.name}: size range {c.size_um}")
            if not c.source or ":" not in c.term:
                raise ValueError(f"class {c.name} needs a term and a source for its size")
            if c.shape not in MIN_VOXELS or any(v < 0 for v in c.seen_to_um.values()):
                raise ValueError(f"class {c.name}: shape {c.shape!r}, seen_to_um {c.seen_to_um}")
            if c.parent and c.parent not in self.index:
                raise ValueError(f"class {c.name}: unknown parent {c.parent!r}")
            self.ancestors(c.name)

    @classmethod
    def load(cls, path: str | Path | None = None) -> Ontology:
        """From a file, by default the one of the repository or, when installed, of the package."""
        if path is None:
            path = Path(__file__).parents[2] / "configs" / "ontology.yaml"
        text = (Path(path).read_text() if Path(path).exists()
                else (importlib.resources.files("anyzoom") / "ontology.yaml").read_text())
        return cls([Class(**{**c, "size_um": tuple(c["size_um"])}) for c in yaml.safe_load(text)["classes"]])

    def __len__(self) -> int:
        return len(self.classes)

    @property
    def names(self) -> list[str]:
        return list(self.index)

    def ancestors(self, name: str) -> list[str]:
        """The classes that contain this one, nearest first."""
        out: list[str] = []
        while name := self.classes[self.index[name]].parent:
            if name in out:
                raise ValueError(f"the parents of {out[0]} form a circle")
            out.append(name)
        return out

    def paths(self) -> np.ndarray:
        """(K, K) True where the column's class is the row's class or one of its ancestors."""
        out = np.eye(len(self), dtype=bool)
        for i, c in enumerate(self.classes):
            out[i, [self.index[a] for a in self.ancestors(c.name)]] = True
        return out

    def targets(self, annotated: Iterable[str]) -> np.ndarray:
        """What a label says about every class, for a source that annotates the given classes: a row for each class, one for
        BACKGROUND and one for UNKNOWN, with 1 (present), 0 (absent) and -1 (not known). Index it with the label.

        A label holds for its class and the classes that contain it. It says nothing about the classes inside it: a voxel
        labeled cortex lies in one of the layers. Of the other classes, only those that the source annotates are absent,
        and with a class all that it contains.
        """
        inside = self.paths()
        seen = np.zeros(len(self), bool)
        seen[[self.index[a] for a in annotated]] = True
        out = np.full((len(self) + 2, len(self)), -1, np.int8)
        for label in range(len(self)):
            related = inside[label] | inside[:, label]
            out[label, seen & ~related] = 0
            out[label, inside[label]] = 1
        out[BACKGROUND, seen] = 0  # rows -1 and -2 from the end
        for row in out:
            row[inside[:, row == 0].any(1)] = 0
        return out

    def shown(self, spacing_um, crop, modality: str = "") -> list[str]:
        """What a view can show of each class: `outline`, `density` or `none`.

        A structure is outlined when it is at least three voxels across, or 1.5 if it is long or flat, and fits in the view.
        For a `modality` with a reading of its own (`seen_to_um`) that decides in place of the size. Countable structures at
        coarser voxels are given as a density. The voxel size that counts is the middle one of the three axes, so that thick
        sections do not hide what is visible in plane; the view is as large as its smallest side, without the thin axis of a slab.
        """
        voxel = sorted(float(s) for s in spacing_um)[1]
        thin = int(np.argmin(crop)) if min(crop) < max(crop) else -1  # the thin axis of planes and slabs
        view = min(float(s) * n for i, (s, n) in enumerate(zip(spacing_um, crop)) if i != thin)
        out = []
        for c in self.classes:
            fine = voxel <= c.outlined_to_um(modality)
            if fine and (c.size_um[1] is None or c.typical_um <= view):
                out.append("outline")
            else:
                out.append("density" if c.countable and not fine else "none")
        return out


def density(centers_vox: np.ndarray, crop, patch, spacing_um) -> np.ndarray:
    """Objects per mm^3 in each patch of a crop, or per mm^2 for a single plane, from the centers of the objects in voxels."""
    grid = [n // p for n, p in zip(crop, patch)]
    at = np.floor(np.asarray(centers_vox, float).reshape(-1, 3) / np.asarray(patch)).astype(int)
    at = at[((at >= 0) & (at < grid)).all(1)]
    counts = np.zeros(grid, np.float32)
    np.add.at(counts, tuple(at.T), 1)
    axes = range(3) if crop[0] > 1 else (1, 2)
    return counts / math.prod(float(spacing_um[a]) * patch[a] / 1000 for a in axes)
