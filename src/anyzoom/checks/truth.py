"""What a person says is in a view, as one file per view, and the classes these files use.

A truth file is an .npz: `labels` (z, y, x) holds a class id per voxel (0: nobody looked), `instances` (optional) an id per
object, and `info` a JSON text with the id of the view, the name of the label set, its `source`, and who made it. The class ids
are those of the label files of sensein/allineate (its docs/labels/SCHEMA.md), so a program there can write truth files from
expert labels. Only labels from people count as truth: every other source is refused.
"""

from __future__ import annotations

import hashlib
import json
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

UNLABELED, BACKGROUND, UNKNOWN, IGNORE = 0, 1, 254, 255
SOURCES = ("human", "consensus")  # consensus: of several people, and accepted by a reviewer


class TruthError(ValueError):
    """A file that cannot be used as truth."""


@dataclass(frozen=True)
class ClassDef:
    id: int
    name: str
    kind: str  # "instance" (countable objects), "semantic" (regions), "special"
    parent: str | None
    description: str


CLASSES: tuple[ClassDef, ...] = (
    ClassDef(1, "background", "special", None, "Confirmed: none of the foreground classes of this label set."),
    ClassDef(2, "nucleus_soma", "instance", "tissue", "A cell nucleus or soma (one instance per cell)."),
    ClassDef(3, "vessel_segment", "instance", "tissue", "A blood-vessel segment between branch points."),
    ClassDef(4, "tissue", "semantic", None, "Any tissue (vs. mounting medium / empty slide)."),
    ClassDef(5, "cortex", "semantic", "tissue", "Cerebral cortex (grey matter), layer not specified."),
    ClassDef(6, "white_matter", "semantic", "tissue", "White matter."),
    ClassDef(7, "layer_1", "semantic", "cortex", "Cortical layer I."),
    ClassDef(8, "layer_2", "semantic", "cortex", "Cortical layer II."),
    ClassDef(9, "layer_3", "semantic", "cortex", "Cortical layer III."),
    ClassDef(10, "layer_4", "semantic", "cortex", "Cortical layer IV."),
    ClassDef(11, "layer_5", "semantic", "cortex", "Cortical layer V."),
    ClassDef(12, "layer_6", "semantic", "cortex", "Cortical layer VI."),
    ClassDef(UNKNOWN, "unknown", "special", None, "Looked at, could not decide. Excluded from loss and metrics."),
    ClassDef(IGNORE, "ignore", "special", None, "Excluded region (artefact, strip seam, fold, bubble)."),
)
CLASS_BY_ID = {c.id: c for c in CLASSES}
CLASS_BY_NAME = {c.name: c for c in CLASSES}


def class_id(name_or_id: str | int) -> int:
    if isinstance(name_or_id, (int, np.integer)):
        if int(name_or_id) not in CLASS_BY_ID:
            raise TruthError(f"unknown class id {name_or_id}")
        return int(name_or_id)
    if name_or_id not in CLASS_BY_NAME:
        raise TruthError(f"unknown class name {name_or_id!r}")
    return CLASS_BY_NAME[name_or_id].id


def ancestors(name_or_id: str | int) -> list[str]:
    """Class hierarchy upwards, e.g. layer_3 -> [cortex, tissue]. A layer label implies cortex and tissue."""
    c = CLASS_BY_ID[class_id(name_or_id)]
    out = []
    while c.parent is not None:
        out.append(c.parent)
        c = CLASS_BY_NAME[c.parent]
    return out


@dataclass
class PseudoLabelPolicy:
    """Loss weight of labels by their source: weight = source_weight * (confidence, if it is used and given), and 0 below
    `min_confidence` or for an excluded tool."""

    source_weight: dict = field(default_factory=lambda: {"human": 1.0, "consensus": 1.0, "pseudo": 0.25, "program": 0.1})
    use_confidence: bool = True
    min_confidence: float = 0.0
    exclude_tools: frozenset = frozenset()


@dataclass
class Truth:
    """The labels of one view."""

    view: str
    labels: np.ndarray
    source: str  # who made them: no default, so that a program has to say that it did
    set_name: str = "regions"
    instances: np.ndarray | None = None
    annotator: str | None = None

    def content_hash(self) -> str:
        h = hashlib.sha256(json.dumps([self.view, self.set_name, self.source, self.annotator, list(self.labels.shape)]).encode())
        h.update(np.asarray(self.labels, np.uint8).tobytes())
        if self.instances is not None:
            h.update(np.asarray(self.instances, np.int64).tobytes())
        return h.hexdigest()

    def check_ids(self) -> None:
        """Refuse class ids that do not exist, before a smaller number type could turn them into others."""
        odd = [i for i in np.unique(self.labels).tolist() if i not in {UNLABELED, *CLASS_BY_ID}]
        if odd:
            raise TruthError(f"{self.view}: unknown class ids {odd[:10]}")

    def evaluated(self) -> np.ndarray:
        """Class ids, with 0 where nothing is evaluated (not looked at, not decided, or excluded)."""
        if self.source not in SOURCES:
            raise TruthError(f"{self.view}: labels from {self.source!r} are never evaluation truth (only {', '.join(SOURCES)})")
        self.check_ids()
        out = np.array(self.labels, np.int64)
        out[np.isin(out, [UNKNOWN, IGNORE])] = 0
        return out


def write_truth(t: Truth, folder: str | Path) -> Path:
    """Write `folder`/<view>.npz (characters that a file name cannot hold become _)."""
    t.check_ids()
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / ("".join(c if c.isalnum() or c in "._-" else "_" for c in t.view) + ".npz")
    if path.exists() and read_truth(path).view != t.view:
        raise TruthError(f"{path.name} already holds the labels of another view")
    info = dict(view=t.view, set=t.set_name, source=t.source, annotator=t.annotator)
    extra = {} if t.instances is None else {"instances": np.asarray(t.instances, np.int64)}
    np.savez_compressed(path, labels=np.asarray(t.labels, np.uint8), info=np.array(json.dumps(info)), **extra)
    return path


def read_truth(path: str | Path) -> Truth:
    try:
        with np.load(path, allow_pickle=False) as z:
            info = json.loads(str(z["info"]))
            inst = np.asarray(z["instances"], np.int64) if "instances" in z.files else None
            return Truth(info["view"], z["labels"], info["source"], info["set"], inst, info.get("annotator"))
    except (KeyError, OSError, ValueError, zipfile.BadZipFile) as e:
        raise TruthError(f"{Path(path).name}: not a truth file ({e})") from e


def instance_agreement(a: np.ndarray, b: np.ndarray, iou_threshold: float = 0.5) -> dict:
    """Greedy one-to-one matching of instances (ids > 0) by IoU >= threshold. Returns matched / unmatched counts,
    F1, precision and recall of ``b`` against ``a``, and the mean IoU of matches (consistency unless ``a`` is gold)."""
    a, b = np.asarray(a), np.asarray(b)
    ia = [i for i in np.unique(a) if i]
    ib = [i for i in np.unique(b) if i]
    pairs = []
    if ia and ib:
        m = (a > 0) & (b > 0)
        pa, pb = a[m], b[m]
        keys, inter = np.unique(np.stack([pa, pb]), axis=1, return_counts=True)
        size_a = dict(zip(*np.unique(a[a > 0], return_counts=True)))
        size_b = dict(zip(*np.unique(b[b > 0], return_counts=True)))
        for (x, y), n in zip(keys.T.tolist(), inter.tolist()):
            iou = n / (size_a[x] + size_b[y] - n)
            if iou >= iou_threshold:
                pairs.append((iou, x, y))
    pairs.sort(reverse=True)
    used_a, used_b, ious = set(), set(), []
    for iou, x, y in pairs:
        if x in used_a or y in used_b:
            continue
        used_a.add(x)
        used_b.add(y)
        ious.append(iou)
    tp = len(ious)
    fp, fn = len(ib) - tp, len(ia) - tp
    prec = tp / (tp + fp) if tp + fp else None
    rec = tp / (tp + fn) if tp + fn else None
    f1 = 2 * tp / (2 * tp + fp + fn) if (tp + fp + fn) else None
    return {
        "kind": "consistency",
        "iou_threshold": iou_threshold,
        "n_a": len(ia),
        "n_b": len(ib),
        "matched": tp,
        "unmatched_a": fn,
        "unmatched_b": fp,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "mean_iou": float(np.mean(ious)) if ious else None,
    }
