"""Labeled sets for evaluation (`configs/eval/*.yaml`) behind one reader.

Each file states the source, the license and where it was read, the specimens, how the labels were made, and what each label
value means. `load_sets` checks these statements, and `EvalSet.require` refuses a set without a license, and a non-commercial
set for any use that trains weights.

`Volume.view` gives a view of one case at any level of the image: the image, the label of each voxel as an index into
`EvalSet.names` (0 is background), and a mask of the voxels whose label is known. Labels are always taken from the finest level
of the label file, because the coarser levels of published label files are made in different ways (samples, maxima). Image and
labels may have different voxel sizes. A voxel of the view gets the label that covers most of it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from pathlib import Path
from urllib.parse import urlparse
from urllib.request import url2pathname

import numpy as np
import yaml
import zarr

from .cache.zarrstore import CachedHTTPStore
from .convert import UNITS_UM, convert_asset, is_nifti
from .heldout import HeldOut
from .ontology import Class, Ontology
from .sources.dandi import Asset, list_assets
from .sources.ngff import Pyramid, read_pyramid
from .structures.view import length_label, scale_bar

_REPO = Path(__file__).resolve().parents[2] / "configs" / "eval"
_WHEEL = Path(__file__).resolve().parent / "eval"  # placed there when a wheel is built
PROVENANCE = {"human": "accuracy", "consensus": "accuracy", "automatic": "agreement", "atlas": "agreement",
              "unknown": "agreement"}  # what a score against such labels is
ROLES = ("external_test", "label_efficiency")
OPEN = ("CC0-1.0", "CC-BY-4.0")  # licenses that do not bind weights trained on the labels
SUBSAMPLES = 8  # points per axis and voxel that look up a label, at most
MAX_READ = 2**30  # label voxels read for one view


class EvalSetError(ValueError):
    pass


@dataclass(frozen=True)
class Case:
    specimen: str
    image: str
    labels: str
    mask: str = ""  # 0 where nobody looked
    absent: tuple[int, ...] = ()  # label values of the set that this case does not have
    figure: dict = field(default_factory=dict)  # level, start and crop of a view that shows the labels


@dataclass(frozen=True)
class EvalSet:
    id: str
    title: str
    source: dict
    license: str | None
    license_source: str
    modality: str
    roles: tuple[str, ...]
    provenance: str
    provenance_note: str
    classes: dict  # label value, or "any" for instance numbers -> class name
    terms: dict[str, str]  # class name -> ontology identifier
    sizes: dict[str, tuple[float, float | None]]  # class name -> smallest and largest extent in um, for classes of its own
    cases: tuple[Case, ...]
    background: tuple[int, ...] = ()  # label values besides 0 that count as background
    ignore: tuple[int, ...] = ()  # label values that are neither right nor wrong
    zero: str = "background"  # or "unknown": 0 means that nobody labeled the voxel, not that none of the classes is there
    not_loadable: str = ""

    @property
    def names(self) -> list[str]:
        return ["background", *dict.fromkeys(self.classes.values())]

    @property
    def report_as(self) -> str:
        """`accuracy` for labels made by people, `agreement` for all others."""
        return PROVENANCE[self.provenance]

    @property
    def ontology(self) -> Ontology:
        """The classes of this set for a decoder and its loss, in the order of `names`, with parents that are in the set."""
        whole = {c.name: c for c in Ontology.load().classes}
        out = []
        for n in self.names[1:]:
            if n in whole:
                c = whole[n]
                out.append(replace(c, parent=c.parent if c.parent in self.names else ""))
            else:
                out.append(Class(n, self.terms[n], n, self.sizes.get(n, (1e-3, None)), f"configs/eval/{self.id}.yaml"))
        return Ontology(out)

    def require(self, training: bool = False) -> None:
        """EvalSetError if the set may not be used: at all without a license, and to train weights unless the license is open
        and the set has the role `label_efficiency`."""
        if not self.license:
            raise EvalSetError(f"evaluation set {self.id}: no confirmed license, so it is not used. {self.license_source}")
        if training and (self.license not in OPEN or "label_efficiency" not in self.roles):
            raise EvalSetError(f"evaluation set {self.id} ({self.license}, {', '.join(self.roles)}) must not train weights")

    def open(self, specimen: str, fetcher, converted: Path, training: bool = False) -> Volume:
        """The case of a specimen. `converted` is the directory for NIfTI files turned to OME-Zarr."""
        self.require(training)
        if self.not_loadable:
            raise EvalSetError(f"evaluation set {self.id} cannot be loaded yet: {self.not_loadable}")
        case = next((c for c in self.cases if c.specimen == specimen), None)
        if case is None:
            raise EvalSetError(f"evaluation set {self.id} has no specimen {specimen}: {[c.specimen for c in self.cases]}")
        assets = {a.path: a for a in list_assets(self.source["dandiset"], self.source.get("version", "draft"))}
        parts = {}
        for part in ("image", "labels", "mask"):
            path = getattr(case, part)
            if path and path not in assets:
                raise FileNotFoundError(f"evaluation set {self.id}: dandiset {self.source['dandiset']} has no {path}")
            parts[part] = _open(assets[path], fetcher, converted, part != "image") if path else None
        return Volume(self, case, **parts)


def _open(asset: Asset, fetcher, converted: Path, labels: bool) -> tuple[zarr.Group, Pyramid]:
    url = asset.url
    if is_nifti(asset.path):
        url = convert_asset(asset, converted, fetcher, labels).as_uri()
    store = url2pathname(urlparse(url).path) if url.startswith("file://") else CachedHTTPStore(url, fetcher)
    group = zarr.open_group(store=store, mode="r")
    return group, read_pyramid(group, url)


@dataclass
class View:
    image: np.ndarray
    labels: np.ndarray  # index into EvalSet.names
    known: np.ndarray  # False: outside the image or the labels, not looked at, or a value that the set ignores
    voxel_um: tuple[float, float, float]
    origin_um: tuple[float, float, float]
    specimen: str
    level: int
    instances: np.ndarray | None = None  # numbers of the objects, for sets of instances


@dataclass
class Volume:
    set: EvalSet
    case: Case
    image: tuple[zarr.Group, Pyramid]
    labels: tuple[zarr.Group, Pyramid]
    mask: tuple[zarr.Group, Pyramid] | None = None

    def __post_init__(self) -> None:
        for other in (self.labels, self.mask):
            if other is None:
                continue
            a, b = ([p.axes[i] for i in p.spatial if i >= 0] for p in (self.image[1], other[1]))
            if a != b:
                raise EvalSetError(f"{self.set.id}, {self.case.specimen}: image and labels have the axes {a} and {b}")
        self.labels = self._aligned(self.labels)
        self.mask = self._aligned(self.mask) if self.mask else None

    def _aligned(self, other: tuple[zarr.Group, Pyramid]) -> tuple[zarr.Group, Pyramid]:
        """`other` with its position along the axes of the image. A NIfTI file can be tilted, and then the position of its
        first voxel in the scanner is not the position along its axes."""
        attrs = [dict(getattr(g, "attrs", {})).get("anyzoom", {}) for g in (self.image[0], other[0])]
        if not all("affine_xyz_to_ras" in a for a in attrs):
            return other
        a, b = (np.asarray(x["affine_xyz_to_ras"], float) for x in attrs)
        u, v = (m[:3, :3] / np.linalg.norm(m[:3, :3], axis=0) for m in (a, b))
        if np.abs(u - v).max() > 2e-3:
            raise EvalSetError(f"{self.set.id}, {self.case.specimen}: the labels are rotated against the image")
        group, pyr = other
        first, fine = self.pyramid.levels[0].translation_um, pyr.levels[0].translation_um
        shift = (u.T @ (b[:3, 3] - a[:3, 3]))[::-1] * UNITS_UM.get(attrs[0].get("unit"), 1000.0)
        move = [f + s - t for f, s, t in zip(first, shift, fine)]
        levels = [replace(lv, translation_um=tuple(t + m for t, m in zip(lv.translation_um, move))) for lv in pyr.levels]
        return group, replace(pyr, levels=levels)

    def cached(self, levels: list[int], margin_um: float | None = None) -> Volume:
        """The same volume with these levels of the image, and the labels, in memory. With `margin_um` only the part around the
        voxels above 0 in the labels, with this much around it. Voxel numbers then count from the corner of that part."""
        def load(what, keep, box):
            group, pyr = what
            arrays, new = {}, []
            for i, lv in enumerate(pyr.levels):
                shape, lo, hi = pyr.spatial_shape(i), [0, 0, 0], list(pyr.spatial_shape(i))
                if box is not None:
                    lo = [min(max(int((a - t) / v + 0.5), 0), n - 1) for a, t, v, n in
                          zip(box[0], lv.translation_um, lv.voxel_um, shape)]
                    hi = [min(max(math.ceil((b - t) / v + 0.5), a + 1), n) for b, t, v, n, a in
                          zip(box[1], lv.translation_um, lv.voxel_um, shape, lo)]
                if i in keep:
                    arrays[lv.path] = _read(group, pyr, i, lo, hi)
                new.append(replace(lv, shape=tuple(b - a for a, b in zip(lo, hi)),
                                   translation_um=tuple(t + a * v for t, a, v in zip(lv.translation_um, lo, lv.voxel_um))))
            return arrays, Pyramid(pyr.url, [pyr.axes[i] if i >= 0 else "z" for i in pyr.spatial], [0, 1, 2], new)

        box = None
        if margin_um is not None:
            group, pyr = self.labels
            lv, shape = pyr.levels[0], pyr.spatial_shape(0)
            lo, hi, step = np.array(shape), np.zeros(3, int), 256
            for z in range(0, shape[0], step):  # in slabs, because whole-brain labels need gigabytes
                x = _read(group, pyr, 0, [z, 0, 0], [min(z + step, shape[0]), *shape[1:]]) > 0
                if x.any():
                    for ax in range(3):
                        at = np.flatnonzero(x.any(tuple(i for i in range(3) if i != ax))) + (z if ax == 0 else 0)
                        lo[ax], hi[ax] = min(lo[ax], at[0]), max(hi[ax], at[-1])
            if (hi < lo).any():
                raise EvalSetError(f"{self.set.id}, {self.case.specimen}: the labels hold no voxel above 0")
            box = [[t + o * v + side * margin_um for t, o, v in zip(lv.translation_um, at, lv.voxel_um)]
                   for at, side in ((lo, -1), (hi, 1))]
        out = replace(self)
        out.image, out.labels = load(self.image, levels, box), load(self.labels, [0], box)
        out.mask = load(self.mask, [0], box) if self.mask else None
        return out

    @property
    def pyramid(self) -> Pyramid:
        return self.image[1]

    def _nearest(self, what: tuple[zarr.Group, Pyramid], level: int, start, crop) -> tuple[np.ndarray, np.ndarray, int]:
        """Values of the finest level of `what` at `k` points per axis in each voxel of a view, and which points lie inside."""
        group, pyr = what
        lv, fine = self.pyramid.levels[level], pyr.levels[0]
        k = min(max(math.ceil(max(v / u for v, u in zip(lv.voxel_um, fine.voxel_um)) - 1e-3), 1), SUBSAMPLES)
        points = []
        for v, t, u, s, o, n in zip(lv.voxel_um, lv.translation_um, fine.voxel_um, fine.translation_um, start, crop):
            within = (np.arange(k) + 0.5) / k - 0.5  # places in a voxel, from its center, in voxels
            at = t + (o + np.arange(n)[:, None] + within[None]) * v
            # a point on the border between two voxels would go either way with the rounding of the metadata
            points.append(np.floor((at.ravel() - s) / u + 0.5 + 1e-4).astype(int))
        shape = pyr.spatial_shape(0)
        inside = [(p >= 0) & (p < n) for p, n in zip(points, shape)]
        ok = inside[0][:, None, None] & inside[1][None, :, None] & inside[2][None, None]
        if not ok.any():
            return np.zeros(ok.shape, np.int64), ok, k
        points = [np.clip(p, 0, n - 1) for p, n in zip(points, shape)]
        lo, hi = [int(p.min()) for p in points], [int(p.max()) + 1 for p in points]
        if math.prod(h - x for x, h in zip(lo, hi)) > MAX_READ:
            raise EvalSetError(f"{self.set.id}: a view of {list(crop)} voxels at level {level} needs labels of "
                               f"{[h - x for x, h in zip(lo, hi)]} voxels; choose a finer level or a smaller view")
        x = _read(group, pyr, 0, lo, hi)
        return x[np.ix_(*(p - a for p, a in zip(points, lo)))], ok, k

    def view(self, level: int, start, crop) -> View:
        """A crop at a level of the image, from voxel `start`. Outside the image it is 0 and unknown."""
        group, pyr = self.image
        lv, shape = pyr.levels[level], pyr.spatial_shape(level)
        lo = [min(max(o, 0), n) for o, n in zip(start, shape)]
        hi = [max(min(o + c, n), a) for o, c, n, a in zip(start, crop, shape, lo)]
        image, there = np.zeros(crop, np.dtype(lv.dtype).newbyteorder("=")), np.zeros(crop, bool)
        if all(b > a for a, b in zip(lo, hi)):
            put = tuple(slice(a - o, b - o) for a, b, o in zip(lo, hi, start))
            image[put], there[put] = _read(group, pyr, level, lo, hi), True

        s = self.set
        values, ok, k = self._nearest(self.labels, level, start, crop)
        values = np.rint(values).astype(np.int64) if values.dtype.kind == "f" else values.astype(np.int64)
        index = {n: i for i, n in enumerate(s.names)}
        ok &= ~np.isin(values, [*s.ignore, 0] if s.zero == "unknown" else s.ignore)
        if "any" in s.classes:
            classes = np.where(values > 0, index[s.classes["any"]], 0)
        else:
            strange = set(np.unique(values[ok]).tolist()) - {0, *s.classes, *s.background}
            if strange:
                raise EvalSetError(f"{s.id}, {self.case.specimen}: the labels hold {sorted(strange)[:10]}, which "
                                   f"configs/eval/{s.id}.yaml does not explain")
            classes = np.zeros(values.shape, np.int64)
            for value, name in s.classes.items():
                classes[values == value] = index[name]
        if self.mask is not None:
            looked, inside, km = self._nearest(self.mask, level, start, crop)
            there &= _share((looked > 0) & inside, crop, km) >= 0.5
        known = _share(ok, crop, k)
        shares = np.stack([_share((classes == i) & ok, crop, k) for i in range(len(index))])
        labels = shares.argmax(0).astype(np.int16)
        return View(image, labels, there & (known >= 0.5), lv.voxel_um,
                    tuple(t + o * v for t, o, v in zip(lv.translation_um, start, lv.voxel_um)), self.case.specimen, level,
                    self._instances(values, labels, crop, k) if "any" in s.classes else None)

    @staticmethod
    def _instances(values: np.ndarray, labels: np.ndarray, crop, k: int) -> np.ndarray:
        """The number at the middle of each labeled voxel, or the largest number in it where the middle has none."""
        parts = values.reshape(crop[0], k, crop[1], k, crop[2], k)
        middle = parts[:, k // 2, :, k // 2, :, k // 2]
        return np.where(labels > 0, np.where(middle > 0, middle, parts.max((1, 3, 5))), 0)


COLORS = np.array([[0, 0, 0], [230, 80, 60], [70, 160, 240], [250, 200, 60], [90, 200, 120], [190, 110, 220], [240, 140, 40],
                   [60, 210, 210], [240, 130, 180], [170, 200, 80], [150, 130, 250]], np.float32)


def overlay(view: View, opacity: float = 0.55) -> np.ndarray:
    """Image and labels side by side as RGB, from the middle of the thinnest axis. Labels are those of any plane of the view,
    so that objects cut by a thin slab show their course. Voxels without a known label are dimmed."""
    ax = int(np.argmin(view.image.shape))
    x = view.image.take(view.image.shape[ax] // 2, ax).astype(np.float32)
    labels, known = view.labels.max(ax), view.known.any(ax)
    lo, hi = np.percentile(x[known] if known.any() else x, [0.5, 99.5])
    gray = np.repeat(np.clip((x - lo) / max(hi - lo, 1e-9), 0, 1)[..., None] * 255, 3, -1)
    colored = np.where(labels[..., None] > 0, (1 - opacity) * gray + opacity * COLORS[(labels - 1) % 10 + 1], gray)
    colored = np.where(known[..., None], colored, colored * 0.4)
    gap = np.full((len(x), max(x.shape[1] // 64, 2), 3), 255, np.float32)
    out = np.concatenate([gray, gap, colored], 1).round().astype(np.uint8)[::-1 if ax else 1]  # superior is up
    um = [v for i, v in enumerate(view.voxel_um) if i != ax][1]  # along the columns of the picture
    return _with_bar(out, x.shape[1], um)


def _with_bar(picture: np.ndarray, width: int, um: float) -> np.ndarray:
    """The picture with a scale bar and its length at the lower left of its first `width` columns, of pixels `um` wide."""
    from PIL import Image, ImageDraw

    im = Image.fromarray(picture)
    d = ImageDraw.Draw(im)
    length = scale_bar(width * um)
    b, rows = length / um, len(picture)
    x0, y0 = max(width // 30, 2), rows - max(rows // 20, 8)
    d.rectangle([x0 - 2, y0 - 14, x0 + max(b, 40) + 2, y0 + 5], fill=(0, 0, 0))
    d.rectangle([x0, y0, x0 + b, y0 + 2], fill=(255, 255, 255))
    d.text((x0, y0 - 13), length_label(length), fill=(255, 255, 255))
    return np.asarray(im)


def _read(group, pyr: Pyramid, level: int, lo, hi) -> np.ndarray:
    lv = pyr.levels[level]
    index: list = [0] * len(lv.shape)
    for ax, a, b in zip(pyr.spatial, lo, hi):
        if ax >= 0:
            index[ax] = slice(a, b)
    return np.asarray(group[lv.path][tuple(index)]).reshape([b - a for a, b in zip(lo, hi)])


def _share(x: np.ndarray, crop, k: int) -> np.ndarray:
    return x.reshape(crop[0], k, crop[1], k, crop[2], k).mean((1, 3, 5), dtype=np.float32)


def load_set(path: Path, ontology: Ontology | None = None, heldout: HeldOut | None = None) -> EvalSet:
    """One file of `configs/eval`, checked: known classes and terms, a known provenance and role, and every specimen in
    `configs/heldout.yaml`, because a model must not have seen it."""
    ontology, heldout = ontology or Ontology.load(), heldout or HeldOut.load()
    d = yaml.safe_load(Path(path).read_text())
    name = Path(path).stem
    known, terms, classes, sizes = {c.name: c.term for c in ontology.classes}, {}, {}, {}
    for value, c in d.pop("classes").items():
        c = {"name": c, "term": known.get(c)} if isinstance(c, str) else c
        if c["term"] is None or (c["name"] in known and c["term"] != known[c["name"]]):
            raise EvalSetError(f"{path}: class {c['name']!r} is not in configs/ontology.yaml with this term, and needs its own")
        classes[value], terms[c["name"]] = c["name"], c["term"]
        if "size_um" in c:
            sizes[c["name"]] = tuple(c["size_um"])
    cases = tuple(Case(**{k: tuple(v) if isinstance(v, list) else v for k, v in c.items()}) for c in d.pop("cases"))
    s = EvalSet(id=name, classes=classes, terms=terms, sizes=sizes, cases=cases,
                **{k: tuple(v) if isinstance(v, list) else v for k, v in d.items()})
    if s.provenance not in PROVENANCE or not s.provenance_note:
        raise EvalSetError(f"{path}: provenance is one of {list(PROVENANCE)}, with a note on how the labels were made")
    if s.zero not in ("background", "unknown"):
        raise EvalSetError(f"{path}: zero is background or unknown")
    if not s.roles or set(s.roles) - set(ROLES):
        raise EvalSetError(f"{path}: roles are among {ROLES}")
    for case in s.cases:
        for p in (case.image, case.labels):
            if heldout.find(s.source.get("dandiset", ""), p) is None:
                raise EvalSetError(f"{path}: specimen {case.specimen} is not in configs/heldout.yaml ({p})")
    return s


def load_sets(root: Path | None = None) -> dict[str, EvalSet]:
    root = root or (_REPO if _REPO.is_dir() else _WHEEL)
    ontology, heldout = Ontology.load(), HeldOut.load()
    return {p.stem: load_set(p, ontology, heldout) for p in sorted(root.glob("*.yaml"))}
