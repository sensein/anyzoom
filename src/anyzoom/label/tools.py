"""The tools of the labeling agent: one function each, the same input and the same output, and a card of where it works.

Input is a `Crop`: voxels with their size, and what is known about them. Output is a `Labels`: an image of the same shape in
which 0 means that nobody said anything, the names of the values, a confidence for each name, and the record of how it was
made.

The confidence is a reading by the one who ran the tool. It is no accuracy. The cards say what was measured against people.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from ..structures.blobs import blob_masks, detect_blobs
from ..structures.classes import gray_and_white, largest_parts
from ..structures.outline import fill_polygon
from .place import PLACE_ERROR


@dataclass(frozen=True)
class Strip:
    """A strip of a slab under a crop: its zarr id, the rows of the crop that it covers, and where its file states the first
    voxel of the crop to be. The joined slab may use corrected positions; the stack model goes by the stated ones."""

    id: str
    rows: tuple[int, int]
    origin_um: tuple[float, float, float]
    voxel_um: tuple[float, float, float]


@dataclass
class Crop:
    """Voxels (z, y, x) with their size and place. `origin_um` is the corner of the first voxel in the file's coordinates."""

    image: np.ndarray
    voxel_um: tuple[float, float, float]
    modality: str = ""  # lightsheet, xray or mri
    stain: str = ""  # YO, NN, LEC, for light-sheet
    source: str = ""
    level: int | str = 0
    origin_um: tuple[float, float, float] = (0.0, 0.0, 0.0)
    sample: str = ""
    subject: str = ""  # without "sub-"
    strips: tuple[Strip, ...] = ()
    empty: float | None = None  # brightness of empty space in the whole slab, for light-sheet


@dataclass
class Labels:
    labels: np.ndarray
    names: dict[int, str]
    confidence: dict[str, float]
    provenance: dict
    instances: bool = False  # each value is one object; `names` then holds one entry, 1
    notes: list[str] = field(default_factory=list)

    def share(self) -> dict[str, float]:
        if self.instances:
            return {self.names[1]: float((self.labels > 0).mean())}
        return {n: float((self.labels == k).mean()) for k, n in self.names.items()}


@dataclass(frozen=True)
class Card:
    """Where a tool works. `voxel_um`: smallest and largest voxel in the plane at which it was used with sense."""

    name: str
    structures: tuple[str, ...]
    modalities: tuple[str, ...]
    voxel_um: tuple[float, float]
    works: str
    fails: str
    measured: str
    license: str = "Apache-2.0 (this repository)"
    training_data: str = "none"
    extra: str = ""  # what has to be installed or given
    stains: tuple[str, ...] = ()

    def fits(self, crop: Crop) -> bool:
        lo, hi = self.voxel_um
        return (
            crop.modality in self.modalities
            and lo <= max(crop.voxel_um[1:]) * 1.001
            and min(crop.voxel_um[1:]) <= hi * 1.001
            and (not self.stains or not crop.stain or crop.stain in self.stains)
        )


TOOLS: dict[str, tuple[Card, Callable[..., Labels]]] = {}


def tool(card: Card):
    def add(fn: Callable[..., Labels]) -> Callable[..., Labels]:
        TOOLS[card.name] = (card, fn)
        return fn

    return add


def _record(crop: Crop, name: str, method: str, kind: str = "semantic", **settings) -> dict:
    from .. import __version__

    card = TOOLS[name][0]
    return {
        "source_image": crop.source,
        "input_level": crop.level,
        "method": method,
        "tool": f"anyzoom.label.{name}",
        "tool_version": __version__,
        "license": card.license,
        "training_data": card.training_data,
        "kind": kind,
        "settings": {k: v for k, v in settings.items() if v is not None},
        "training_use": "no: not checked by a person",
    }


def _um(crop: Crop, um: float) -> list[float]:
    return [um / v if n > 1 else 0.0 for v, n in zip(crop.voxel_um, crop.image.shape)]


TISSUE = 0.2  # light-sheet: tissue is brighter than this share of the way from empty space to the bright part of the crop


def tissue_mask(crop: Crop, share: float | None = None, smooth_um: float | None = None) -> np.ndarray:
    """Tissue: brighter than `share` of the way from empty space to the bright part (90th percentile) of the crop.

    In light-sheet `crop.empty` says how bright empty space is in this slab, so a crop full of tissue comes back as tissue.
    In MRI and HiP-CT the darkest voxels of the crop stand for it, and a crop full of tissue loses its darkest part.
    """
    from scipy.ndimage import binary_fill_holes, gaussian_filter

    g = gaussian_filter(crop.image.astype(np.float32), _um(crop, smooth_um or 2 * max(crop.voxel_um[1:])))
    if crop.modality == "lightsheet":
        lo, share = empty_of(crop), TISSUE if share is None else share
    else:
        lo, share = float(np.percentile(g, 0.5)), 0.25 if share is None else share
    hi = float(np.percentile(g, 90))
    m = g > lo + share * (hi - lo)
    if hi <= lo or m.all() or not m.any():
        return np.full(m.shape, bool(hi > lo and m.any()))
    return np.stack([binary_fill_holes(p) for p in largest_parts(m)])


def empty_of(crop: Crop) -> float:
    if crop.empty is None:
        raise ValueError(
            "give `empty`, the brightness of empty space in this slab: a crop alone cannot tell (anyzoom.label.run.empty_value)"
        )
    return crop.empty


@tool(
    Card(
        "tissue",
        ("tissue",),
        ("lightsheet", "xray", "mri"),
        (2, 1000),
        "tissue against empty background",
        "a crop full of tissue in MRI and HiP-CT: it then calls the darkest part background. Embedding medium of "
        "the same gray (HiP-CT)",
        "not against people; one threshold for a picture",
    )
)
def tissue(crop: Crop, share: float | None = None) -> Labels:
    m = tissue_mask(crop, share)
    out = np.where(m, 2, 1).astype(np.uint8)
    notes = ["no background found: all of the crop is called tissue"] if m.all() else []
    if crop.modality != "lightsheet":
        notes.append("if the crop holds no empty space, the part called background is tissue")
    return Labels(
        out,
        {1: "background", 2: "tissue"},
        {"tissue": 0.9, "background": 0.9 if crop.modality == "lightsheet" else 0.6},
        _record(crop, "tissue", "one threshold between background and tissue", share=share),
        notes=notes,
    )


def otsu(values: np.ndarray, bins: int = 256) -> float:
    """The threshold that separates two groups of values best (Otsu)."""
    n, edges = np.histogram(values, bins)
    mid = (edges[1:] + edges[:-1]) / 2
    w = np.cumsum(n)
    m = np.cumsum(n * mid)
    with np.errstate(divide="ignore", invalid="ignore"):
        between = (m[-1] * w / w[-1] - m) ** 2 / (w * (w[-1] - w))
    return float(mid[np.nanargmax(np.where(np.isfinite(between), between, -1))])


def graininess(crop: Crop, detail_um: float | None = None, over_um: float = 180.0, tissue=None) -> np.ndarray:
    """Spread of the finest detail over the local brightness (log). Cells make gray matter grainy, fibers are smooth. Lines
    along the strips (x) are taken out first."""
    from scipy.ndimage import gaussian_filter, uniform_filter1d

    v = crop.image.astype(np.float32) - empty_of(crop)
    p = max(crop.voxel_um[1:])
    s, w = [0.0, *_um(crop, detail_um or 1.2 * p)[1:]], [0.0, *_um(crop, over_um)[1:]]
    h = v - gaussian_filter(v, s)
    h = h - uniform_filter1d(h, max(3, min(81, v.shape[2] // 4)), axis=2)
    t = np.ones(v.shape, bool) if tissue is None else tissue
    e = np.minimum(h**2, np.percentile(h[t] ** 2, 97)) * t
    n = gaussian_filter(t.astype(np.float32), w) + 1e-3
    m = gaussian_filter(v * t, w) / n
    return 0.5 * np.log(np.maximum(gaussian_filter(e, w) / n, 1e-3)) - np.log(np.maximum(m, 1))


APART = 0.5  # natural log; a limit from two images, not a tested check


@tool(
    Card(
        "gray_white_grain",
        ("cortex", "white_matter"),
        ("lightsheet",),
        (10, 60),
        "cortex against white matter in YO and NN at about 20 to 60 um, where bright cells show as grain, in a crop that holds "
        "both. It was used where cortex was brighter than white matter and where it was darker",
        "It does not run by itself: a crop with only one of the two can still come out as both, and there is no tested check for "
        "it. Look first whether both are there. Cortex and white matter came out swapped in 11 % of the windows of slab 24. "
        "80 um and coarser. Dark cells, or an inverted image, were never tried, and the measure divides by the brightness. "
        "Vessels and strip edges are grainy too; deep gray nuclei count as cortex; the border is right to about 0.2 mm only",
        "windows of 2 mm that hold both, median share of voxels that agree with the label: 0.96 in slab 164, 0.87 in 24, 1.00 in "
        "127, where a person checked the label but grain helped to make it; 0.94 in 58 and 0.85 in 165, against "
        "outlines of a model. "
        "The tool alone was not judged by a person",
        extra="the brightness of empty space in the whole slab (`empty`; `read_crop` finds it)",
        stains=("YO", "NN"),
    )
)
def gray_white_grain(crop: Crop, split: float | None = None, over_um: float = 180.0, min_mm2: float = 0.3) -> Labels:
    """Refuses a crop whose two groups lie closer than `APART`, unless `split` is given: one threshold always finds two groups."""
    from scipy.ndimage import label, median_filter

    t = tissue_mask(crop)
    g = graininess(crop, over_um=over_um, tissue=t)
    g = median_filter(g, size=(min(3, g.shape[0]), 5, 5))
    if not t.any():
        raise ValueError("the crop is empty")
    chosen, split = split is None, otsu(g[t]) if split is None else split
    low, high = g[t & (g <= split)], g[t & (g > split)]
    apart = float(high.mean() - low.mean()) if len(low) and len(high) else 0.0
    if chosen and apart < APART:
        raise ValueError(
            f"the grain does not fall into two groups (distance {apart:.2f}, at least {APART} needed): the crop "
            f"looks like cortex only or "
            "white matter only. Take a larger crop, or give `split` if you see both"
        )
    notes = ["the tool does not know whether both cortex and white matter are here: look before you use it"]
    if t.all():
        notes.append("no background in the crop")
    out = np.where(t, np.where(g > split, 2, 1), 0).astype(np.uint8)
    least = min_mm2 * 1e6 / (crop.voxel_um[1] * crop.voxel_um[2])
    for z in range(len(out)):
        for k in (1, 2):
            parts, _ = label(out[z] == k)
            size = np.bincount(parts.ravel())
            size[0] = 1 << 40
            out[z][(size < least)[parts]] = 3 - k
    out[~t] = 3
    return Labels(
        out,
        {1: "white_matter", 2: "cortex", 3: "background"},
        {"white_matter": 0.6, "cortex": 0.6, "background": 0.9},
        _record(
            crop,
            "gray_white_grain",
            "spread of the finest detail over the local brightness, one threshold",
            split=split,
            over_um=over_um,
            apart=round(apart, 3),
        ),
        notes=notes,
    )


@tool(
    Card(
        "gray_white_gain",
        ("cortex", "white_matter", "gray_matter"),
        ("mri", "xray"),
        (60, 1000),
        "two tissue classes of known brightness under one smooth gain, ex vivo MRI and HiP-CT",
        "gray matter that lies between the two values, such as globus pallidus and thalamus; needs the two values from "
        "the picture",
        "MRI, two hemispheres not used to choose it: Dice of cortex 0.93 and 0.97, border within a voxel; HiP-CT unchecked",
    )
)
def gray_white_gain(
    crop: Crop,
    white: float,
    gray: float,
    smooth_um: float | None = None,
    drift_um=(14000.0, 7000.0),
    tissue_share: float = 0.5,
    tissue: np.ndarray | None = None,
    rim_um: float = 0.0,
) -> Labels:
    from scipy.ndimage import binary_erosion, distance_transform_edt

    t = tissue_mask(crop, tissue_share) if tissue is None else tissue
    rim = np.zeros(t.shape, bool)
    if rim_um:
        rim = t & (distance_transform_edt(t, sampling=crop.voxel_um) < rim_um)
    seed = rim if rim.any() else t & (np.abs(crop.image - gray) < 0.1 * abs(gray - white)) & binary_erosion(t)
    p = crop.voxel_um[1]
    lab, _ = gray_and_white(
        crop.image.astype(np.float32),
        t,
        seed if rim.any() else np.zeros_like(t),
        white,
        gray,
        p,
        smooth_um or p,
        drift_um=drift_um,
    )
    out = np.where(t, lab, 3).astype(np.uint8)
    return Labels(
        out,
        {1: "white_matter", 2: "gray_matter", 3: "background"},
        {"white_matter": 0.8, "gray_matter": 0.75, "background": 0.9},
        _record(
            crop,
            "gray_white_gain",
            "two brightness values under one smooth gain",
            white=white,
            gray=gray,
            drift_um=list(drift_um),
        ),
    )


def depth(outer: np.ndarray, inner: np.ndarray, between: np.ndarray, voxel_um, rounds: int = 400) -> np.ndarray:
    """0 at `outer`, 1 at `inner`, and in `between` the solution of the Laplace equation, plane by plane."""
    from scipy.ndimage import distance_transform_edt

    a = distance_transform_edt(~outer, sampling=voxel_um)
    b = distance_transform_edt(~inner, sampling=voxel_um)
    d = np.where(between, a / np.maximum(a + b, 1e-6), np.where(inner, 1.0, 0.0)).astype(np.float32)
    known = np.pad(outer | inner | between, ((0, 0), (1, 1), (1, 1)))  # the rim of the crop: nothing flows across it
    q = np.pad(d, ((0, 0), (1, 1), (1, 1)))
    for _ in range(rounds):
        s, n = np.zeros_like(d), np.zeros_like(d)
        for ax, w in ((1, 1 / voxel_um[1] ** 2), (2, 1 / voxel_um[2] ** 2)):
            for step in (1, -1):
                ok = np.roll(known, step, ax)[:, 1:-1, 1:-1]
                s += w * ok * np.roll(q, step, ax)[:, 1:-1, 1:-1]
                n += w * ok
        d = np.where(between & (n > 0), s / np.maximum(n, 1e-12), d)
        q[:, 1:-1, 1:-1] = d
    return d


def profile(image: np.ndarray, depth_: np.ndarray, where: np.ndarray, bins: int = 50) -> tuple[np.ndarray, np.ndarray]:
    """Median of the image and its robust spread at each depth, both over the median of the whole."""
    k = np.clip((depth_[where] * bins).astype(int), 0, bins - 1)
    v = image[where].astype(np.float32)
    mid = np.median(v)
    out = np.full((2, bins), np.nan)
    for i in range(bins):
        q = v[k == i]
        if len(q) > 20:
            out[:, i] = np.median(q) / mid, (np.percentile(q, 95) - np.percentile(q, 50)) / mid
    return out[0], out[1]


@tool(
    Card(
        "layers",
        ("layer_1", "layer_4", "cortical bands"),
        ("lightsheet", "mri"),
        (5, 160),
        "bands of cortex at fixed shares of the depth between two borders that are right; the shares come from the "
        "profile and the picture",
        "borders that are off carry the error into every layer. Around the bottom of a sulcus layers do not keep "
        "their share: the "
        "border of layers I and II went from 0.16 to 0.40 of the depth, and the model of equal volume did not repair it (0.19 to "
        "0.35; on a bank it was worse). Draw each border there. Names of layers need cells or an atlas",
        "MRI: Dice 0.83 to 0.87 for two layer groups after three human examples; light-sheet unchecked",
        stains=("YO", "NN"),
    )
)
def layers(crop: Crop, outer: np.ndarray, inner: np.ndarray, cortex: np.ndarray, cuts, names, confidence=None) -> Labels:
    """`cuts` are depths from 0 (surface) to 1 (white matter) between the bands `names`, outermost first."""
    if len(names) != len(cuts) + 1:
        raise ValueError("one more name than cuts")
    d = depth(outer, inner, cortex, crop.voxel_um)
    out = np.where(cortex, np.digitize(d, cuts) + 1, 0).astype(np.uint8)
    table = {i + 1: n for i, n in enumerate(names)}
    return Labels(
        out,
        table,
        {n: (confidence or {}).get(n, 0.5) for n in names},
        _record(crop, "layers", "fixed shares of the depth between two borders (Laplace)", cuts=list(map(float, cuts))),
    )


def dim_rows(crop: Crop, share: float = 0.6, over_um: float = 60.0) -> list[tuple[int, int]]:
    """Ranges of rows, across the strips, in which bright detail stands out from the haze, relative to its brightness, less than
    `share` of what it does in the crop as a whole."""
    from scipy.ndimage import gaussian_filter1d, label

    v = crop.image.astype(np.float32)
    mid = np.median(v, axis=2)
    top = (np.percentile(v, 98, axis=2) - mid) / np.maximum(mid, 1)
    top = gaussian_filter1d(np.median(top, axis=0), over_um / crop.voxel_um[1])
    parts, n = label(top < share * np.median(top))
    rows = [np.flatnonzero(parts == i + 1) for i in range(n)]
    return [(int(q[0]), int(q[-1]) + 1) for q in rows if len(q) * crop.voxel_um[1] >= over_um]


@tool(
    Card(
        "cells",
        ("nucleus_soma",),
        ("lightsheet",),
        (1, 6),
        "bright round cells of known size, YO and NN at 1 to 3 um; counts and centers",
        "cells darker than their surroundings, as in an inverted image: it finds the gaps between them. Touching "
        "cells merge or split; dim strips. The notes name rows where few cells stand out, which can be white "
        "matter as well; NN in some slabs; 5 um voxels show most large "
        "cells only; masks are rough",
        "CellSeg3D (people): F1 of centers 0.91, 0.81 with one setting for all volumes. With half of each volume dimmed to 35 %, "
        "`local_um` raises 0.73 to 0.77. In a dim strip of slab 128 it finds 19 % of the usual number in place "
        "of 9 %; YO slab 164 agrees with Cellpose-SAM on 91 to 92 % of cells, which is "
        "no accuracy",
        stains=("YO", "NN"),
    )
)
def cells(
    crop: Crop,
    diameter_um: float,
    k: float = 4.0,
    valid: np.ndarray | None = None,
    height: float = 0.45,
    local_um: float = 0.0,
) -> Labels:
    """`local_um` follows the noise within the plane, so that a dim part gets a threshold of its own. The notes name rows
    where few bright
    cells stand out. The tool cannot tell a dim strip from tissue with few cells."""
    s = [max(diameter_um / 2.35 / v * 0.9, 0.6) for v in crop.voxel_um]
    at, strength = detect_blobs(crop.image, s, k, valid, local_um / crop.voxel_um[1])
    m = blob_masks(crop.image, at, s, reach=2.2, height=height)
    out = Labels(
        m,
        {1: "nucleus_soma"},
        {"nucleus_soma": 0.7},
        _record(
            crop,
            "cells",
            "Laplacian of a Gaussian at one size, peaks over a robust noise level",
            "instances",
            diameter_um=diameter_um,
            k=k,
            height=height,
            local_um=local_um or None,
        ),
        instances=True,
    )
    out.provenance["count"] = len(at)
    for a, b in dim_rows(crop):
        out.notes.append(
            f"few bright cells stand out in rows {a} to {b} (of {crop.image.shape[1]}): either a dim strip or "
            f"tissue with few cells. "
            "Look at another stain"
        )
    return out


@tool(
    Card(
        "cellpose_sam",
        ("nucleus_soma",),
        ("lightsheet",),
        (1, 3),
        "a second opinion on cells: YO at 2.6 um in slab 164, NN at 2.6 um in slab 165; the voxels as they are, without a size",
        "YO in slab 127, NN in three of four slabs, every view at 5 um, mouse nuclei below the blob detector",
        "CellSeg3D (people): F1 of centers 0.75, below `cells`",
        license="code and weights BSD-3-Clause",
        training_data="INCLUDES NON-COMMERCIAL SETS (CC BY-NC), as its authors state. Keep these labels apart",
        extra="cellpose 4 with the weights cpsam_v2 and a GPU, run outside of this package "
        "(scripts/structures/cells_cellpose.py)",
        stains=("YO", "NN"),
    )
)
def cellpose_sam(crop: Crop, masks: np.ndarray) -> Labels:
    """The masks of a run made elsewhere, with the record that belongs to them."""
    if masks.shape != crop.image.shape:
        raise ValueError(f"masks of {masks.shape} for a crop of {crop.image.shape}")
    out = Labels(
        masks.astype(np.int32),
        {1: "nucleus_soma"},
        {"nucleus_soma": 0.6},
        _record(crop, "cellpose_sam", "Cellpose-SAM, flows from planes in three directions, no size given", "instances"),
        instances=True,
    )
    out.provenance["count"] = len(np.unique(masks[masks > 0]))
    return out


@tool(
    Card(
        "vessels",
        ("vessel_segment",),
        ("lightsheet",),
        (2, 30),
        "bright vessels in LEC as ridges over a slow glow, best where the glow is low",
        "where the glow is high most of what it finds is noise; capillaries break into pieces, and joining the pieces by their "
        "direction did not help. False wide vessels: a dark hole of 100 um without a wall, the inside of a loop "
        "of one thin vessel, and "
        "a mesh of thin lines (6.5 % of the voxels wide against 0.9 % thin, in a made-up image)",
        "not against people. The wide class was set up and looked at in the same three crops of two slabs",
        stains=("LEC",),
    )
)
def vessels(
    crop: Crop,
    radii_um=(5.0, 10.0),
    glow_um: float = 40.0,
    high: float = 9.0,
    low: float = 4.0,
    min_length_um: float = 40.0,
    wide_um: float = 40.0,
) -> Labels:
    """Thin vessels (1) are ridges, by hysteresis in units of the robust noise of the ridge measure. Vessels wider than
    `wide_um` (2) are bright bodies at a coarser scale, with what a closed bright wall encloses, so that a hollow one comes
    out whole. 0 turns that off."""
    from scipy.ndimage import find_objects, label

    best = _ridge(crop, radii_um, glow_um)
    r = best / (np.median(best[best > 0]) + 1e-9)
    parts, _ = label(r > low, np.ones((3, 3, 3)))
    boxes = find_objects(parts)
    keep = [
        k
        for k in np.unique(parts[r > high])
        if k and np.sqrt(sum(((b.stop - b.start) * v) ** 2 for b, v in zip(boxes[k - 1], crop.voxel_um))) > min_length_um
    ]
    out = np.isin(parts, keep).astype(np.uint8)
    names = {1: "vessel_segment"}
    if wide_um:
        wide = _wide(crop, out > 0, wide_um)
        out[wide] = 2
        names[2] = "wide_vessel"
    return Labels(
        out,
        names,
        dict.fromkeys(names.values(), 0.6),
        _record(
            crop,
            "vessels",
            "ridges of the log image over a slow glow, hysteresis; wide ones by body and wall",
            radii_um=list(radii_um),
            glow_um=glow_um,
            high=high,
            low=low,
            min_length_um=min_length_um,
            wide_um=wide_um,
        ),
    )


def _ridge(crop: Crop, radii_um, glow_um: float) -> np.ndarray:
    from scipy.ndimage import gaussian_filter

    u = np.log1p(np.maximum(crop.image, 0).astype(np.float32))
    u = u - gaussian_filter(u, _um(crop, glow_um))
    best = np.zeros_like(u)
    for r in radii_um:
        s = [max(q, 0.6) if q else 0 for q in _um(crop, r * 0.7)]
        h = {}
        for i in range(3):
            for j in range(i, 3):
                h[i, j] = gaussian_filter(u, s, order=[(a == i) + (a == j) for a in range(3)]) * max(s[i], 0.6) * max(s[j], 0.6)
        m = np.stack([np.stack([h[min(i, j), max(i, j)] for j in range(3)], -1) for i in range(3)], -2)
        w = np.linalg.eigvalsh(m)
        best = np.maximum(best, np.where((w[..., 0] < 0) & (w[..., 1] < 0), np.sqrt(np.abs(w[..., 0] * w[..., 1])), 0))
    return best


KEEPS = 0.55  # share of its height that a vessel of the asked width keeps when it is smoothed


def _wide(crop: Crop, thin: np.ndarray, wide_um: float) -> np.ndarray:
    """Vessels wider than `wide_um`: bodies that are bright after smoothing over a third of that width, and the inside of closed
    walls."""
    from scipy.ndimage import (
        binary_closing,
        binary_fill_holes,
        binary_opening,
        distance_transform_edt,
        gaussian_filter,
        label,
        maximum_filter,
    )

    vox = np.asarray(crop.voxel_um, float)
    u = np.log1p(np.maximum(crop.image, 0).astype(np.float32))
    g = gaussian_filter(u, _um(crop, wide_um / 4)) - gaussian_filter(u, _um(crop, 3 * wide_um))
    noise = 1.4826 * np.median(np.abs(g - np.median(g))) + 1e-6
    bright = g > np.median(g) + 4 * noise
    # a thin vessel fades when it is smoothed over the width that is asked for, a wide one does not
    sharp = gaussian_filter(u, _um(crop, wide_um / 16)) - gaussian_filter(u, _um(crop, 3 * wide_um))
    peak = maximum_filter(sharp, size=[max(1, int(wide_um / v) | 1) for v in vox])
    seed = bright & (g > KEEPS * peak) & (distance_transform_edt(bright, sampling=vox) > 0.4 * wide_um)
    body = bright & (distance_transform_edt(~seed, sampling=vox) < 0.6 * wide_um)
    wall = binary_closing(thin | body, np.ones((1, 3, 3)), iterations=2)
    out = body.copy()
    plane = vox[1] * vox[2]
    for z in range(len(out)):
        holes, _ = label(binary_fill_holes(wall[z]) & ~wall[z])
        area = np.bincount(holes.ravel()) * plane
        area[0] = 0
        inside = binary_opening(((area > (wide_um / 3) ** 2) & (area < (6 * wide_um) ** 2))[holes])
        if inside.any():
            rim = distance_transform_edt(~inside, sampling=vox[1:]) < wide_um / 2
            out[z] |= inside | (rim & wall[z])
    return out


@tool(
    Card(
        "grow",
        ("any part that differs in brightness from what is around it",),
        ("lightsheet", "xray", "mri"),
        (1, 1000),
        "one structure with a clear edge, inside an outline that was drawn or a region that is known",
        "leaks where the edge fades; needs a person or an agent to give the place and the threshold",
        "not against people",
    )
)
def grow(
    crop: Crop,
    name: str,
    inside: np.ndarray,
    above: float | None = None,
    below: float | None = None,
    smooth_um: float | None = None,
    confidence: float = 0.7,
    min_voxels: int = 20,
    fill: bool = False,
) -> Labels:
    from scipy.ndimage import binary_fill_holes, gaussian_filter

    if above is None and below is None:
        raise ValueError("give `above` or `below`")
    g = gaussian_filter(crop.image.astype(np.float32), _um(crop, smooth_um or min(crop.voxel_um[1:]) * 0.7))
    m = inside & (g > above if above is not None else True) & (g < below if below is not None else True)
    m = largest_parts(m, 0.05, min_voxels)
    if fill:
        m = np.stack([binary_fill_holes(p) for p in m])
    return Labels(
        m.astype(np.uint8),
        {1: name},
        {name: confidence},
        _record(crop, "grow", "threshold inside a known region", above=above, below=below, smooth_um=smooth_um),
    )


@tool(
    Card(
        "strips",
        ("strip_artifact",),
        ("lightsheet",),
        (2, 330),
        "rows that are darker or brighter than the rows above and below along the whole width, from the seams of "
        "strips and uneven light",
        "a real border that runs along x looks the same; look at the picture",
        "not against people",
    )
)
def strips(crop: Crop, over_um: float = 1500.0, k: float = 4.0) -> Labels:
    from scipy.ndimage import median_filter

    v = np.log1p(np.maximum(crop.image, 0).astype(np.float32))
    n = max(3, int(over_um / crop.voxel_um[1]) | 1)
    row = np.median(v - median_filter(v, size=(1, n, 1)), axis=2)
    s = 1.4826 * np.median(np.abs(row - np.median(row))) + 1e-6
    bad = np.abs(row - np.median(row)) > k * s
    out = np.repeat(bad[:, :, None], v.shape[2], 2).astype(np.uint8)
    return Labels(
        out,
        {1: "strip_artifact"},
        {"strip_artifact": 0.6},
        _record(crop, "strips", "rows off the running median of their neighbors", over_um=over_um, k=k),
    )


@tool(
    Card(
        "regions",
        ("regions of the MRI",),
        ("lightsheet",),
        (30, 330),
        "says which regions of the brain lie where, for slabs of sub-MITU01",
        "borders follow no edge of the image; sulcal gray matter ends up in the wrong gyrus",
        f"place: {PLACE_ERROR}. Regions unchecked",
        license="Apache-2.0 (this repository, SynthSeg); slabs.json of sensein/allineate CC-BY-4.0, from DANDI:000108 "
        "and DANDI:000026",
        training_data="SynthSeg: synthetic images made from label maps",
        extra="slabs.json, and a SynthSeg run on the MRI (scripts/label/synthseg_mri.py)",
    )
)
def regions(crop: Crop, places) -> Labels:
    zyx = np.indices(crop.image.shape).reshape(3, -1).T
    at = np.array(places.at(places.scanner_mm(crop, zyx)))
    names = [n for n in np.unique(at) if n != "outside"]
    out = np.zeros(len(at), np.uint8)
    for i, n in enumerate(names):
        out[at == n] = i + 1
    return Labels(
        out.reshape(crop.image.shape),
        {i + 1: n for i, n in enumerate(names)},
        dict.fromkeys(names, 0.4),
        _record(crop, "regions", "SynthSeg on the MRI, carried by the matrix of the slab"),
    )


@tool(
    Card(
        "shapes",
        ("anything that can be outlined by eye",),
        ("lightsheet", "xray", "mri"),
        (1, 1000),
        "outlines drawn in allineate or given as polygons; best for layers, nuclei and odd structures, and to correct "
        "other tools",
        "one plane at a time; a model that draws sees less than a person and is too sure",
        "hand labels of a model, unchecked",
    )
)
def shapes(crop: Crop, polygons, planes: int = 1, confidence=None, drawn_with: str = "polygon") -> Labels:
    """`polygons`: (name, plane, [(y, x), ...] in um from the corner of the crop, width in um or None). Later ones lie on top. A
    width makes a line of that width out of an open line. Each covers `planes` planes around its own."""
    names = list(dict.fromkeys(p[0] for p in polygons))
    out = np.zeros(crop.image.shape, np.uint8)
    vox = np.asarray(crop.voxel_um[1:])
    for name, z, points, width in polygons:
        q = np.asarray(points, float)
        m = fill_polygon(q / vox - 0.5, out.shape[1:]) if width is None else near_line(q, out.shape[1:], vox, width / 2)
        a = z - planes // 2
        out[max(a, 0) : max(a + planes, 0), m] = names.index(name) + 1
    return Labels(
        out,
        {i + 1: n for i, n in enumerate(names)},
        {n: (confidence or {}).get(n, 0.6) for n in names},
        _record(crop, "shapes", "outlines drawn by an AI agent", drawn_with=drawn_with, planes=planes, shapes=len(polygons)),
    )


def near_line(points_um: np.ndarray, shape, voxel_um, reach_um: float) -> np.ndarray:
    """Pixels no farther than `reach_um` from an open line."""
    y, x = np.indices(shape)
    p = np.stack([(y + 0.5) * voxel_um[0], (x + 0.5) * voxel_um[1]], -1)
    d = np.full(shape, np.inf)
    for a, b in zip(points_um[:-1], points_um[1:]):
        ab = b - a
        t = np.clip(((p - a) @ ab) / max(ab @ ab, 1e-9), 0, 1)
        d = np.minimum(d, np.linalg.norm(p - a - t[..., None] * ab, axis=-1))
    return d <= reach_um


def fitting(crop: Crop, structure: str = "") -> list[Card]:
    """Cards of the tools made for this modality, stain and voxel size, and for the structure if one is named."""
    return [c for c, _ in TOOLS.values() if c.fits(crop) and (not structure or structure in c.structures)]


def dice(a: np.ndarray, b: np.ndarray) -> float:
    n = a.sum() + b.sum()
    return float(2 * (a & b).sum() / n) if n else float("nan")
