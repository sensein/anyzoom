"""`anyzoom label`: what is known about a crop before anything is labeled, and the labels of the tools that can run by
themselves.

The command does not decide what is in a crop. It collects what the one who looks needs: the place, the size of a voxel against
the size of each structure, the tools that fit, and a picture in three windows. docs/labeling-agent.md says how to go on from
there.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

from ..ontology import Ontology
from ..sources.ngff import read_pyramid
from ..sources.slab import Slab
from ..structures.io import open_image, write_labels
from ..structures.view import panel, percentile_display, sheet
from .place import PLACE_ERROR, SUBJECT, Places
from .tools import TOOLS, Crop, Labels, Strip, cells, fitting, regions, tissue, vessels

STAINS = {"YO": "YOYO: nuclei of all cells", "NN": "NeuN: cell bodies of neurons", "LEC": "lectin: walls of vessels"}
SHOWS = {
    "xray": "HiP-CT: density. Fibers are a little brighter than gray matter, empty vessels are dark",
    "mri": "MRI: the contrast depends on the sequence. Look which side of the cortex is bright before naming anything",
}


def modality_of(path: str) -> str:
    """By the BIDS suffix. An image of another kind is `unknown`, and no tool offers itself for it."""
    name = path.rsplit("/", 1)[-1]
    if re.search(r"_SPIM\.", name):
        return "lightsheet"
    if re.search(r"_XPCT\.", name):
        return "xray"
    if re.search(r"_(T1w|T2w|T2starw|FLASH|MEGRE|VFA|PDw|MP2RAGE|dwi)\.", name):
        return "mri"
    return "unknown"


def named(source: str) -> tuple[str, str]:
    """Dandiset and path of `dandiset:path`. Another way to write the same address could get past the list of held-out tissue,
    so only the plain one is taken."""
    dandiset, _, path = source.partition(":")
    parts = path.split("/")
    if not re.fullmatch(r"\d{6}", dandiset) or not path or {"", ".", ".."} & set(parts) or re.search(r"[\\%?#\s]", path):
        raise ValueError("give the source as dandiset:path, with six digits and the path as the archive lists it")
    return dandiset, path


def strips_of(im, level: int, lo, hi) -> tuple[Strip, ...]:
    """The strips under a box, with the positions that their own files state."""
    id_ = re.compile(r"/zarr/([0-9a-f-]{36})")
    if not isinstance(im.group, Slab):
        lv, found = im.pyramid.levels[level], id_.search(im.asset.url)
        origin = tuple(float(t + a * v) for t, a, v in zip(lv.translation_um, lo, lv.voxel_um))
        return (Strip(found[1], (0, int(hi[1] - lo[1])), origin, tuple(map(float, lv.voxel_um))),) if found else ()
    out = []
    for off, (group, p) in zip(im.group.offsets[level], im.group.strips):
        a, b = int(off[1]), int(off[1]) + p.spatial_shape(level)[1]
        if b <= lo[1] or a >= hi[1]:
            continue
        lv, found = read_pyramid(group, p.url).levels[level], id_.search(p.url)
        if not found:
            return ()
        origin = tuple(float(t + (q - o) * v) for t, q, o, v in zip(lv.translation_um, lo, off, lv.voxel_um))
        out.append(Strip(found[1], (a - int(lo[1]), b - int(lo[1])), origin, tuple(map(float, lv.voxel_um))))
    return tuple(out)


def empty_value(im) -> float | None:
    """The brightness of empty space around the tissue of a whole slab or strip: a low percentile at the coarsest level,
    without the
    voxels that hold no data. A crop alone can't tell, because it may be full of tissue."""
    v = im.read(len(im.pyramid.levels) - 1)
    v = v[v > 0]
    return float(np.percentile(v, 0.5)) if v.size else None


def read_crop(source: str, level: int, box, stitch: bool | None = None, fetcher=None, assets=None) -> Crop:
    """`source` is dandiset:path; `box` is z0 y0 x0 z1 y1 x1 in voxels of the level. A held-out image is refused before it is
    read."""
    dandiset, path = named(source)
    whole = "_SPIM." in path and "_chunk-" not in path
    im = open_image(dandiset, path, fetcher, assets, stitch=whole if stitch is None else stitch)
    lo, hi = np.array(box[:3], int), np.array(box[3:], int)
    if (lo < 0).any() or (hi <= lo).any() or (hi > im.shape(level)).any():
        raise ValueError(f"the box must lie in {im.shape(level)}")
    lv = im.pyramid.levels[level]
    subject, sample, stain = (re.search(rf"(?:^|[/_]){k}-([A-Za-z0-9]+)", path) for k in ("sub", "sample", "stain"))
    voxel = tuple(float(v) for v in lv.voxel_um)
    return Crop(
        im.read(level, lo, hi),
        voxel,
        modality_of(path),
        stain[1] if stain else "",
        f"dandi:{dandiset}/{path}",
        level,
        tuple(float(t + a * v) for t, a, v in zip(lv.translation_um, lo, voxel)),
        sample[1] if sample else "",
        subject[1] if subject else "",
        strips_of(im, level, lo, hi),
        empty_value(im) if modality_of(path) == "lightsheet" else None,
    )


def describe(crop: Crop, places: Places | None = None, ontology: Ontology | None = None) -> dict:
    """The facts to have before looking. No structure is named here as present."""
    ontology = ontology or Ontology.load()
    voxel = max(crop.voxel_um[1:])
    seen = ontology.shown(crop.voxel_um, crop.image.shape, crop.modality)
    if not crop.image.size or not crop.image.any():
        raise ValueError("the crop is empty")
    lo, mid, hi = (float(q) for q in np.percentile(crop.image, (1, 50, 99)))
    out = {
        "source": crop.source,
        "level": crop.level,
        "voxel_um": [round(v, 3) for v in crop.voxel_um],
        "field_mm": [round(n * v / 1000, 3) for n, v in zip(crop.image.shape, crop.voxel_um)],
        "image_shows": STAINS.get(crop.stain) or SHOWS.get(crop.modality, "unknown"),
        "by_size": {
            c.name: {"visible_as": s, "voxels_across": [round(q / voxel, 1) if q else None for q in c.size_um]}
            for c, s in zip(ontology.classes, seen)
        },
        "intensity": {
            "p1": lo,
            "median": mid,
            "p99": hi,
            "saturated": float((crop.image == crop.image.max()).mean()),
            "empty": float((crop.image == 0).mean()),
        },
        "tools": {
            c.name: {
                "for": list(c.structures),
                "works": c.works,
                "fails": c.fails,
                "measured": c.measured,
                "license": c.license,
                "training_data": c.training_data,
                "needs": c.extra,
            }
            for c in fitting(crop)
        },
        "to_do": "look in several windows and at neighboring planes, then name what is there with the evidence for it",
    }
    if places is not None and crop.subject == SUBJECT and crop.sample:
        try:
            found = places.expected(crop)
            out["place"] = {
                "regions": [
                    {"name": e.name, "share": e.share, "distance_mm": e.distance_mm, "depth_mm": e.depth_mm, "expect": e.expect}
                    for e in found
                ],
                "error_of_slab_mm": places.error_mm(crop.sample, crop.stain),
                "note": f"SynthSeg on the MRI at 1 mm, through the matrix of the slab. Error of the place: {PLACE_ERROR}. "
                f"It says what to "
                "look for",
            }
        except (KeyError, ValueError) as e:
            out["place"] = {"regions": [], "note": f"the place is not known: {e}"}
    return out


def by_itself(crop: Crop, structure: str, places: Places | None = None) -> Labels:
    """The tool that labels a structure without a person or an agent choosing settings from the picture."""
    fits = {c.name for c in fitting(crop)}
    voxel = max(crop.voxel_um[1:])
    if structure == "nucleus_soma" and "cells" in fits:
        return cells(crop, diameter_um=13.0 if crop.stain == "NN" else 10.0)
    if structure == "vessel_segment" and "vessels" in fits:
        r = max(5.0, 0.6 * voxel)
        return vessels(
            crop, radii_um=(r, 1.8 * r), glow_um=max(40.0, 6 * voxel), high=9.0, low=4.0, min_length_um=max(60.0, 5 * voxel)
        )
    if structure == "tissue":
        return tissue(crop)
    if structure == "regions" and places is not None:
        return regions(crop, places)
    named = [c.name for c, _ in TOOLS.values() if crop.modality in c.modalities and structure in c.structures]
    raise ValueError(
        f"no tool labels {structure} at {voxel:g} um in this kind of image by itself. "
        + (f"With settings from the picture: {', '.join(named)}. " if named else "")
        + "Or draw it (anyzoom.label.annotator)"
    )


def picture(crop: Crop, labels: dict[str, Labels] | None = None, height: int = 420):
    """The middle plane in three windows, the first and last plane, and each label over the middle plane."""
    z, um = crop.image.shape[0] // 2, crop.voxel_um[1:]
    mid = crop.image[z].astype(np.float32)
    shots = [
        panel(mid, um, percentile_display(mid, p, gamma=g), t, None, height)
        for p, g, t in (((1, 99.7), 1.0, "middle, wide window"), ((20, 99.9), 0.6, "bright end"), ((0.1, 80), 1.0, "dark end"))
    ]
    shots += [
        panel(
            crop.image[k].astype(np.float32),
            um,
            percentile_display(crop.image[k].astype(np.float32), (1, 99.7)),
            f"plane {k}",
            None,
            height,
        )
        for k in sorted({0, crop.image.shape[0] - 1} - {z})
    ]
    shots += [panel(mid, um, percentile_display(mid, (1, 99.7)), n, r.labels[z], height) for n, r in (labels or {}).items()]
    return sheet(shots, 3)


def run(crop: Crop, out: str | Path, structures=(), places: Places | None = None) -> dict:
    """Write report.json, picture.png and one label image for each structure that a tool can label by itself."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    report, made = describe(crop, places), {}
    report["labels"] = {}
    for s in structures:
        try:
            r = by_itself(crop, s, places)
        except ValueError as e:
            report["labels"][s] = {"made": False, "why": str(e)}
            continue
        made[s] = r
        write_labels(
            out / f"{s}.ome.zarr",
            np.minimum(r.labels, 1) if r.instances else r.labels,
            crop.voxel_um,
            crop.origin_um,
            r.names,
            r.provenance,
        )
        if r.instances:
            np.savez_compressed(out / f"{s}_instances.npz", labels=r.labels.astype(np.int32))
        report["labels"][s] = {
            "made": True,
            "tool": r.provenance["tool"],
            "names": r.names,
            "share": r.share(),
            "confidence": r.confidence,
            "notes": r.notes,
            "checked": "no: look at it before you use it",
        }
    picture(crop, made).save(out / "picture.png")
    (out / "report.json").write_text(json.dumps(report, indent=1))
    return report
