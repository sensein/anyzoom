"""Where am I? The regions to expect in a crop of a light-sheet slab of sub-MITU01, from the MRI of the same brain.

Two files are needed, and neither is in this repository. The matrices of the slabs come from the stack model of
sensein/allineate (docs/models/runs/stack/slabs.json, its docs/models/STACK.md). The regions are a SynthSeg run on the MRI of
DANDI:000108; scripts/label/synthseg_mri.py makes the input. SynthSeg expects a whole brain, and only one hemisphere was
scanned, so it runs on the hemisphere joined with its own mirror image.

A place is right to about 1 mm in the plane of a slab, and SynthSeg itself is no better than its 1 mm voxels. The list says
what to look for. It is not a label.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import numpy as np

ERROR_MM = 1.5  # of a border: 1 mm from the place of the slab, 1 mm from the voxels of SynthSeg
SUBCORTICAL = {
    2: "cerebral white matter",
    3: "cerebral cortex",
    4: "lateral ventricle",
    5: "inferior lateral ventricle",
    7: "cerebellar white matter",
    8: "cerebellar cortex",
    10: "thalamus",
    11: "caudate nucleus",
    12: "putamen",
    13: "globus pallidus",
    14: "third ventricle",
    15: "fourth ventricle",
    16: "brainstem",
    17: "hippocampus",
    18: "amygdala",
    24: "cerebrospinal fluid",
    26: "nucleus accumbens",
    28: "ventral diencephalon",
}
PARCELS = (
    "",
    "banks of the superior temporal sulcus",
    "caudal anterior cingulate",
    "caudal middle frontal",
    "",
    "cuneus",
    "entorhinal",
    "fusiform",
    "inferior parietal",
    "inferior temporal",
    "isthmus of the cingulate",
    "lateral occipital",
    "lateral orbitofrontal",
    "lingual",
    "medial orbitofrontal",
    "middle temporal",
    "parahippocampal",
    "paracentral",
    "pars opercularis",
    "pars orbitalis",
    "pars triangularis",
    "pericalcarine",
    "postcentral",
    "posterior cingulate",
    "precentral",
    "precuneus",
    "rostral anterior cingulate",
    "rostral middle frontal",
    "superior frontal",
    "superior parietal",
    "superior temporal",
    "supramarginal",
    "frontal pole",
    "temporal pole",
    "transverse temporal",
    "insula",
)


def name_of(value: int) -> str:
    """The region of a SynthSeg value, without its side: the mirrored half of the image is not tissue that exists."""
    if value >= 1000:
        return PARCELS[value % 1000] + " cortex"
    return SUBCORTICAL.get(
        value - 39
        if value in (41, 42)
        else {43: 4, 44: 5, 46: 7, 47: 8, 49: 10, 50: 11, 51: 12, 52: 13, 53: 17, 54: 18, 58: 26, 60: 28}.get(value, value),
        f"SynthSeg {value}",
    )


def _whole(v: np.ndarray, share: float = 0.2) -> np.ndarray:
    """Parcels of cortex without their scattered pieces, such as a bit of temporal pole in the occipital lobe: cortex without a
    name."""
    from scipy.ndimage import find_objects, label

    out = v.copy()
    for i, box in enumerate(find_objects(v), 1):
        if box is None or i < 1000:
            continue
        parts, n = label(v[box] == i)
        size = np.bincount(parts.ravel())
        size[0] = 0
        out[box][(parts > 0) & (size[parts] < share * size.max())] = 42
    return out


@dataclass
class Expected:
    """A region: the share of the crop it should fill, and the distance of the crop to it (0 inside)."""

    name: str
    share: float
    distance_mm: float

    @property
    def expect(self) -> str:
        """`yes` if it should be here even with an error of the place, `maybe` if the error decides."""
        return "yes" if self.share > 0.25 else "maybe"


class Places:
    """Slabs of sub-MITU01 in the scanner frame, and the regions of the MRI."""

    def __init__(self, slabs: str | Path, regions: str | Path | None = None, medial_mm: float | None = None):
        self.table = json.loads(Path(slabs).read_text())
        self.regions, self.medial_mm = regions, medial_mm

    def matrix(self, sample: str, stain: str, asset: str | None = None) -> np.ndarray:
        """[R, A, S] in mm of file coordinates [x, y, z, 1] in um."""
        if str(sample) in self.table["held_out"]:
            raise PermissionError(f"slab {sample} is held out")
        s = self.table["slabs"][str(sample)]["stains"][stain]
        if "strip_matrices" in s:
            m = s["strip_matrices"][s["strips"].index(asset) if asset in s["strips"] else len(s["strips"]) // 2]
        else:
            m = s["scanner_um_from_file_um"]
        return np.asarray(m, float) / 1000

    def error_mm(self, sample: str, stain: str) -> float:
        """The stated error in the plane of this slab."""
        return float(self.table["slabs"][str(sample)]["stains"][stain]["error_in_plane_mm"])

    @cached_property
    def _volume(self):
        import nibabel

        im = nibabel.load(self.regions)
        v, a = np.asarray(im.dataobj).astype(int), im.affine
        if self.medial_mm is not None:  # the half that is tissue
            x = a[0, 0] * np.arange(v.shape[0]) + a[0, 3]
            v[x < self.medial_mm] = 0
        return _whole(v), np.linalg.inv(a), np.linalg.norm(a[:3, 0])

    @cached_property
    def _trees(self):
        from scipy.spatial import cKDTree

        v, inv, step = self._volume
        names: dict[str, list] = {}
        for value in np.unique(v[v > 0]):
            names.setdefault(name_of(int(value)), []).append(np.argwhere(v == value))
        return {n: cKDTree(np.concatenate(p)) for n, p in names.items()}, step

    def at(self, ras_mm: np.ndarray) -> list[str]:
        """The region at each point."""
        v, inv, _ = self._volume
        i = np.rint(ras_mm @ inv[:3, :3].T + inv[:3, 3]).astype(int)
        ok = ((i >= 0) & (i < v.shape)).all(1)
        out = np.zeros(len(i), int)
        out[ok] = v[tuple(i[ok].T)]
        return [name_of(int(q)) if q else "outside" for q in out]

    def expected(self, sample: str, stain: str, lo_um, hi_um, within_mm: float = 3.0, n: int = 12) -> list[Expected]:
        """Regions in a box given by file coordinates (z, y, x) in um, and those no farther than `within_mm`, by share."""
        m = self.matrix(sample, stain)
        lo, hi = np.asarray(lo_um, float), np.asarray(hi_um, float)
        axes = [np.linspace(a, b, max(2, min(n, int((b - a) / 300) + 2))) for a, b in zip(lo, hi)]
        z, y, x = (g.ravel() for g in np.meshgrid(*axes, indexing="ij"))
        ras = np.c_[x, y, z] @ m[:, :3].T + m[:, 3]
        here = self.at(ras)
        trees, step = self._trees
        _, inv, _ = self._volume
        index = ras @ inv[:3, :3].T + inv[:3, 3]
        out = []
        for name, tree in trees.items():
            share = here.count(name) / len(here)
            d = 0.0 if share else float(tree.query(index)[0].min() * step)
            if d <= within_mm:
                out.append(Expected(name, round(share, 3), round(float(d), 1)))
        return sorted(out, key=lambda e: (-e.share, e.distance_mm))
