"""Where am I? The regions to expect in a crop of a light-sheet slab of sub-MITU01, from the MRI of the same brain.

Two files are needed, and neither is in this repository. The matrices of the slabs come from the stack model of
sensein/allineate (docs/models/runs/stack/slabs.json, its docs/models/STACK.md). The regions are a SynthSeg run on the MRI of
DANDI:000108; scripts/label/synthseg_mri.py makes the input. SynthSeg expects a whole brain, and only one hemisphere was
scanned, so it runs on the hemisphere joined with its own mirror image.

Every slab states its own error, and the voxels of SynthSeg are 1 mm. The list says what to look for. It is not a label.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import numpy as np

SUBJECT = "MITU01"
SYNTHSEG_MM = 1.0  # a voxel
PLACE_ERROR = "0.4 to 5.6 mm in the plane, median 1.1, stated by the stack model for each slab"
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
    """A region: the share of the crop it should fill, the distance of the crop to it (0 inside), and how deep the crop reaches
    into it, counted from the nearest other region."""

    name: str
    share: float
    distance_mm: float
    depth_mm: float
    error_mm: float

    @property
    def expect(self) -> str:
        """`yes` if a part of it would stay in the crop when the place is off by twice the error, `maybe` otherwise."""
        return "yes" if self.depth_mm > 2 * self.error_mm else "maybe"


class Places:
    """Slabs of sub-MITU01 in the scanner frame, and the regions of the MRI."""

    def __init__(self, slabs: str | Path, regions: str | Path | None = None, medial_mm: float | None = None):
        self.table = json.loads(Path(slabs).read_text())
        self.regions, self.medial_mm = regions, medial_mm

    def matrix(self, sample: str, stain: str, strip: str | None = None) -> np.ndarray:
        """[R, A, S] in mm of file coordinates [x, y, z, 1] in um. Some slabs have a matrix for each strip: then `strip`, its
        zarr id, is needed. The matrices of two strips can differ by the width of the slab."""
        if str(sample) in self.table["held_out"]:
            raise PermissionError(f"slab {sample} is held out")
        s = self.table["slabs"][str(sample)]["stains"][stain]
        if "strip_matrices" in s:
            if strip not in s["strips"]:
                raise ValueError(f"slab {sample} {stain} has a matrix for each strip, and strip {strip} is not one of them")
            m = s["strip_matrices"][s["strips"].index(strip)]
        else:
            m = s["scanner_um_from_file_um"]
        return np.asarray(m, float) / 1000

    def error_mm(self, sample: str, stain: str) -> float:
        """The stated error in the plane of this slab."""
        return float(self.table["slabs"][str(sample)]["stains"][stain]["error_in_plane_mm"])

    @staticmethod
    def check(crop) -> None:
        """The table holds slabs of one donor. The numbers of its other hemisphere, MITU01h3, count other slabs."""
        if crop.subject != SUBJECT:
            raise ValueError(f"the places are those of sub-{SUBJECT}, this crop is of sub-{crop.subject or '(unknown)'}")
        if not crop.sample or not crop.stain:
            raise ValueError("the crop does not say which slab and stain it is of")

    def scanner_mm(self, crop, zyx: np.ndarray) -> np.ndarray:
        """[R, A, S] in mm of voxels (z, y, x) of a crop, each through the strip that covers it."""
        self.check(crop)
        zyx = np.asarray(zyx, float)
        out = np.full((len(zyx), 3), np.nan)
        if not crop.strips:  # the slab as one piece: right only if it has one matrix
            m = self.matrix(crop.sample, crop.stain)
            um = (zyx + 0.5) * np.asarray(crop.voxel_um) + np.asarray(crop.origin_um)
            return um[:, ::-1] @ m[:, :3].T + m[:, 3]
        middle = np.array([sum(s.rows) / 2 for s in crop.strips])
        row = zyx[:, 1] + 0.5
        cover = np.array([(row >= s.rows[0]) & (row <= s.rows[1]) for s in crop.strips])
        which = np.where(cover, np.abs(row - middle[:, None]), np.inf).argmin(0)
        gap = ~cover.any(0)
        which[gap] = np.abs(row[gap] - middle[:, None]).argmin(0)
        for i in np.unique(which):
            s, at = crop.strips[i], which == i
            m = self.matrix(crop.sample, crop.stain, s.id)
            um = (zyx[at] + 0.5) * np.asarray(s.voxel_um) + np.asarray(s.origin_um)
            out[at] = um[:, ::-1] @ m[:, :3].T + m[:, 3]
        return out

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

    def _depth(self, name: str, index: np.ndarray) -> float:
        """The largest distance in mm from points in a region to the nearest voxel of another one."""
        from scipy.ndimage import distance_transform_edt

        if name not in self._inside:
            v, _, step = self._volume
            values = [int(q) for q in np.unique(v[v > 0]) if name_of(int(q)) == name]
            self._inside[name] = distance_transform_edt(np.isin(v, values)) * step
        i = np.rint(index).astype(int)
        ok = ((i >= 0) & (i < self._inside[name].shape)).all(1)
        return float(self._inside[name][tuple(i[ok].T)].max()) if ok.any() else 0.0

    @cached_property
    def _inside(self) -> dict[str, np.ndarray]:
        return {}

    def expected(self, crop, within_mm: float | None = None, n: int = 12) -> list[Expected]:
        """Regions in a crop, and those no farther than `within_mm` (3 mm, or twice the error of the place), by share."""
        self.check(crop)
        shape, voxel = np.array(crop.image.shape), np.asarray(crop.voxel_um)
        axes = [np.linspace(-0.5, k - 0.5, max(2, min(n, int(k * v / 300) + 2))) for k, v in zip(shape, voxel)]
        zyx = np.stack([g.ravel() for g in np.meshgrid(*axes, indexing="ij")], 1)
        ras = self.scanner_mm(crop, zyx)
        here = self.at(ras)
        trees, step = self._trees
        _, inv, _ = self._volume
        index = ras @ inv[:3, :3].T + inv[:3, 3]
        error = float(np.hypot(self.error_mm(crop.sample, crop.stain), SYNTHSEG_MM))
        within = max(3.0, 2 * error) if within_mm is None else within_mm
        out = []
        for name, tree in trees.items():
            share = here.count(name) / len(here)
            d = 0.0 if share else float(tree.query(index)[0].min() * step)
            if d <= within:
                out.append(
                    Expected(
                        name, round(share, 3), round(d, 1), round(self._depth(name, index) if share else 0.0, 1), round(error, 2)
                    )
                )
        return sorted(out, key=lambda e: (-e.share, e.distance_mm))
