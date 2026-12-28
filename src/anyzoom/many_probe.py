"""The test with three inputs (`anyzoom.three_inputs`) for several encoders at once, on cortical layers or on brain regions.

    python -m anyzoom.many_probe --set development_layers --donors I55 I63 I64 EXC022 --encoder a=RUN/encoder.pt ... --out DIR
    python -m anyzoom.many_probe --regions DIR --encoder a=RUN/encoder.pt --published b=configs/pilot2c_openmind.yaml \
        --random vit=RUN/encoder.pt --out DIR

`--published` takes the published weights of a config as they are, `--random` the architecture of a run (or, for a config file,
of that config) from random weights (three seeds). The features of every donor or group are kept in `--out`; a second
start reads them.

With `--regions` the folder holds `subjects.txt`, `t1w/S_run-1_T1w.nii.gz`, `synthseg/seg/S.nii.gz` and
`synthseg/qc/S.csv` (SynthSeg with --qc and --resample, whose image in `synthseg/image` is taken where it wrote one). The labels
are automatic, so a score is agreement with the program, not accuracy. A subject with a quality score below `LEAST_QC` is left
out. The subjects go to 4 groups in turn, and a group takes the place of a donor, so no subject is in two groups. A class is
scored if it is the most frequent one in at least `LEAST_TOKENS` tokens of every group.
"""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from . import finetune as ft
from . import three_inputs as ti
from .config import load_config
from .evalsets import View, load_sets, overlay
from .fetchd import make_fetcher
from .storage import Layout

LEAST_QC = 0.65
LEAST_TOKENS = 100
GROUPS = 4
# name -> FreeSurfer labels, left and right together
REGIONS = {"white_matter": (2, 41), "cortex": (3, 42), "lateral_ventricle": (4, 43, 5, 44), "cerebellar_white_matter": (7, 46),
           "cerebellar_cortex": (8, 47), "thalamus": (10, 49), "caudate": (11, 50), "putamen": (12, 51), "pallidum": (13, 52),
           "hippocampus": (17, 53), "amygdala": (18, 54), "brainstem": (16,)}


class Classes:
    names = list(REGIONS)

    def __len__(self):
        return len(self.names)


class RegionSet:
    ontology = Classes()
    names = ["background", *REGIONS]
    modality = "mri"


@dataclass
class Case:
    specimen: str


class ArrayVolume:
    """A scan of 1 mm and its region labels in memory, z, y, x from inferior, posterior, left, as `finetune.Views` reads them."""

    set = RegionSet()

    def __init__(self, folder: Path, subject: str):
        import nibabel as nib
        resampled = folder / "synthseg" / "image" / f"{subject}.nii.gz"  # SynthSeg writes it only if it resampled
        image = nib.as_closest_canonical(nib.load(resampled if resampled.exists() else
                                                  folder / "t1w" / f"{subject}_run-1_T1w.nii.gz"))
        seg = nib.as_closest_canonical(nib.load(folder / "synthseg" / "seg" / f"{subject}.nii.gz"))
        if image.shape != seg.shape or not np.allclose(image.affine, seg.affine, atol=1e-3):
            raise ValueError(f"{subject}: image and labels are not on one grid")
        zooms = tuple(float(z) for z in image.header.get_zooms()[:3])
        if not np.allclose(zooms, 1, atol=0.01):
            raise ValueError(f"{subject}: voxels of {zooms} mm, not 1 mm")
        x = np.clip(np.nan_to_num(np.asarray(image.dataobj, dtype=np.float32)), 0, None)
        ids = np.rint(np.asarray(seg.dataobj)).astype(np.int32)
        labels = np.zeros(ids.shape, np.int16)
        for i, values in enumerate(REGIONS.values(), 1):
            labels[np.isin(ids, values)] = i
        self.x, self.y = np.ascontiguousarray(x.T), np.ascontiguousarray(labels.T)
        self.case, self.voxel = Case(subject), (1000.0, 1000.0, 1000.0)
        self.pyramid = self  # `finetune` asks the pyramid for a level and its shape
        self.levels = [type("Level", (), {"voxel_um": self.voxel})()]

    def spatial_shape(self, level: int):
        return self.x.shape

    def view(self, level: int, start, crop) -> View:
        image, labels = np.zeros(crop, np.float32), np.zeros(crop, np.int16)
        lo = [min(max(o, 0), n) for o, n in zip(start, self.x.shape)]
        hi = [max(min(o + c, n), a) for o, c, n, a in zip(start, crop, self.x.shape, lo)]
        put = tuple(slice(a - o, b - o) for a, b, o in zip(lo, hi, start))
        get = tuple(slice(a, b) for a, b in zip(lo, hi))
        image[put], labels[put] = self.x[get], self.y[get]
        origin = tuple(o * v for o, v in zip(start, self.voxel))
        return View(image, labels, labels > 0, self.voxel, origin, self.case.specimen, level)


def kept_subjects(folder: Path) -> tuple[list[str], dict]:
    """The subjects whose quality scores all reach `LEAST_QC`, and the lowest score of each subject."""
    kept, lowest = [], {}
    for s in (folder / "subjects.txt").read_text().split():
        rows = list(csv.reader((folder / "synthseg" / "qc" / f"{s}.csv").open()))
        scores = [float(v) for v in rows[1][1:]]
        lowest[s] = min(scores)
        if lowest[s] >= LEAST_QC:
            kept.append(s)
    return kept, lowest


def chosen_classes(data: dict) -> list[int]:
    """Columns of the classes that are the most frequent one in at least `LEAST_TOKENS` tokens of every group."""
    n = next(iter(data.values()))[1].shape[1]
    least = torch.stack([torch.bincount(c[c.sum(1) > 0].argmax(1), minlength=n) for _, c in data.values()]).amin(0)
    return [i for i in range(n) if least[i] >= LEAST_TOKENS]


def pictures(folder: Path, subjects: list[str], out: Path) -> None:
    """The middle slice of three planes of a few subjects with their labels and a scale bar."""
    from PIL import Image
    for s in subjects:
        v = ArrayVolume(folder, s)
        for axis, name in enumerate(("axial", "coronal", "sagittal")):
            start, crop = [0, 0, 0], list(v.x.shape)
            start[axis], crop[axis] = v.x.shape[axis] // 2, 1
            Image.fromarray(overlay(v.view(0, start, crop))).save(out / f"synthseg-{s}-{name}.png")


def units(a) -> tuple[list[str], dict, list[str]]:
    """Names of the donors or groups; for each, the volumes of which it consists; the classes."""
    if a.regions:
        kept, lowest = kept_subjects(a.regions)
        groups = {f"group{g + 1}": kept[g::GROUPS] for g in range(GROUPS)}
        (a.out / "subjects.json").write_text(json.dumps({"groups": groups, "lowest_qc": lowest, "least_qc": LEAST_QC}, indent=1))
        return list(groups), {g: [lambda s=s: ArrayVolume(a.regions, s) for s in v] for g, v in groups.items()}, list(REGIONS)
    which = load_sets()[a.dev_set]
    ti.development_paths(which, a.donors)  # before anything is opened
    here = load_config([a.config])
    fetcher = make_fetcher(here, mode="direct")

    def open_case(donor):
        volume = which.open(donor, fetcher, Layout.from_config(here).converted, training=True)
        plan = ft.Plan(unit="acquisition")
        margin = max(plan.crop) * max(volume.pyramid.levels[plan.level].voxel_um)
        return volume.cached([plan.level], margin)
    return a.donors, {d: [lambda d=d: open_case(d)] for d in a.donors}, [c.name for c in which.ontology.classes]


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--regions", type=Path)
    p.add_argument("--set", dest="dev_set")
    p.add_argument("--donors", nargs="+")
    p.add_argument("--encoder", action="append", default=[], metavar="NAME=PATH")
    p.add_argument("--published", action="append", default=[], metavar="NAME=CONFIG")
    p.add_argument("--random", action="append", default=[], metavar="NAME=PATH",
                   help="architecture of this run or config, 3 seeds")
    p.add_argument("--config", default="configs/pilot.yaml")
    p.add_argument("--out", required=True, type=Path)
    a = p.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    names, volumes, classes = units(a)
    plan = ft.Plan(unit="acquisition")
    modality_config = load_config([a.config])

    encoders, data = None, {}
    for unit in names:
        saved = a.out / f"features-{unit}.pt"
        if saved.exists():
            data[unit] = torch.load(saved, weights_only=True)
            continue
        if encoders is None:
            encoders = {}
            for item in a.random:
                name, _, path = item.partition("=")
                scratch = (ft.random_weights(load_config([a.config, path], ["model.name=primus_m"])) if path.endswith(".yaml")
                           else ft.scratch_of(path))
                encoders.update({f"{name}-random-{s}": scratch(s)[0].to(device).eval() for s in ti.SEEDS})
            for item in a.published:
                name, _, path = item.partition("=")
                cfg = load_config([a.config, path], ["model.name=primus_m"])
                encoders[name] = ft.encoder_from(None, cfg)(0)[0].to(device).eval()
            for item in a.encoder:
                name, _, path = item.partition("=")
                encoders[name] = ft.encoder_from(path, None)(0)[0].to(device).eval()
        parts = [ti.extract(open_volume(), plan, modality_config, encoders, device) for open_volume in volumes[unit]]
        data[unit] = ({k: torch.cat([f[k] for f, _ in parts]) for k in parts[0][0]}, torch.cat([c for _, c in parts]))
        torch.save(data[unit], saved)
        print(unit, len(data[unit][1]), "labeled tokens", flush=True)

    if a.regions:
        at = chosen_classes(data)
        classes = [classes[i] for i in at]
        for unit, (features, counts) in data.items():
            counts = counts[:, at]
            keep = counts.sum(1) > 0
            data[unit] = ({k: v[keep] for k, v in features.items()}, counts[keep])
        print("classes scored:", classes, flush=True)

    inputs = ti.Inputs(data, device, 0)
    settings = ti.choose(inputs, names, classes)
    strict, early = ti.development(inputs, names, classes), ti.early_check(inputs, settings, names, classes)
    (a.out / "scores.json").write_text(json.dumps({"classes": classes, "units": names, "settings": settings, "strict": strict,
                                                   "early": early}, indent=1))
    text = ("**Agreement with automatic labels (SynthSeg), not accuracy.**\n\n" if a.regions else
            "**Early check on development donors, not a validation.**\n\n")
    text += "## Main table: settings chosen on another donor or group, two in the head\n\n" + ti.table(strict, classes)
    text += "\n## Early check, settings tuned on the same donors (decides nothing)\n\n" + ti.table(early, classes)
    (a.out / "scores.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
