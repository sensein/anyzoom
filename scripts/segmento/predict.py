"""Labels by Segmento for the cells that `anyzoom incontext --export` has written (docs/incontext-evaluation.md).

Runs in an environment of its own, not in that of anyzoom:

    git clone https://github.com/halleewong/Segmento && git -C Segmento checkout 55560f6
    python -m venv segmento-env && segmento-env/bin/pip install -e Segmento nibabel
    segmento-env/bin/python scripts/segmento/predict.py FOLDER

Every view is one volume with its voxel size. Segmento resamples a volume so that its longest side has 128 voxels.
"""

import argparse
import tempfile
import time
from pathlib import Path

import nibabel as nib
import numpy as np
from segmento import SegmentoPredictor

SMALL = {"nucleus_soma", "vessel_segment", "axon", "white_matter_fiber"}  # many objects in a view


def save(x: np.ndarray, voxel_um, path: Path) -> Path:
    """(z, y, x) as NIfTI with the axes x, y, z and voxels in mm."""
    affine = np.diag([*(float(v) / 1000 for v in reversed(list(voxel_um))), 1.0])
    nib.save(nib.Nifti1Image(np.transpose(x, (2, 1, 0)), affine), path)
    return path


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("folder", type=Path)
    p.add_argument("--revision", default="v0.1", help="release of the weights")
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    model = SegmentoPredictor.from_pretrained(revision=args.revision, device=args.device, ct=False)
    for f in sorted(args.folder.glob("*.npz")):
        out = f.with_name(f.stem + ".labels.npy")
        if out.exists():
            continue
        d, t0 = np.load(f), time.monotonic()
        voxel, few = d["voxel_um"], not SMALL & set(d["names"].tolist())
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            images = [save(x.astype(np.float32), voxel, tmp / f"image{i}.nii.gz") for i, x in enumerate(d["examples"])]
            labels = [save(y.astype(np.int16), voxel, tmp / f"label{i}.nii.gz") for i, y in enumerate(d["labels"])]
            model.set_context([str(x) for x in images], [str(x) for x in labels])
            found = []
            for x in d["target"]:
                target = save(x.astype(np.float32), voxel, tmp / "target.nii.gz")
                # the filter keeps only as many objects as the examples hold, which is wrong for nuclei and vessels
                model.predict(str(target), cc_filter=few).save(str(tmp / "answer.nii.gz"))
                y = np.asarray(nib.as_closest_canonical(nib.load(tmp / "answer.nii.gz")).dataobj)
                found.append(np.transpose(y.reshape(y.shape[:3]), (2, 1, 0)).round().astype(np.int16))
        y = np.stack(found)
        if y.shape != d["target"].shape:
            raise SystemExit(f"{f.name}: Segmento gave {y.shape} for {d['target'].shape}")
        np.save(out, np.maximum(y, 0))
        print(f"{f.stem}: {len(y)} views in {time.monotonic() - t0:.1f} s", flush=True)


if __name__ == "__main__":
    main()
