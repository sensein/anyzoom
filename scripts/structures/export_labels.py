"""Write the label sets as OME-Zarr label images with provenance, and a manifest."""

import json, os, hashlib, subprocess, numpy as np, nibabel as nib
from anyzoom.structures.io import write_labels, allowed
from anyzoom.sources.dandi import Asset

W = os.environ["ANYZOOM_LABELS"] + "/"
O = W + "labels/"
commit = subprocess.run(["git", "-C", W + "repo", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
rows = []


def sha(p):
    h = hashlib.sha256()
    for r, _, f in sorted(os.walk(p)):
        for q in sorted(f):
            h.update(open(os.path.join(r, q), "rb").read())
    return h.hexdigest()


def put(name, lab, vox, org, names, **p):
    d, path = p["source_image"].split("/", 1) if p["source_image"].startswith("dandi:") else ("", "")
    if d:
        allowed(Asset(d[6:], path, "", "zarr", "", 0))
    p.setdefault("job", "interactive session on a compute node")
    p.setdefault("kind", "model visual reading, not ground truth")
    p = (
        dict(
            tool_version="anyzoom " + commit[:12],
            license="Apache-2.0 (code of this repository); the labels follow the image license",
            **p,
        )
        if "tool_version" not in p
        else p
    )
    p["anyzoom_commit"] = commit
    U = {
        "000108-MITU01-24_L5_cortex": "no: not usable. A person found 6 of 8 random border places off or wrong",
        "000108-MITU01-127_L5_cortex": "no: not usable. A person found 7 of 9 random border places off or wrong",
        "000108-MITU01-164_L5_cortex": "no: not usable. A person found all 9 random border places off by a little",
    }
    if name in U:
        p["training_use"] = U[name]
    elif name.startswith("ds002179"):
        p["training_use"] = (
            "with limits: cortex and white matter by a program that was scored on two other brains, with a one-voxel band of unknown at borders. Other classes: no, not checked by a person"
        )
    elif p.get("checked_by_a_person"):
        pass
    elif not p["training_use"].startswith("no"):
        p["training_use"] = "no: not checked by a person, rests on the reading of a model"
    f = write_labels(O + name + ".ome.zarr", lab, vox, org, names, p, levels=3)
    rows.append(
        dict(
            name=name,
            source=p["source_image"],
            voxel_um=list(map(float, vox)),
            level=p["input_level"],
            training_use=p["training_use"],
            sha256=sha(f),
            voxels=json.load(open(O + name + ".ome.json"))["voxels"],
        )
    )
    print(name, rows[-1]["voxels"], flush=True)


R = json.load(open(W + "mri/rec_b.json"))
L = np.load(W + "mri/cand_b.npy")
keep = {r["value"]: n for n, r in R.items()}
put(
    "000243-S01_L2_brainstem",
    L,
    (200.0,) * 3,
    (75.0,) * 3,
    keep,
    source_image="dandi:000243/sub-S01/anat/sub-S01_T2w.ome.zarr",
    source_id="zarr 7723d02f-1f71-4553-a7b0-47bda1ae8b42",
    method="outlines on 3 to 10 axial planes read at 200 um, joined by signed distance, border moved by at most 0.4 to 0.7 mm to the local intensity change; inferior olive: bright ribbon inside the outline",
    tool="anyzoom.structures.outline",
    settings=dict(records=R),
    input_level=2,
    confidence=dict(
        red_nucleus=0.97,
        substantia_nigra=0.9,
        periaqueductal_gray=0.95,
        inferior_olive=0.95,
        pyramid=0.95,
        mammillary_body=0.9,
        inferior_colliculus=0.75,
        superior_cerebellar_peduncle=0.8,
        medial_lemniscus=0.7,
    ),
    unknown_note="Structures end at the first and last outlined plane, not at their anatomical end. Everything unlabeled is unknown.",
    training_use="with limits",
)
# whole ex vivo brain: back to the voxel grid of the NIfTI file
f = W + "exv/sub-EXC004_synthesized_FLASH25_reorient_crop_downsample_500um.nii.gz"
im = nib.load(f)
q = np.load(W + "exv/fit2.npy")[::-1].transpose(2, 1, 0)
q = np.where(np.isin(q, (9, 10, 11, 12)), 0, q)  # cerebellum, brainstem, ventral diencephalon were not checked well enough
o = nib.orientations.ornt_transform(nib.orientations.axcodes2ornt("RAS"), nib.io_orientation(im.affine))
q = nib.orientations.apply_orientation(q, o)
assert q.shape == im.shape
N = {
    1: "white_matter",
    2: "cortex",
    3: "ventricle",
    4: "caudate_nucleus",
    5: "putamen",
    6: "globus_pallidus",
    7: "thalamus",
    8: "hippocampus_and_amygdala",
}
put(
    "ds002179-EXC004_500um_brain",
    q.transpose(2, 1, 0),
    (500.0,) * 3,
    (0.0,) * 3,
    N,
    source_image="openneuro:ds002179 v1.1.0/derivatives/sub-EXC004/processed_data/downsampled_data/" + os.path.basename(f),
    source_sha256="e2511e9a77aa6fac0d0be750f8227c9b445bdc64ab188ede75288e7b70f8a7a6",
    source_license="CC0",
    kind="cortex and white matter: fitted by a program, checked by eye on every 10th plane in three directions. Other classes: tool output, checked by eye on some planes",
    method="cortex and white matter: one shared gain field anchored to the cortical rim (scripts/structures/brain_fit.py), then the callosum set by region and intensity for this brain; other classes: SynthSeg 2.0 robust, unchanged",
    tool="anyzoom.structures.classes.gray_and_white; SynthSeg-robust 2.0 (mri_synthseg)",
    known_faults="SynthSeg classes: ventral striatum split by a straight line, part of the pallidum missed near coronal plane 205, upper caudate missed near planes 235 to 245. Fit: the last 8 to 10 mm of the left occipital pole are unknown; gray matter below the septum and in the basal forebrain is counted as cortex. Corrected on 2026-12-22: the back of the callosum, the fornix and the septum were labeled cortex (4 mL), a band under the pallidum white matter (0.9 mL)",
    tool_version="FreeSurfer 8.0.0-1 (build 20250203-0f2bd3a)",
    license="SynthSeg Apache-2.0; FreeSurfer license",
    tool_training_data="label maps of public and restricted-access MRI sets; no image data. Terms of the label maps were not checked one by one",
    settings=dict(array_order="z,y,x of the NIfTI voxel grid (i=x)", affine=im.affine.tolist()),
    input_level="500 um file",
    confidence=dict(
        cortex=0.93,
        white_matter=0.93,
        caudate_nucleus=0.8,
        putamen=0.8,
        globus_pallidus=0.75,
        thalamus=0.8,
        ventricle=0.85,
        hippocampus_and_amygdala=0.7,
    ),
    training_use="cortex and white matter: yes, with a one-voxel band of unknown at borders; other classes: with limits",
)
# HiP-CT
q = np.load(W + "hiplab/hemi_4_clean.npy")
common = dict(
    method="tissue, gray and white matter from intensities read off the image, with their drift followed locally",
    tool="anyzoom.structures.classes",
)
put(
    "001278-Hb2_hemi_L4_cortex",
    q,
    (251.712,) * 3,
    (125.856 - 7.866,) * 3,
    {1: "white_matter", 2: "cortex"},
    source_image="dandi:001278/sourcedata/raw/sub-Hb2/micr/sub-Hb2_sample-leftHemi_acq-overview_XPCT.ome.zarr",
    source_id="zarr 2b5428c6-b667-40c6-a257-61973cff5005",
    settings=dict(
        medium=27500,
        gray=28500,
        white=29300,
        smooth_um=300,
        drift_um=6000,
        split=0.5,
        unknown="planes z<215 (cerebellum, brainstem, inferior temporal lobe), brainstem region to z=250, two ellipsoids around the deep nuclei, ventricles, and layers of cortex thinner than 1.5 mm",
    ),
    input_level=4,
    confidence=dict(cortex=0.9, white_matter=0.93),
    training_use="with limits: this program has not been scored on any human labels in HiP-CT",
    **common,
)
from scipy import ndimage as ndi

q = np.load(W + "hiplab/slab_3.npy")
d = ndi.distance_transform_edt(q > 0)
rim = (q == 2) & (d <= 3)
i = ndi.distance_transform_edt(~(d > 3), return_distances=False, return_indices=True)
q = np.where(rim & (q[tuple(i)] == 1), 0, q)  # cut faces: a thin rim that looks gray beside white matter
q[:, :, :][
    np.broadcast_to(
        (
            ((np.ogrid[: q.shape[0], : q.shape[1], : q.shape[2]][1] - 140) / 45) ** 2
            + ((np.ogrid[: q.shape[0], : q.shape[1], : q.shape[2]][2] - 170) / 50) ** 2
            < 1
        ),
        q.shape,
    )
    & (np.arange(q.shape[0])[:, None, None] > 200)
] = 0
put(
    "001278-Hb2_posteriorslab_L3_cortex",
    q,
    (188.864,) * 3,
    (94.432 - 11.804,) * 3,
    {1: "white_matter", 2: "cortex"},
    source_image="dandi:001278/derivatives/sub-Hb2/micr/sub-Hb2_sample-leftHemi+posteriorSlab_acq-overview_desc-masked_XPCT.ome.zarr",
    source_id="zarr d412b664-ebbb-43b8-9721-0819c9e893da",
    settings=dict(
        medium=22450,
        gray=23750,
        white=24450,
        smooth_um=350,
        drift_um=6000,
        split=0.5,
        unknown="rim of the cut faces and the thalamus",
    ),
    input_level=3,
    confidence=dict(cortex=0.9, white_matter=0.92),
    training_use="with limits (cut faces)",
    **common,
)
R = json.load(open(W + "hiplab/zoom1_5.json"))
q = np.load(W + "hiplab/zoom1_5.npy")
put(
    "001278-Hb2_zoom1_L5_midbrain",
    q,
    (75.936,) * 3,
    (37.968 - 1.187,) * 3,
    {r["value"]: n for n, r in R.items()},
    source_image="dandi:001278/sourcedata/raw/sub-Hb2/micr/sub-Hb2_sample-leftHemi_acq-zoom1_XPCT.ome.zarr",
    source_id="zarr 715f7747-f166-4204-958f-051e0413ad80",
    method="outlines on 4 to 6 planes, joined by signed distance; border moved to the local intensity change, except mostly the red nucleus, which differs by texture and not by intensity",
    tool="anyzoom.structures.outline",
    settings=dict(records=R),
    input_level=5,
    confidence=dict(red_nucleus=0.9, cerebral_peduncle_crus=0.95, mammillary_body=0.85, oculomotor_nerve=0.7),
    unknown_note="The field of view cuts all structures; ends are not anatomical.",
    training_use="with limits",
)
# light-sheet, inside one strip
for st, f, n, c in (("YO", "lab0_YO.npz", "nucleus_soma", 0.5), ("LEC", "lab_LEC.npz", "vessel_segment", 0.6)):
    l = 0 if st == "YO" else 1
    e = np.load(f"{W}lsm/m127a_{st}_L{l}.npz")
    m = (np.load(W + "lsm/" + f)["m"] > 0).astype(np.uint8)
    x = e["vox"]
    put(
        f"000108-MITU01-127_{st}_L{l}_crop",
        m,
        x,
        [a * b for a, b in zip(e["lo"], x)],
        {1: n},
        source_image="dandi:000108/" + str(e["path"]),
        method="bright blobs (Laplacian of a Gaussian)"
        if st == "YO"
        else "bright ridges with hysteresis after removing the slow glow",
        tool="anyzoom.structures.blobs" if st == "YO" else "scripts/structures/lsm_vessels.py",
        settings=dict(crop_first_voxel=e["lo"].tolist(), intensity="before strip and illumination correction"),
        input_level=l,
        confidence={n: c},
        unknown_note="Unlabeled does not mean background: many cells and faint vessels are missed.",
        training_use="no",
    )
json.dump(rows, open(O + "manifest.json", "w"), indent=1)
L = np.load(W + "lsm/slab/lines_127_YO_L4.npy")
J = json.load(open(W + "lsm/slab/lines.json"))
os.makedirs(W + "labels_other_space", exist_ok=True)
np.savez_compressed(W + "labels_other_space/000108-MITU01-127_YO_L4_midsurface_bands.npz", labels=L, voxel_um=(58.0, 41.024))
json.dump(
    dict(
        names={1: "bright mid-cortical band, probably layer IV", 2: "dark rim, probably near white matter"},
        space="the curved surface halfway between the two faces of the slab, (y, x). NOT the coordinates of the source image",
        source="dandi:000108 sub-MITU01 sample-127 YO, level 4",
        correction="sensein/allineate branch issue-233-illum, commit 9592b404 (being repaired, allineate#235)",
        training_use="no",
        tool="scripts/structures/lsm_lines.py",
        paths=J,
    ),
    open(W + "labels_other_space/000108-MITU01-127_YO_L4_midsurface_bands.json", "w"),
)
H = hashlib.sha256(open(W + "tools/VesSynth/models/weights/HiPCT_model50_epoch_490", "rb").read()).hexdigest()
T2 = hashlib.sha256(open(W + "tools/VesSynth/models/weights/T2star_model23_epoch465", "rb").read()).hexdigest()
for n, f, vx, c, t0, src, h, lv in (
    (
        "001278-Hb2_zoom1_L3_vessels",
        "zoom1_L3",
        18.984,
        (340, 300, 300),
        9.492 - 1.187,
        "dandi:001278/sourcedata/raw/sub-Hb2/micr/sub-Hb2_sample-leftHemi_acq-zoom1_XPCT.ome.zarr",
        H,
        3,
    ),
    (
        "001278-Hb2_STNblock_L2_vessels",
        "stn_L2",
        31.54,
        (700, 500, 650),
        11.8,
        "dandi:001278/sourcedata/raw/sub-Hb2/micr/sub-Hb2_sample-leftHemi+STNblock_acq-overview_XPCT.ome.zarr",
        H,
        2,
    ),
    ("000243-S01_L1_vessels", "S01_L1", 100.0, (60, 80, 280), 25.0, "dandi:000243/sub-S01/anat/sub-S01_T2w.ome.zarr", T2, 1),
):
    m = (nib.load(W + f"tools/out/ves/ves_{f}_vessels_binary_th_0.3.nii.gz").get_fdata() > 0).astype(np.uint8)
    put(
        n,
        m,
        (vx,) * 3,
        [a * vx + t0 for a in c],
        {1: "vessel_segment"},
        kind="tool output, checked by eye on one plane",
        source_image=src,
        method="VesSynth, " + ("T2star" if h == T2 else "HiPCT") + " model, threshold 0.3",
        tool="VesSynth",
        tool_version="1f02f40b6d25ec062d730812073152e5f23dfc8f",
        weights_sha256=h,
        license="code MIT; no license stated for the weights",
        job="34022200",
        settings=dict(crop_first_voxel=c, voxel_um=vx),
        input_level=lv,
        confidence=dict(vessel_segment=0.85 if f != "stn_L2" else 0.6),
        unknown_note="Bright vessels are missed." if f == "stn_L2" else "Unlabeled is unknown.",
        training_use="no: weights without a license",
    )
json.dump(rows, open(O + "manifest.json", "w"), indent=1)
# slabs of DANDI:000108: cortex and white matter on the surface halfway through the slab, in the coordinates of the strips
import csv

for n, st, used in ((164, "NN", "NN"), (24, "NN", "NN and LEC"), (127, "YO", "YO and LEC")):
    d = np.load(f"{W}slabs/final_{n}.npz")
    r = json.load(open(f"{W}slabs/out/sub-MITU01_{n}_{st}.json"))
    src = (
        f"dandi:000108/sub-MITU01/ses-{r['session']}/micr/sub-MITU01_ses-{r['session']}_sample-{n}_stain-{st}_run-1_SPIM.ome.zarr"
    )
    put(
        f"000108-MITU01-{n}_L5_cortex",
        d["V"],
        d["sp"],
        d["origin"],
        {1: "white_matter", 2: "cortex"},
        source_image=src,
        source_license="CC-BY-4.0",
        source_strips=r["assets"],
        method=f"strokes drawn by a model on {used}, random forest within the same slab, one round of corrected strokes, places seen to be wrong set to unknown; checked by eye",
        tool="scripts/structures/slab_fit.py (scikit-learn 1.10.0)",
        settings=dict(
            correction=r["correction"],
            warnings=r["warnings"],
            positions=r["positions"],
            missing_strips=r["missing_files"],
            seam_spread=r["record"]["seam_spread"],
            gain_over_median={
                k: dict(max=round(v["max_over_median"], 2), min=round(v["min_over_median"], 2))
                for k, v in json.load(open(W + "slabs/gain.json")).items()
                if k.split()[0] == str(n) and k.split()[1] in used
            },
        ),
        input_level=5,
        confidence=dict(cortex=0.85, white_matter=0.85),
        known_faults="the border is where the intensity changes most, not a border named by a person. Thin blades of white matter inside gyri can be missing",
        unknown_note="Labeled are three planes of level 5 around the surface halfway between the two faces of the slab. Everything above and below is unknown.",
        training_use="with limits",
    )
e = np.load(W + "lsm/m164_YO_L0.npz")
x = e["vox"]
allowed(Asset("000108", str(e["path"]), "", "zarr", "", 0))
put(
    "000108-MITU01-164_YO_L0_crop_cells",
    (np.load(W + "cells/m164_YO_L0_plain.npz")["m"] > 0).astype(np.uint8),
    x,
    [a * b for a, b in zip(e["lo"], x)],
    {1: "nucleus_soma"},
    kind="tool output, checked by eye on one plane",
    source_image="dandi:000108/" + str(e["path"]),
    source_license="CC-BY-4.0",
    method="Cellpose-SAM on the voxels as they are, flows from planes in three directions, no size given",
    tool="Cellpose-SAM",
    tool_version="cellpose 4.2.1.1, weights cpsam_v2 of mouseland/cellpose-sam 7c61431b5fbb078f3296754bd15d9f51b320f837",
    weights_sha256="0f1cc3f7ecdd8a037a57c6c48d9d8921391be4cbce3fa9f13c3e3a2e1253c667",
    license="code and weights BSD-3-Clause",
    tool_training_data="INCLUDES NON-COMMERCIAL SETS: the authors state that all Cellpose models are trained on data under CC BY-NC. Use allowed by the project owner; keep these labels separable",
    job="34047175",
    settings=dict(
        crop_first_voxel=e["lo"].tolist(),
        intensity="before strip and illumination correction",
        do_3D=True,
        diameter=None,
        anisotropy=float(x[0] / min(x[1:])),
    ),
    input_level=0,
    confidence=dict(nucleus_soma=0.8),
    known_faults="outlines are generous: median diameter 18 um against 14 um. Touching nuclei are one object in this image",
    unknown_note="Unlabeled does not mean background.",
    training_use="with limits: places and counts, not outlines; made by a tool with non-commercial training data",
)
# round 2 of slabs 24 and 127: border from the MRI, then from the slab itself, on the grid of level 4
from scipy import ndimage as _nd
import sys as _s

_s.path[:0] = [W + "redo", W + "review", W + "contrast"]
from final import margin

CH = {
    24: "random places: 4 right, 5 off by a little, 0 wrong of 9; doubtful: 3 off by a little of 3",
    127: "random places: 4 right, 4 off by a little, 0 wrong, 1 undecided of 9; doubtful: 2 off by a little, 1 undecided of 3",
    164: "random places: 8 right, 1 off by a little, 0 wrong of 9; doubtful: 3 off by a little of 3",
}
for n, st, used in ((24, "NN", "NN and LEC"), (127, "YO", "YO"), (164, "NN", "NN")):
    for ver in ("tested", "margin", "final"):
        d = np.load(f"{W}redo/new_{n}.npz" if ver != "final" else f"{W}redo/final_{n}.npz")
        L = d["L"]
        sp = d["sp"]
        L0 = L
        L = L if ver == "tested" else margin(L, sp[1:] / 1000)
        r = json.load(open(f"{W}slabs/out/sub-MITU01_{n}_{st}.json"))
        f = json.load(open(f"{W}slabs/out/sub-MITU01_{n}_{st}_field.json"))
        mid = (np.array(f["top_um"]) + np.array(f["bottom_um"])) / 2
        s5 = np.array(f["spacing_um"])[1:]
        yy, xx = np.meshgrid(
            (np.arange(L.shape[0]) + 0.5) * sp[1] / s5[0] - 0.5,
            (np.arange(L.shape[1]) + 0.5) * sp[2] / s5[1] - 0.5,
            indexing="ij",
        )
        k = np.round(_nd.map_coordinates(mid, [yy, xx], order=1, mode="nearest") / sp[0] - 0.5).astype(int)
        y, x = np.nonzero(L)
        V = np.zeros((int(k[y, x].max()) + 3, *L.shape), np.uint8)
        for o in (-1, 0, 1):
            V[np.clip(k[y, x] + o, 0, len(V) - 1), y, x] = L[y, x]
        src = f"dandi:000108/sub-MITU01/ses-{r['session']}/micr/sub-MITU01_ses-{r['session']}_sample-{n}_stain-{st}_run-1_SPIM.ome.zarr"
        put(
            f"000108-MITU01-{n}_L4_cortex_" + dict(tested="round2", margin="round2_margin", final="final")[ver],
            V,
            sp,
            d["origin"],
            {1: "white_matter", 2: "cortex"},
            source_image=src,
            source_license="CC-BY-4.0",
            source_strips=r["assets"],
            method=f"border of gray and white matter in the MRI of the same brain, fitted to the slab within and through the plane (squared or signed local correlation), then moved to where {used} changes: "
            + {
                127: "graininess of YO",
                24: "local brightness, by at most 0.9 mm",
                164: "brightness and graininess, brightness alone for the last 0.35 mm",
            }[n]
            + "; a few places set by eye",
            tool="scripts/structures/border_*.py",
            derived_from=[
                "dandi:000026 derivatives/EPIC/sub-KC001 flip-2 image (no labels), CC-BY-4.0",
                "sensein/allineate#237 links of slab, photo and MRI",
            ],
            settings=dict(
                correction=r["correction"],
                warnings=r["warnings"],
                positions=r["positions"],
                label_sha256=hashlib.sha256(L.tobytes()).hexdigest(),
            ),
            input_level=4,
            confidence=dict(cortex=0.8, white_matter=0.8),
            known_faults="The border runs through the thin dark band at the inner edge of cortex in YO. A bright slit without layers near x 51, y 45 mm is labeled as cortex, and a person could not decide on it"
            if n == 127
            else "thin tips of white matter near x 67, y 10 mm and x 50, y 13 mm are uncertain"
            if n == 24
            else "the tip of the sulcus near x 27, y 21 mm is up to 0.5 mm too thick, because white matter is as bright as cortex there",
            unknown_note="Labeled are three planes of level 4 around the surface halfway between the two faces of the slab. Everything above and below is unknown.",
            training_use={
                "tested": "with limits: checked by a person. For training use the version with a margin, _round2_margin",
                "margin": "with limits: checked by a person; 0.3 mm on both sides of the border are unknown",
                "final": "with limits: the checked label, corrected at the lines of the person, 0.3 mm on both sides of the border unknown. This version was not tested again",
            }[ver],
            checked_by_a_person=CH[n],
            version_note={
                "tested": "as the person saw it, unchanged",
                "margin": "the tested label with a margin",
                "final": "made from the tested label and "
                + ("the lines of round 3" if n == 164 else "the lines of rounds 1 and 2")
                + " (labels/reference)",
            }[ver],
        )
json.dump(rows, open(O + "manifest.json", "w"), indent=1)
