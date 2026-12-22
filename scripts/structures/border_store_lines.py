"""The answers and lines of the person who judged round 1, in a plain format with where they came from."""

import sys, json, csv
from review_compare import *
from border_distance import first, second, signed, resample

O = "labels/reference/"
name = "000108-MITU01_cortex-border_round1"
com = {}
for l in T.splitlines():
    m = re.match(r"(\d+)-(\d+)(\*?) ([^|]+)(.*)", l)
    if m:
        c = [x.strip() for x in m[5].split("|") if x.strip() and not x.strip().startswith("line")]
        com[m[1], int(m[2])] = (bool(m[3]), c[0] if c else "")
with open(O + name + "_answers.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["slab", "place", "x_mm", "y_mm", "chosen", "answer", "comment"])
    for (s, i), (a, ls) in L.items():
        p = (C[s] + X[s])[i - 1]
        w.writerow([s, i, *p, "doubtful" if com[s, i][0] else "random", a, com[s, i][1]])
n = 0
with open(O + name + "_lines.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["slab", "place", "line", "point", "x_mm", "y_mm"])
    for (s, i), (a, ls) in L.items():
        for k, l in enumerate(ls):
            n += 1
            [w.writerow([s, i, k + 1, j + 1, *map(float, p)]) for j, p in enumerate(l)]
src = {}
stats = {}
for s, st in (("24", "NN"), ("127", "YO"), ("164", "NN")):
    r = json.load(open(f"slabs/out/sub-MITU01_{s}_{st}.json"))
    src[s] = dict(
        image=f"dandi:000108/sub-MITU01/ses-{r['session']}/micr/sub-MITU01_ses-{r['session']}_sample-{s}_stain-{st}_run-1_SPIM.ome.zarr",
        strips=r["assets"],
        origin_um=np.load(f"slabs/out/sub-MITU01_{s}_{st}_L4.npz")["origin"].tolist(),
    )
for tag, g in (("first label (anyzoom#91)", first), ("second label", second)):
    for s in ("24", "127", "164"):
        lab, sp = g(s)
        v = np.concatenate([signed(lab, sp, resample(l)) for (q, i), (a, ls) in L.items() if q == s for l in ls])
        stats[f"{tag}, slab {s}"] = dict(
            length_mm=round(len(v) * 0.1, 1),
            median_mm=round(float(np.median(abs(v))), 2),
            p90_mm=round(float(np.percentile(abs(v), 90)), 2),
            signed_median_mm=round(float(np.median(v)), 2),
            within_0_2_mm=round(float(np.mean(abs(v) <= 0.2)), 2),
        )
json.dump(
    dict(
        what="Border between cortex and white matter, judged and drawn by a person on zoomed views",
        provenance="drawn by the project lead on 22 December 2026",
        how="mouse on views of 7 mm at about 40 um per pixel, stains switchable, the first label of anyzoom#91 visible and switchable; lines thinned to 0.03 mm",
        frame="x along the strips and y across them, in mm from the corner of the first voxel of the slab (origin_um), on the surface halfway between the two faces of the slab, after the illumination correction of sensein/allineate 46095360",
        sources=src,
        source_license="CC-BY-4.0",
        lines=n,
        distance_to_labels=stats,
        signed="+: the label puts the border too deep, into white matter",
        caveat="The lines guided the second labels, so their distance to the second labels is not a test of them. The places are partly random and partly chosen because the first label looked doubtful.",
    ),
    open(O + name + ".json", "w"),
    indent=1,
)
for k, v in stats.items():
    print(k, v)
print(n, "lines")
