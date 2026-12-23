"""The answers and lines of the person who judged rounds 1 and 2, in a plain format with where they came from."""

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

# round 2: the second labels of slabs 24 and 127
from border_round2 import answers, signed as sg2

A = answers("review2/answers2.txt")
P2 = json.load(open("review2/places.json"))
X2 = json.load(open("review2/doubts.json"))
name = "000108-MITU01_cortex-border_round2"
with open(O + name + "_answers.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["slab", "place", "x_mm", "y_mm", "chosen", "answer", "comment"])
    for (s, i), a in A.items():
        w.writerow([s, i, *(P2[s] + X2[s])[i - 1], "doubtful" if a["doubt"] else "random", a["answer"], a["comment"]])
with open(O + name + "_lines.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["slab", "place", "line", "point", "x_mm", "y_mm"])
    [
        w.writerow([s, i, k + 1, j + 1, *map(float, p)])
        for (s, i), a in A.items()
        for k, l in enumerate(a["lines"])
        for j, p in enumerate(l)
    ]
st = {}
for s in ("24", "127"):
    lab, sp = second(s)
    for t, dt in (("random", False), ("doubtful", True)):
        v = np.concatenate(
            [sg2(lab, sp, resample(l)) for (q, i), a in A.items() if q == s and a["doubt"] == dt for l in a["lines"]]
        )
        v = v[abs(v) < 50]
        c = {}
        for (q, i), a in A.items():
            if q == s and a["doubt"] == dt:
                c[a["answer"]] = c.get(a["answer"], 0) + 1
        st[f"slab {s}, {t} places"] = dict(
            answers=c,
            length_mm=round(len(v) * 0.1, 1),
            median_mm=round(float(np.median(abs(v))), 2),
            p90_mm=round(float(np.percentile(abs(v), 90)), 2),
            signed_median_mm=round(float(np.median(v)), 2),
        )
b = json.load(open(O + "000108-MITU01_cortex-border_round1.json"))
b.update(
    what="Second labels of slabs 24 and 127, judged and corrected by a person on zoomed views",
    how="as in round 1, with the second label visible and switchable",
    sources={k: v for k, v in b["sources"].items() if k != "164"},
    lines=sum(len(a["lines"]) for a in A.values()),
    distance_to_labels=st,
    labels_tested={
        "24": "label_sha256 of 000108-MITU01-24_L4_cortex_round2",
        "127": "label_sha256 of 000108-MITU01-127_L4_cortex_round2",
    },
    caveat="The random places were drawn after the labels were frozen, so the answers test the second labels. Lines were drawn mostly where the border was off, with the label in view, so their distance is not the error over the whole border. They were then used to make the final version, which is not tested again.",
)
json.dump(b, open(O + name + ".json", "w"), indent=1)
for k, v in st.items():
    print(k, v)

# round 3: the second label of slab 164
A = answers("review3/answers3.txt")
P3 = json.load(open("review3/places.json"))
X3 = json.load(open("review3/doubts.json"))
name = "000108-MITU01_cortex-border_round3"
with open(O + name + "_answers.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["slab", "place", "x_mm", "y_mm", "chosen", "answer", "comment"])
    for (s, i), a in A.items():
        w.writerow([s, i, *(P3[s] + X3[s])[i - 1], "doubtful" if a["doubt"] else "random", a["answer"], a["comment"]])
with open(O + name + "_lines.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["slab", "place", "line", "point", "x_mm", "y_mm"])
    [
        w.writerow([s, i, k + 1, j + 1, *map(float, p)])
        for (s, i), a in A.items()
        for k, l in enumerate(a["lines"])
        for j, p in enumerate(l)
    ]
lab, sp = second("164")
st = {}
for t, dt in (("random", False), ("doubtful", True)):
    v = np.concatenate([sg2(lab, sp, resample(l)) for a in A.values() if a["doubt"] == dt for l in a["lines"]])
    v = v[abs(v) < 50]
    c = {}
    for a in A.values():
        if a["doubt"] == dt:
            c[a["answer"]] = c.get(a["answer"], 0) + 1
    st[f"slab 164, {t} places"] = dict(
        answers=c,
        length_mm=round(len(v) * 0.1, 1),
        median_mm=round(float(np.median(abs(v))), 2),
        p90_mm=round(float(np.percentile(abs(v), 90)), 2),
        signed_median_mm=round(float(np.median(v)), 2),
    )
q = json.load(open(O + "000108-MITU01_cortex-border_round1.json"))["sources"]["164"]
b.update(
    what="Second label of slab 164, judged and corrected by a person on zoomed views",
    sources={"164": q},
    lines=sum(len(a["lines"]) for a in A.values()),
    distance_to_labels=st,
    labels_tested={"164": "label_sha256 of 000108-MITU01-164_L4_cortex_round2"},
)
json.dump(b, open(O + name + ".json", "w"), indent=1)
for k, v in st.items():
    print(k, v)
