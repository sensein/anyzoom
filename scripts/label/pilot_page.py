"""One page for a person: the 8 crops with their labels, neighboring planes and an answer for each structure.

Works in $ANYZOOM_LABELS, with scripts/structures on PYTHONPATH."""

import os

HERE = os.path.dirname(os.path.abspath(__file__)) + "/"
import re, sys, json, pickle, io, base64
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from pilot_notes import N
from anyzoom.label.place import Places

P = Places("agent/slabs.json", "agent/fs/mirrored_seg.nii.gz", -29.106)
Z = dict(p1=12, p2=8, p3=10, p4=12, p5=14, p5f=20, p6=20, p7=25, p8=15)
SM = dict(
    p1=("128", "YO"), p2=("58", "YO"), p3=("165", "NN"), p4=("105", "YO"), p5=("128", "LEC"), p5f=("128", "LEC"), p6=("165", "NN")
)
CMP = json.load(open("agent/out/compare.json"))
C = [
    (255, 106, 77),
    (79, 209, 255),
    (255, 214, 80),
    (143, 214, 120),
    (226, 130, 255),
    (255, 160, 200),
    (120, 160, 255),
    (255, 170, 60),
    (90, 220, 190),
    (200, 200, 120),
    (240, 240, 240),
]
uri = lambda b, t: f"data:image/{t};base64," + base64.b64encode(b).decode()
D = []
tot = 0
n = 0
for t, c in N.items():
    V = []
    for f, name in c["v"]:
        d = np.load(f"agent/out/{'p7o' if f == 'p7' else f}.npz")
        v, vox, z = d["v"].astype(np.float32), d["vox"], Z[f]
        I = pickle.load(open(f"agent/out/items_{f}.pkl", "rb"))
        e = (slice(None), slice(40, 375), slice(125, 310)) if f == "p7" else (slice(None),) * 3
        v = v[e]
        off = [o for o in (-12, -8, -5, -3, -2, -1, 0, 1, 2, 3, 5, 8, 12) if 0 <= z + o < len(v)]
        off = [o for o in off if abs(o) not in ((3, 12) if f in ("p1", "p6", "p5f") else (3, 8))]
        um = min(vox[1:])
        H, W = v.shape[1] * vox[1] / um, v.shape[2] * vox[2] / um
        s = max(1, min(1000 / max(H, W), 6))
        h, w = round(H * s), round(W * s)
        lo, hi = np.percentile(v[z], [0.5, 99.8] if f != "p5f" else [0.5, 99.6])
        g = 0.6 if f in ("p5", "p5f", "p4") else 0.8 if f == "p1" else 1.0
        if f == "p7":
            lo = np.percentile(v[z], 30)
        J = []
        for o in off:
            q = ndi.gaussian_filter(v[max(z + o - 1, 0) : z + o + 2].max(0), 0.4) if f == "p5f" else v[z + o]
            b = io.BytesIO()
            Image.fromarray((np.clip((q - lo) / (hi - lo), 0, 1) ** g * 255).astype("uint8")).resize((w, h), Image.BICUBIC).save(
                b, "JPEG", quality=70
            )
            J.append(uri(b.getvalue(), "jpeg"))
        items = []
        for i, q in enumerate(I):
            m = q["mask"][e]
            k = np.concatenate(
                [np.asarray(Image.fromarray((m[z + o] * 255).astype("uint8")).resize((w, h), Image.BILINEAR)) > 127 for o in off]
            )
            b = io.BytesIO()
            Image.fromarray(k).convert("1").save(b, "PNG", optimize=True)
            items.append(
                dict(
                    uid=f"{f}-{i}",
                    name=q["name"],
                    conf=q["conf"],
                    why=q["why"].rstrip("."),
                    tool=q["tool"],
                    term=q["term"],
                    alt=q["alt"],
                    color=C[i % len(C)],
                    mask=uri(b.getvalue(), "png"),
                )
            )
            n += not q["alt"]
        ex = ""
        if f in SM:
            a, b_ = SM[f]
            L = P.expected(a, b_, d["origin"], np.array(d["origin"]) + np.array(d["v"].shape) * vox)
            ex = f"Place of the slab: error {P.error_mm(a, b_)} mm in the plane, as stated by the stack model. " + "; ".join(
                f"{x.name} {round(100 * x.share)} %" if x.share else f"{x.name} {x.distance_mm} mm away" for x in L[:9]
            )
        V.append(
            dict(
                name=name, w=w, h=h, um=float(um / s), planes=J, offset=[float(o * vox[0]) for o in off], items=items, expected=ex
            )
        )
        print(
            f,
            (w, h),
            len(off),
            "planes",
            round(sum(map(len, J)) / 1e6, 2),
            "MB images",
            round(sum(len(i["mask"]) for i in items) / 1e6, 2),
            "MB masks",
        )
    D.append(
        dict(
            title=c["title"],
            what=c["what"],
            neuro=c["neuro"],
            image=c["image"],
            plan=c["plan"],
            failed=c["failed"],
            views=V,
            compare=[] if t == "p5" and 0 else CMP.get(t, []),
        )
    )
u = lambda t: re.sub(r"\bum\b", "µm", t).replace("mm3", "mm³").replace("cannot", "can’t") if isinstance(t, str) else t
for c in D:
    c["compare"] = [[u(a), b] for a, b in c["compare"]]
    for v_ in c["views"]:
        for q in v_["items"]:
            q["why"], q["tool"] = u(q["why"]), u(q["tool"])
s = open(HERE + "pilot_page.html").read().replace("__N__", str(n)).replace("__DATA__", json.dumps(D).replace("</", "<\\/"))
open("agent/page/labeling-agent-8-crops.html", "w").write(s)
print(n, "structures", round(len(s) / 1e6, 1), "MB")
