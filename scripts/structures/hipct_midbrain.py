"""DANDI:001278 Hb2 zoom1, level 5 (76 um): structures of the cerebral peduncle from my outlines."""

import os
import numpy as np, json
from scipy import ndimage as ndi
from anyzoom.structures.outline import *

W = os.environ["ANYZOOM_LABELS"] + "/"
v = np.load(W + "data/hip_zoom1_5.npy").astype(np.float32)
S = (75.9,) * 3
K = 1.865


def P(X, Y, s):
    return [[(float(q.split(",")[1]) - Y) / K, (float(q.split(",")[0]) - X) / K] for q in s.split()]


E = lambda X, Y, cx, cy, rx, ry: ellipse(((cy - Y) / K, (cx - X) / K), (ry / K, rx / K))
O = {
    "red_nucleus": {
        165: [P(535, 537, "775,690 830,675 890,690 918,740 900,790 850,805 795,790 765,745")],
        180: [P(1016, 537, "1240,705 1300,680 1370,690 1415,735 1425,790 1380,815 1300,805 1250,770 1232,735")],
        195: [P(54, 1047, "265,1220 310,1185 370,1180 430,1205 470,1260 470,1310 430,1335 350,1330 290,1290 262,1250")],
        205: [P(535, 1047, "745,1215 790,1185 850,1180 920,1215 955,1270 950,1320 900,1340 830,1325 770,1290 742,1250")],
        215: [
            P(1016, 1047, "1225,1215 1275,1190 1340,1185 1400,1215 1440,1270 1440,1320 1390,1345 1310,1325 1250,1285 1220,1245")
        ],
    },
    "cerebral_peduncle_crus": {
        90: [P(535, 27, "655,330 680,290 720,285 790,330 850,350 900,380 955,400 950,440 880,460 800,450 720,415 665,370")],
        120: [
            P(
                1016,
                27,
                "1120,320 1150,280 1200,310 1250,350 1310,375 1380,370 1440,370 1440,440 1350,458 1260,450 1180,410 1130,360",
            )
        ],
        150: [
            P(54, 537, "145,830 170,795 220,830 270,860 330,880 400,890 475,890 478,960 420,985 360,995 280,960 200,905 150,865")
        ],
        165: [P(535, 537, "612,840 650,800 700,850 760,885 830,900 900,895 960,900 960,990 830,990 730,950 650,900 620,870")],
        180: [P(1016, 537, "1090,840 1110,810 1160,860 1230,900 1300,915 1380,910 1440,910 1440,980 1230,980 1150,930 1100,880")],
        195: [P(54, 1047, "118,1360 140,1330 180,1370 250,1410 330,1430 400,1435 480,1435 480,1475 230,1475 160,1430 125,1390")],
    },
    "mammillary_body": {
        150: [E(54, 537, 88, 780, 23, 23)],
        165: [E(535, 537, 580, 785, 44, 43)],
        180: [E(1016, 537, 1060, 785, 55, 55)],
        195: [E(54, 1047, 98, 1300, 45, 52)],
    },
    "oculomotor_nerve": {
        90: [E(535, 27, 641, 275, 30, 45), E(535, 27, 586, 370, 27, 27)],
        120: [E(1016, 27, 1053, 375, 22, 22)],
        150: [E(54, 537, 78, 888, 20, 22)],
        165: [E(535, 537, 552, 890, 17, 24)],
    },
}
lab = np.zeros(v.shape, np.uint8)
rec = {}
for k, (n, o) in enumerate(O.items(), 1):
    D = interpolate(o, v.shape, 0, S, cap_planes=6 if n != "red_nucleus" else 8)
    f = fit_boundary(
        v, D, S, reach_um=350 if "nerve" not in n else 200, smooth_um=120, weight=0.2 if n == "red_nucleus" else 0.6, valid=v > 0
    )
    q = ndi.binary_opening(ndi.binary_closing(f.mask, iterations=2) & (v > 0))
    lab[q & (lab == 0)] = k
    rec[n] = dict(
        value=k, mm3=float(q.sum() * 0.0759**3), cnr=f.contrast_to_noise, moved=f.moved_share, inside=f.inside, outside=f.outside
    )
    print(n, rec[n])
np.save(W + "hiplab/zoom1_5.npy", lab)
json.dump(rec, open(W + "hiplab/zoom1_5.json", "w"), indent=1)
from anyzoom.structures.view import *

ps = []
for z in (90, 120, 158, 172, 188, 210):
    s = v[z]
    b = np.percentile(s[s > 0], [45, 99.3])
    ps.append(panel(s, (76, 76), Display(b[0], b[1], 0.8), f"zoom1 L5 z={z}", lab[z], 430))
sheet(ps, 3).save(W + "renders/hip/z15lab.png")
