"""Why was the first label of slab 164 too thin? The same forest without one part at a time, and the distance to the lines of a person."""

import sys
from slab_fit import *

sys.path.insert(0, os.environ["ANYZOOM_LABELS"] + "/redo")
from border_distance import signed, frames

n = 164
T = tissue(n, "NN")
m, idx, u = strokes(n, T.shape)
F0 = feats(n, ["NN"], T)
sp = load(n, "NN")["sp"][1:] / 1000
fr = frames("164")
names = [
    "g1",
    "g2",
    "g4",
    "g8",
    "g16",
    "g1-40",
    "g2-40",
    "g4-40",
    "g8-40",
    "g2-8",
    "g4-16",
    "g1-4",
    "sd2",
    "sd5",
    "grad",
    "d90",
    "d30",
]


def go(tag, keep, mm=m):
    a = (mm > 0) & T
    ix = idx.copy()
    ix[(mm > 0) & (ix == 0)] = 999
    w = None
    r = RandomForestClassifier(200, min_samples_leaf=8, max_features=0.3, class_weight="balanced", n_jobs=-1, random_state=0).fit(
        F0[a][:, keep], mm[a]
    )
    p = np.zeros(T.shape, np.float32)
    p[T] = r.predict_proba(F0[T][:, keep])[:, 1]
    L, q = clean(p, T)
    v = np.concatenate([signed(L, sp, x[1]) for x in fr])
    print(f"{tag:46s} signed median {np.median(v):+.2f} mm, |d| {np.median(abs(v)):.2f}", flush=True)


A = list(range(17))
go("as made", A)
go("without the distance to the surface", [i for i in A if i < 15])
go("without smoothing above 0.16 mm", [0, 1, 5, 6, 11, 14, 15, 16])
go("finest brightness only", [0, 5])
# strokes of cortex reach how close to the border?
d = ndi.distance_transform_edt(np.load("slabs/final_164.npz")["L"] != 1, sampling=sp)
print(
    "distance of my cortex strokes from labeled white matter: median %.2f mm, closest 5%% %.2f"
    % (np.median(d[(m == 2) & T]), np.percentile(d[(m == 2) & T], 5))
)
g = ndi.gaussian_filter(np.nan_to_num(load(n, "NN")["c"]), 1)
print(
    "brightness on cortex strokes, white strokes, and at the drawn line",
    np.median(g[(m == 2) & T]).round(),
    np.median(g[(m == 1) & T]).round(),
    np.median(
        np.concatenate([ndi.map_coordinates(g, [x[1][:, 1] / sp[0] - 0.5, x[1][:, 0] / sp[1] - 0.5], order=1) for x in fr])
    ).round(),
)
