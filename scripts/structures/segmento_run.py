import os
import torch, numpy as np, nibabel as nib, time, glob, tarfile, gzip, random
from segmento import SegmentoPredictor

W = os.environ["ANYZOOM_LABELS"] + "/"
O = W + "tools/out/"
P = SegmentoPredictor.from_pretrained(revision="d8d20a717d783261d35648c4912cba11a9941bf6", device="cuda", ct=False)


def dice(a, b):
    return 2 * (a & b).sum() / max(a.sum() + b.sum(), 1)


for n in ("mid", "med"):
    P.set_context([W + f"tools/in/bs_{n}_ctxi.nii.gz"], [W + f"tools/in/bs_{n}_ctxl.nii.gz"])
    t = time.time()
    p = P.predict(W + f"tools/in/bs_{n}_tgti.nii.gz")
    p.save(O + f"bs_{n}.nii.gz")
    q = nib.load(O + f"bs_{n}.nii.gz").get_fdata().astype(int)
    r = nib.load(W + f"tools/in/bs_{n}_tgtl.nii.gz").get_fdata().astype(int)
    print(
        n,
        q.shape,
        r.shape,
        "%.1fs" % (time.time() - t),
        {int(k): round(float(dice(q == k, r == k)), 3) for k in np.unique(r) if k},
        flush=True,
    )
# MSD hippocampus: context from other cases with human masks, targets the five calibration cases
t = tarfile.open(W + "calib/t4.tar")
im = sorted(x for x in t.getnames() if "/imagesTr/hippo" in x)
test = ["008", "188", "242", "331", "368"]
pool = [x for x in im if x[-10:-7] not in test]
random.seed(57)
ctx = random.sample(pool, 8)


def get(x, kind):
    f = O + f"msd_{kind}_{x[-10:-7]}.nii.gz"
    open(f, "wb").write(t.extractfile(x if kind == "i" else x.replace("imagesTr", "labelsTr")).read())
    return f


for m in (3, 8):
    P.set_context([get(x, "i") for x in ctx[:m]], [get(x, "l") for x in ctx[:m]])
    s = []
    for c in test:
        x = f"Task04_Hippocampus/imagesTr/hippocampus_{c}.nii.gz"
        P.predict(get(x, "i")).save(O + f"msd_p{m}_{c}.nii.gz")
        q = nib.load(O + f"msd_p{m}_{c}.nii.gz").get_fdata().astype(int)
        r = nib.load(get(x, "l")).get_fdata().astype(int)
        s.append([dice(q > 0, r > 0), dice(q == 1, r == 1), dice(q == 2, r == 2)])
        print(m, c, np.round(s[-1], 3), flush=True)
    print("MSD context", m, "mean whole/ant/post", np.mean(s, 0).round(3), flush=True)
I = W + "tools/in/"
P.set_context([I + "c26_I64_i.nii.gz", I + "c26_EXC022_i.nii.gz"], [I + "c26_I64_l.nii.gz", I + "c26_EXC022_l.nii.gz"])
for s in ("I55", "I63"):
    P.predict(I + f"c26_{s}_i.nii.gz").save(O + f"c26_{s}.nii.gz")
    print("layers", s, flush=True)
r = nib.load(I + "hip_slab_l.nii.gz").get_fdata().astype(int)
for n in ("hip", "mri"):
    P.set_context([I + f"{n}_ctx_i.nii.gz"], [I + f"{n}_ctx_l.nii.gz"])
    for t in ["hip_slab_i", "hip_ctx_i"] if n == "mri" else ["hip_slab_i"]:
        P.predict(I + t + ".nii.gz").save(O + f"{n}_to_{t}.nii.gz")
        q = nib.load(O + f"{n}_to_{t}.nii.gz").get_fdata().astype(int)
        rr = r if t == "hip_slab_i" else nib.load(I + "hip_ctx_l.nii.gz").get_fdata().astype(int)
        k = rr >= 0
        print(n, "->", t, [round(float(dice((q == c) & k, (rr == c) & k)), 3) for c in (1, 2)], flush=True)
print("peak GB", torch.cuda.max_memory_allocated() / 1e9)
