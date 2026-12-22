"""Fit the MRI of the same brain to a slab, within the plane and through it, starting from the affine link of allineate#234. The measure is the
squared local correlation, which does not care whether white matter is bright or dark. Writes the MRI, and its position between white
matter (0) and cortex (1), on the grid of the slab."""

import sys
import os

os.environ.setdefault("MARGIN", "1")
from contrast_base import *
import torch, torch.nn.functional as F

P = 0.12
RIM = float(os.environ.get("RIM", 1.2))
STIFF = float(os.environ.get("STIFF", 3.0))
SIGN = {
    "24": (-1, -1),
    "127": (1, -1),
    "164": (1, 1),
}  # does the stain follow the MRI (cortex bright), from the survey of #92 and, for 127, from the views; 0: do not assume it
STAINS = {"24": ("NN", "LEC"), "127": ("YO", "LEC"), "164": ("NN", "YO")}
torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", 4)))
G = np.load("redo/mri_gw.npz")
K = int(G["K"])


def blur(a, s):
    r = int(3 * s) + 1
    k = torch.exp(-0.5 * (torch.arange(-r, r + 1) / s) ** 2)
    k = (k / k.sum()).view(1, 1, -1)
    return F.conv2d(F.conv2d(F.pad(a, (r, r, r, r), mode="replicate"), k[..., None, :]), k[..., None])


def run(n):
    I = [np.load(f"slabs/out/sub-MITU01_{n}_{s}_L4.npz") for s in STAINS[n]]
    sp = I[0]["sp"][1:] / 1000
    H, W = int(I[0]["c"].shape[0] * sp[0] / P), int(I[0]["c"].shape[1] * sp[1] / P)
    gy, gx = (np.arange(H) + 0.5) * P, (np.arange(W) + 0.5) * P
    yy, xx = np.meshgrid(gy, gx, indexing="ij")
    S = []
    for d in I:
        c = np.nan_to_num(d["c"])
        s = d["sp"][1:] / 1000
        a = ndi.map_coordinates(ndi.gaussian_filter(c, 1.2), [yy / s[0] - 0.5, xx / s[1] - 0.5], order=1)
        S.append(a)
    b = float(I[0]["bg"])
    med = np.median(S[0][S[0] > b + 0.3 * np.percentile(S[0] - b, 90)])
    tis = ndi.binary_fill_holes(ndi.binary_opening(S[0] > b + 0.45 * (med - b), iterations=2))
    tis &= S[0] > b + 0.4 * (med - b)
    S = [
        np.log(np.clip(a - float(d["bg"]), np.percentile(a[tis] - float(d["bg"]), 1), np.percentile(a[tis] - float(d["bg"]), 99)))
        for a, d in zip(S, I)
    ]
    q = D[n]
    ph = link(q, "slab").inverse(np.stack([xx, yy], -1))
    r = link(q, "mri").forward(ph)
    i = r @ INV[:3, :3].T + INV[:3, 3]
    lo = np.maximum(np.floor(i.reshape(-1, 3).min(0)).astype(int) - 25, 0)
    hi = np.minimum(np.ceil(i.reshape(-1, 3).max(0)).astype(int) + 26, VOL.shape)
    V = torch.tensor(
        np.log(np.maximum(np.asarray(VOL[lo[0] : hi[0], lo[1] : hi[1], lo[2] : hi[2]], np.float32) - float(G["b"]) + 3, 1.0))
    )[None, None]
    size = torch.tensor(V.shape[2:], dtype=torch.float32)
    base = torch.tensor((i - lo).astype(np.float32))
    A = torch.tensor(INV[:3, :3].astype(np.float32))
    e1, e2 = (r[1:, :-1] - r[:-1, :-1])[H // 2, W // 2], (r[:-1, 1:] - r[:-1, :-1])[H // 2, W // 2]
    e1, e2 = e1 / np.linalg.norm(e1), e2 / np.linalg.norm(e2)
    nn = np.cross(e1, e2)
    B = torch.tensor(np.stack([e1, e2, nn], 1).astype(np.float32))  # displacement in mm along slab y, slab x and through the slab
    T = torch.tensor(tis.astype(np.float32))[None, None]
    core = torch.tensor((ndi.distance_transform_edt(tis) * P > RIM).astype(np.float32))[None, None]
    X = [torch.tensor(a.astype(np.float32))[None, None] for a in S]

    def sample(vol, u, sz=size, sc=1.0, off=0.0):
        p = (base + (u[0].permute(1, 2, 0) @ B.T) @ A.T - off) / sc
        g = 2 * p / (sz - 1) - 1
        return F.grid_sample(vol, g[None, None][..., [2, 1, 0]], align_corners=True, padding_mode="border")[:, :, 0]

    u = torch.zeros(1, 3, H, W)
    log = []
    for step, sig, it in ((10.0, 3.0, 60), (5.0, 1.6, 80), (2.5, 0.9, 100)):
        c = torch.zeros(1, 3, int(H * P / step) + 3, int(W * P / step) + 3, requires_grad=True)
        opt = torch.optim.Adam([c], lr=0.02)
        f = 2 if step > 3 else 1
        for k in range(it):
            du = F.interpolate(c, size=(H, W), mode="bicubic", align_corners=True)
            m = sample(V, u + du)
            mt = torch.sigmoid((m - np.log(3.0 + 2.2)) * 6)
            dn = lambda a: F.avg_pool2d(a, f) if f > 1 else a
            s = sig / P / f
            w = dn(core)
            M = dn(m)
            bl = lambda a: blur(a, s)
            w0 = bl(w).clamp(min=1e-3)
            M = M - 3.3
            mm = bl(M * w) / w0
            vm = bl(M * M * w) / w0 - mm**2 + 4e-3
            loss = 0
            for x, sg in zip(X, SIGN[n]):
                Y = dn(x - x[core > 0].median())
                my = bl(Y * w) / w0
                vy = bl(Y * Y * w) / w0 - my**2 + 1e-3
                cv = bl(M * Y * w) / w0 - mm * my
                q2 = cv**2 / (vm * vy) if sg == 0 else sg * cv / torch.sqrt(vm * vy)
                loss = loss - (q2 * w).sum() / w.sum() / len(X)
            sim = float(loss.detach())
            o = ((mt - T) ** 2).mean() / T.mean()
            lap = c[..., 2:, 1:-1] + c[..., :-2, 1:-1] + c[..., 1:-1, 2:] + c[..., 1:-1, :-2] - 4 * c[..., 1:-1, 1:-1]
            reg = (lap**2).mean() * STIFF + 0.1 * (c[:, 2] ** 2).mean()
            loss = loss + 0.5 * o + reg
            opt.zero_grad()
            loss.backward()
            opt.step()
        u = (u + F.interpolate(c, size=(H, W), mode="bicubic", align_corners=True)).detach()
        log.append((step, round(sim, 3), round(float(o), 3)))
        print(
            n,
            "grid %.1f mm: correlation2 %.3f outline %.3f" % (step, -sim, float(o)),
            "shift mm, median in plane %.2f through %.2f, 95%% %.2f %.2f"
            % (
                float(u[0, :2].norm(dim=0)[T[0, 0] > 0].median()),
                float(u[0, 2].abs()[T[0, 0] > 0].median()),
                float(torch.quantile(u[0, :2].norm(dim=0)[T[0, 0] > 0][::7], 0.95)),
                float(torch.quantile(u[0, 2].abs()[T[0, 0] > 0][::7], 0.95)),
            ),
            flush=True,
        )
    un = u[0].numpy()
    jac = (1 + np.gradient(un[0], P, axis=0)) * (1 + np.gradient(un[1], P, axis=1)) - np.gradient(un[0], P, axis=1) * np.gradient(
        un[1], P, axis=0
    )
    print("  area change %.2f to %.2f" % tuple(np.percentile(jac[tis], [0.1, 99.9])))
    l2, h2 = lo // K, -(-hi // K)
    g = lambda a: torch.tensor(np.asarray(a[l2[0] : h2[0] + 1, l2[1] : h2[1] + 1, l2[2] : h2[2] + 1]).astype(np.float32))[
        None, None
    ]
    tv = g(G["t"])
    Tv = g(G["T"])
    sz = torch.tensor(tv.shape[2:], dtype=torch.float32)
    off = torch.tensor((l2 * K - lo + (K - 1) / 2).astype(np.float32))
    res = {}
    for name, uu in (("affine", torch.zeros_like(u)), ("fit", u)):
        res["t_" + name] = sample(tv, uu, sz, K, off)[0, 0].numpy()
        res["T_" + name] = sample(Tv, uu, sz, K, off)[0, 0].numpy()
        res["m_" + name] = sample(V, uu)[0, 0].numpy()
    np.savez_compressed(f"redo/reg_{n}.npz", u=un.astype(np.float16), tissue=tis, s=np.stack(S).astype(np.float32), P=P, **res)


for n in sys.argv[1:]:
    run(n)
