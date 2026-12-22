from lsm_correct import *

for t in ("sub-MITU01:127:YO", "sub-MITU01:100:YO", "sub-MITU01:127:LEC"):
    sub, n, st = t.split(":")
    S = E.load(W + "lsm/cache", sub, n, st, 5)
    f = IL.estimate(E.strips_of(S), S[0]["scale"])
    S4 = E.load(W + "lsm/cache", sub, n, st, 4)
    sp = S4[0]["scale"]
    m = IL.stitch(E.with_model(f, S4), [s["tr"] for s in S4], sp)
    c = IL.sheet(m, f, sp, 0.5)
    z = np.stack([IL.sheet(m, f, sp, d) for d in (0.4, 0.45, 0.5, 0.55, 0.6)]).mean(0)
    np.savez_compressed(f"{W}lsm/corr_{sub}_{n}_{st}_L4.npz", c=c, cm=z, sp=sp, bg=f.background)
    print(t, c.shape, sp, flush=True)
