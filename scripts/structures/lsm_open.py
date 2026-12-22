import pickle, os, re, numpy as np, zarr, collections
from anyzoom.sources.dandi import list_assets
from anyzoom.cache.fetcher import Fetcher
from anyzoom.structures.io import open_image

W = os.environ["ANYZOOM_LABELS"] + "/"
Z = os.environ["DANDI_000108_COPY"] + "/"


def assets():
    f = W + "data/a108.pkl"
    if not os.path.exists(f):
        pickle.dump([a for a in list_assets("000108") if a.path.endswith("_SPIM.ome.zarr")], open(f, "wb"))
    return pickle.load(open(f, "rb"))


A = None


def local(asset_list):
    return Fetcher(
        "direct",
        local_prefixes={
            f"{a.url}{l}/": f"{Z}{a.object_id}/{l}/"
            for a in asset_list
            for l in (4, 5, 6)
            if os.path.isdir(f"{Z}{a.object_id}/{l}")
        },
    )


def find(sub, sample, stain):
    global A
    A = A or assets()
    p = re.compile(rf"sub-{sub}/.*sample-{sample}_stain-{stain}_")
    return [a for a in A if p.search(a.path)]


def slab(sub, sample, stain, run=0, level_local=True):
    s = find(sub, sample, stain)
    g = sorted({re.sub(r"_chunk-[^_/]+", "", a.path) for a in s})
    return open_image("000108", g[run], local(s) if level_local else Fetcher("direct"), A, stitch=True)


if __name__ == "__main__":
    a = assets()
    print(len(a))
    for sub, n, st in (("MITU01", "60", "YO"), ("MITU01", "100", "YO"), ("MITU01", "127", "YO")):
        im = slab(sub, n, st)
        print(
            n,
            im.asset.path,
            [(l.index, im.shape(l.index), [round(x, 1) for x in l.voxel_um]) for l in im.pyramid.levels],
            im.group.missing,
        )
        for l in (6, 5):
            v = im.read(l)
            np.save(f"{W}lsm/{sub}_{n}_{st}_L{l}.npy", v)
            print(v.shape, np.percentile(v, [1, 50, 99]))
