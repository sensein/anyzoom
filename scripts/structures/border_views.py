import sys
from border_build import *


def quad(n, st, box, name, ppm=48):
    d = np.load(f"slabs/out/sub-MITU01_{n}_{st}_L4.npz")
    sp = d["sp"][1:] / 1000
    f = np.load(f"redo/new_{n}.npz")
    x0, x1, y0, y1 = box
    W, H = int((x1 - x0) * ppm), int((y1 - y0) * ppm)
    yy, xx = np.meshgrid(
        (y0 + (np.arange(H) + 0.5) / ppm) / sp[0] - 0.5, (x0 + (np.arange(W) + 0.5) / ppm) / sp[1] - 0.5, indexing="ij"
    )
    c = ndi.map_coordinates(np.nan_to_num(d["c"]).astype(np.float32), [yy, xx], order=1)
    loc = ndi.gaussian_filter(c, 3 * ppm) + 1
    t = c > np.percentile(c, 90) * 0.25
    g = ndi.gaussian_filter(t.astype(np.float32), 2.5 * ppm) + 1e-3
    mu = ndi.gaussian_filter(c * t, 2.5 * ppm) / g
    sd = np.sqrt(np.maximum(ndi.gaussian_filter(np.where(t, (c - mu) ** 2, 0), 2.5 * ppm) / g, 1))
    im = Image.fromarray((np.clip(0.5 + (c - mu) / (4.2 * sd), 0, 1) * 255 * t).astype("uint8")).convert("RGB")
    q = ImageDraw.Draw(im)
    for l in contour(f["L"], f["sp"][1:] / 1000):
        q.line([((a - x0) * ppm, (b - y0) * ppm) for a, b in l], fill=(255, 80, 60), width=2)
    for x in range(int(x0), int(x1) + 1, 5):
        q.text(((x - x0) * ppm + 2, 2), str(x), fill=(120, 255, 160))
        q.line([((x - x0) * ppm, 0), ((x - x0) * ppm, 8)], fill=(120, 255, 160))
    for y in range(int(y0), int(y1) + 1, 5):
        q.text((2, (y - y0) * ppm + 2), str(y), fill=(120, 255, 160))
        q.line([(0, (y - y0) * ppm), (8, (y - y0) * ppm)], fill=(120, 255, 160))
    im.save(name)


if __name__ == "__main__":
    if "24" in ONLY:
        for i, b in enumerate(((0, 39, 0, 25), (39, 78, 0, 25), (0, 39, 24, 49), (39, 78, 24, 49))):
            quad("24", "NN", b, f"redo/q24_{i}.png")
    if "127" in ONLY:
        for i, b in enumerate(
            ((0, 38, 0, 34), (36, 74, 0, 34), (71, 109, 0, 34), (0, 38, 33, 67), (36, 74, 33, 67), (71, 109, 33, 67))
        ):
            quad("127", "YO", b, f"redo/q127_{i}.png")
    if "164" in ONLY:
        for i, b in enumerate(((0, 31, 0, 27), (29, 60, 0, 27), (0, 31, 25, 52), (29, 60, 25, 52))):
            quad("164", "NN", b, f"redo/q164_{i}.png", 58)
