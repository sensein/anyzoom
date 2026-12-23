"""Helpers of pilot_draw.py: places in mm from the corner of a crop, and a ruler over a view.

Works in $ANYZOOM_LABELS, with scripts/structures on PYTHONPATH."""

import os
import numpy as np, io, json, sys
from PIL import Image, ImageDraw
from anyzoom.label.annotator import *

EXE = os.environ.get("CHROMIUM")


def crop(tag):
    d = np.load(f"agent/out/{tag}.npz")
    return d, np.array(d["lo"]) * np.array(d["vox"]), np.array(d["vox"])


def grid(a, o, step=1.0, png=None, shapes=()):
    """screen with a ruler in mm from the corner of the crop"""
    im = Image.open(io.BytesIO(a.look())).convert("RGB")
    p = a._panel()
    off = np.array([p["frame"]["x"] + p["box"][0], p["frame"]["y"] + p["box"][1]])
    g = ImageDraw.Draw(im)
    W, H = im.size
    a0, a1 = (a.to_image([off, off + [W, H]]) - o[1:]) / 1000
    for k in np.arange(np.ceil(a0[1] / step), a1[1] / step):
        x = a.to_screen([[0, k * step * 1000 + o[2]]])[0][0] - off[0]
        g.line([(x, 0), (x, H)], fill=(70, 110, 160), width=1)
        g.text((x + 2, 2), f"{k * step:g}", fill=(255, 220, 0))
    for k in np.arange(np.ceil(a0[0] / step), a1[0] / step):
        y = a.to_screen([[k * step * 1000 + o[1], 0]])[0][1] - off[1]
        g.line([(0, y), (W, y)], fill=(70, 110, 160), width=1)
        g.text((2, y + 2), f"{k * step:g}", fill=(255, 220, 0))
    im.save(png)


def goto(a, o, z, y, x, s, v):
    a.go(o[0] + (z + 0.5) * v[0], o[1] + y * 1000, o[2] + x * 1000, s)
