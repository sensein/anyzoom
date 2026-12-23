"""Render planes the way a viewer shows them, with every display setting stated on the image.

A display setting is (lo, hi, gamma) on intensity or on log(1 + intensity): u = clip((v - lo) / (hi - lo), 0, 1) ** gamma.
Gamma below 1 opens up dark tissue; gamma above 1 opens up bright tissue. This is the same convention as the shader of
the allineate viewer.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

PALETTE = [(230, 75, 53), (0, 160, 135), (77, 187, 213), (243, 155, 0), (145, 100, 200), (240, 220, 60), (250, 120, 190),
           (120, 200, 80)]


@dataclass(frozen=True)
class Display:
    lo: float
    hi: float
    gamma: float = 1.0
    log: bool = False
    invert: bool = False

    def __call__(self, v: np.ndarray) -> np.ndarray:
        """Displayed gray in 0 to 1."""
        x = np.asarray(v, dtype=np.float32)
        if self.log:
            x = np.log1p(np.maximum(x, 0))
        u = np.clip((x - self.lo) / max(self.hi - self.lo, 1e-9), 0, 1) ** self.gamma
        return 1 - u if self.invert else u

    def text(self) -> str:
        unit = "log " if self.log else ""
        return f"{unit}window {self.lo:.4g} to {self.hi:.4g}, gamma {self.gamma:g}" + (", inverted" if self.invert else "")


def percentile_display(v: np.ndarray, p=(1.0, 99.5), gamma: float = 1.0, log: bool = False, mask=None,
                       invert: bool = False) -> Display:
    """Window from percentiles of the voxels that hold data (or of `mask`)."""
    x = v[mask] if mask is not None else v[v != 0]
    if x.size == 0:
        return Display(0, 1, gamma, log, invert)
    x = np.asarray(x, dtype=np.float32)
    if log:
        x = np.log1p(np.maximum(x, 0))
    lo, hi = np.percentile(x, p)
    return Display(float(lo), float(hi), gamma, log, invert)


def local_contrast(v: np.ndarray, sigma, log: bool = False, eps: float = 1e-3) -> np.ndarray:
    """(v - local mean) / local spread, over a Gaussian neighbourhood of `sigma` voxels. Voxels without data stay 0."""
    from scipy.ndimage import gaussian_filter

    has = (v != 0).astype(np.float32)
    x = np.asarray(v, dtype=np.float32)
    x = np.log1p(np.maximum(x, 0)) if log else x
    w = gaussian_filter(has, sigma) + 1e-6
    m = gaussian_filter(x * has, sigma) / w
    s = np.sqrt(np.maximum(gaussian_filter((x - m) ** 2 * has, sigma) / w, 0))
    return np.where(has > 0, (x - m) / (s + eps), 0)


def scale_bar(width_um: float) -> float:
    """A round length between a tenth and a quarter of the view's width."""
    target = width_um / 5
    base = 10.0 ** np.floor(np.log10(target))
    return float(max((b * base for b in (1, 2, 5) if b * base <= target), default=base))


def length_label(um: float) -> str:
    return f"{um / 1000:g} mm" if um >= 1000 else f"{um:g} um"


def panel(plane: np.ndarray, spacing_um: tuple[float, float], display: Display, title: str = "", labels=None, height: int = 480,
          alpha: float = 0.0, origin=(0, 0), ticks: bool = True, names=("y", "x"), interpolate: bool = True):
    """One plane (rows, columns) as an image with a scale bar, voxel ticks and outlines of an integer label plane.

    The picture has square physical pixels. `origin` is the voxel index of the plane's first row and column, so the ticks
    are coordinates of the whole volume.
    """
    from PIL import Image, ImageDraw

    rows, cols = plane.shape
    h_um, w_um = rows * spacing_um[0], cols * spacing_um[1]
    height, width = int(height), max(1, int(round(height * w_um / h_um)))
    rgb = np.repeat((display(plane) * 255).astype(np.uint8)[..., None], 3, -1)
    im = Image.fromarray(rgb).resize((width, height), Image.BILINEAR if interpolate else Image.NEAREST)
    if labels is not None:
        big = np.asarray(Image.fromarray(labels.astype(np.int32)).resize((width, height), Image.NEAREST))
        a = np.asarray(im).astype(np.float32)
        edge = np.zeros(big.shape, bool)
        edge[1:] |= big[1:] != big[:-1]
        edge[:, 1:] |= big[:, 1:] != big[:, :-1]
        for k in np.unique(big[big > 0]):
            c = np.array(PALETTE[(int(k) - 1) % len(PALETTE)], np.float32)
            inside = big == k
            a[inside] = a[inside] * (1 - alpha) + c * alpha
            near = inside & edge
            near[:-1] |= edge[1:] & inside[:-1]
            near[:, :-1] |= edge[:, 1:] & inside[:, :-1]
            a[near] = c
        im = Image.fromarray(a.astype(np.uint8))
    left, top = (46, 18) if ticks else (0, 18)
    out = Image.new("RGB", (width + left, height + top + (14 if ticks else 0)), (255, 255, 255))
    out.paste(im, (left, top))
    d = ImageDraw.Draw(out)
    d.text((left + 2, 3), title, fill=(0, 0, 0))
    if ticks:
        for n, size, o, vertical in ((rows, height, origin[0], True), (cols, width, origin[1], False)):
            step = max(1, int(round(n / 6 / 10.0) * 10)) if n > 60 else max(1, n // 6)
            first = -(-o // step) * step
            for i in range(first, o + n, step):
                p = (i - o + 0.5) / n * size
                if vertical:
                    d.line([(left - 5, top + p), (left, top + p)], fill=(0, 0, 0))
                    d.text((2, top + p - 6), str(i), fill=(0, 0, 0))
                else:
                    d.line([(left + p, top + height), (left + p, top + height + 4)], fill=(0, 0, 0))
                    d.text((left + p + 2, top + height + 2), str(i), fill=(0, 0, 0))
    bar = scale_bar(w_um)
    b = bar / w_um * width
    x0, y0 = left + width - b - 10, top + height - 12
    d.rectangle([x0 - 4, y0 - 15, x0 + b + 4, y0 + 7], fill=(0, 0, 0))
    d.rectangle([x0, y0, x0 + b, y0 + 3], fill=(255, 255, 255))
    d.text((x0, y0 - 13), length_label(bar), fill=(255, 255, 255))
    return out


def sheet(images: list, columns: int = 3, gap: int = 8, caption: str = ""):
    """Panels in a grid, with a caption line on top."""
    from PIL import Image, ImageDraw

    rows = [images[i:i + columns] for i in range(0, len(images), columns)]
    widths = [max((r[c].width for r in rows if c < len(r)), default=0) for c in range(min(columns, len(images)))]
    heights = [max(i.height for i in r) for r in rows]
    top = 16 if caption else 0
    out = Image.new("RGB", (sum(widths) + gap * (len(widths) + 1), sum(heights) + gap * (len(rows) + 1) + top), (255, 255, 255))
    if caption:
        ImageDraw.Draw(out).text((gap, 4), caption, fill=(0, 0, 0))
    y = gap + top
    for r, h in zip(rows, heights):
        x = gap
        for im, w in zip(r, widths):
            out.paste(im, (x, y))
            x += w + gap
        y += h + gap
    return out
