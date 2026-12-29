"""The networks that were trained here, to read their checkpoints and run them (``load_run``). The training code was taken out in
December 2026 (#646); the model cards name the last commit that has it.

- ``tiny3d``: a deliberately small 3-D CNN that proved the pipeline end to end (view-level classification only).
- ``unet3d``: the issue #12 baseline. An nnU-Net-style 3-D U-Net: two 3x3x3 convolutions per stage, each followed by
  instance norm and leaky ReLU; strided-convolution downsampling; transposed-convolution upsampling; skip
  connections by concatenation. The pooling plan follows nnU-Net's rule and is derived from the training patch
  (``pool_plan``), so the thin 16-plane z axis of the bank's 16 x 128 x 128 windows stops being pooled before y and x
  do. Heads (any subset, ``heads``):

  - ``cls``: view-level tissue stratum (the bank's heuristic label, as tiny3d), from the pooled bottleneck;
  - ``tissue``: dense logits (background, tissue);
  - ``nuclei``: dense logits for nucleus/soma foreground and for the normalised distance to the instance boundary
    (1 at the centre, 0 at the edge); ``anyzoom.checks.targets.decode_instances`` turns them into instances.

The voxel size (log2 um, z/y/x) can be fed in (``spacing_input``). tiny3d appends it to the pooled features; unet3d
modulates every encoder stage with it (FiLM, initialised to the identity). unet3d leaves it off by default: the
zoom survey (docs/zoom-survey.md) names the U-Net with level randomisation and no conditioning as the
control for the scale-conditioned model (#13)."""

from __future__ import annotations

import inspect
from pathlib import Path

import torch
from torch import nn

MODELS: dict = {}
# Level-0 voxel of DANDI 000108 at 4x (z, y, x), in um. Only the ratios enter the pooling plan.
NOMINAL_SPACING_UM = (2.5, 3.6, 2.5)


def register(name):
    def deco(cls):
        MODELS[name] = cls
        return cls

    return deco


@register("tiny3d")
class Tiny3D(nn.Module):
    def __init__(self, n_classes=7, width=16, depth=3, spacing_input=True):
        super().__init__()
        layers, c = [], 1
        for d in range(depth):
            w = width * 2**d
            k, s = ((1, 3, 3), (1, 2, 2)) if d == 0 else (3, 2)  # first block in-plane only (thin z patches)
            pad = (0, 1, 1) if d == 0 else 1
            layers += [nn.Conv3d(c, w, k, stride=s, padding=pad), nn.GroupNorm(min(8, w), w), nn.GELU()]
            c = w
        self.features = nn.Sequential(*layers)
        self.spacing_input = spacing_input
        self.head = nn.Sequential(nn.Linear(c + (3 if spacing_input else 0), c), nn.GELU(), nn.Linear(c, n_classes))

    def forward(self, x, spacing=None):
        h = self.features(x).mean(dim=(2, 3, 4))
        if self.spacing_input:
            h = torch.cat([h, spacing.to(h.dtype)], dim=1)
        return self.head(h)


# --------------------------------------------------------------------------------------------------------- unet3d


def pool_plan(patch, n_pool=4, spacing=NOMINAL_SPACING_UM, min_size=4):
    """nnU-Net's pooling rule. At each stage, the axes that can still be halved without going below ``min_size``
    voxels are candidates; of those, every axis whose current spacing is less than twice the smallest candidate
    spacing is pooled. Returns per-stage strides [z, y, x]; stops early when no axis can be pooled.

    For a 16 x 64 x 64 patch: [2,2,2], [2,2,2], [1,2,2], [1,2,2] (bottleneck 4 x 4 x 4)."""
    size, sp, plan = [int(p) for p in patch], [float(s) for s in spacing], []
    for _ in range(int(n_pool)):
        cand = [a for a in range(3) if size[a] >= 2 * min_size]
        if not cand:
            break
        m = min(sp[a] for a in cand)
        s = [2 if a in cand and sp[a] / m < 2 else 1 for a in range(3)]
        plan.append(s)
        size = [n // k for n, k in zip(size, s)]
        sp = [v * k for v, k in zip(sp, s)]
    return plan


NORMS = ("instance", "batch")


def norm_layer(kind, c):
    """``instance``: per-sample statistics over the tile (nnU-Net's default). It removes each channel's tile mean and
    scale, so the absolute input level (kept by per-acquisition normalization) reaches the output only through
    zero-padding effects at the tile borders, and a tile that is all tissue looks like one that is all background.
    ``batch``: batch statistics while training, running statistics at inference: a fixed per-voxel affine map at
    inference, so the absolute level survives and a voxel's output does not depend on the rest of the tile."""
    if kind == "instance":
        return nn.InstanceNorm3d(c, affine=True)
    if kind == "batch":
        return nn.BatchNorm3d(c)
    raise ValueError(f"unet3d norm {kind!r}: one of {list(NORMS)}")


class ConvBlock(nn.Sequential):
    """Two (conv 3x3x3 -> norm -> leaky ReLU) units; the first conv carries the stage's stride. Module names do not
    depend on ``norm`` (indices 1 and 4 are the norms), so state-dict keys match across norms."""

    def __init__(self, cin, cout, stride=1, norm="instance", kernel_z=3):
        k, pad = (int(kernel_z), 3, 3), (int(kernel_z) // 2, 1, 1)
        super().__init__(
            nn.Conv3d(cin, cout, k, stride=stride, padding=pad, bias=False),
            norm_layer(norm, cout),
            nn.LeakyReLU(0.01, inplace=True),
            nn.Conv3d(cout, cout, k, padding=pad, bias=False),
            norm_layer(norm, cout),
            nn.LeakyReLU(0.01, inplace=True),
        )


class FiLM(nn.Module):
    """Per-channel scale and shift from the log2 voxel size; zero-initialised, so it starts as the identity."""

    def __init__(self, c):
        super().__init__()
        self.lin = nn.Linear(3, 2 * c)
        nn.init.zeros_(self.lin.weight)
        nn.init.zeros_(self.lin.bias)

    def forward(self, h, spacing):
        s = (spacing.to(h.dtype) - 3.0) / 2.5  # log2 um: about -1.6 (0.34 um) to 7.9 (232 um)
        g, b = self.lin(s).chunk(2, dim=1)
        return h * (1 + g[:, :, None, None, None]) + b[:, :, None, None, None]


DENSE_HEADS = {"tissue": 2, "nuclei": 2}  # output channels of each dense head
HEADS = ("cls", *DENSE_HEADS)


@register("unet3d")
class UNet3D(nn.Module):
    """nnU-Net-style 3-D U-Net. ``forward(x, spacing)`` returns a dict with one entry per head: ``cls`` (B, n_classes),
    ``tissue`` (B, 2, z, y, x), ``nuclei`` (B, 2, z, y, x; channel 0 foreground, 1 distance), all logits.

    Inputs must be divisible by ``multiple`` (the product of the strides per axis) and at least twice it along one
    axis (instance norm needs more than one bottleneck voxel); any such size works, which is what
    the ONNX export's dynamic shape relies on. ``strides`` overrides the plan derived from ``patch``. ``norm``:
    ``instance`` (default) or ``batch``; see ``norm_layer``. ``kernel_z``: 3 (default) or 1; with 1 and strides that
    never pool z, the network is a 2-D U-Net applied to every plane of a stack at once (issue #157), and instance
    norm then pools its statistics over the planes of the tile."""

    def __init__(
        self,
        n_classes=7,
        width=16,
        depth=5,
        max_width=256,
        spacing_input=False,
        heads=("cls", "tissue", "nuclei"),
        strides=(),
        patch=(16, 64, 64),
        norm="instance",
        kernel_z=3,
    ):
        super().__init__()
        bad = [h for h in heads if h not in HEADS]
        if bad or not heads:
            raise ValueError(f"unet3d heads {list(heads)}: choose from {list(HEADS)}")
        if norm not in NORMS:
            raise ValueError(f"unet3d norm {norm!r}: one of {list(NORMS)}")
        if int(kernel_z) not in (1, 3):
            raise ValueError(f"unet3d kernel_z {kernel_z!r}: 1 or 3")
        self.kernel_z = int(kernel_z)
        self.norm = norm
        self.strides = (
            [tuple(int(v) for v in s) for s in strides] if strides else [tuple(s) for s in pool_plan(patch, int(depth) - 1)]
        )
        if any(len(s) != 3 for s in self.strides):
            raise ValueError(f"unet3d strides {self.strides}: each stride is [z, y, x]")
        n = len(self.strides)
        widths = [min(int(width) * 2**i, int(max_width)) for i in range(n + 1)]
        self.widths, self.heads, self.spacing_input = widths, tuple(heads), bool(spacing_input)
        kz = self.kernel_z
        self.enc = nn.ModuleList(
            [ConvBlock(1, widths[0], norm=norm, kernel_z=kz)]
            + [ConvBlock(widths[i], widths[i + 1], self.strides[i], norm, kz) for i in range(n)]
        )
        self.film = nn.ModuleList([FiLM(w) for w in widths]) if self.spacing_input else None
        dense = [h for h in self.heads if h in DENSE_HEADS]
        self.up, self.dec = nn.ModuleList(), nn.ModuleList()
        if dense:  # no decoder when only the view-level head is asked for
            for i in reversed(range(n)):
                self.up.append(nn.ConvTranspose3d(widths[i + 1], widths[i], self.strides[i], stride=self.strides[i], bias=False))
                self.dec.append(ConvBlock(2 * widths[i], widths[i], norm=norm, kernel_z=kz))
        self.out = nn.ModuleDict({h: nn.Conv3d(widths[0], DENSE_HEADS[h], 1) for h in dense})
        if "cls" in self.heads:
            c = widths[-1]
            self.cls = nn.Sequential(
                nn.Linear(c + (3 if self.spacing_input else 0), c), nn.LeakyReLU(0.01), nn.Linear(c, n_classes)
            )

    @property
    def multiple(self):
        m = [1, 1, 1]
        for s in self.strides:
            m = [a * b for a, b in zip(m, s)]
        return tuple(m)

    def forward(self, x, spacing=None):
        if self.spacing_input and spacing is None:
            raise ValueError("unet3d was built with spacing_input: pass the log2 voxel size (B, 3)")
        skips, h = [], x
        for i, blk in enumerate(self.enc):
            h = blk(h)
            if self.film is not None:
                h = self.film[i](h, spacing)
            skips.append(h)
        out = {}
        if "cls" in self.heads:
            g = h.mean(dim=(2, 3, 4))
            if self.spacing_input:
                g = torch.cat([g, spacing.to(g.dtype)], dim=1)
            out["cls"] = self.cls(g)
        if len(self.out):
            for up, dec, skip in zip(self.up, self.dec, reversed(skips[:-1])):
                h = dec(torch.cat([up(h), skip], dim=1))
            for name, conv in self.out.items():
                out[name] = conv(h)
        return out


def build(cfg, n_classes):
    m = dict(cfg["model"])
    name = m.pop("name")
    if name not in MODELS:
        raise ValueError(f"model.name {name!r}: one of {sorted(MODELS)}")
    cls = MODELS[name]
    if "patch" in inspect.signature(cls).parameters:  # the pooling plan follows the training patch
        m["patch"] = tuple(cfg["data"]["patch"])
    return cls(n_classes=n_classes, **m)


def checkpoints(rdir):
    d = Path(rdir) / "checkpoints"
    return sorted(d.glob("ckpt-*.pt")) if d.is_dir() else []


def read_config(rdir) -> dict:
    """``config.yaml`` of a run directory: the resolved settings of its training."""
    import yaml

    return yaml.safe_load((Path(rdir) / "config.yaml").read_text())


def load_run(rdir, n_classes, device="cpu", checkpoint=None):
    """(net, cfg, checkpoint path, its content) of a run directory: ``checkpoint``, or the newest readable one (a truncated file
    falls
    back to the one before)."""
    cfg = read_config(rdir)
    for ck in [Path(checkpoint)] if checkpoint else reversed(checkpoints(rdir)):
        try:
            st = torch.load(ck, map_location=device, weights_only=True)
        except Exception:  # truncated or corrupt file
            if checkpoint:
                raise
            continue
        net = build(cfg, n_classes)
        net.load_state_dict(st["model"])
        return net.to(device).eval(), cfg, ck, st
    raise FileNotFoundError(f"{rdir}: no readable checkpoint")
