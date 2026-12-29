"""The model interface the harness evaluates, and adapters.

A model is a Python callable ``fn(volume, voxel_um)``: ``volume`` is a (z, y, x) float32 array of log(I+1) values as
stored in the snapshot bank (0 = no data), ``voxel_um`` the (dz, dy, dx) voxel size in micrometers. It returns one of

- ``(C, z, y, x)`` float class probabilities (a dense / segmentation model),
- ``(z, y, x)`` integer class indices (dense labels),
- ``(C,)`` float class probabilities, or an integer, for the whole view (a view classifier such as ``tiny3d``,
  ``anyzoom.checks.unet``).

:class:`EvalModel` wraps the callable with its class names and which classes count as background (everything else is
foreground) or as countable objects. Adapters:

- :func:`torch_model` for an ``nn.Module`` (called as ``module(x, spacing)`` when its forward takes
  a spacing, with x normalized as in training and spacing = log2 voxel size), and :func:`load_train_run` for a run
  directory of the training code that was here until December 2026 (config.yaml + newest checkpoint; #646);
- :func:`onnx_model` for an ONNX file (needs onnxruntime; raises ImportError with a clear message otherwise);
- built-in baselines: :func:`otsu_tissue`, :func:`log_blobs` (physical cell scale), :func:`voxel_blobs` (fixed voxel
  scale: deliberately not scale-aware, a negative control), :func:`constant`.

``resolve(spec)`` turns a CLI string (``builtin:otsu-tissue``, ``torch-run:DIR``, ``onnx:PATH``,
``python:package.module:factory``) into an EvalModel.
"""

from __future__ import annotations

import importlib
import inspect
import json
import math
import os
from dataclasses import dataclass

import numpy as np

BACKGROUND_NAMES = ("background", "bg", "empty", "none")


@dataclass
class Output:
    """A prediction normalized by :meth:`EvalModel.predict`."""

    kind: str  # "dense" or "view"
    labels: np.ndarray  # dense: (z, y, x) int; view: 0-d int
    proba: np.ndarray | None = None  # dense: (C, z, y, x); view: (C,)


class EvalModel:
    """A model under evaluation. ``fn(volume, voxel_um)`` -> see module docstring.

    classes:        class names, in the order of the probability axis / label values
    background:     names of the classes that are not foreground (default: any of background / bg / empty / none)
    object_classes: names of countable classes (cells, vessel segments): connected components are counted as objects
    gate_quantity:  what the registry's levels / intensity gates compare: "density" (objects per area or volume of the
                    first object class; the default for models with object classes, e.g. cells) or "fg_fraction"
                    (the default otherwise; use it for vessels, whose connected segments merge at coarse levels)
    info:           free-form provenance (source file, sha256, config hash) copied into the report
    """

    def __init__(self, fn, classes, name="model", background=None, object_classes=(), info=None, gate_quantity=None):
        self.fn, self.classes, self.name = fn, [str(c) for c in classes], str(name)
        if len(self.classes) < 1:
            raise ValueError("a model needs at least one class name")
        bg = BACKGROUND_NAMES if background is None else tuple(background)
        self.background = [c for c in self.classes if c in bg]
        self.foreground = [c for c in self.classes if c not in self.background]
        self.object_classes = [c for c in object_classes if c in self.classes]
        self.gate_quantity = gate_quantity or ("density" if self.object_classes else "fg_fraction")
        if self.gate_quantity not in ("density", "fg_fraction") or (self.gate_quantity == "density" and not self.object_classes):
            raise ValueError(f"gate_quantity {self.gate_quantity!r}: density needs object classes; else fg_fraction")
        self.info = dict(info or {})

    @property
    def fg_index(self) -> list[int]:
        return [self.classes.index(c) for c in self.foreground]

    def describe(self) -> dict:
        return dict(
            name=self.name,
            classes=self.classes,
            background=self.background,
            foreground=self.foreground,
            object_classes=self.object_classes,
            gate_quantity=self.gate_quantity,
            info=self.info,
        )

    def predict(self, volume, voxel_um) -> Output:
        v = np.ascontiguousarray(volume, np.float32)
        out = self.fn(v, tuple(float(s) for s in voxel_um))
        return self._normalize(np.asarray(out), v.shape)

    def _normalize(self, a, shape) -> Output:
        k = len(self.classes)
        if a.ndim == 0 or (a.ndim == 1 and a.size == 1 and np.issubdtype(a.dtype, np.integer)):
            lab = int(a.reshape(()))
            self._check_label(lab)
            return Output("view", np.asarray(lab))
        if a.ndim == 1:
            if a.size != k:
                raise ValueError(f"{self.name}: view output has {a.size} values for {k} classes")
            p = a.astype(np.float32)
            return Output("view", np.asarray(int(np.argmax(p))), p)
        if a.ndim == 3 and tuple(a.shape) == tuple(shape):
            if np.issubdtype(a.dtype, np.floating):
                raise ValueError(f"{self.name}: a (z, y, x) output must be integer labels, got {a.dtype}")
            lab = a.astype(np.int32)
            if lab.size and (lab.min() < 0 or lab.max() >= k):
                raise ValueError(f"{self.name}: labels outside 0..{k - 1}")
            return Output("dense", lab)
        if a.ndim == 4 and a.shape[0] == k and tuple(a.shape[1:]) == tuple(shape):
            p = a.astype(np.float32)
            return Output("dense", np.argmax(p, 0).astype(np.int32), p)
        raise ValueError(
            f"{self.name}: output shape {a.shape} does not fit volume {tuple(shape)} and {k} classes "
            "(expected (C, z, y, x), (z, y, x) int, (C,) or a scalar)"
        )

    def _check_label(self, lab):
        if not 0 <= lab < len(self.classes):
            raise ValueError(f"{self.name}: label {lab} outside 0..{len(self.classes) - 1}")


def from_callable(fn, classes, **kw) -> EvalModel:
    return EvalModel(fn, classes, **kw)


# ------------------------------------------------------------------------------------------------------- torch


def normalize_input(v, min_range=0.5):
    """What the networks were trained with: log intensity mapped so the view's p01 -> 0 and p99 -> 1 (percentiles of the
    data voxels, as in the bank manifest), with a floor on the range (``anyzoom.checks.normalize``)."""
    from .normalize import normalize

    m = v > 0
    if not m.any():
        return np.zeros_like(v, np.float32)
    p01, p99 = np.percentile(v[m], [1, 99])
    return normalize(v, p01, p99, min_range)


def _accepts_spacing(module) -> bool:
    try:
        return "spacing" in inspect.signature(module.forward).parameters
    except (TypeError, ValueError):
        return False


def _to_proba(logits, already_proba=False):
    """(1, C, ...) logits -> (C, ...) probabilities. One channel is read as a sigmoid foreground score."""
    a = np.asarray(logits, np.float32)[0]
    if already_proba:
        return a
    if a.shape[0] == 1:
        p = 1.0 / (1.0 + np.exp(-a[0]))
        return np.stack([1.0 - p, p])
    a = a - a.max(axis=0, keepdims=True)
    e = np.exp(a)
    return e / e.sum(axis=0, keepdims=True)


def _pad_to(x, multiple):
    if multiple <= 1:
        return x, None
    pads = [(0, (-s) % multiple) for s in x.shape]
    return np.pad(x, pads, mode="edge"), tuple(slice(0, s) for s in x.shape)


def torch_model(
    module, classes, name="torch", device="cpu", normalize=True, pad_multiple=1, spacing_input=None, **kw
) -> EvalModel:
    """Wrap an ``nn.Module`` taking (B, 1, z, y, x) [+ (B, 3) log2-um spacing] and returning (B, C) or (B, C, z, y, x)
    logits (one channel: sigmoid foreground). ``pad_multiple`` edge-pads the input (U-Nets need sizes divisible by
    2^depth) and crops the output back."""
    import torch

    module = module.to(device).eval()
    use_sp = _accepts_spacing(module) if spacing_input is None else bool(spacing_input)

    def fn(v, sp):
        x = normalize_input(v) if normalize else v
        x, crop = _pad_to(x, int(pad_multiple))
        xt = torch.as_tensor(x[None, None], device=device)
        with torch.no_grad():
            if use_sp:
                st = torch.as_tensor(np.log2(np.asarray(sp, np.float32))[None], device=device)
                y = module(xt, st)
            else:
                y = module(xt)
        p = _to_proba(y.float().cpu().numpy())
        if p.ndim == 4 and crop is not None:
            p = p[(slice(None),) + crop]
        return p

    info = dict(
        kind="torch",
        parameters=int(sum(t.numel() for t in module.parameters())),
        spacing_input=use_sp,
        normalize="p01/p99 of data voxels (anyzoom.checks.normalize)" if normalize else "none",
    )
    info.update(kw.pop("info", {}) or {})
    return EvalModel(fn, classes, name=name, info=info, **kw)


def load_train_run(path, device="cpu", classes=None, **kw) -> EvalModel:
    """A run directory of the former training code (config.yaml + checkpoints/ckpt-*.pt, newest readable one), or a
    checkpoint file inside one. Class names default to the bank's tissue strata for ``data.task: tissue``."""
    from pathlib import Path

    from . import snapshot as S
    from . import unet as U

    p = Path(path)
    rdir = p.parent.parent if p.is_file() else p
    cfg = U.read_config(rdir)
    task = cfg["data"].get("task", "tissue")
    classes = list(classes or (S.TISSUES if task == "tissue" else []))
    if not classes:
        raise ValueError(f"{rdir}: data.task={task!r}; pass the class names")
    net, cfg, ck, st = U.load_run(rdir, len(classes), device, p if p.is_file() else None)
    info = dict(run_dir=str(rdir), checkpoint=str(ck), step=st.get("step"), config_hash=st.get("config_hash"), model=cfg["model"])
    return torch_model(
        net, classes, name=kw.pop("name", f"{cfg['run'].get('name', 'run')}@{st.get('step')}"), device=device, info=info, **kw
    )


# ------------------------------------------------------------------------------------------------------- ONNX


def onnx_model(path, classes=None, name=None, normalize=True, outputs="logits", pad_multiple=1, **kw) -> EvalModel:
    """An ONNX model with input x (1, 1, z, y, x) float32 and, if it has a second input, spacing (1, 3) log2 um.
    Class names come from ``classes`` or a sidecar ``<path>.json`` with {"classes": [...]}. ``outputs``: logits
    (softmax / sigmoid applied here) or proba."""
    try:
        import onnxruntime as ort
    except ImportError as e:  # optional dependency
        raise ImportError("onnx models need onnxruntime (pip install onnxruntime)") from e
    import hashlib

    side = str(path) + ".json"
    if classes is None and os.path.exists(side):
        with open(side) as f:
            classes = json.load(f)["classes"]
    if not classes:
        raise ValueError(f'{path}: pass the class names (or write {side} with {{"classes": [...]}})')
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    ins = sess.get_inputs()

    def fn(v, sp):
        x = normalize_input(v) if normalize else v
        x, crop = _pad_to(x, int(pad_multiple))
        feed = {ins[0].name: x[None, None].astype(np.float32)}
        if len(ins) > 1:
            feed[ins[1].name] = np.log2(np.asarray(sp, np.float32))[None]
        p = _to_proba(sess.run(None, feed)[0], already_proba=(outputs == "proba"))
        if p.ndim == 4 and crop is not None:
            p = p[(slice(None),) + crop]
        return p

    with open(path, "rb") as f:
        sha = hashlib.sha256(f.read()).hexdigest()
    info = dict(kind="onnx", path=str(path), sha256=sha, onnxruntime=ort.__version__, inputs=[i.name for i in ins])
    return EvalModel(fn, classes, name=name or os.path.basename(str(path)), info=info, **kw)


# ------------------------------------------------------------------------------------------------------- built-ins


def otsu_tissue() -> EvalModel:
    """Tissue vs background by an Otsu threshold of the view's data voxels (log units): a simple, contrast-robust
    baseline (a gain is a shift of log intensity, which moves the threshold with it)."""
    from .snapshot import otsu

    def fn(v, sp):
        m = v > 0
        if m.sum() < 16 or np.ptp(v[m]) < 0.05:  # flat or no data: nothing to split
            return np.zeros(v.shape, np.int32)
        return ((v > otsu(v[m])) & m).astype(np.int32)

    return EvalModel(fn, ["background", "tissue"], name="otsu-tissue", info=dict(kind="builtin"))


def _blob_labels(v, sigma_vox, k, min_noise=1e-3):
    from scipy import ndimage as ndi

    from .zoomstats import _filled, log2d, noise_log_std, noise_sigma

    f, m = _filled(v)
    if m.sum() < 64:
        return np.zeros(v.shape, np.int32)
    sn = noise_sigma(v, m)
    sn = sn if np.isfinite(sn) and sn > min_noise else max(min_noise, 0.01 * float(np.ptp(v[m])))
    r = -log2d(f, sigma_vox) * sigma_vox**2  # bright blobs -> positive response
    thr = k * sn * noise_log_std(sigma_vox)
    lab = (r > thr) & m
    if v.shape[0] > 1:
        lab = ndi.binary_opening(lab, np.ones((1, 2, 2), bool))
    return lab.astype(np.int32)


def log_blobs(radius_um=5.0, k=5.0) -> EvalModel:
    """Bright blobs at a fixed *physical* radius (in-plane LoG at sigma = r / sqrt(2) um, response above k times the
    noise-only response). Below the scale where a cell is resolved (sigma < 0.7 voxels, as in anyzoom.checks.zoomstats) it finds
    nothing."""

    def fn(v, sp):
        s = radius_um / math.sqrt(2) / math.sqrt(sp[1] * sp[2])
        if s < 0.7:
            return np.zeros(v.shape, np.int32)
        return _blob_labels(v, s, k)

    return EvalModel(
        fn,
        ["background", "nucleus_soma"],
        name=f"log-blobs-{radius_um:g}um",
        object_classes=["nucleus_soma"],
        info=dict(kind="builtin", radius_um=radius_um, k=k),
    )


def voxel_blobs(sigma_vox=1.5, k=5.0) -> EvalModel:
    """Bright blobs at a fixed *voxel* scale whatever the voxel size: a negative control that scale consistency
    should flag (its objects per mm^2 change with the pyramid level)."""
    return EvalModel(
        lambda v, sp: _blob_labels(v, sigma_vox, k),
        ["background", "nucleus_soma"],
        name=f"voxel-blobs-{sigma_vox:g}vox",
        object_classes=["nucleus_soma"],
        info=dict(kind="builtin", sigma_vox=sigma_vox, k=k),
    )


def constant(classes=("background", "tissue"), label=1) -> EvalModel:
    """Predicts one class everywhere (tests, and a floor for every metric)."""
    return EvalModel(
        lambda v, sp: np.full(v.shape, label, np.int32), classes, name=f"constant-{classes[label]}", info=dict(kind="builtin")
    )


BUILTINS = {"otsu-tissue": otsu_tissue, "log-blobs": log_blobs, "voxel-blobs": voxel_blobs, "constant": constant}


def resolve(spec: str, classes=None, device="cpu", **kw) -> EvalModel:
    """CLI model spec -> EvalModel. ``builtin:NAME``, ``torch-run:RUN_DIR_OR_CKPT``, ``onnx:PATH``,
    ``python:package.module:factory`` (factory() returns an EvalModel)."""
    kind, _, arg = spec.partition(":")
    if kind == "builtin":
        if arg not in BUILTINS:
            raise ValueError(f"builtin model {arg!r}: one of {sorted(BUILTINS)}")
        return BUILTINS[arg]()
    if kind == "torch-run":
        return load_train_run(arg, device=device, classes=classes, **kw)
    if kind == "onnx":
        return onnx_model(arg, classes=classes, **kw)
    if kind == "python":
        mod, _, attr = arg.partition(":")
        m = getattr(importlib.import_module(mod), attr)()
        if not isinstance(m, EvalModel):
            raise TypeError(f"{spec}: factory must return an EvalModel")
        return m
    raise ValueError(f"model spec {spec!r}: use builtin:, torch-run:, onnx: or python:")
