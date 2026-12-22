"""Encoders as ONNX graphs for a browser (`anyzoom export`).

What depends on the voxel size and not on the image is computed apart from the network: the rotary cosines and sines and
the modulation of the ViT, and the like for the other models. The network graph takes these tables as inputs, so it can run
in half precision (positions reach 10^5 um, above its range of 65,504) and needs standard operators only. A second, small
graph in full precision computes the tables.

* ViT: `<name>-<patch>-<precision>.onnx`, one graph per patch shape, for any number of tokens. Input `patches`
  (1, tokens, voxels per patch): the crop cut into patches, z first. `<name>-tables.onnx` takes `position_um`
  (1, tokens, 3), the center of each token from the corner of the crop, and `spacing_um`, `level` and `modality`.
* Other encoders: `<name>-<geometry>-<precision>.onnx` with the crop of that geometry, input `image` (1, 1, D, H, W), and
  one `-tables` graph per geometry.

`manifest.json` lists the graphs with inputs, outputs, SHA-256, and a test case each: inputs and PyTorch outputs as raw
little-endian files, for a parity check in the browser.
"""

from __future__ import annotations

import collections
import copy
import hashlib
import json
import logging
import warnings
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .config import Config
from .model.hier import HierEncoder, rank
from .model.primus import PrimusEncoder
from .model.vit import ViTEncoder, patch_key

OPSET = 18


class _Tables(nn.Module):
    """The tables of an encoder from voxel size (1, 3), level (1,) and modality (1,), and for the ViT the positions."""

    def __init__(self, encoder: nn.Module, crop=None, strides=None):
        super().__init__()
        self.encoder, self.crop, self.strides = encoder, crop, strides

    def forward(self, spacing_um, level, modality, position_um=None):
        e = self.encoder
        if isinstance(e, ViTEncoder):
            mod = e.conditions([{"spacing_um": spacing_um, "level": level, "modality": modality}])
            return *e.rope.angles(e.places(position_um, spacing_um)), *(m[:, None] for m in mod or [])
        if isinstance(e, HierEncoder):
            return tuple(e.tables(self.crop, self.strides, spacing_um, level, modality))
        return tuple(e.tables(spacing_um, level, modality))


class _Network(nn.Module):
    """An encoder as a function of the image or its patches, and the tables. Returns its feature maps, or the tokens."""

    def __init__(self, encoder: nn.Module, patch, strides=None):
        super().__init__()
        self.encoder, self.patch, self.strides = encoder, patch, strides

    def forward(self, x, *tables):
        e = self.encoder
        if not isinstance(e, ViTEncoder):
            return tuple(e.compute(x, self.strides, list(tables)))
        x, ang = e.embed(x, self.patch), tables[:2]
        for blk in e.blocks:
            x = blk(x, ang, tables[2] if len(tables) > 2 else None)
        return (e.norm(x),)


def table_names(encoder: nn.Module) -> list[str]:
    if isinstance(encoder, ViTEncoder):
        return ["cos", "sin"] + (["modulation"] if encoder.conditioning else [])
    if isinstance(encoder, HierEncoder):
        return [f"{n}_{i}" for i in range(len(encoder.channels)) for n in ("token", "cos", "sin", "key_cos", "key_sin")]
    return [f"film_{i}" for i in range(len(encoder.channels))] if encoder.cond is not None else []


def _write(module: nn.Module, args: tuple, path: Path, inputs: list[str], outputs: list[str], dynamic) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        logging.getLogger("torch.onnx").setLevel(logging.ERROR)
        torch.onnx.export(module.eval(), args, str(path), input_names=inputs, output_names=outputs, dynamo=True,
                          opset_version=OPSET, dynamic_shapes=dynamic, external_data=False, verbose=False)


def _half(source: Path, target: Path) -> None:
    """The graph with 16-bit weights and arithmetic, and 32-bit inputs and outputs."""
    import onnx
    from onnxruntime.transformers.float16 import convert_float_to_float16
    onnx.save(convert_float_to_float16(onnx.load(str(source)), keep_io_types=True), str(target))


def run_graph(path, feeds: dict[str, np.ndarray]) -> list[np.ndarray]:
    """The outputs of a graph with ONNX Runtime on the CPU."""
    import onnxruntime
    options = onnxruntime.SessionOptions()
    options.log_severity_level = 3
    return onnxruntime.InferenceSession(str(path), options, providers=["CPUExecutionProvider"]).run(None, feeds)


def export(encoder: nn.Module, cfg: Config, out: Path, precisions=("fp32", "fp16"), tokens: int = 1024,
           limit: float = 1e-3, log=print) -> dict:
    """Write all graphs of an encoder and check them against PyTorch on a random crop. Returns the manifest.

    Raises ValueError if a graph in fp32 differs by `limit` or more anywhere. The difference of fp16 is only reported.
    """
    import onnx
    if isinstance(encoder, PrimusEncoder):
        raise ValueError("primus_m is a comparison model of 150 M parameters and is not exported for a browser")
    out.mkdir(parents=True, exist_ok=True)
    encoder = encoder.eval().cpu()
    vit, name = isinstance(encoder, ViTEncoder), cfg.model.name if cfg.model.name != "vit" else cfg.model.size
    names = table_names(encoder)
    manifest: dict = {"model": name, "opset": OPSET, "torch": torch.__version__, "modalities": cfg.model.modalities,
                      "rank_input": cfg.model.rank_input,
                      **{k: getattr(cfg.model, k) for k in ("cond_norm", "mod_limit", "qk_norm")},
                      "encoder_params": sum(p.numel() for p in encoder.parameters()),
                      "graphs": []}
    rng = torch.Generator().manual_seed(0)
    cases = {patch_key(g.patch) if vit else g.name: g for g in cfg.data.geometries}
    where = {"spacing_um": torch.tensor([[5.0, 2.5, 2.5]]), "level": torch.tensor([1.0]), "modality": torch.tensor([1])}

    def entry(path: Path, kind: str, case: str, precision: str, feeds: dict, results: dict, **more) -> dict:
        graph = onnx.load(str(path)).graph
        found = run_graph(path, {k: v.numpy() for k, v in feeds.items()})
        worst = max(float(np.abs(a - b.numpy()).max()) for a, b in zip(found, results.values()))
        if precision == "fp32" and not worst < limit:
            raise ValueError(f"{path.name} differs from PyTorch by {worst:.2g}, more than {limit:g}")
        log(f"{path.name}: {path.stat().st_size / 1e6:.1f} MB, largest difference from PyTorch {worst:.2g}")
        test = {}
        for k, v in {**feeds, **results}.items():
            f = out / "test" / f"{kind}-{case}-{k}.bin"
            f.parent.mkdir(exist_ok=True)
            v.contiguous().numpy().tofile(f)
            test[k] = {"file": f"test/{f.name}", "shape": list(v.shape), "type": str(v.dtype).split(".")[1]}
        return {"file": path.name, "kind": kind, "case": case, "precision": precision, "bytes": path.stat().st_size,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "inputs": list(feeds), "outputs": list(results),
                "operators": dict(sorted(collections.Counter(n.op_type for n in graph.node).items())),
                "difference": worst, "test": test, **more}

    with torch.no_grad():
        for case, g in cases.items():
            info: dict = {"patch": list(g.patch)}
            if vit:
                grid = _grid(g, tokens)
                n, info["grid"] = int(np.prod(grid)), list(grid)
                x = {"patches": torch.rand(1, n, int(np.prod(g.patch)), generator=rng)}
                index = torch.from_numpy(np.stack(np.unravel_index(np.arange(n), grid), -1)).float()
                feeds = {**where, "position_um": ((index + 0.5) * torch.tensor(g.patch) * where["spacing_um"])[None]}
                tables, net = _Tables(encoder), _Network(encoder, list(g.patch))
                some = {1: torch.export.Dim("tokens", min=2, max=65536)}
                dyn_tables, dyn_net = (None, None, None, some), (some, (some, some, *([None] * (len(names) - 2))))
                outputs, shared = ["tokens"], case != next(iter(cases))
            else:
                x = {"image": torch.rand(1, 1, *g.crop, generator=rng)}
                if cfg.model.rank_input:
                    x = {"image": rank(x["image"])}
                strides = encoder.strides({"image": x["image"], "patch": g.patch})
                feeds, info = where, {**info, "crop": list(g.crop), "strides": [list(s) for s in strides]}
                tables, net = _Tables(encoder, g.crop, strides), _Network(encoder, list(g.patch), strides)
                dyn_tables = dyn_net = None
                outputs, shared = [f"stage_{i}" for i in range(len(encoder.channels))], not names
            made = tables(*feeds.values())
            if not shared:  # the ViT has the same tables for every patch
                path = out / (f"{name}-tables.onnx" if vit else f"{name}-{case}-tables.onnx")
                _write(tables, tuple(feeds.values()), path, list(feeds), names, dyn_tables)
                manifest["graphs"].append(entry(path, "tables", "all" if vit else case, "fp32", feeds, dict(zip(names, made)),
                                                **({} if vit else info)))
            args = (*x.values(), *made)
            feeds, results = {**x, **dict(zip(names, made))}, dict(zip(outputs, net(*args)))
            full = out / f"{name}-{case}-fp32.onnx"
            _write(net, args, full, list(feeds), outputs, dyn_net)
            for precision in precisions:
                path = out / f"{name}-{case}-{precision}.onnx"
                if precision == "fp16":
                    _half(full, path)
                manifest["graphs"].append(entry(path, "network", case, precision, feeds, results, **info))
            if "fp32" not in precisions:
                full.unlink()
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    return manifest


def check(encoder: nn.Module, manifest: dict, out: Path, groups: list[dict]) -> list[dict]:
    """Largest difference between the graphs and PyTorch for real crops, given as groups of one sample (`MAE.forward`)."""
    from .model.vit import patchify, token_centres_um
    encoder = encoder.eval().cpu()
    vit, rows = isinstance(encoder, ViTEncoder), []
    for g in groups:
        case = patch_key(g["patch"]) if vit else g["geometry"]
        tables = next(x for x in manifest["graphs"] if x["kind"] == "tables" and x["case"] in ("all", case))
        feeds = {k: g[k] for k in ("spacing_um", "level", "modality")}
        x, grid = patchify(g["image"], g["patch"])
        if vit:
            feeds["position_um"] = token_centres_um(grid, g["patch"], g["spacing_um"])
        else:
            x = rank(g["image"]) if manifest["rank_input"] else g["image"]
        made = run_graph(out / tables["file"], {k: feeds[k].numpy() for k in tables["inputs"]})
        with torch.no_grad():
            maps = [m for m, _ in encoder.features(g)]
        want = [maps[0].flatten(2).transpose(1, 2)] if vit else maps
        for graph in manifest["graphs"]:
            if graph["kind"] == "network" and graph["case"] == case:
                found = run_graph(out / graph["file"], dict(zip(graph["inputs"], [x.numpy(), *made])))
                worst = max(float(np.abs(a - b.numpy()).max()) for a, b in zip(found, want))
                rows.append({"file": graph["file"], "dataset": g.get("dataset", ""), "difference": worst})
    return rows


def _grid(g, tokens: int) -> tuple[int, int, int]:
    """The token grid of the crop, enlarged or reduced in plane to about `tokens` tokens."""
    grid = [c // p for c, p in zip(g.crop, g.patch)]
    if grid[0] == grid[1] == grid[2]:
        side = max(1, round(tokens ** (1 / 3)))
        return side, side, side
    side = max(1, round((tokens / grid[0]) ** 0.5))
    return grid[0], side, side


def pool_crops(cfg: Config, n: int) -> list[dict]:
    """n crops of each geometry from the block pool, as groups of one sample."""
    from .data.dataset import _Crops
    from .heldout import HeldOut
    from .pool.shards import list_shards, read_shard
    from .storage import Layout
    from .train.loop import inputs
    data = copy.deepcopy(cfg.data)
    data.batching, data.context_prob = "fixed", 0.0
    crops = _Crops(data, cfg.model.modalities, 0, cfg.sources.allowed_licenses, HeldOut.load())
    rng, left, out = np.random.default_rng(0), {g.name: n for g in data.geometries}, []
    for shard in list_shards(Layout.from_config(cfg).pool):
        for block, meta in read_shard(shard):
            g = next((g for g in data.geometries if g.name == meta.get("geometry")), None)
            if g and left[g.name] and crops.usable(block.shape, meta):
                left[g.name] -= 1
                group = inputs(crops.collate([crops.sample(block, meta, g, rng)], g), "cpu")[0]
                out.append({**group, "geometry": g.name, "dataset": meta.get("dataset", "")})
        if not any(left.values()):
            break
    return out
