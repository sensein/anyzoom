"""Start an encoder from published weights (`model.init`), listed with license and checksum in `configs/weights.yaml`.

The loader fails on every name in the file that it does not know and on every part of the encoder that stays without weights,
apart from the parts that this package adds: the conditioning, which starts at zero and leaves the network unchanged, and the
mark of a context crop.
"""

from __future__ import annotations

import re
from pathlib import Path

import torch
import yaml
from torch import nn

from .model.primus import PrimusEncoder, offset
from .model.reference import PlaneEncoder
from .model.vit import BASE, SharedPatch
from .pool.pins import file_sha256

_REPO = Path(__file__).resolve().parents[2] / "configs" / "weights.yaml"
_WHEEL = Path(__file__).resolve().parent / "weights.yaml"  # placed there when a wheel is built
LICENSES = ("CC0-1.0", "CC-BY-4.0", "Apache-2.0", "MIT", "BSD-3-Clause")
OWN = re.compile(r"^(cond\.|ada\.|context_mark$|marker\.|embed\.size$)")  # parts of the encoder that no published file has
UNUSED = re.compile(r"^(up_projection|decoder|mask_token)(\.|$)")  # parts of the file that belong to its pretraining task


def entry(name: str, path: Path | None = None) -> dict:
    """The entry of `configs/weights.yaml`; ValueError if its license is not in LICENSES."""
    known = yaml.safe_load((path or (_REPO if _REPO.is_file() else _WHEEL)).read_text())
    if name not in known:
        raise ValueError(f"model.init {name!r} is not one of {sorted(known)} (configs/weights.yaml)")
    e = known[name]
    if e.get("license") not in LICENSES:
        raise ValueError(f"model.init {name!r}: the license {e.get('license')!r} is not one of {LICENSES}. Weights trained from "
                         "it would inherit its terms")
    return e


def _blocks(source: dict[str, torch.Tensor], i: int, blk: nn.Module) -> dict[nn.Parameter | torch.Tensor, torch.Tensor]:
    """What goes where in a block. `source` is emptied as it is read."""
    def take(name: str) -> torch.Tensor:
        return source.pop(f"eva.blocks.{i}.{name}")
    s1, c1, g1, s2, c2, g2 = offset(blk)
    q = blk.attn.qkv
    out = [(s1, take("norm1.bias")), (c1, take("norm1.weight") - 1), (g1, take("gamma_1") - 1),
           (s2, take("norm2.bias")), (c2, take("norm2.weight") - 1), (g2, take("gamma_2") - 1),
           (q.weight, torch.cat([take(f"attn.{k}_proj.weight") for k in "qkv"]))]
    bias = take("attn.q_proj.bias")
    out.append((q.bias, torch.cat([bias, torch.zeros_like(bias), take("attn.v_proj.bias")])))  # the keys have none
    for ours, theirs in ((blk.attn.proj[0], "attn.norm"), (blk.attn.proj[1], "attn.proj"), (blk.mlp.gate, "mlp.fc1_g"),
                         (blk.mlp.value, "mlp.fc1_x"), (blk.mlp.norm, "mlp.norm"), (blk.mlp.out, "mlp.fc2")):
        out += [(ours.weight, take(theirs + ".weight")), (ours.bias, take(theirs + ".bias"))]
    return out


def _patches(encoder: PrimusEncoder, weight: torch.Tensor, bias: torch.Tensor, mean: float, std: float) -> list:
    """The kernel of 8 x 8 x 8 voxels for every patch shape. A patch of fewer voxels is read as if each voxel were repeated until
    there are eight, so its weights are sums of those of the kernel (as in `SharedPatch`). `mean` and `std` of the images here
    are folded in, because the kernel was trained on z-scored images."""
    w = weight.reshape(len(weight), BASE**3) / std
    b = bias - mean * w.sum(1)
    if isinstance(encoder.embed, SharedPatch):
        return [(encoder.embed.linear.weight, w), (encoder.embed.linear.bias, b)]
    out = []
    for key, layer in encoder.embed.items():
        p = [int(v) for v in key.split("x")]
        if any(v < 1 or BASE % v for v in p):
            raise ValueError(f"patch {key}: every side must be 1, 2, 4 or 8 voxels to start from a kernel of 8")
        parts = w.reshape(-1, p[0], BASE // p[0], p[1], BASE // p[1], p[2], BASE // p[2])
        out += [(layer.weight, parts.sum((2, 4, 6)).flatten(1)), (layer.bias, b)]
    return out


@torch.no_grad()
def load_primus(encoder: PrimusEncoder, weights: dict[str, torch.Tensor], mean: float = 0.0, std: float = 1.0) -> dict:
    """Copy the weights of a Primus checkpoint (dynamic_network_architectures) into the encoder. Returns a summary."""
    source = {re.sub(r"^(module\.|_orig_mod\.)+", "", k): v.float() for k, v in weights.items()}
    left_out = sorted(k for k in source if UNUSED.match(k))
    for k in left_out:
        source.pop(k)
    try:
        pos = source.pop("eva.pos_embed")
        n = round(pos.shape[1] ** (1 / 3))
        if n**3 != pos.shape[1]:
            raise ValueError(f"the checkpoint has {pos.shape[1]} positions, which is not a cube")
        pairs = _patches(encoder, source.pop("down_projection.proj.weight"), source.pop("down_projection.proj.bias"), mean, std)
        for i, blk in enumerate(encoder.blocks):
            pairs += _blocks(source, i, blk)
        pairs += [(encoder.norm.weight, source.pop("eva.norm.weight")), (encoder.norm.bias, source.pop("eva.norm.bias")),
                  (encoder.absolute, pos.transpose(1, 2).reshape(1, -1, n, n, n))]
    except KeyError as exc:
        raise ValueError(f"the checkpoint has no {exc.args[0]}: it is not a Primus of {len(encoder.blocks)} blocks") from exc
    if source:
        raise ValueError(f"the checkpoint has {len(source)} parts that the encoder does not know: {sorted(source)[:5]}")
    for target, value in pairs:
        if target.shape != value.shape:
            raise ValueError(f"a part of shape {tuple(value.shape)} in the checkpoint meets one of {tuple(target.shape)}")
        target.copy_(value.to(target.device))
    names = {id(p): n for n, p in encoder.named_parameters()}
    set_ = {names[id(t)] for t, _ in pairs if id(t) in names} | {f"blocks.{i}.ada_bias" for i in range(len(encoder.blocks))}
    without = [n for n in names.values() if n not in set_ and not OWN.match(n)]
    if without:
        raise ValueError(f"parts of the encoder got no weights: {without}")
    return {"loaded": len(weights) - len(left_out), "left_out": left_out,
            "new": [n for n in names.values() if n not in set_],
            "parameters_loaded": sum(v.numel() for _, v in pairs)}


def initialize(encoder: nn.Module, name: str, file: str | Path, log=print) -> dict:
    """Start `encoder` from an entry of `configs/weights.yaml`. Returns what `run.json` records."""
    e, file = entry(name), Path(file)
    if not isinstance(encoder, {"primus_m": PrimusEncoder, "dinov2_l": PlaneEncoder}[e["model"]]):
        raise ValueError(f"model.init {name!r} needs model.name={e['model']}")
    if not file.is_file():
        raise FileNotFoundError(f"model.init_file {file}: first download {e['file']} of {e['repository']}, commit {e['commit']}")
    sha = file_sha256(file)
    if sha != e["sha256"]:
        raise ValueError(f"{file} has the SHA-256 {sha}, not {e['sha256']} as in configs/weights.yaml")
    if file.suffix == ".safetensors":
        from safetensors.torch import load_file
        saved = load_file(file)
    else:
        saved = torch.load(file, map_location="cpu", weights_only=True)
    if isinstance(encoder, PlaneEncoder):
        summary = encoder.load(saved)
    else:
        summary = load_primus(encoder, saved.get("network_weights", saved), e["mean"], e["std"])
    log(f"started from {e['repository']} at {e['commit'][:7]} ({e['license']}): {summary['loaded']} tensors, "
        f"{summary['parameters_loaded'] / 1e6:.1f} M parameters; not in the encoder: {len(summary['left_out'])}; "
        f"new here: {len(summary['new'])} tensors")
    return {**{k: e[k] for k in ("repository", "url", "commit", "file", "license", "attribution")}, "name": name, "sha256": sha,
            **summary}
