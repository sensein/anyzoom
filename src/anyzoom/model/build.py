"""The pretraining models by name (`model.name`).

Each is a module that takes a list of groups (`MAE.forward`) and returns the loss and numbers for the log. Its `encoder`
is what a finished run keeps. An encoder has `features(g)`: feature maps (b, channels, D, H, W), finest first, each with its
voxel size in micrometres (b, 3), for a group with `image`, `spacing_um`, `level`, `modality` and `patch`.
"""

from __future__ import annotations

from torch import nn

from . import hier, resenc
from .mae import MAE
from .masked import DenseMIM
from .resenc import ResDecoder, ResEncoder
from .vit import build_encoder as build_vit


def build_encoder(cfg, patches: list) -> nn.Module:
    """The encoder of a `ModelConfig`; `patches` are the patch shapes of the data."""
    if cfg.name == "vit":
        return build_vit(cfg, patches)
    common = len(cfg.modalities), cfg.conditioning, cfg.modality_dropout
    if cfg.name == "hier":
        return hier.HierEncoder(cfg.channels or hier.CHANNELS, cfg.blocks or hier.BLOCKS, *common, cfg.rope_min_um,
                                cfg.rope_max_um, cfg.rank_input)
    return ResEncoder(cfg.channels or resenc.CHANNELS, cfg.blocks or resenc.BLOCKS, *common)


def build_model(cfg, patches: list) -> nn.Module:
    """The encoder with its decoder and pretraining task."""
    encoder = build_encoder(cfg, patches)
    if cfg.name == "vit":
        return MAE(encoder, patches, cfg.decoder_dim, cfg.decoder_depth, cfg.mask_ratio, cfg.norm_pix_loss,
                   cfg.context_concentration)
    decoder = (hier.HierDecoder if cfg.name == "hier" else ResDecoder)(encoder.channels)
    return DenseMIM(encoder, decoder, cfg.mask_ratio, cfg.norm_pix_loss)
