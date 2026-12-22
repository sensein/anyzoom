"""The pretraining models by name (`model.name`).

Each is a module that takes a list of groups (`MAE.forward`) and returns the loss and numbers for the log. Its `encoder`
is what a finished run keeps. An encoder has `features(g)`: feature maps (b, channels, D, H, W), finest first, each with its
voxel size in micrometres (b, 3), for a group with `image`, `spacing_um`, `level`, `modality` and `patch`.
"""

from __future__ import annotations

from torch import nn

from .mae import MAE
from .masked import DenseMIM
from .resenc import BLOCKS, CHANNELS, ResDecoder, ResEncoder
from .vit import build_encoder as build_vit


def build_encoder(cfg, patches: list) -> nn.Module:
    """The encoder of a `ModelConfig`; `patches` are the patch shapes of the data."""
    if cfg.name == "vit":
        return build_vit(cfg, patches)
    return ResEncoder(cfg.channels or CHANNELS, cfg.blocks or BLOCKS, len(cfg.modalities), cfg.conditioning,
                      cfg.modality_dropout)


def build_model(cfg, patches: list) -> nn.Module:
    """The encoder with its decoder and pretraining task."""
    encoder = build_encoder(cfg, patches)
    if cfg.name == "vit":
        return MAE(encoder, patches, cfg.decoder_dim, cfg.decoder_depth, cfg.mask_ratio, cfg.norm_pix_loss,
                   cfg.context_concentration)
    return DenseMIM(encoder, ResDecoder(encoder.channels), cfg.mask_ratio, cfg.norm_pix_loss)
