"""The pretraining models by name (`model.name`).

Each is a module that takes a list of groups (`MAE.forward`) and returns the loss and numbers for the log. Its `encoder`
is what a finished run keeps. An encoder has `features(g)`: feature maps (b, channels, D, H, W), finest first, each with its
voxel size in micrometres (b, 3), for a group with `image`, `spacing_um`, `level`, `modality` and `patch`.
"""

from __future__ import annotations

import torch
from torch import nn

from ..config import Config, config_from_dict, expand_env
from . import hier, primus, reference, resenc
from .distill import Distill
from .mae import MAE
from .masked import DenseMIM
from .primus import PrimusEncoder
from .resenc import ResDecoder, ResEncoder
from .student import Student
from .vit import build_encoder as build_vit


def build_encoder(cfg, patches: list) -> nn.Module:
    """The encoder of a `ModelConfig`; `patches` are the patch shapes of the data."""
    if cfg.name == "vit":
        return build_vit(cfg, patches)
    if cfg.name == "primus_m":
        return PrimusEncoder(cfg.dim or primus.DIM, cfg.depth or primus.DEPTH, cfg.heads or primus.HEADS, patches,
                             n_modalities=len(cfg.modalities), modality_dropout=cfg.modality_dropout,
                             patch_embed=cfg.patch_embed, attention=cfg.attention, pack_tokens=cfg.pack_tokens,
                             n_markers=len(cfg.markers), cond_norm=cfg.cond_norm, mod_limit=cfg.mod_limit,
                             qk_norm=cfg.qk_norm)
    if cfg.name == "dinov2_l":
        return reference.PlaneEncoder(cfg.dim or 1024, cfg.depth or 24, cfg.heads or 16)
    if cfg.name == "swin_unetr":
        return reference.SwinUNETR(cfg.dim or 48)
    common = len(cfg.modalities), cfg.conditioning, cfg.modality_dropout
    if cfg.name == "hier":
        return hier.HierEncoder(cfg.channels or hier.CHANNELS, cfg.blocks or hier.BLOCKS, *common, cfg.rope_min_um,
                                cfg.rope_max_um, cfg.rank_input)
    return ResEncoder(cfg.channels or resenc.CHANNELS, cfg.blocks or resenc.BLOCKS, *common)


def build_model(cfg, patches: list, distill=None, student=None) -> nn.Module:
    """The encoder with its decoder and pretraining task. `distill` and `student` are the sections of these names of the
    config."""
    if cfg.name in reference.NAMES:
        raise ValueError(f"{cfg.name} is a reference for `anyzoom finetune` and has no pretraining here")
    encoder = build_encoder(cfg, patches)
    if student and student.teacher:
        if distill and distill.on:
            raise ValueError("a run has a teacher (student.teacher) or self-distillation, not both")
        teacher, theirs = load_encoder(expand_env(student.teacher))
        if theirs.model.modalities != cfg.modalities or list(theirs.model.markers) != list(cfg.markers):
            raise ValueError("teacher and student need the same model.modalities and model.markers, in the same order")
        return Student(encoder, student, teacher)
    if cfg.name in ("vit", "primus_m"):
        mae = MAE(encoder, patches, cfg.decoder_dim, cfg.decoder_depth, cfg.mask_ratio, cfg.norm_pix_loss,
                  cfg.context_concentration)
        return Distill(mae, distill) if distill and distill.on else mae
    if distill and distill.on:
        raise ValueError(f"self-distillation needs a vit or primus_m, not {cfg.name}")
    decoder = (hier.HierDecoder if cfg.name == "hier" else ResDecoder)(encoder.channels)
    return DenseMIM(encoder, decoder, cfg.mask_ratio, cfg.norm_pix_loss)


def load_encoder(path, trainable: bool = False) -> tuple[nn.Module, Config]:
    """The encoder that a finished run wrote to `encoder.pt`, in evaluation mode unless `trainable`, and the run's config."""
    saved = torch.load(path, map_location="cpu", weights_only=True)
    cfg = config_from_dict(saved["config"])
    encoder = build_encoder(cfg.model, [g.patch for g in cfg.data.geometries])
    encoder.load_state_dict(saved["encoder"])
    return encoder.train(trainable).requires_grad_(trainable), cfg
