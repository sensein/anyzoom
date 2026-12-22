"""Published models as reference points for the evaluation (`anyzoom finetune`). They are not candidates.

* `dinov2_l`: DINOv2 ViT-L (facebook/dinov2-large, Apache-2.0), frozen, trained on photographs. It reads every plane of a crop
  along its first axis by itself. A plane is enlarged so that a patch of the plan (8 x 8 voxels) covers the 14 x 14 pixels of
  a patch of the model, which gives it as many tokens per plane as the ViT of this package has.
* `swin_unetr`: SwinUNETR-v2 of MONAI (Apache-2.0) from random weights, trained on the labels only. The sides of its crop must
  be multiples of 32 voxels.

Neither takes the voxel size as an input; the decoder does. Both need the extra `references` (transformers, monai).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

NAMES = {"dinov2_l": "DINOv2 ViT-L of photographs, frozen, plane by plane along {axis}",
         "swin_unetr": "SwinUNETR-v2 from random weights at a fixed crop"}
AXIS = "the first axis of the crop (z of the volume in cubes and in scored views)"
MODES = {"dinov2_l": ("frozen",), "swin_unetr": ("full",)}  # of `anyzoom finetune`

Maps = list[tuple[torch.Tensor, torch.Tensor]]


def describe(name: str) -> str | None:
    """What a report says of a reference; None for the models of this package."""
    return NAMES[name].format(axis=AXIS) if name in NAMES else None


class PlaneEncoder(nn.Module):
    """DINOv2 on every plane of a crop."""

    PATCH = 14
    MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)  # preprocessor_config.json of the model

    def __init__(self, dim: int = 1024, depth: int = 24, heads: int = 16, image_size: int = 518, planes_at_once: int = 64):
        super().__init__()
        from transformers import Dinov2Config, Dinov2Model
        self.planes_at_once = planes_at_once
        self.net = Dinov2Model(Dinov2Config(hidden_size=dim, num_hidden_layers=depth, num_attention_heads=heads,
                                            image_size=image_size, patch_size=self.PATCH))
        self.register_buffer("mean", torch.tensor(self.MEAN)[:, None, None], persistent=False)
        self.register_buffer("std", torch.tensor(self.STD)[:, None, None], persistent=False)

    def load(self, weights: dict[str, torch.Tensor]) -> dict:
        """Take the weights of a published file. Returns a summary."""
        from transformers import Dinov2Model
        net, info = Dinov2Model.from_pretrained(None, config=self.net.config, state_dict=dict(weights), output_loading_info=True)
        wrong = {k: sorted(map(str, v)) for k, v in info.items() if v}
        if wrong:
            raise ValueError(f"the file does not fit DINOv2 of width {self.net.config.hidden_size}: {str(wrong)[:500]}")
        self.net = net
        return {"loaded": len(weights), "left_out": [], "new": [], "parameters_loaded": sum(p.numel() for p in net.parameters())}

    def features(self, g: dict, taps: list[int] | None = None) -> Maps:
        """Maps (b, dim, planes, y, x) after four blocks, evenly spaced, or after the blocks `taps`, counted from 1."""
        x = g["image"]
        b, _, d, h, w = x.shape
        ph, pw = g["patch"][1:]
        if h % ph or w % pw:
            raise ValueError(f"planes of {h} x {w} voxels are not whole patches of {ph} x {pw}")
        n = len(self.net.encoder.layer)
        taps = taps or sorted({max(1, round(n * i / 4)) for i in (1, 2, 3, 4)})
        grid = h // ph, w // pw
        parts: list[list[torch.Tensor]] = [[] for _ in taps]
        for planes in x.transpose(1, 2).flatten(0, 1).split(self.planes_at_once):
            planes = F.interpolate(planes, [s * self.PATCH for s in grid], mode="bilinear", align_corners=False)
            states = self.net((planes - self.mean) / self.std, output_hidden_states=True).hidden_states
            for part, i in zip(parts, taps):
                part.append(self.net.layernorm(states[i])[:, 1:])  # without the class token
        spacing = g["spacing_um"] * g["spacing_um"].new_tensor([1, ph, pw])
        return [(torch.cat(p).reshape(b, d, *grid, -1).permute(0, 4, 1, 2, 3), spacing) for p in parts]


class SwinUNETR(nn.Module):
    """All stages of the decoder of MONAI's SwinUNETR-v2, finest first, in place of its last layer."""

    def __init__(self, width: int = 48):
        super().__init__()
        if not hasattr(torch.jit, "interface"):  # MONAI 1.6 decorates a class with it on import; torch 2.16 has it no longer
            torch.jit.interface = lambda c: c
        from monai.networks.nets import SwinUNETR as Net
        self.net = Net(in_channels=1, out_channels=1, feature_size=width, use_v2=True)
        self.net.out = nn.Identity()

    def features(self, g: dict, taps: list[int] | None = None) -> Maps:
        net, x = self.net, g["image"] - 0.5
        if any(s % 32 for s in x.shape[2:]) or max(x.shape[2:]) < 64:  # its instance norm needs two voxels in the last stage
            raise ValueError("the sides of a crop for swin_unetr must be multiples of 32 voxels, and one at least 64, not "
                             f"{tuple(x.shape[2:])}")
        h = net.swinViT(x, net.normalize)
        y = net.encoder10(h[4])
        out = [y]
        for up, skip in ((net.decoder5, h[3]), (net.decoder4, net.encoder4(h[2])), (net.decoder3, net.encoder3(h[1])),
                         (net.decoder2, net.encoder2(h[0])), (net.decoder1, net.encoder1(x))):
            y = up(y, skip)
            out.append(y)
        size = x.shape[2]
        maps = [(y, g["spacing_um"] * (size // y.shape[2])) for y in reversed(out)]
        return [maps[i - 1] for i in taps] if taps else maps
