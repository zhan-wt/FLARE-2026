"""Backbone networks: ResEnc U-Net, MedNeXt-style U-Net, and a fast student.

All three share the same encoder-decoder skeleton and emit (a) main logits and
(b) optional deep-supervision logits at coarser scales. They all expose a
``features()`` method returning the decoder feature map just before the final
1x1 conv, which the distillation module uses for feature-level KD.

These are compact stand-ins (a few M params) so they train on synthetic
phantoms. The *roles* match the paper:

* ``ResEncUNet``   -> strong CNN teacher (nnU-Net ResEnc family).
* ``MedNeXtUNet``  -> representation-diverse teacher (ConvNeXt / MedNeXt-v2).
* ``FastStudent``  -> lightweight deployable student (SegResNet-like).
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from .blocks import ConvNormAct, Down, MedNeXtBlock, ResidualBlock, Up


class _UNetBase(nn.Module):
    """Shared encoder-decoder with deep supervision and a feature hook."""

    def __init__(
        self,
        in_channels: int,
        num_classes: int,
        widths: Sequence[int],
        block: str,
        norm: str,
        blocks_per_stage: int,
        deep_supervision: bool,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.deep_supervision = deep_supervision
        self.block = block
        widths = list(widths)

        # stem
        if block == "res":
            self.stem = nn.Sequential(
                ConvNormAct(in_channels, widths[0], 3, norm=norm),
                ResidualBlock(widths[0], widths[0], norm=norm),
            )
        else:
            self.stem = nn.Sequential(
                ConvNormAct(in_channels, widths[0], 3, norm=norm),
                MedNeXtBlock(widths[0], norm=norm),
            )

        # encoder
        self.downs = nn.ModuleList(
            [
                Down(widths[i], widths[i + 1], block=block, norm=norm, n_blocks=blocks_per_stage)
                for i in range(len(widths) - 1)
            ]
        )
        # decoder
        self.ups = nn.ModuleList()
        decoder_out_widths = []
        for i in range(len(widths) - 1, 0, -1):
            self.ups.append(
                Up(widths[i], widths[i - 1], widths[i - 1], block=block, norm=norm, n_blocks=blocks_per_stage)
            )
            decoder_out_widths.append(widths[i - 1])  # channels output at each decoder step

        # heads
        self.head = nn.Conv3d(widths[0], num_classes, 1)
        if deep_supervision:
            # one aux head per decoder step EXCEPT the finest (last) step, with
            # channel counts matching the decoder output at that step (in order).
            self.aux_heads = nn.ModuleList(
                [nn.Conv3d(decoder_out_widths[j], num_classes, 1)
                 for j in range(len(decoder_out_widths) - 1)]
            )
        self._last_features: Optional[torch.Tensor] = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skips: List[torch.Tensor] = []
        x = self.stem(x)
        skips.append(x)
        for down in self.downs:
            x = down(x)
            skips.append(x)
        # x is bottleneck; skips[-1] == bottleneck
        aux_logits: List[torch.Tensor] = []
        for j, up in enumerate(self.ups):
            skip = skips[-(j + 2)]
            x = up(x, skip)
            # collect aux logits at every decoder step except the finest (last);
            # aux_heads[j] has channels matching this step's output.
            if (self.deep_supervision and hasattr(self, "aux_heads")
                    and j < len(self.aux_heads)):
                aux_logits.append(self.aux_heads[j](x))
        self._last_features = x
        logits = self.head(x)
        if self.deep_supervision and self.training and aux_logits:
            # return list: [main, aux_coarse...]; trainer handles resizing
            return [logits, *aux_logits]  # type: ignore[return-value]
        return logits

    def features(self) -> torch.Tensor:
        """Decoder feature map before the final 1x1 conv (for feature KD)."""
        if self._last_features is None:
            raise RuntimeError("Call forward() before features().")
        return self._last_features

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


class ResEncUNet(_UNetBase):
    """Residual-encoder U-Net -- the strong CNN teacher (nnU-Net ResEnc family).

    ``preset`` loosely mirrors the ResEnc M/L/XL VRAM ladder by scaling width.
    Defaults are tiny so the model trains on synthetic phantoms.
    """

    PRESETS = {
        "tiny": (16, 32, 64, 128),
        "M": (32, 64, 128, 256),
        "L": (32, 64, 128, 256, 320),
        "XL": (48, 96, 192, 384, 512),
    }

    def __init__(
        self,
        in_channels: int = 1,
        num_classes: int = 6,
        preset: str = "tiny",
        norm: str = "instance",
        blocks_per_stage: int = 2,
        deep_supervision: bool = True,
    ) -> None:
        widths = self.PRESETS[preset]
        super().__init__(
            in_channels, num_classes, widths, "res", norm, blocks_per_stage, deep_supervision
        )


class MedNeXtUNet(_UNetBase):
    """ConvNeXt/MedNeXt-style U-Net -- representation-diverse teacher.

    Uses depthwise inverted-bottleneck blocks with GRN. ``kernel_size`` mirrors
    the MedNeXt k3/k5 variants.
    """

    PRESETS = {
        "tiny": (16, 32, 64, 128),
        "B": (32, 64, 128, 256),
        "L": (32, 64, 128, 256, 320),
    }

    def __init__(
        self,
        in_channels: int = 1,
        num_classes: int = 6,
        preset: str = "tiny",
        norm: str = "group",
        blocks_per_stage: int = 2,
        deep_supervision: bool = True,
    ) -> None:
        widths = self.PRESETS[preset]
        super().__init__(
            in_channels, num_classes, widths, "mednext", norm, blocks_per_stage, deep_supervision
        )


class FastStudent(_UNetBase):
    """Lightweight student for deployment (SegResNet-like capacity).

    Fewer stages, fewer blocks, narrower widths -- the model that actually gets
    quantized (INT8) and submitted under the FLARE inference budget.
    """

    def __init__(
        self,
        in_channels: int = 1,
        num_classes: int = 6,
        width: int = 16,
        norm: str = "instance",
        deep_supervision: bool = False,
    ) -> None:
        widths = (width, width * 2, width * 4)
        super().__init__(
            in_channels, num_classes, widths, "res", norm, blocks_per_stage=1, deep_supervision=deep_supervision
        )


def build_model(name: str, num_classes: int, in_channels: int = 1, **kwargs) -> nn.Module:
    """Factory used by configs/scripts."""
    name = name.lower()
    if name in ("resenc", "resencunet", "resenc_unet"):
        return ResEncUNet(in_channels, num_classes, **kwargs)
    if name in ("mednext", "mednextunet", "mednext_unet"):
        return MedNeXtUNet(in_channels, num_classes, **kwargs)
    if name in ("student", "faststudent", "fast_student"):
        return FastStudent(in_channels, num_classes, **kwargs)
    raise ValueError(f"unknown model name: {name}")
