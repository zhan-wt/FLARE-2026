"""Shared 3D network building blocks.

These are compact, dependency-free re-implementations of the *ideas* behind the
backbones used in the paper. They are not bit-exact copies of nnU-Net /
MedNeXt-v2 code; they are small enough to train on synthetic phantoms while
preserving the architectural features the method discussion relies on:

* residual encoder stages (nnU-Net ResEnc, Isensee et al., MICCAI 2024);
* ConvNeXt-style inverted-bottleneck blocks with depthwise conv + GRN
  (MedNeXt / MedNeXt-v2, Roy et al., MICCAI 2023 / arXiv:2512.17774);
* deep supervision hooks.
"""
from __future__ import annotations

from typing import List, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


def get_norm(num_channels: int, kind: str = "instance") -> nn.Module:
    if kind == "instance":
        return nn.InstanceNorm3d(num_channels, affine=True)
    if kind == "batch":
        return nn.BatchNorm3d(num_channels)
    if kind == "group":
        groups = min(8, num_channels)
        return nn.GroupNorm(groups, num_channels)
    raise ValueError(f"unknown norm kind: {kind}")


class ConvNormAct(nn.Module):
    """Conv3d -> Norm -> activation."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        kernel_size: int = 3,
        stride: int = 1,
        norm: str = "instance",
        act: str = "leakyrelu",
    ) -> None:
        super().__init__()
        pad = kernel_size // 2
        self.conv = nn.Conv3d(in_ch, out_ch, kernel_size, stride=stride, padding=pad, bias=False)
        self.norm = get_norm(out_ch, norm)
        self.act = nn.LeakyReLU(0.01, inplace=True) if act == "leakyrelu" else nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.norm(self.conv(x)))


class ResidualBlock(nn.Module):
    """Two 3x3x3 convs with a residual connection (nnU-Net ResEnc style)."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1, norm: str = "instance") -> None:
        super().__init__()
        self.conv1 = ConvNormAct(in_ch, out_ch, 3, stride=stride, norm=norm)
        self.conv2 = nn.Conv3d(out_ch, out_ch, 3, padding=1, bias=False)
        self.norm2 = get_norm(out_ch, norm)
        self.act = nn.LeakyReLU(0.01, inplace=True)
        if stride != 1 or in_ch != out_ch:
            self.down = nn.Sequential(
                nn.Conv3d(in_ch, out_ch, 1, stride=stride, bias=False),
                get_norm(out_ch, norm),
            )
        else:
            self.down = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = self.down(x)
        out = self.conv1(x)
        out = self.norm2(self.conv2(out))
        return self.act(out + identity)


class GRN3d(nn.Module):
    """Global Response Normalization for 3D (ConvNeXt-v2 / MedNeXt-v2).

    GRN computes a global L2 norm over spatial dims per channel, normalizes
    across channels, and applies a learned per-channel gain/bias with a residual.
    Roy et al. (arXiv:2512.17774) add 3D GRN to MedNeXt-v2.
    """

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.gamma = nn.Parameter(torch.zeros(1, dim, 1, 1, 1))
        self.beta = nn.Parameter(torch.zeros(1, dim, 1, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gx = torch.norm(x, p=2, dim=(2, 3, 4), keepdim=True)        # (N, C, 1,1,1)
        nx = gx / (gx.mean(dim=1, keepdim=True) + 1e-6)
        return self.gamma * (x * nx) + self.beta + x


class MedNeXtBlock(nn.Module):
    """ConvNeXt-style inverted bottleneck block for 3D (MedNeXt flavour).

    Depthwise kxkxk conv -> norm -> pointwise expand -> GELU -> GRN -> pointwise
    project, with a residual connection. ``exp_ratio`` is the inverted-bottleneck
    expansion (MedNeXt uses up to 4x).
    """

    def __init__(self, dim: int, kernel_size: int = 3, exp_ratio: int = 4, norm: str = "group") -> None:
        super().__init__()
        pad = kernel_size // 2
        self.dwconv = nn.Conv3d(dim, dim, kernel_size, padding=pad, groups=dim, bias=False)
        self.norm = get_norm(dim, norm)
        hidden = dim * exp_ratio
        self.pw1 = nn.Conv3d(dim, hidden, 1)
        self.act = nn.GELU()
        self.grn = GRN3d(hidden)
        self.pw2 = nn.Conv3d(hidden, dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        x = self.norm(self.dwconv(x))
        x = self.pw2(self.grn(self.act(self.pw1(x))))
        return x + identity


class Down(nn.Module):
    """Strided downsampling stage."""

    def __init__(self, in_ch: int, out_ch: int, block: str = "res", norm: str = "instance", n_blocks: int = 2):
        super().__init__()
        layers: List[nn.Module] = []
        if block == "res":
            layers.append(ResidualBlock(in_ch, out_ch, stride=2, norm=norm))
            for _ in range(n_blocks - 1):
                layers.append(ResidualBlock(out_ch, out_ch, stride=1, norm=norm))
        else:  # mednext
            layers.append(nn.Conv3d(in_ch, out_ch, 2, stride=2))  # downsample
            for _ in range(n_blocks):
                layers.append(MedNeXtBlock(out_ch, norm=norm))
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class Up(nn.Module):
    """Trilinear/transpose upsampling + skip concat + refinement."""

    def __init__(self, in_ch: int, skip_ch: int, out_ch: int, block: str = "res", norm: str = "instance", n_blocks: int = 2):
        super().__init__()
        self.up = nn.ConvTranspose3d(in_ch, out_ch, 2, stride=2)
        merged = out_ch + skip_ch
        layers: List[nn.Module] = []
        if block == "res":
            layers.append(ResidualBlock(merged, out_ch, stride=1, norm=norm))
            for _ in range(n_blocks - 1):
                layers.append(ResidualBlock(out_ch, out_ch, stride=1, norm=norm))
        else:
            layers.append(nn.Conv3d(merged, out_ch, 1))
            for _ in range(n_blocks):
                layers.append(MedNeXtBlock(out_ch, norm=norm))
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        # pad if needed (odd sizes)
        if x.shape[2:] != skip.shape[2:]:
            x = F.interpolate(x, size=skip.shape[2:], mode="trilinear", align_corners=False)
        x = torch.cat([x, skip], dim=1)
        return self.block(x)
