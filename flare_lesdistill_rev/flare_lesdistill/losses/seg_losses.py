"""Segmentation losses for organ + lesion training.

Implements the loss family discussed in the paper:

* Soft Dice (per-class, optionally lesion-weighted);
* Cross-entropy with optional per-voxel weight (supports an *ignore* label for
  uncertainty-gated pseudo-labels);
* Focal loss (Lin et al., 2017) for hard-voxel emphasis;
* Tversky loss (Salehi et al., 2017) with asymmetric FP/FN penalties;
* Focal-Tversky loss (Abraham & Khan, ISBI 2019) for small-lesion recall;
* a compound ``SegLoss`` (DiceCE + optional Focal/Tversky) with deep-supervision
  weighting.

All losses accept an ``ignore_index`` (default ``-1``). Voxels with that label
are excluded from *every* term -- this is exactly how we drop low-confidence
pseudo-label regions in the uncertainty-gated student training.
"""
from __future__ import annotations

from typing import List, Optional, Sequence, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

Logits = Union[torch.Tensor, List[torch.Tensor]]


def _one_hot(target: torch.Tensor, num_classes: int, ignore_index: int = -1):
    """One-hot encode ``target`` (N, D, H, W) -> (N, C, D, H, W).

    Returns the one-hot tensor and a validity mask (N, 1, D, H, W) that is 0
    where ``target == ignore_index``.
    """
    valid = (target != ignore_index)
    safe = target.clone()
    safe[~valid] = 0
    oh = F.one_hot(safe, num_classes).permute(0, 4, 1, 2, 3).float()
    mask = valid.unsqueeze(1).float()
    return oh * mask, mask


class SoftDiceLoss(nn.Module):
    """Multi-class soft Dice with optional per-class weights."""

    def __init__(self, num_classes: int, ignore_index: int = -1, smooth: float = 1.0,
                 class_weights: Optional[Sequence[float]] = None):
        super().__init__()
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.smooth = smooth
        if class_weights is not None:
            self.register_buffer("class_weights", torch.tensor(class_weights, dtype=torch.float32))
        else:
            self.class_weights = None  # type: ignore[assignment]

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        probs = torch.softmax(logits, dim=1)
        oh, mask = _one_hot(target, self.num_classes, self.ignore_index)
        probs = probs * mask
        dims = (0, 2, 3, 4)
        inter = (probs * oh).sum(dims)
        denom = probs.sum(dims) + oh.sum(dims)
        dice = (2 * inter + self.smooth) / (denom + self.smooth)
        loss_per_class = 1.0 - dice
        if self.class_weights is not None:
            w = self.class_weights.to(loss_per_class.device)
            return (loss_per_class * w).sum() / (w.sum() + 1e-6)
        return loss_per_class.mean()


class WeightedCE(nn.Module):
    """Cross-entropy with ignore-index and optional per-voxel weights."""

    def __init__(self, ignore_index: int = -1, class_weights: Optional[Sequence[float]] = None):
        super().__init__()
        self.ignore_index = ignore_index
        if class_weights is not None:
            self.register_buffer("class_weights", torch.tensor(class_weights, dtype=torch.float32))
        else:
            self.class_weights = None  # type: ignore[assignment]

    def forward(self, logits: torch.Tensor, target: torch.Tensor,
                voxel_weight: Optional[torch.Tensor] = None) -> torch.Tensor:
        w = self.class_weights.to(logits.device) if self.class_weights is not None else None
        ce = F.cross_entropy(logits, target.clamp(min=0), weight=w,
                             ignore_index=self.ignore_index, reduction="none")
        valid = (target != self.ignore_index).float()
        if voxel_weight is not None:
            ce = ce * voxel_weight
        return (ce * valid).sum() / (valid.sum() + 1e-6)


class FocalLoss(nn.Module):
    """Multi-class focal loss (Lin et al., 2017)."""

    def __init__(self, gamma: float = 2.0, ignore_index: int = -1):
        super().__init__()
        self.gamma = gamma
        self.ignore_index = ignore_index

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        logp = F.log_softmax(logits, dim=1)
        ce = F.nll_loss(logp, target.clamp(min=0), ignore_index=self.ignore_index, reduction="none")
        p = torch.exp(-ce)
        focal = ((1 - p) ** self.gamma) * ce
        valid = (target != self.ignore_index).float()
        return (focal * valid).sum() / (valid.sum() + 1e-6)


class TverskyLoss(nn.Module):
    """Tversky loss with asymmetric FP/FN weighting (Salehi et al., 2017).

    ``beta > alpha`` penalizes false negatives more -- raises recall, which is
    what we want for small lesions. With ``alpha = beta = 0.5`` this reduces to
    soft Dice. Optionally restricts the loss to a subset of classes (e.g. only
    the lesion class) via ``class_ids``.
    """

    def __init__(self, num_classes: int, alpha: float = 0.3, beta: float = 0.7,
                 ignore_index: int = -1, smooth: float = 1.0,
                 class_ids: Optional[Sequence[int]] = None):
        super().__init__()
        self.num_classes = num_classes
        self.alpha = alpha
        self.beta = beta
        self.ignore_index = ignore_index
        self.smooth = smooth
        self.class_ids = list(class_ids) if class_ids is not None else None

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        probs = torch.softmax(logits, dim=1)
        oh, mask = _one_hot(target, self.num_classes, self.ignore_index)
        probs = probs * mask
        dims = (0, 2, 3, 4)
        tp = (probs * oh).sum(dims)
        fp = (probs * (1 - oh)).sum(dims)
        fn = ((1 - probs) * oh).sum(dims)
        tversky = (tp + self.smooth) / (tp + self.alpha * fp + self.beta * fn + self.smooth)
        loss_per_class = 1.0 - tversky
        if self.class_ids is not None:
            idx = torch.tensor(self.class_ids, device=loss_per_class.device)
            loss_per_class = loss_per_class.index_select(0, idx)
        return loss_per_class.mean()


class FocalTverskyLoss(TverskyLoss):
    """Focal-Tversky loss (Abraham & Khan, ISBI 2019): ``(1 - TI)^(1/gamma)``.

    The focal exponent further up-weights hard, low-overlap classes (small
    lesions). ``gamma > 1`` increases focus.
    """

    def __init__(self, *args, gamma: float = 1.33, **kwargs):
        super().__init__(*args, **kwargs)
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        probs = torch.softmax(logits, dim=1)
        oh, mask = _one_hot(target, self.num_classes, self.ignore_index)
        probs = probs * mask
        dims = (0, 2, 3, 4)
        tp = (probs * oh).sum(dims)
        fp = (probs * (1 - oh)).sum(dims)
        fn = ((1 - probs) * oh).sum(dims)
        tversky = (tp + self.smooth) / (tp + self.alpha * fp + self.beta * fn + self.smooth)
        ft = torch.pow(1.0 - tversky, 1.0 / self.gamma)
        if self.class_ids is not None:
            idx = torch.tensor(self.class_ids, device=ft.device)
            ft = ft.index_select(0, idx)
        return ft.mean()


class SegLoss(nn.Module):
    """Compound loss: ``w_dice*Dice + w_ce*CE + w_focal*Focal + w_tversky*FT``.

    Handles deep supervision: if ``logits`` is a list ``[main, aux1, aux2, ...]``,
    each entry is compared against a downsampled target with geometrically
    decaying weights (1, 1/2, 1/4, ...), as in nnU-Net.
    """

    def __init__(
        self,
        num_classes: int,
        ignore_index: int = -1,
        w_dice: float = 1.0,
        w_ce: float = 1.0,
        w_focal: float = 0.0,
        w_tversky: float = 0.0,
        tversky_alpha: float = 0.3,
        tversky_beta: float = 0.7,
        tversky_gamma: float = 1.33,
        lesion_class_id: Optional[int] = None,
        class_weights: Optional[Sequence[float]] = None,
    ):
        super().__init__()
        self.dice = SoftDiceLoss(num_classes, ignore_index, class_weights=class_weights)
        self.ce = WeightedCE(ignore_index, class_weights=class_weights)
        self.focal = FocalLoss(ignore_index=ignore_index)
        # Tversky restricted to the lesion class when given (recall booster)
        class_ids = [lesion_class_id] if lesion_class_id is not None else None
        self.tversky = FocalTverskyLoss(
            num_classes, alpha=tversky_alpha, beta=tversky_beta,
            gamma=tversky_gamma, ignore_index=ignore_index, class_ids=class_ids,
        )
        self.w = dict(dice=w_dice, ce=w_ce, focal=w_focal, tversky=w_tversky)

    def _single(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        loss = self.w["dice"] * self.dice(logits, target) + self.w["ce"] * self.ce(logits, target)
        if self.w["focal"] > 0:
            loss = loss + self.w["focal"] * self.focal(logits, target)
        if self.w["tversky"] > 0:
            loss = loss + self.w["tversky"] * self.tversky(logits, target)
        return loss

    def forward(self, logits: Logits, target: torch.Tensor) -> torch.Tensor:
        if isinstance(logits, (list, tuple)):
            total = logits[0].new_tensor(0.0)
            weight_sum = 0.0
            for i, lg in enumerate(logits):
                w = 0.5 ** i
                if lg.shape[2:] != target.shape[1:]:
                    tgt = F.interpolate(
                        target.unsqueeze(1).float(), size=lg.shape[2:], mode="nearest"
                    ).squeeze(1).long()
                else:
                    tgt = target
                total = total + w * self._single(lg, tgt)
                weight_sum += w
            return total / weight_sum
        return self._single(logits, target)
