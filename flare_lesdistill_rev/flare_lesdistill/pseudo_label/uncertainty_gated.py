"""Uncertainty-gated teacher-student pseudo-labeling.

Given a teacher ensemble and an unlabeled volume, produce a pseudo-label plus an
*ignore mask* marking voxels that should not supervise the student. The acceptance
rule combines four signals (paper Section "Uncertainty-gated pseudo-labeling"):

1. **Confidence** -- max softmax probability >= ``tau_conf``.
2. **Ensemble agreement** -- teachers agree on the argmax label (disagreement ->
   ignore). "Teacher disagreement as supervision-free uncertainty."
3. **Low entropy** -- normalized predictive entropy <= ``tau_entropy``.
4. **Anatomy consistency** -- organ predictions must form a single plausible
   component (largest-component cleanup); lesion predictions are exempt from size
   pruning but must lie inside an organ region.

Crucially, **small lesions are not discarded merely for low mean confidence**:
a lesion voxel is accepted if its *max* probability is high even when entropy is
moderate, because boundary entropy is naturally high for small structures.
"""
from __future__ import annotations

import dataclasses
from typing import Dict, List, Optional, Tuple

import numpy as np

try:
    from scipy import ndimage
    _HAS_SCIPY = True
except Exception:  # pragma: no cover
    _HAS_SCIPY = False

import torch

from ..cascade.inference import sliding_window_inference


@dataclasses.dataclass
class PseudoLabelConfig:
    num_classes: int
    organ_labels: List[int]
    lesion_label: int
    tau_conf: float = 0.90          # organ confidence threshold
    tau_entropy: float = 0.35       # max normalized entropy to accept
    tau_lesion_conf: float = 0.60   # lower bar for lesions (recall-preserving)
    require_agreement: bool = True
    patch_size: Tuple[int, int, int] = (64, 96, 96)
    overlap: float = 0.5
    amp: bool = False


@torch.no_grad()
def _teacher_outputs(models, image, cfg, device):
    """Return mean probs, normalized entropy, and per-teacher argmax stack."""
    # mean probs + entropy via ensemble path
    mean_probs, unc = sliding_window_inference(
        image, models, cfg.num_classes, patch_size=cfg.patch_size,
        overlap=cfg.overlap, device=device, return_uncertainty=True, amp=cfg.amp,
    )
    # per-teacher argmax for agreement
    argmaxes = []
    for m in (models if isinstance(models, (list, tuple)) else [models]):
        p, _ = sliding_window_inference(
            image, m, cfg.num_classes, patch_size=cfg.patch_size,
            overlap=cfg.overlap, device=device, return_uncertainty=False, amp=cfg.amp,
        )
        argmaxes.append(p[0].argmax(0).cpu().numpy())
    return mean_probs[0].cpu().numpy(), unc[0, 0].cpu().numpy(), np.stack(argmaxes, 0)


def generate_pseudo_label(
    models,
    image: torch.Tensor,
    cfg: PseudoLabelConfig,
    device: Optional[torch.device] = None,
) -> Dict[str, np.ndarray]:
    """Return ``{pseudo_label, ignore_mask, accept_fraction}``.

    ``pseudo_label`` uses the convention 0=bg, organs, lesion. ``ignore_mask`` is
    1 where the voxel should be *ignored* during student training (set those
    labels to the loss ignore_index before use).
    """
    probs, entropy, argmaxes = _teacher_outputs(models, image, cfg, device)
    mean_argmax = probs.argmax(0)
    max_prob = probs.max(0)

    # 1) base confidence/entropy acceptance (organ rule)
    accept = (max_prob >= cfg.tau_conf) & (entropy <= cfg.tau_entropy)

    # 2) lesion recall-preserving rule: accept lesion voxels with high *max* prob
    lesion_prob = probs[cfg.lesion_label]
    lesion_accept = (mean_argmax == cfg.lesion_label) & (lesion_prob >= cfg.tau_lesion_conf)
    accept = accept | lesion_accept

    # 3) ensemble agreement: ignore where teachers disagree on the label
    if cfg.require_agreement and argmaxes.shape[0] > 1:
        agree = np.all(argmaxes == argmaxes[0:1], axis=0)
        accept = accept & agree

    pseudo = mean_argmax.astype(np.int64)

    # 4) anatomy constraints
    pseudo, accept = _apply_anatomy_constraints(pseudo, accept, probs, cfg)

    ignore_mask = (~accept).astype(np.uint8)
    accept_fraction = float(accept.mean())
    return dict(pseudo_label=pseudo, ignore_mask=ignore_mask,
                accept_fraction=accept_fraction, entropy=entropy)


def _apply_anatomy_constraints(pseudo, accept, probs, cfg: PseudoLabelConfig):
    """Largest-component cleanup for organs; organ-containment for lesions."""
    if not _HAS_SCIPY:
        return pseudo, accept
    struct = ndimage.generate_binary_structure(3, 1)

    # organs: keep largest component; ignore the rest (don't trust stray organ blobs)
    organ_region = np.zeros(pseudo.shape, dtype=bool)
    for lab in cfg.organ_labels:
        m = pseudo == lab
        if m.sum() == 0:
            continue
        cc, n = ndimage.label(m, structure=struct)
        if n > 1:
            sizes = ndimage.sum(np.ones_like(cc), cc, index=range(1, n + 1))
            largest = int(np.argmax(sizes)) + 1
            stray = m & (cc != largest)
            accept = accept & (~stray)          # ignore stray organ voxels
            pseudo[stray] = 0
            m = cc == largest
        organ_region |= m

    # lesions: must lie inside an organ region; if outside, ignore (likely FP)
    les = pseudo == cfg.lesion_label
    outside = les & (~organ_region)
    accept = accept & (~outside)
    pseudo[outside] = 0
    return pseudo, accept


class PseudoLabelStore:
    """Caches pseudo-labels + ignore masks for the unlabeled pool.

    In a real run this would write NIfTI files to disk; here we keep arrays in
    memory (the synthetic pool is small). The student dataset reads from this
    store and applies the ignore mask by setting ignored voxels to ``-1``.
    """

    def __init__(self) -> None:
        self._store: Dict[str, Dict[str, np.ndarray]] = {}
        self.history: List[Dict[str, float]] = []

    def put(self, case_id: str, pseudo: np.ndarray, ignore: np.ndarray) -> None:
        self._store[case_id] = dict(pseudo=pseudo, ignore=ignore)

    def get(self, case_id: str) -> Optional[Dict[str, np.ndarray]]:
        return self._store.get(case_id)

    def labels_with_ignore(self, case_id: str, ignore_index: int = -1) -> Optional[np.ndarray]:
        rec = self._store.get(case_id)
        if rec is None:
            return None
        lab = rec["pseudo"].copy()
        lab[rec["ignore"].astype(bool)] = ignore_index
        return lab

    def __len__(self) -> int:
        return len(self._store)
