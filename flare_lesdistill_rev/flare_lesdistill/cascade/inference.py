"""Sliding-window inference with Gaussian weighting and uncertainty estimation.

Used by every inference path: the coarse organ/tumor stage, the teacher ensemble
pseudo-labeling, and the final student. Returns both class probabilities and a
voxel-wise uncertainty map (predictive entropy, optionally averaged over an
ensemble), which feeds the uncertainty-gated pseudo-label filter and case-adaptive
compute allocation.
"""
from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F


def _gaussian_weight(patch_size: Sequence[int], sigma_scale: float = 0.125) -> torch.Tensor:
    """Gaussian importance weight to suppress patch-border artifacts."""
    coords = [np.arange(s) - (s - 1) / 2.0 for s in patch_size]
    grids = np.meshgrid(*coords, indexing="ij")
    sigmas = [s * sigma_scale for s in patch_size]
    g = np.zeros(patch_size, dtype=np.float32)
    for grid, sig in zip(grids, sigmas):
        g = g + (grid / (sig + 1e-6)) ** 2
    w = np.exp(-0.5 * g)
    w = np.maximum(w, w.max() * 1e-3)
    return torch.from_numpy(w)


def _compute_steps(image_size: int, patch_size: int, overlap: float) -> List[int]:
    if image_size <= patch_size:
        return [0]
    step = max(int(round(patch_size * (1 - overlap))), 1)
    n = int(np.ceil((image_size - patch_size) / step)) + 1
    steps = [min(i * step, image_size - patch_size) for i in range(n)]
    return sorted(set(steps))


@torch.no_grad()
def sliding_window_inference(
    image: torch.Tensor,
    model_or_models,
    num_classes: int,
    patch_size: Sequence[int] = (64, 96, 96),
    overlap: float = 0.5,
    device: Optional[torch.device] = None,
    return_uncertainty: bool = False,
    amp: bool = False,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Run sliding-window inference; optionally ensemble + uncertainty.

    Parameters
    ----------
    image:
        Tensor of shape (1, C, D, H, W).
    model_or_models:
        A single ``nn.Module`` or a list of modules (ensemble averaged in prob
        space). All must output (N, num_classes, ...) logits.
    return_uncertainty:
        If True, also return voxel-wise predictive entropy normalized to [0, 1].

    Returns
    -------
    probs:
        (1, num_classes, D, H, W) averaged class probabilities.
    uncertainty:
        (1, 1, D, H, W) normalized entropy, or None.
    """
    if device is None:
        device = next(_iter_models(model_or_models)[0].parameters()).device
    models = _iter_models(model_or_models)
    image = image.to(device)
    _, C, D, H, W = image.shape
    ps = [min(p, s) for p, s in zip(patch_size, (D, H, W))]
    weight = _gaussian_weight(ps).to(device)

    prob_accum = torch.zeros((1, num_classes, D, H, W), device=device)
    weight_accum = torch.zeros((1, 1, D, H, W), device=device)

    zs = _compute_steps(D, ps[0], overlap)
    ys = _compute_steps(H, ps[1], overlap)
    xs = _compute_steps(W, ps[2], overlap)

    for z in zs:
        for y in ys:
            for x in xs:
                patch = image[:, :, z:z + ps[0], y:y + ps[1], x:x + ps[2]]
                probs = _ensemble_probs(models, patch, num_classes, amp)
                w = weight[None, None]
                prob_accum[:, :, z:z + ps[0], y:y + ps[1], x:x + ps[2]] += probs * w
                weight_accum[:, :, z:z + ps[0], y:y + ps[1], x:x + ps[2]] += w

    probs = prob_accum / (weight_accum + 1e-6)
    unc = None
    if return_uncertainty:
        ent = -(probs * torch.log(probs + 1e-8)).sum(dim=1, keepdim=True)
        ent = ent / np.log(num_classes)  # normalize to [0,1]
        unc = ent.clamp(0, 1)
    return probs, unc


def _iter_models(model_or_models) -> List["torch.nn.Module"]:
    if isinstance(model_or_models, (list, tuple)):
        return list(model_or_models)
    return [model_or_models]


def _ensemble_probs(models, patch, num_classes, amp) -> torch.Tensor:
    acc = None
    for m in models:
        m.eval()
        if amp and patch.is_cuda:
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                out = m(patch)
        else:
            out = m(patch)
        if isinstance(out, (list, tuple)):
            out = out[0]
        p = torch.softmax(out.float(), dim=1)
        acc = p if acc is None else acc + p
    return acc / len(models)
