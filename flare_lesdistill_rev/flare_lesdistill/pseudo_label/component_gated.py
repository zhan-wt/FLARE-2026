"""Component-level uncertainty-gated pseudo-labeling (paper Sec. "Component-level
uncertainty-gated pseudo-labeling").

This implements the revision's second formal contribution. Unlike per-voxel strict
agreement (which discards small lesions whose boundary entropy is naturally high),
lesion pseudo-labels are accepted at the *connected-component* level under a soft
teacher quorum and an anatomy proximity prior, and the student is supervised with:

  * a HARD target on the high-confidence component core,
  * a SOFT (probabilistic) target on the boundary, and
  * a per-voxel weight w_v = 1 - eta_v (uncertainty downweighting),

so that teacher disagreement becomes a training weight, not a binary veto. Rejected
components and disagreement regions get weight 0 (the ignore case), recovering a hard
ignore mask in the limit w_v -> 0.

The output of :func:`generate_component_pseudo_label` is designed to plug directly
into the uncertainty-weighted distillation loss and the weighted compound seg loss.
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
class ComponentPLConfig:
    num_classes: int
    organ_labels: List[int]
    lesion_label: int
    # organ rule
    tau_conf: float = 0.90
    tau_entropy: float = 0.35
    # lesion component rule
    tau_max: float = 0.60          # max prob in component
    tau_topq: float = 0.50         # top-q mean prob in component
    topq: float = 0.1
    tau_core: float = 0.80         # hard-target core threshold
    quorum: int = 1                # >= r of M teachers must support the component
    support_frac: float = 0.20     # teacher "supports" if it covers this frac of C
    lesion_prob_thresh: float = 0.30  # threshold to form lesion components
    # anatomy plausibility (fraction of component voxels with organ/body proximity)
    min_anatomy_frac: float = 0.10
    patch_size: Tuple[int, int, int] = (64, 96, 96)
    overlap: float = 0.5
    amp: bool = False


@torch.no_grad()
def _teacher_stack(models, image, cfg, device):
    """Mean probs, normalized entropy, and per-teacher lesion masks."""
    mean_probs, unc = sliding_window_inference(
        image, models, cfg.num_classes, patch_size=cfg.patch_size,
        overlap=cfg.overlap, device=device, return_uncertainty=True, amp=cfg.amp)
    lesion_masks = []
    for m in (models if isinstance(models, (list, tuple)) else [models]):
        p, _ = sliding_window_inference(
            image, m, cfg.num_classes, patch_size=cfg.patch_size,
            overlap=cfg.overlap, device=device, return_uncertainty=False, amp=cfg.amp)
        lab = p[0].argmax(0).cpu().numpy()
        lesion_masks.append(lab == cfg.lesion_label)
    return (mean_probs[0].cpu().numpy(), unc[0, 0].cpu().numpy(),
            np.stack(lesion_masks, 0))


def generate_component_pseudo_label(
    models,
    image: torch.Tensor,
    cfg: ComponentPLConfig,
    anatomy_prior: Optional[np.ndarray] = None,
    device: Optional[torch.device] = None,
) -> Dict[str, np.ndarray]:
    """Return component-level pseudo-labels with soft targets and weights.

    Returns a dict with:
      pseudo_label   (D,H,W) int64       -- argmax label (organs + lesion)
      weight         (D,H,W) float32      -- per-voxel w_v in [0,1]; 0 = ignore
      soft_target    (C,D,H,W) float32    -- soft probabilities for KD on lesion boundary
      core_mask      (D,H,W) bool         -- hard-target lesion core
      accept_fraction float
      n_accepted_components int
    """
    if not _HAS_SCIPY:
        raise RuntimeError("SciPy required for component pseudo-labeling.")
    probs, entropy, les_stack = _teacher_stack(models, image, cfg, device)
    M = les_stack.shape[0]
    mean_argmax = probs.argmax(0).astype(np.int64)
    lesion_prob = probs[cfg.lesion_label]

    weight = np.zeros(entropy.shape, dtype=np.float32)
    core_mask = np.zeros(entropy.shape, dtype=bool)
    pseudo = mean_argmax.copy()

    # --- organ rule: high-confidence, low-entropy voxels ---
    max_prob = probs.max(0)
    organ_ok = np.zeros(entropy.shape, dtype=bool)
    for lab in cfg.organ_labels:
        organ_ok |= (mean_argmax == lab)
    organ_accept = organ_ok & (max_prob >= cfg.tau_conf) & (entropy <= cfg.tau_entropy)
    weight[organ_accept] = (1.0 - entropy)[organ_accept]

    # --- lesion rule: component-level soft acceptance ---
    struct = ndimage.generate_binary_structure(3, 1)
    lesion_seed = (mean_argmax == cfg.lesion_label) | (lesion_prob >= cfg.lesion_prob_thresh)
    cc, n = ndimage.label(lesion_seed, structure=struct)

    if anatomy_prior is None:
        anatomy_prior = np.ones(entropy.shape, dtype=np.float32)

    n_accepted = 0
    # first, clear lesion from pseudo where it will not be accepted; re-add on accept
    pseudo[pseudo == cfg.lesion_label] = 0
    for cid in range(1, n + 1):
        comp = cc == cid
        csize = int(comp.sum())
        if csize == 0:
            continue
        p_comp = lesion_prob[comp]
        p_max = float(p_comp.max())
        # top-q mean
        k = max(1, int(round(cfg.topq * p_comp.size)))
        p_topq = float(np.partition(p_comp, -k)[-k:].mean())
        # teacher quorum: how many teachers cover >= support_frac of the component
        support = sum(
            1 for m in range(M)
            if (les_stack[m][comp].sum() / (csize + 1e-6)) >= cfg.support_frac
        )
        # anatomy plausibility
        anat_frac = float((anatomy_prior[comp] > 0).mean())

        accept = (p_max >= cfg.tau_max and p_topq >= cfg.tau_topq
                  and support >= cfg.quorum and anat_frac >= cfg.min_anatomy_frac)
        if not accept:
            continue
        n_accepted += 1
        pseudo[comp] = cfg.lesion_label
        # hard core vs soft boundary
        core = comp & (lesion_prob >= cfg.tau_core)
        core_mask |= core
        # weight by 1 - entropy for the whole component
        weight[comp] = (1.0 - entropy)[comp]

    accept_fraction = float((weight > 0).mean())
    return dict(
        pseudo_label=pseudo,
        weight=weight.astype(np.float32),
        soft_target=probs.astype(np.float32),  # full soft probs (used on boundary)
        core_mask=core_mask,
        accept_fraction=accept_fraction,
        n_accepted_components=int(n_accepted),
        entropy=entropy,
    )


class ComponentPseudoLabelStore:
    """Caches component-level pseudo-labels + weights for the unlabeled pool."""

    def __init__(self) -> None:
        self._store: Dict[str, Dict[str, np.ndarray]] = {}

    def put(self, case_id: str, pseudo: np.ndarray, weight: np.ndarray,
            core_mask: Optional[np.ndarray] = None) -> None:
        rec = dict(pseudo=pseudo, weight=weight)
        if core_mask is not None:
            rec["core"] = core_mask
        self._store[case_id] = rec

    def get(self, case_id: str) -> Optional[Dict[str, np.ndarray]]:
        return self._store.get(case_id)

    def labels_with_ignore(self, case_id: str, ignore_index: int = -1,
                           weight_thresh: float = 1e-6) -> Optional[np.ndarray]:
        """Hard labels with weight<=thresh mapped to ignore_index."""
        rec = self._store.get(case_id)
        if rec is None:
            return None
        lab = rec["pseudo"].copy()
        lab[rec["weight"] <= weight_thresh] = ignore_index
        return lab

    def __len__(self) -> int:
        return len(self._store)
