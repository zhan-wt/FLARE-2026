"""Soft anatomy prior and class-specific topology-aware post-processing.

These two pieces implement the revision's replacement of two hard heuristics:

* ``anatomy_proximity_prior`` replaces the hard "lesions only inside organs" rule
  with a graded prior A(v) in [0,1] (paper Eq. prior): inside-organ -> 1, just
  outside organ boundary -> decaying, intra-abdominal body -> small constant, air
  -> 0. Candidates are formed by p_les(v) * (eps + A(v)) >= tau, so the prior
  modulates rather than vetoes evidence.

* ``topology_aware_postprocess`` replaces a single "largest connected component per
  class" rule with a per-class topology table: solid organs keep the largest (or
  top-1/2) component; paired organs keep the largest per side; tubular structures
  keep top-k; small organs are handled conservatively; lesions are NEVER pruned by
  a fixed size and are instead ranked by calibrated confidence and anatomy
  proximity.
"""
from __future__ import annotations

import dataclasses
from typing import Dict, List, Optional, Sequence

import numpy as np

try:
    from scipy import ndimage
    _HAS_SCIPY = True
except Exception:  # pragma: no cover
    _HAS_SCIPY = False


# --------------------------------------------------------------------------- #
# Soft anatomy prior
# --------------------------------------------------------------------------- #
def anatomy_proximity_prior(
    organ_mask: np.ndarray,         # (D, H, W) organ argmax (0 = bg/lesion/air)
    body_mask: Optional[np.ndarray] = None,  # (D, H, W) bool; if None, inferred
    boundary_decay_mm: float = 10.0,
    spacing: Sequence[float] = (2.5, 1.5, 1.5),
    body_prior: float = 0.3,
) -> np.ndarray:
    """Return A(v) in [0,1] combining inside-organ, near-boundary, and body priors.

    Implements paper Eq. (prior):
        A(v) = max( 1[v in organ],
                    rho(d(v, organ)),
                    beta_body * 1[v in body] ).
    ``rho`` is an exponential decay of the distance (mm) to the nearest organ.
    """
    if not _HAS_SCIPY:
        # degrade gracefully: inside-organ prior only
        return (organ_mask > 0).astype(np.float32)
    inside = organ_mask > 0
    # distance (mm) from each voxel to the nearest organ voxel
    dist = ndimage.distance_transform_edt(~inside, sampling=spacing)
    rho = np.exp(-dist / max(boundary_decay_mm, 1e-3)).astype(np.float32)

    if body_mask is None:
        # infer a coarse body mask: everything that is not air-like background.
        # Here we approximate body as a filled hull of the organ mask dilated out,
        # which is sufficient for the synthetic harness; real pipelines should pass
        # a proper body mask from preprocessing.
        body = ndimage.binary_dilation(inside, iterations=8)
        body = ndimage.binary_fill_holes(body)
    else:
        body = body_mask.astype(bool)

    prior = np.maximum(inside.astype(np.float32), rho)
    prior = np.maximum(prior, body.astype(np.float32) * float(body_prior))
    return np.clip(prior, 0.0, 1.0).astype(np.float32)


def soft_gated_candidates(
    lesion_prob: np.ndarray,
    anatomy_prior: np.ndarray,
    tau: float = 0.30,
    eps_a: float = 0.05,
    min_vox: int = 1,
):
    """Form candidates via p_les(v) * (eps_a + A(v)) >= tau (paper Eq. softcand).

    Returns ``(labeled_components, n_components)``.
    """
    if not _HAS_SCIPY:
        raise RuntimeError("SciPy required for candidate generation.")
    seed = lesion_prob * (eps_a + anatomy_prior) >= tau
    struct = ndimage.generate_binary_structure(3, 1)
    lab, n = ndimage.label(seed, structure=struct)
    if min_vox > 1 and n > 0:
        keep = np.zeros_like(lab)
        nid = 0
        for i in range(1, n + 1):
            if (lab == i).sum() >= min_vox:
                nid += 1
                keep[lab == i] = nid
        lab, n = keep, nid
    return lab, int(n)


def proximity_class(anatomy_prior_value: float) -> str:
    """Map an A(v) value to a graded post-processing class for lesions."""
    if anatomy_prior_value >= 0.99:
        return "inside_organ"
    if anatomy_prior_value >= 0.3:
        return "near_boundary"
    if anatomy_prior_value > 0.0:
        return "intra_abdominal"
    return "air"


# --------------------------------------------------------------------------- #
# Class-specific topology-aware post-processing
# --------------------------------------------------------------------------- #
@dataclasses.dataclass
class ClassTopology:
    """Per-class cleanup policy."""

    # 'largest', 'top2', 'per_side', 'topk', 'conservative', or 'none'
    rule: str = "largest"
    topk: int = 1


def default_topology_table(organ_labels: List[int], lesion_label: int,
                           paired: Optional[List[int]] = None,
                           tubular: Optional[List[int]] = None,
                           small: Optional[List[int]] = None) -> Dict[int, ClassTopology]:
    """Build a sensible default class-topology table.

    Without dataset-specific anatomy knowledge we default solid organs to
    'largest'; callers can mark paired/tubular/small organs explicitly.
    """
    paired = set(paired or [])
    tubular = set(tubular or [])
    small = set(small or [])
    table: Dict[int, ClassTopology] = {}
    for lab in organ_labels:
        if lab in paired:
            table[lab] = ClassTopology(rule="per_side")
        elif lab in tubular:
            table[lab] = ClassTopology(rule="topk", topk=3)
        elif lab in small:
            table[lab] = ClassTopology(rule="conservative")
        else:
            table[lab] = ClassTopology(rule="largest")
    # lesions: never fixed-size pruned
    table[lesion_label] = ClassTopology(rule="none")
    return table


def topology_aware_postprocess(
    seg: np.ndarray,
    organ_labels: List[int],
    lesion_label: int,
    table: Optional[Dict[int, ClassTopology]] = None,
) -> np.ndarray:
    """Apply class-specific connected-component cleanup (paper Sec. postproc).

    Lesions are passed through untouched (no fixed-size pruning). Organs are cleaned
    according to their class topology rule.
    """
    if not _HAS_SCIPY:
        return seg
    table = table or default_topology_table(organ_labels, lesion_label)
    out = seg.copy()
    struct = ndimage.generate_binary_structure(3, 1)

    for lab in organ_labels:
        policy = table.get(lab, ClassTopology(rule="largest"))
        if policy.rule == "none" or policy.rule == "conservative":
            # conservative: do not prune small organs (avoid deleting real structure)
            continue
        m = out == lab
        if m.sum() == 0:
            continue
        cc, n = ndimage.label(m, structure=struct)
        if n <= 1:
            continue
        sizes = ndimage.sum(np.ones_like(cc), cc, index=range(1, n + 1))
        order = np.argsort(sizes)[::-1] + 1  # component ids, largest first
        if policy.rule == "largest":
            keep_ids = set(order[:1].tolist())
        elif policy.rule == "top2":
            keep_ids = set(order[:2].tolist())
        elif policy.rule == "topk":
            keep_ids = set(order[: max(1, policy.topk)].tolist())
        elif policy.rule == "per_side":
            # split by left/right (last spatial axis midpoint) and keep largest per side
            keep_ids = _largest_per_side(cc, n)
        else:
            keep_ids = set(order[:1].tolist())
        remove = m & ~np.isin(cc, list(keep_ids))
        out[remove] = 0
    # lesions intentionally untouched
    return out


def _largest_per_side(cc: np.ndarray, n: int) -> set:
    """Keep the largest component on each side of the mid-sagittal plane."""
    mid = cc.shape[-1] // 2
    left_best, right_best = (0, -1.0), (0, -1.0)  # (id, size)
    for i in range(1, n + 1):
        comp = cc == i
        size = float(comp.sum())
        # decide side by center of mass along last axis
        com_x = np.argwhere(comp)[:, -1].mean()
        if com_x < mid:
            if size > left_best[1]:
                left_best = (i, size)
        else:
            if size > right_best[1]:
                right_best = (i, size)
    return {i for i, s in (left_best, right_best) if i > 0}
