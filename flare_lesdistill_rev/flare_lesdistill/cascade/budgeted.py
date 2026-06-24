"""Budgeted lesion-risk refinement (paper Sec. "Budgeted lesion-risk refinement").

This module implements the first formal contribution of the revised method: instead
of deciding whether to refine lesion ROIs by a *count* threshold (which can skip the
one or two small lesions that most need refining), we

  1. score each lesion candidate component by a *risk* that does not rely on the
     unstable mean lesion probability (Eq. risk in the paper):

        r(b) = l1 * max p_les(b)
             + l2 * topq_mean p_les(b)
             + l3 * mean_boundary_entropy(b)
             + l4 * anatomy_prior(b)
             - l5 * (1 - compactness(b))

  2. select the ROIs to refine by solving a 0/1 knapsack that maximizes total
     expected recall gain g(r(b)) subject to a per-case latency/memory budget B,
     solved greedily by descending density g(r(b)) / cost(b); and

  3. enforce a recall-safety rule: whenever any candidate exceeds a high-risk
     threshold tau_r, the single highest-risk ROI is always refined regardless of
     budget. The fast path (no refinement) is taken only when there are no
     candidates or all are below tau_r.

These functions are pure and deterministic so they can be unit-tested without a GPU.
"""
from __future__ import annotations

import dataclasses
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

try:
    from scipy import ndimage
    _HAS_SCIPY = True
except Exception:  # pragma: no cover
    _HAS_SCIPY = False


@dataclasses.dataclass
class RiskWeights:
    """Weights (lambda_1..5) for the ROI risk score and the high-risk threshold."""

    l1_max: float = 1.0           # max lesion probability in the component
    l2_topq: float = 1.0          # robust top-q mean lesion probability
    l3_boundary_entropy: float = 0.5
    l4_anatomy: float = 0.5
    l5_incompactness: float = 0.5
    topq: float = 0.1             # fraction for top-q mean (e.g. top 10%)
    tau_r: float = 0.5            # high-risk threshold for the safety rule


@dataclasses.dataclass
class BudgetConfig:
    """Per-case refinement budget and cost model."""

    budget: float = 1.0           # abstract budget B (e.g. seconds or a cost unit)
    # cost(b) = base + per_voxel * |padded ROI|; calibrate to the refinement net
    cost_base: float = 0.0
    cost_per_kvox: float = 1.0    # cost per 1000 padded ROI voxels


# --------------------------------------------------------------------------- #
# Component descriptors
# --------------------------------------------------------------------------- #
def _component_boundary(mask: np.ndarray) -> np.ndarray:
    """Boundary voxels of a binary component (mask minus its erosion)."""
    if not _HAS_SCIPY:
        return mask
    er = ndimage.binary_erosion(mask, ndimage.generate_binary_structure(3, 1),
                                border_value=0)
    return mask ^ er


def _compactness(mask: np.ndarray) -> float:
    """Volume-to-bounding-box ratio in [0, 1]; 1.0 = fills its bbox (compact)."""
    vol = float(mask.sum())
    if vol == 0:
        return 0.0
    idx = np.argwhere(mask)
    extent = (idx.max(0) - idx.min(0) + 1)
    bbox = float(np.prod(extent))
    return float(np.clip(vol / (bbox + 1e-6), 0.0, 1.0))


def topq_mean(values: np.ndarray, q: float) -> float:
    """Mean of the top-q fraction of ``values`` (robust high-signal evidence)."""
    if values.size == 0:
        return 0.0
    k = max(1, int(round(q * values.size)))
    part = np.partition(values, -k)[-k:]
    return float(part.mean())


@dataclasses.dataclass
class Candidate:
    """A scored lesion candidate ROI."""

    comp_id: int
    bbox: Tuple[slice, slice, slice]
    n_vox: int
    risk: float
    cost: float


def score_candidates(
    lesion_prob: np.ndarray,         # (D, H, W) coarse lesion probability
    entropy: np.ndarray,             # (D, H, W) normalized predictive entropy
    anatomy_prior: np.ndarray,       # (D, H, W) A(v) in [0, 1]
    cand_labels: np.ndarray,         # (D, H, W) labeled candidate components
    n_components: int,
    weights: RiskWeights,
    budget_cfg: BudgetConfig,
    refine_margin: int = 6,
    min_dim: int = 16,
) -> List[Candidate]:
    """Compute the risk score and cost for every candidate component.

    Implements Eq. (risk) of the paper. ``cost`` is the estimated refinement cost of
    the padded ROI under the budget cost model.
    """
    if not _HAS_SCIPY:
        raise RuntimeError("SciPy required for candidate scoring.")
    shape = lesion_prob.shape
    slices = ndimage.find_objects(cand_labels)
    out: List[Candidate] = []
    for cid in range(1, n_components + 1):
        sl = slices[cid - 1]
        if sl is None:
            continue
        comp = cand_labels[sl] == cid
        p_local = lesion_prob[sl][comp]
        if p_local.size == 0:
            continue
        # risk terms
        p_max = float(p_local.max())
        p_topq = topq_mean(p_local, weights.topq)
        bnd = _component_boundary(comp)
        ent_bnd = float(entropy[sl][bnd].mean()) if bnd.any() else 0.0
        a_mean = float(anatomy_prior[sl][comp].mean())
        comp_compact = _compactness(comp)
        risk = (weights.l1_max * p_max
                + weights.l2_topq * p_topq
                + weights.l3_boundary_entropy * ent_bnd
                + weights.l4_anatomy * a_mean
                - weights.l5_incompactness * (1.0 - comp_compact))
        # padded ROI cost
        padded = []
        for s, dim in zip(sl, shape):
            start = max(s.start - refine_margin, 0)
            stop = min(s.stop + refine_margin, dim)
            padded.append(max(stop - start, min_dim))
        n_padded = int(np.prod(padded))
        cost = budget_cfg.cost_base + budget_cfg.cost_per_kvox * (n_padded / 1000.0)
        bbox = tuple(
            slice(max(s.start - refine_margin, 0), min(s.stop + refine_margin, dim))
            for s, dim in zip(sl, shape)
        )
        out.append(Candidate(comp_id=cid, bbox=bbox, n_vox=int(comp.sum()),
                             risk=float(risk), cost=float(cost)))
    return out


def expected_recall_gain(risk: float) -> float:
    """Nondecreasing map g(.) from risk to expected recall gain.

    A smooth, saturating map keeps the knapsack value bounded; any nondecreasing
    function preserves the ranking. We use a logistic of the risk.
    """
    return float(1.0 / (1.0 + np.exp(-risk)))


def select_budgeted(
    candidates: List[Candidate],
    weights: RiskWeights,
    budget_cfg: BudgetConfig,
) -> Tuple[List[Candidate], Dict[str, float]]:
    """Greedy knapsack selection by descending density g(r)/cost, with safety rule.

    Returns the selected candidates and a small report. Implements Eqs. (knapsack)
    and the recall-safety guarantee of the paper.
    """
    if not candidates:
        return [], {"selected": 0.0, "used_budget": 0.0, "fast_path": 1.0,
                    "forced_high_risk": 0.0}

    # safety rule precondition: is there any high-risk candidate?
    has_high_risk = any(c.risk >= weights.tau_r for c in candidates)
    if not has_high_risk:
        # fast path: no refinement at all
        return [], {"selected": 0.0, "used_budget": 0.0, "fast_path": 1.0,
                    "forced_high_risk": 0.0}

    # greedy by density
    ranked = sorted(
        candidates,
        key=lambda c: expected_recall_gain(c.risk) / max(c.cost, 1e-6),
        reverse=True,
    )
    selected: List[Candidate] = []
    used = 0.0
    for c in ranked:
        if used + c.cost <= budget_cfg.budget:
            selected.append(c)
            used += c.cost

    # safety rule (i): ensure the single highest-risk ROI is refined regardless of budget
    forced = 0.0
    top = max(candidates, key=lambda c: c.risk)
    if top.comp_id not in {c.comp_id for c in selected}:
        selected.append(top)
        used += top.cost
        forced = 1.0

    return selected, {
        "selected": float(len(selected)),
        "used_budget": float(used),
        "fast_path": 0.0,
        "forced_high_risk": forced,
    }
