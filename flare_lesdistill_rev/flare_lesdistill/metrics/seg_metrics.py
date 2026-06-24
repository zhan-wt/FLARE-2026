"""Evaluation metrics mirroring the FLARE challenge scoring.

Organ-level: Dice (DSC), Normalized Surface Dice (NSD), 95% Hausdorff (HD95).
Lesion-level: lesion-wise recall (instance detection), false positives per case,
small-lesion recall (by volume bin), and absolute volume error.

The surface metrics use a morphological surface extraction and Euclidean distance
transform. SciPy is used when available (fast, exact); a NumPy fallback keeps the
module importable without SciPy, though only Dice/volume metrics are supported
there. Real FLARE evaluation should use the official scripts when released; these
implementations are for development and the synthetic harness.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np

try:
    from scipy import ndimage
    from scipy.ndimage import distance_transform_edt, label as cc_label

    _HAS_SCIPY = True
except Exception:  # pragma: no cover
    _HAS_SCIPY = False


# --------------------------------------------------------------------------- #
# Overlap metrics
# --------------------------------------------------------------------------- #
def dice_score(pred: np.ndarray, gt: np.ndarray, label: int) -> float:
    p = pred == label
    g = gt == label
    denom = p.sum() + g.sum()
    if denom == 0:
        return float("nan")  # class absent in both -> undefined, excluded in mean
    return float(2.0 * (p & g).sum() / denom)


def volume_error(pred: np.ndarray, gt: np.ndarray, label: int,
                 spacing: Tuple[float, float, float]) -> float:
    """Absolute volume error in mL for a class."""
    vox_ml = float(np.prod(spacing)) / 1000.0
    vp = (pred == label).sum() * vox_ml
    vg = (gt == label).sum() * vox_ml
    return float(abs(vp - vg))


# --------------------------------------------------------------------------- #
# Surface metrics
# --------------------------------------------------------------------------- #
def _surface_distances(p: np.ndarray, g: np.ndarray,
                       spacing: Tuple[float, float, float]):
    if not _HAS_SCIPY:
        raise RuntimeError("SciPy required for surface metrics (NSD/HD95).")
    if p.sum() == 0 or g.sum() == 0:
        return None
    # surface voxels = foreground minus eroded foreground
    struct = ndimage.generate_binary_structure(3, 1)
    p_surf = p ^ ndimage.binary_erosion(p, struct, border_value=0)
    g_surf = g ^ ndimage.binary_erosion(g, struct, border_value=0)
    dt_g = distance_transform_edt(~g_surf, sampling=spacing)
    dt_p = distance_transform_edt(~p_surf, sampling=spacing)
    d_pg = dt_g[p_surf]   # pred surface -> gt surface
    d_gp = dt_p[g_surf]   # gt surface -> pred surface
    return d_pg, d_gp


def nsd_score(pred: np.ndarray, gt: np.ndarray, label: int,
              spacing: Tuple[float, float, float], tol_mm: float = 1.0) -> float:
    """Normalized Surface Dice at tolerance ``tol_mm``."""
    p = pred == label
    g = gt == label
    if p.sum() == 0 and g.sum() == 0:
        return float("nan")
    sd = _surface_distances(p, g, spacing)
    if sd is None:
        return 0.0
    d_pg, d_gp = sd
    n = (d_pg <= tol_mm).sum() + (d_gp <= tol_mm).sum()
    d = d_pg.size + d_gp.size
    return float(n / (d + 1e-6))


def hd95_score(pred: np.ndarray, gt: np.ndarray, label: int,
               spacing: Tuple[float, float, float]) -> float:
    p = pred == label
    g = gt == label
    if p.sum() == 0 or g.sum() == 0:
        return float("nan")
    sd = _surface_distances(p, g, spacing)
    if sd is None:
        return float("nan")
    d_pg, d_gp = sd
    alld = np.concatenate([d_pg, d_gp])
    return float(np.percentile(alld, 95))


# --------------------------------------------------------------------------- #
# Lesion (instance) metrics
# --------------------------------------------------------------------------- #
def lesion_instances(mask: np.ndarray) -> Tuple[np.ndarray, int]:
    """Connected-component labeling of a binary lesion mask."""
    if not _HAS_SCIPY:
        raise RuntimeError("SciPy required for lesion instance metrics.")
    struct = ndimage.generate_binary_structure(3, 1)
    lab, n = cc_label(mask, structure=struct)
    return lab, int(n)


def lesion_detection_metrics(
    pred: np.ndarray,
    gt: np.ndarray,
    lesion_label: int,
    spacing: Tuple[float, float, float],
    iou_thresh: float = 0.1,
    small_max_ml: float = 0.5,
) -> Dict[str, float]:
    """Lesion-wise recall, FP/case, and small-lesion recall.

    A GT lesion instance counts as detected if any predicted lesion instance
    overlaps it with IoU >= ``iou_thresh`` (a lenient detection criterion suited
    to small tumors, following FLARE-style lesion evaluation). Small lesions are
    those with GT volume <= ``small_max_ml`` mL.
    """
    pred_les = pred == lesion_label
    gt_les = gt == lesion_label
    vox_ml = float(np.prod(spacing)) / 1000.0

    out = dict(
        lesion_recall=float("nan"),
        small_lesion_recall=float("nan"),
        fp_per_case=0.0,
        n_gt_lesions=0.0,
        n_pred_lesions=0.0,
    )
    if gt_les.sum() == 0 and pred_les.sum() == 0:
        return out

    pred_lab, n_pred = lesion_instances(pred_les)
    gt_lab, n_gt = lesion_instances(gt_les)
    out["n_gt_lesions"] = float(n_gt)
    out["n_pred_lesions"] = float(n_pred)

    detected = 0
    detected_small = 0
    n_small = 0
    matched_pred = set()
    for gi in range(1, n_gt + 1):
        g_inst = gt_lab == gi
        g_vol = g_inst.sum() * vox_ml
        is_small = g_vol <= small_max_ml
        n_small += int(is_small)
        best_iou = 0.0
        best_pred = -1
        # only test predicted instances that touch this GT instance
        cand = np.unique(pred_lab[g_inst])
        for pi in cand[cand > 0]:
            p_inst = pred_lab == pi
            inter = (p_inst & g_inst).sum()
            union = (p_inst | g_inst).sum()
            iou = inter / (union + 1e-6)
            if iou > best_iou:
                best_iou = iou
                best_pred = int(pi)
        if best_iou >= iou_thresh:
            detected += 1
            matched_pred.add(best_pred)
            if is_small:
                detected_small += 1

    # false positives = predicted instances that matched no GT instance
    fp = 0
    for pi in range(1, n_pred + 1):
        if pi in matched_pred:
            continue
        # does this predicted instance overlap ANY gt lesion enough?
        p_inst = pred_lab == pi
        if (p_inst & gt_les).sum() == 0:
            fp += 1
        else:
            # overlaps some gt but below thresh for its best match -> count soft FP
            cand = np.unique(gt_lab[p_inst])
            matched = False
            for gi in cand[cand > 0]:
                g_inst = gt_lab == gi
                inter = (p_inst & g_inst).sum()
                union = (p_inst | g_inst).sum()
                if inter / (union + 1e-6) >= iou_thresh:
                    matched = True
                    break
            if not matched:
                fp += 1

    if n_gt > 0:
        out["lesion_recall"] = detected / n_gt
    if n_small > 0:
        out["small_lesion_recall"] = detected_small / n_small
    out["fp_per_case"] = float(fp)
    return out


# --------------------------------------------------------------------------- #
# Aggregation over a dataset
# --------------------------------------------------------------------------- #
class MetricAccumulator:
    """Accumulate per-case metrics and report means that ignore NaNs.

    NaN handling matters: a class absent in both pred and GT yields an undefined
    Dice, which must be *excluded* (not counted as 0) -- otherwise organ means
    are unfairly penalized, a well-known FLARE evaluation subtlety.
    """

    def __init__(self, organ_labels: List[int], lesion_label: Optional[int],
                 spacing: Tuple[float, float, float]):
        self.organ_labels = organ_labels
        self.lesion_label = lesion_label
        self.spacing = spacing
        self._rows: List[Dict[str, float]] = []

    def add_case(self, pred: np.ndarray, gt: np.ndarray,
                 spacing: Optional[Tuple[float, float, float]] = None) -> Dict[str, float]:
        sp = spacing or self.spacing
        row: Dict[str, float] = {}
        organ_dice, organ_nsd, organ_hd95 = [], [], []
        for lab in self.organ_labels:
            d = dice_score(pred, gt, lab)
            row[f"dice_organ_{lab}"] = d
            if not np.isnan(d):
                organ_dice.append(d)
            if _HAS_SCIPY:
                nsd = nsd_score(pred, gt, lab, sp)
                hd = hd95_score(pred, gt, lab, sp)
                row[f"nsd_organ_{lab}"] = nsd
                row[f"hd95_organ_{lab}"] = hd
                if not np.isnan(nsd):
                    organ_nsd.append(nsd)
                if not np.isnan(hd):
                    organ_hd95.append(hd)
        row["organ_dice_mean"] = float(np.mean(organ_dice)) if organ_dice else float("nan")
        if organ_nsd:
            row["organ_nsd_mean"] = float(np.mean(organ_nsd))
        if organ_hd95:
            row["organ_hd95_mean"] = float(np.mean(organ_hd95))

        if self.lesion_label is not None:
            row["dice_lesion"] = dice_score(pred, gt, self.lesion_label)
            row["volerr_lesion_ml"] = volume_error(pred, gt, self.lesion_label, sp)
            if _HAS_SCIPY:
                row["nsd_lesion"] = nsd_score(pred, gt, self.lesion_label, sp)
                det = lesion_detection_metrics(pred, gt, self.lesion_label, sp)
                row.update(det)
        self._rows.append(row)
        return row

    def aggregate(self) -> Dict[str, float]:
        if not self._rows:
            return {}
        keys = set().union(*[r.keys() for r in self._rows])
        out: Dict[str, float] = {}
        for k in sorted(keys):
            vals = np.array([r.get(k, np.nan) for r in self._rows], dtype=np.float64)
            vals = vals[~np.isnan(vals)]
            if vals.size:
                out[f"{k}__mean"] = float(vals.mean())
                out[f"{k}__std"] = float(vals.std())
        return out

    @property
    def rows(self) -> List[Dict[str, float]]:
        return self._rows


# --------------------------------------------------------------------------- #
# Calibration / quality-control metrics (revised "effectual" head)
# --------------------------------------------------------------------------- #
def expected_calibration_error(confidences: np.ndarray, correct: np.ndarray,
                               n_bins: int = 15) -> float:
    """Expected Calibration Error (ECE).

    ``confidences`` in [0,1] are the predicted top-class probabilities; ``correct``
    is a boolean array of whether each prediction was correct. Returns the
    bin-weighted gap between average confidence and accuracy.
    """
    confidences = np.asarray(confidences, dtype=np.float64).ravel()
    correct = np.asarray(correct, dtype=np.float64).ravel()
    if confidences.size == 0:
        return float("nan")
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = confidences.size
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        m = (confidences > lo) & (confidences <= hi) if i > 0 else (confidences >= lo) & (confidences <= hi)
        if not m.any():
            continue
        acc = correct[m].mean()
        conf = confidences[m].mean()
        ece += (m.sum() / n) * abs(acc - conf)
    return float(ece)


def brier_score(probs: np.ndarray, onehot: np.ndarray) -> float:
    """Multi-class Brier score = mean squared error between probs and one-hot GT.

    ``probs`` and ``onehot`` are (C, ...) arrays. Lower is better.
    """
    probs = np.asarray(probs, dtype=np.float64)
    onehot = np.asarray(onehot, dtype=np.float64)
    return float(((probs - onehot) ** 2).sum(axis=0).mean())


def conformal_fnr_threshold(cal_lesion_probs, cal_lesion_labels,
                            alpha: float = 0.1) -> float:
    """Calibrate a lesion operating threshold controlling the false-negative rate.

    Given calibration lesion probabilities and binary lesion labels (lists over
    components or voxels), return the largest threshold ``t`` such that the
    empirical FNR at ``t`` does not exceed ``alpha`` (i.e. sensitivity >= 1-alpha),
    a simple conformal-style risk-control calibration. Returns a probability in
    [0,1].
    """
    probs = np.asarray(cal_lesion_probs, dtype=np.float64).ravel()
    labels = np.asarray(cal_lesion_labels, dtype=bool).ravel()
    pos = probs[labels]
    if pos.size == 0:
        return 0.0
    # FNR(t) = fraction of positives with prob < t; want FNR <= alpha
    # -> t = the alpha-quantile of positive probabilities
    t = float(np.quantile(pos, alpha))
    return float(np.clip(t, 0.0, 1.0))
