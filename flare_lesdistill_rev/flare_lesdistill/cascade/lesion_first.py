"""Lesion-first resource-aware cascade.

Pipeline (paper Section "Method / Lesion-first cascade"):

  Stage 1  Coarse whole-volume model -> organ masks + coarse lesion probability.
  Stage 2  Organ-conditioned lesion *candidate* generation (high recall) from
           coarse lesion prob + organ context + HU + uncertainty.
  Stage 3  High-resolution patch *refinement* network re-segments each candidate
           ROI given (image patch, organ prior, coarse lesion logits).
  Stage 4  Lesion-preserving post-processing + hard-negative bank update.

Design choices that matter for FLARE:
* Candidate recall is deliberately high; false positives are controlled later by
  the refinement net + hard-negative mining, not by deleting small components.
* Post-processing keeps the largest connected component *per organ* but NEVER
  prunes lesion components by a fixed size threshold (small multifocal tumors).
* Case-adaptive compute: easy cases (few/low-uncertainty candidates) skip Stage 3.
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

import torch

from .inference import sliding_window_inference


@dataclasses.dataclass
class CascadeConfig:
    num_classes: int
    organ_labels: List[int]
    lesion_label: int
    patch_size: Tuple[int, int, int] = (64, 96, 96)
    overlap: float = 0.5
    # candidate generation
    cand_prob_thresh: float = 0.30        # low threshold -> high recall
    cand_uncertainty_thresh: float = 0.20  # also propose high-uncertainty voxels
    cand_min_vox: int = 1                  # keep even tiny candidates
    refine_patch: Tuple[int, int, int] = (32, 48, 48)
    refine_margin: int = 6
    max_candidates: int = 512        # safety cap (keep largest-prob candidates)
    # --- revised method (v0.2): budgeted lesion-risk refinement ---
    use_budgeted: bool = True              # use risk-budget schedule (Sec. BLRR)
    budget: float = 50.0                   # per-case refinement budget B
    cost_per_kvox: float = 1.0             # ROI cost model
    tau_r: float = 0.5                     # high-risk safety threshold
    # --- soft anatomy prior + topology-aware post-processing ---
    use_soft_prior: bool = True            # graded A(v) instead of hard organ mask
    boundary_decay_mm: float = 10.0
    spacing: Tuple[float, float, float] = (2.5, 1.5, 1.5)
    # legacy fallback (count-based fast path) when use_budgeted=False
    max_candidates_fast_path: int = 0
    amp: bool = False


# --------------------------------------------------------------------------- #
# Stage 2: candidate generation
# --------------------------------------------------------------------------- #
def generate_lesion_candidates(
    coarse_probs: np.ndarray,       # (C, D, H, W)
    organ_mask: np.ndarray,         # (D, H, W) organ argmax (0=bg)
    uncertainty: Optional[np.ndarray],
    cfg: CascadeConfig,
) -> Tuple[np.ndarray, int]:
    """Return a labeled candidate map and the number of candidates.

    A voxel is a candidate if the coarse lesion probability exceeds a *low*
    threshold OR (it lies inside an organ AND uncertainty is high). This biases
    strongly toward recall; refinement removes false positives.
    """
    if not _HAS_SCIPY:
        raise RuntimeError("SciPy required for candidate generation.")
    lesion_prob = coarse_probs[cfg.lesion_label]
    seed = lesion_prob >= cfg.cand_prob_thresh
    if uncertainty is not None:
        inside_organ = organ_mask > 0
        seed = seed | (inside_organ & (uncertainty >= cfg.cand_uncertainty_thresh)
                       & (lesion_prob >= cfg.cand_prob_thresh * 0.5))
    struct = ndimage.generate_binary_structure(3, 1)
    lab, n = ndimage.label(seed, structure=struct)
    if cfg.cand_min_vox > 1:
        keep = np.zeros_like(lab)
        new_id = 0
        for i in range(1, n + 1):
            comp = lab == i
            if comp.sum() >= cfg.cand_min_vox:
                new_id += 1
                keep[comp] = new_id
        lab, n = keep, new_id
    # safety cap: if too many candidates (e.g. a weak coarse model early in
    # training), keep only the top-``max_candidates`` by mean lesion probability.
    if n > cfg.max_candidates:
        scores = ndimage.mean(lesion_prob, labels=lab, index=range(1, n + 1))
        order = np.argsort(scores)[::-1][: cfg.max_candidates]
        keep_ids = set((order + 1).tolist())
        keep = np.zeros_like(lab)
        new_id = 0
        for i in range(1, n + 1):
            if i in keep_ids:
                new_id += 1
                keep[lab == i] = new_id
        lab, n = keep, new_id
    return lab, int(n)


def candidate_bboxes(cand_map: np.ndarray, margin: int, shape) -> List[Tuple[slice, slice, slice]]:
    """Bounding boxes (with margin) for each candidate component."""
    boxes = []
    if not _HAS_SCIPY:
        return boxes
    slices = ndimage.find_objects(cand_map)
    for sl in slices:
        if sl is None:
            continue
        exp = []
        for s, dim in zip(sl, shape):
            start = max(s.start - margin, 0)
            stop = min(s.stop + margin, dim)
            exp.append(slice(start, stop))
        boxes.append(tuple(exp))
    return boxes


# --------------------------------------------------------------------------- #
# Stage 4: lesion-preserving post-processing
# --------------------------------------------------------------------------- #
def lesion_preserving_postprocess(
    seg: np.ndarray,
    cfg: CascadeConfig,
    keep_largest_organ: bool = True,
) -> np.ndarray:
    """Clean organs by largest-component; keep ALL lesion components.

    This is the key post-processing asymmetry described in the paper: standard
    organ pipelines keep only the largest connected component per organ to remove
    false positives, but applying the same rule to lesions deletes small/multifocal
    tumors and destroys recall. We therefore prune organs only.
    """
    if not _HAS_SCIPY:
        return seg
    out = seg.copy()
    struct = ndimage.generate_binary_structure(3, 1)
    if keep_largest_organ:
        for lab in cfg.organ_labels:
            m = out == lab
            if m.sum() == 0:
                continue
            cc, n = ndimage.label(m, structure=struct)
            if n <= 1:
                continue
            sizes = ndimage.sum(np.ones_like(cc), cc, index=range(1, n + 1))
            largest = int(np.argmax(sizes)) + 1
            # remove non-largest organ components (set to background)
            remove = m & (cc != largest)
            out[remove] = 0
    # lesions are intentionally left untouched
    return out


# --------------------------------------------------------------------------- #
# Hard-negative bank
# --------------------------------------------------------------------------- #
class HardNegativeBank:
    """Collects false-positive lesion ROIs for re-sampling during training.

    During validation/inference on labeled data, predicted lesion components that
    do not overlap any GT lesion are recorded as hard negatives (with their host
    organ and a coarse descriptor). The training sampler can then over-sample
    these regions to teach the refinement net to suppress them. Here we store
    lightweight descriptors (case id, bbox, host organ, size) rather than voxels.
    """

    def __init__(self) -> None:
        self.entries: List[Dict] = []

    def update_from_case(
        self,
        case_id: str,
        pred: np.ndarray,
        gt: Optional[np.ndarray],
        cfg: CascadeConfig,
    ) -> int:
        if not _HAS_SCIPY or gt is None:
            return 0
        struct = ndimage.generate_binary_structure(3, 1)
        pred_les = pred == cfg.lesion_label
        gt_les = gt == cfg.lesion_label
        cc, n = ndimage.label(pred_les, structure=struct)
        added = 0
        slices = ndimage.find_objects(cc)
        for i, sl in enumerate(slices, start=1):
            if sl is None:
                continue
            comp = cc == i
            if (comp & gt_les).sum() == 0:  # no overlap with any GT lesion -> FP
                host = 0
                # host organ = majority organ label around the FP
                organ_vals = pred[sl]
                organ_vals = organ_vals[(organ_vals > 0) & (organ_vals != cfg.lesion_label)]
                if organ_vals.size:
                    host = int(np.bincount(organ_vals).argmax())
                self.entries.append(
                    dict(case_id=case_id, bbox=[(s.start, s.stop) for s in sl],
                         host_organ=host, size=int(comp.sum()))
                )
                added += 1
        return added

    def __len__(self) -> int:
        return len(self.entries)


# --------------------------------------------------------------------------- #
# Orchestrator
# --------------------------------------------------------------------------- #
class LesionFirstCascade:
    """Runs the full lesion-first cascade on a single volume.

    ``coarse_model`` produces organ + coarse lesion probabilities; ``refine_model``
    (optional) re-segments candidate ROIs. If ``refine_model`` is None, the cascade
    degrades gracefully to a single-stage segmentation (useful as an ablation and
    for the fast student, which is single-stage by design).
    """

    def __init__(self, coarse_model, refine_model, cfg: CascadeConfig,
                 device: Optional[torch.device] = None):
        self.coarse = coarse_model
        self.refine = refine_model
        self.cfg = cfg
        self.device = device

    @torch.no_grad()
    def run(self, image: torch.Tensor, logger=None, case_id: str = "case") -> Dict:
        """Run the cascade. Returns seg + budgeted-refinement diagnostics.

        Revised pipeline (v0.2): soft anatomy prior -> soft-gated candidates ->
        budgeted lesion-risk selection -> high-res refinement -> topology-aware
        post-processing.
        """
        from .anatomy import (anatomy_proximity_prior, soft_gated_candidates,
                              topology_aware_postprocess)
        from .budgeted import (BudgetConfig, RiskWeights, score_candidates,
                               select_budgeted)

        cfg = self.cfg
        ctx = logger.case(case_id) if logger is not None else _nullcase()
        with ctx as rec:
            # Stage 1: coarse ensemble pass
            with _stage(logger, rec, "forward"):
                probs, unc = sliding_window_inference(
                    image, self.coarse, cfg.num_classes,
                    patch_size=cfg.patch_size, overlap=cfg.overlap,
                    device=self.device, return_uncertainty=True, amp=cfg.amp,
                )
            probs_np = probs[0].cpu().numpy()
            unc_np = unc[0, 0].cpu().numpy() if unc is not None else np.zeros(probs_np.shape[1:], np.float32)
            seg = probs_np.argmax(0).astype(np.int64)
            organ_mask = seg.copy()
            organ_mask[organ_mask == cfg.lesion_label] = 0
            lesion_prob = probs_np[cfg.lesion_label]

            report = {"fast_path": 1.0, "selected": 0.0, "forced_high_risk": 0.0,
                      "used_budget": 0.0}
            n_cand = 0
            used_refine = False

            if self.refine is not None:
                with _stage(logger, rec, "postprocess"):
                    # soft anatomy prior A(v)
                    if cfg.use_soft_prior:
                        prior = anatomy_proximity_prior(
                            organ_mask, boundary_decay_mm=cfg.boundary_decay_mm,
                            spacing=cfg.spacing)
                        cand_map, n_cand = soft_gated_candidates(
                            lesion_prob, prior, tau=cfg.cand_prob_thresh,
                            min_vox=cfg.cand_min_vox)
                    else:
                        prior = (organ_mask > 0).astype(np.float32)
                        cand_map, n_cand = generate_lesion_candidates(
                            probs_np, organ_mask, unc_np, cfg)

                if cfg.use_budgeted and n_cand > 0:
                    # budgeted lesion-risk refinement (Sec. BLRR)
                    weights = RiskWeights(tau_r=cfg.tau_r)
                    bcfg = BudgetConfig(budget=cfg.budget,
                                        cost_per_kvox=cfg.cost_per_kvox)
                    cands = score_candidates(
                        lesion_prob, unc_np, prior, cand_map, n_cand,
                        weights, bcfg, refine_margin=cfg.refine_margin)
                    selected, report = select_budgeted(cands, weights, bcfg)
                    if selected:
                        used_refine = True
                        with _stage(logger, rec, "forward"):
                            seg = self._refine_selected(image, seg, selected,
                                                        lesion_prob, prior)
                elif n_cand > cfg.max_candidates_fast_path:
                    # legacy count-based fast path (ablation A4)
                    used_refine = True
                    with _stage(logger, rec, "forward"):
                        seg = self._refine_candidates(image, seg, cand_map, probs_np)

            with _stage(logger, rec, "postprocess"):
                seg = topology_aware_postprocess(
                    seg, cfg.organ_labels, cfg.lesion_label)

        return dict(seg=seg, n_candidates=int(n_cand), used_refine=used_refine,
                    uncertainty=unc_np, budget_report=report)

    @torch.no_grad()
    def _refine_selected(self, image, seg, selected, lesion_prob, prior) -> np.ndarray:
        """Refine only the budget-selected ROIs (list of Candidate)."""
        cfg = self.cfg
        img_np = image[0, 0].cpu().numpy()
        min_dim = 16
        for cand in selected:
            box = cand.bbox
            patch_img = img_np[box]
            patch_prior = prior[box]
            patch_coarse = lesion_prob[box]
            inp = np.stack([patch_img, patch_prior, patch_coarse], axis=0)
            pads = []
            for s in inp.shape[1:]:
                deficit = max(min_dim - s, 0)
                lo = deficit // 2
                pads.append((lo, deficit - lo))
            inp_p = np.pad(inp, [(0, 0), pads[0], pads[1], pads[2]], mode="constant")
            inp_t = torch.from_numpy(inp_p[None]).float()
            if self.device is not None:
                inp_t = inp_t.to(self.device)
            out = self.refine(inp_t)
            if isinstance(out, (list, tuple)):
                out = out[0]
            ref = torch.softmax(out.float(), dim=1)[0].cpu().numpy()
            ref_lab = ref.argmax(0)
            d, h, w = inp.shape[1:]
            ref_lab = ref_lab[pads[0][0]:pads[0][0] + d,
                              pads[1][0]:pads[1][0] + h,
                              pads[2][0]:pads[2][0] + w]
            sub = seg[box]
            lesion_here = ref_lab == cfg.lesion_label
            sub[(sub == cfg.lesion_label) & (~lesion_here)] = 0
            # organ-conditioned add relaxed to anatomy prior > 0 (soft prior)
            add = lesion_here & (patch_prior > 0)
            sub[add] = cfg.lesion_label
            seg[box] = sub
        return seg

    @torch.no_grad()
    def _refine_candidates(self, image, seg, cand_map, coarse_probs) -> np.ndarray:
        cfg = self.cfg
        shape = seg.shape
        boxes = candidate_bboxes(cand_map, cfg.refine_margin, shape)
        img_np = image[0, 0].cpu().numpy()
        organ_prior = (seg > 0).astype(np.float32)
        coarse_lesion = coarse_probs[cfg.lesion_label]
        # minimum spatial size so the patch does not collapse below 1 voxel at the
        # bottleneck (3 downsamplings -> need >= 8 per dim; use a safe margin).
        min_dim = 16
        for box in boxes:
            patch_img = img_np[box]
            patch_prior = organ_prior[box]
            patch_coarse = coarse_lesion[box]
            inp = np.stack([patch_img, patch_prior, patch_coarse], axis=0)  # (3, d, h, w)

            # symmetric zero-pad each spatial dim up to min_dim
            pads = []
            for s in inp.shape[1:]:
                deficit = max(min_dim - s, 0)
                lo = deficit // 2
                hi = deficit - lo
                pads.append((lo, hi))
            inp_p = np.pad(inp, [(0, 0), pads[0], pads[1], pads[2]], mode="constant")
            inp_t = torch.from_numpy(inp_p[None]).float()
            if self.device is not None:
                inp_t = inp_t.to(self.device)
            out = self.refine(inp_t)
            if isinstance(out, (list, tuple)):
                out = out[0]
            ref = torch.softmax(out.float(), dim=1)[0].cpu().numpy()
            ref_lab = ref.argmax(0)
            # crop back to the original (unpadded) ROI
            d, h, w = inp.shape[1:]
            ref_lab = ref_lab[pads[0][0]:pads[0][0] + d,
                              pads[1][0]:pads[1][0] + h,
                              pads[2][0]:pads[2][0] + w]
            # write back only lesion vs non-lesion decisions inside the ROI
            sub = seg[box]
            lesion_here = ref_lab == cfg.lesion_label
            sub[(sub == cfg.lesion_label) & (~lesion_here)] = 0  # remove FP
            add = lesion_here & (patch_prior > 0)                # organ-conditioned add
            sub[add] = cfg.lesion_label
            seg[box] = sub
        return seg


# --------------------------------------------------------------------------- #
# small context helpers
# --------------------------------------------------------------------------- #
import contextlib


@contextlib.contextmanager
def _nullcase():
    class _R:  # noqa: D401 - tiny stand-in record
        pass
    yield _R()


@contextlib.contextmanager
def _stage(logger, rec, name):
    if logger is None:
        yield
    else:
        with logger.stage(rec, name):
            yield
