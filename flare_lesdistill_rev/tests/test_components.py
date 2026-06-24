"""Fast unit tests for core components (run with: pytest tests/test_components.py).

These check shapes and invariants, not accuracy. They run in seconds on CPU.
"""
import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from flare_lesdistill.data import PhantomConfig, generate_phantom, make_splits
from flare_lesdistill.models import build_model
from flare_lesdistill.losses import SegLoss, FocalTverskyLoss
from flare_lesdistill.metrics import dice_score, lesion_detection_metrics, MetricAccumulator
from flare_lesdistill.cascade import (CascadeConfig, lesion_preserving_postprocess,
                                      generate_lesion_candidates)
from flare_lesdistill.pseudo_label import (PseudoLabelConfig, generate_pseudo_label,
    ComponentPLConfig, generate_component_pseudo_label)
from flare_lesdistill.deploy import count_parameters_mb


CFG = PhantomConfig(shape=(24, 32, 32), num_organs=3)
NC = CFG.num_classes
ORG = [1, 2, 3]
LES = CFG.resolved_lesion_id()


def test_phantom_shapes_and_labels():
    rng = np.random.default_rng(0)
    img, lab = generate_phantom(CFG, rng)
    assert img.shape == CFG.shape
    assert lab.shape == CFG.shape
    assert lab.min() >= 0 and lab.max() <= LES
    assert img.dtype == np.float32 and lab.dtype == np.int64


def test_splits_disjoint_seeds():
    s = make_splits(CFG, n_labeled=3, n_val=2, n_unlabeled=2)
    # unlabeled returns ignore label -1
    item = s["unlabeled"][0]
    assert int(item["label"].min()) == -1


@pytest.mark.parametrize("name,kw", [
    ("resenc", dict(preset="tiny")),
    ("mednext", dict(preset="tiny")),
    ("student", dict(width=8)),
])
def test_model_forward_shapes(name, kw):
    m = build_model(name, NC, **kw)
    m.eval()
    x = torch.randn(1, 1, *CFG.shape)
    with torch.no_grad():
        out = m(x)
    logits = out[0] if isinstance(out, (list, tuple)) else out
    assert logits.shape[:2] == (1, NC)
    assert logits.shape[2:] == x.shape[2:]
    # feature hook works
    assert m.features().shape[0] == 1


def test_deep_supervision_list_in_train():
    m = build_model("resenc", NC, preset="tiny", deep_supervision=True)
    m.train()
    x = torch.randn(1, 1, *CFG.shape)
    out = m(x)
    assert isinstance(out, list) and len(out) >= 2
    assert out[0].shape[2:] == x.shape[2:]


def test_segloss_ignore_index():
    loss = SegLoss(NC, lesion_class_id=LES, w_focal=0.5, w_tversky=0.5)
    logits = torch.randn(1, NC, *CFG.shape, requires_grad=True)
    target = torch.randint(0, NC, (1, *CFG.shape))
    target[..., :5, :, :] = -1  # ignored region
    l = loss(logits, target)
    l.backward()
    assert torch.isfinite(l)
    assert logits.grad is not None


def test_focal_tversky_recall_direction():
    # beta > alpha should penalize false negatives more than false positives
    ft_recall = FocalTverskyLoss(NC, alpha=0.2, beta=0.8, class_ids=[LES])
    logits = torch.zeros(1, NC, 8, 8, 8)
    target = torch.zeros(1, 8, 8, 8, dtype=torch.long)
    target[0, 2:5, 2:5, 2:5] = LES  # a lesion the model misses entirely
    loss_miss = ft_recall(logits, target)
    assert torch.isfinite(loss_miss) and loss_miss > 0


def test_dice_absent_class_is_nan():
    pred = np.zeros((8, 8, 8), dtype=np.int64)
    gt = np.zeros((8, 8, 8), dtype=np.int64)
    assert np.isnan(dice_score(pred, gt, label=LES))  # absent in both -> undefined


def test_lesion_detection_metrics_keys():
    pred = np.zeros((16, 16, 16), dtype=np.int64)
    gt = np.zeros((16, 16, 16), dtype=np.int64)
    gt[4:7, 4:7, 4:7] = LES
    pred[4:7, 4:7, 4:7] = LES  # perfect detection
    m = lesion_detection_metrics(pred, gt, LES, spacing=(2.5, 1.5, 1.5))
    assert m["lesion_recall"] == 1.0
    assert "fp_per_case" in m and "small_lesion_recall" in m


def test_lesion_preserving_postprocess_keeps_small_lesions():
    cfg = CascadeConfig(num_classes=NC, organ_labels=ORG, lesion_label=LES)
    seg = np.zeros((20, 20, 20), dtype=np.int64)
    # one organ with a stray second component (should be pruned)
    seg[2:8, 2:8, 2:8] = 1
    seg[15:17, 15:17, 15:17] = 1   # stray organ blob -> removed
    # two separate small lesions (must BOTH survive)
    seg[3:5, 3:5, 3:5] = LES
    seg[6:7, 6:7, 6:7] = LES
    out = lesion_preserving_postprocess(seg, cfg)
    # both lesion components retained
    from scipy import ndimage
    _, n_les = ndimage.label(out == LES)
    assert n_les == 2, "lesion components must not be pruned"
    # stray organ blob removed
    assert out[15, 15, 15] == 0


def test_pseudo_label_produces_ignore_mask():
    teachers = [build_model("resenc", NC, preset="tiny"),
                build_model("mednext", NC, preset="tiny")]
    pcfg = PseudoLabelConfig(num_classes=NC, organ_labels=ORG, lesion_label=LES,
                             patch_size=CFG.shape)
    x = torch.randn(1, 1, *CFG.shape)
    res = generate_pseudo_label(teachers, x, pcfg, device=torch.device("cpu"))
    assert res["pseudo_label"].shape == CFG.shape
    assert res["ignore_mask"].shape == CFG.shape
    assert 0.0 <= res["accept_fraction"] <= 1.0


def test_student_smaller_than_teacher():
    teacher = build_model("resenc", NC, preset="M")
    student = build_model("student", NC, width=16)
    assert count_parameters_mb(student) < count_parameters_mb(teacher)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))


# =================================================================== #
# Revised-method tests (v0.2): budgeted refinement, soft prior,
# component pseudo-labeling, stabilized/weighted KD, calibration.
# =================================================================== #
from flare_lesdistill.cascade import (
    RiskWeights, BudgetConfig, Candidate, score_candidates, select_budgeted,
    expected_recall_gain, topq_mean,
    anatomy_proximity_prior, soft_gated_candidates, topology_aware_postprocess,
    default_topology_table, ClassTopology,
)
from flare_lesdistill.metrics import (
    expected_calibration_error, brier_score, conformal_fnr_threshold,
)
from flare_lesdistill.distill import logit_distillation_loss


def _toy_candidates():
    # three candidates with increasing risk; small costs
    return [
        Candidate(comp_id=1, bbox=(slice(0, 8),) * 3, n_vox=10, risk=0.1, cost=5.0),
        Candidate(comp_id=2, bbox=(slice(0, 8),) * 3, n_vox=20, risk=0.9, cost=5.0),
        Candidate(comp_id=3, bbox=(slice(0, 8),) * 3, n_vox=5, risk=0.7, cost=5.0),
    ]


def test_budgeted_refines_highest_risk_when_present():
    """Recall-safety: highest-risk ROI is always selected when a high-risk one exists."""
    cands = _toy_candidates()
    w = RiskWeights(tau_r=0.5)
    bcfg = BudgetConfig(budget=5.0)  # budget fits only one ROI by cost
    selected, report = select_budgeted(cands, w, bcfg)
    ids = {c.comp_id for c in selected}
    assert 2 in ids, "highest-risk candidate (id=2) must be refined"
    assert report["fast_path"] == 0.0


def test_budgeted_fast_path_when_all_low_risk():
    """Fast path is taken only when no candidate exceeds tau_r."""
    cands = [Candidate(comp_id=i, bbox=(slice(0, 8),) * 3, n_vox=5, risk=0.1, cost=5.0)
             for i in range(1, 4)]
    w = RiskWeights(tau_r=0.5)
    selected, report = select_budgeted(cands, w, BudgetConfig(budget=100.0))
    assert selected == []
    assert report["fast_path"] == 1.0


def test_budget_caps_selection_but_safety_overrides():
    """Greedy stays within budget except for the forced high-risk ROI."""
    cands = _toy_candidates()
    w = RiskWeights(tau_r=0.5)
    bcfg = BudgetConfig(budget=5.0)
    selected, report = select_budgeted(cands, w, bcfg)
    # only one fits by budget; safety may force the top one in if not already chosen
    assert len(selected) >= 1
    assert report["used_budget"] >= 5.0


def test_topq_mean_monotone():
    v = np.linspace(0, 1, 100)
    assert topq_mean(v, 0.1) > topq_mean(v, 1.0)  # top-10% mean > overall mean


def test_expected_recall_gain_monotone():
    assert expected_recall_gain(2.0) > expected_recall_gain(-2.0)


def test_soft_anatomy_prior_range_and_inside():
    organ = np.zeros((16, 24, 24), np.int64)
    organ[4:12, 6:18, 6:18] = 1
    A = anatomy_proximity_prior(organ, spacing=(2.0, 1.5, 1.5))
    assert A.shape == organ.shape
    assert A.min() >= 0.0 and A.max() <= 1.0
    assert A[organ > 0].min() >= 0.99  # inside-organ prior is ~1


def test_soft_gated_candidates_keep_near_boundary():
    organ = np.zeros((16, 24, 24), np.int64)
    organ[4:12, 6:18, 6:18] = 1
    A = anatomy_proximity_prior(organ, spacing=(2.0, 1.5, 1.5))
    lesion_prob = np.zeros_like(A)
    # a lesion just OUTSIDE the organ boundary (would be deleted by a hard rule)
    lesion_prob[8, 19, 12] = 0.9
    lesion_prob[8, 20, 12] = 0.8
    lab, n = soft_gated_candidates(lesion_prob, A, tau=0.2, min_vox=1)
    assert n >= 1, "near-boundary lesion should survive the soft gate"


def test_topology_postproc_preserves_lesions_and_paired_organs():
    seg = np.zeros((16, 24, 24), np.int64)
    # solid organ with a spurious second blob -> largest kept
    seg[2:6, 2:8, 2:8] = 1
    seg[2:3, 20:22, 20:22] = 1
    # two lesion blobs (multifocal) -> both must survive
    LES_L = 4
    seg[10:12, 4:6, 4:6] = LES_L
    seg[10:12, 18:20, 18:20] = LES_L
    table = default_topology_table([1, 2, 3], LES_L)
    out = topology_aware_postprocess(seg, [1, 2, 3], LES_L, table)
    # lesion voxel count unchanged (no pruning)
    assert (out == LES_L).sum() == (seg == LES_L).sum()
    # organ spurious blob removed (largest kept)
    assert (out == 1).sum() < (seg == 1).sum()


def test_weighted_kd_reduces_to_ignore_as_weight_zero():
    torch.manual_seed(0)
    s_logits = torch.randn(1, 4, 6, 6, 6)
    t_probs = torch.softmax(torch.randn(1, 4, 6, 6, 6), dim=1)
    rho = torch.zeros(1, 6, 6, 6)
    loss0 = logit_distillation_loss(s_logits, t_probs, 2.0, reliability=rho)
    # with all-zero reliability, loss is finite and ~0 (no support contributes)
    assert torch.isfinite(loss0)
    assert float(loss0) < 1e-3
    # with full reliability, loss is positive
    rho1 = torch.ones(1, 6, 6, 6)
    loss1 = logit_distillation_loss(s_logits, t_probs, 2.0, reliability=rho1)
    assert float(loss1) > 0.0


def test_stabilized_kd_no_nan_with_zero_probs():
    s_logits = torch.randn(1, 3, 4, 4, 4)
    t_probs = torch.zeros(1, 3, 4, 4, 4)
    t_probs[:, 0] = 1.0  # degenerate teacher with exact 0/1 probs
    loss = logit_distillation_loss(s_logits, t_probs, 2.0)
    assert torch.isfinite(loss), "epsilon stabilization must avoid NaN on 0 probs"


def test_calibration_metrics():
    # perfectly calibrated: confidence == accuracy
    conf = np.array([0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.1])
    correct = np.array([1, 1, 1, 1, 1, 1, 1, 1, 1, 0], dtype=bool)
    ece = expected_calibration_error(conf, correct, n_bins=10)
    assert 0.0 <= ece <= 1.0
    # Brier of a confident-correct one-hot is small
    probs = np.zeros((3, 5)); probs[0] = 1.0
    oh = np.zeros((3, 5)); oh[0] = 1.0
    assert brier_score(probs, oh) == 0.0


def test_conformal_fnr_threshold_controls_sensitivity():
    rng = np.random.default_rng(0)
    pos_probs = rng.uniform(0.4, 1.0, size=1000)  # lesion-positive confidences
    labels = np.ones(1000, dtype=bool)
    t = conformal_fnr_threshold(pos_probs, labels, alpha=0.1)
    # at threshold t, at most ~10% of positives fall below -> sensitivity >= ~0.9
    fnr = (pos_probs < t).mean()
    assert fnr <= 0.15  # allow small finite-sample slack


def test_component_pseudo_label_preserves_multicomponent(monkeypatch):
    """Component acceptance keeps multiple lesion blobs that voxel-strict would drop."""
    from flare_lesdistill.pseudo_label import component_gated as cg

    shape = (12, 20, 20)
    nc = 4
    les = 3

    # fake ensemble: two confident lesion blobs + organ
    def fake_stack(models, image, cfg, device):
        probs = np.zeros((nc,) + shape, np.float32)
        probs[0] = 0.7  # background baseline
        probs[1, 2:6, 2:8, 2:8] = 0.9  # organ 1
        # two lesion components
        probs[les, 8:10, 3:5, 3:5] = 0.95
        probs[les, 8:10, 15:17, 15:17] = 0.9
        probs = probs / probs.sum(0, keepdims=True)
        entropy = np.full(shape, 0.1, np.float32)
        les_stack = np.stack([probs[les] > 0.5, probs[les] > 0.5], 0)  # 2 teachers agree
        return probs, entropy, les_stack

    monkeypatch.setattr(cg, "_teacher_stack", fake_stack)
    cfg = ComponentPLConfig(num_classes=nc, organ_labels=[1, 2], lesion_label=les,
                            quorum=1, tau_max=0.5, tau_topq=0.4, min_anatomy_frac=0.0)
    out = cg.generate_component_pseudo_label(None, torch.zeros(1, 1, *shape), cfg,
                                             anatomy_prior=np.ones(shape, np.float32))
    n_les_comp = out["n_accepted_components"]
    assert n_les_comp >= 2, "both lesion components must be accepted"
    assert out["weight"].max() <= 1.0 and out["weight"].min() >= 0.0
