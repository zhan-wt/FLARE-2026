"""Knowledge distillation from the teacher ensemble to the fast student.

Two complementary objectives (paper Section "Distillation to a fast student"):

* **Logit KD** -- KL divergence between temperature-softened student and
  (soft) teacher-ensemble class distributions.
* **Feature KD** -- L2 between projected student decoder features and teacher
  decoder features (channel dimensions are matched by a 1x1 projection).

The total student objective is

    L = w_sup * SegLoss(student, hard_label)
      + w_kd  * T^2 * KL(student_T || teacher_T)
      + w_feat* MSE(proj(student_feat), teacher_feat)

where the hard label is the ground truth on labeled data or the (ignore-masked)
pseudo-label on unlabeled data. ``T`` is the distillation temperature.
"""
from __future__ import annotations

import dataclasses
from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclasses.dataclass
class DistillConfig:
    temperature: float = 2.0
    w_sup: float = 1.0
    w_kd: float = 1.0
    w_feat: float = 0.5


class FeatureProjector(nn.Module):
    """1x1 conv to match student feature channels to teacher feature channels."""

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.proj = nn.Conv3d(in_ch, out_ch, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)


def logit_distillation_loss(student_logits: torch.Tensor,
                            teacher_probs: torch.Tensor,
                            temperature: float,
                            reliability: Optional[torch.Tensor] = None,
                            eps: float = 1e-6) -> torch.Tensor:
    """Stabilized, reliability-weighted per-voxel KD (paper Eqs. qstab, kd).

    The teacher soft target is formed in a numerically stable way by softening the
    *probabilities* directly,

        q_T = normalize_c( (p_T + eps)^(1/T) ),

    which avoids the ``log 0`` instability of softening via ``log p / T``. The loss
    is a per-voxel reliability-weighted KL averaged over its effective support:

        L_KD = sum_v rho_v T^2 KL(q_T(v) || softmax(z_S(v)/T)) / (sum_v rho_v + eps),

    where ``reliability`` is rho_v in [0,1] (1 on labeled voxels, the pseudo-label
    weight w_v on unlabeled voxels). If ``reliability`` is None, all voxels are
    weighted equally (rho_v = 1), recovering the plain per-voxel KD.
    """
    T = temperature
    s_log = F.log_softmax(student_logits / T, dim=1)            # (N, C, D, H, W)
    # stabilized teacher softening on probabilities (Eq. qstab)
    t_pow = (teacher_probs.clamp_min(0.0) + eps) ** (1.0 / T)
    t_soft = t_pow / t_pow.sum(dim=1, keepdim=True).clamp_min(eps)
    # per-voxel KL: sum over class channel
    kl_map = (t_soft * (torch.log(t_soft + eps) - s_log)).sum(dim=1)  # (N, D, H, W)
    if reliability is None:
        return kl_map.mean() * (T * T)
    rho = reliability
    if rho.dim() == kl_map.dim() + 1 and rho.shape[1] == 1:
        rho = rho[:, 0]
    num = (rho * kl_map).sum()
    den = rho.sum().clamp_min(eps)
    return (num / den) * (T * T)


def feature_distillation_loss(student_feat: torch.Tensor,
                              teacher_feat: torch.Tensor,
                              projector: "FeatureProjector",
                              stop_grad: bool = True) -> torch.Tensor:
    """L2 between projected student features and (stop-gradient) teacher features.

    Student features are trilinearly resized to the teacher's spatial size before
    matching (paper Eq. feat). ``stop_grad`` detaches the teacher side.
    """
    s = projector(student_feat)
    if s.shape[2:] != teacher_feat.shape[2:]:
        s = F.interpolate(s, size=teacher_feat.shape[2:], mode="trilinear",
                          align_corners=False)
    tf = teacher_feat.detach() if stop_grad else teacher_feat
    return F.mse_loss(s, tf)


def multiteacher_feature_distillation(
    student_feats: List[torch.Tensor],
    teacher_feats_per_teacher: List[List[torch.Tensor]],
    projectors: "nn.ModuleList",
    scale_weights: Optional[List[float]] = None,
) -> torch.Tensor:
    """Per-teacher, per-scale feature distillation with stop-gradient (Eq. feat).

    ``student_feats`` is a list over scales; ``teacher_feats_per_teacher`` is a list
    over teachers, each a list over the same scales; ``projectors`` is a flat
    ModuleList indexed by (scale, teacher). Each teacher is matched separately
    (never averaged), addressing heterogeneous teacher feature semantics.
    """
    n_scales = len(student_feats)
    n_teachers = len(teacher_feats_per_teacher)
    if scale_weights is None:
        # weight coarse scales more (they are more reliable)
        scale_weights = [1.0 / (2 ** i) for i in range(n_scales)]
    total = student_feats[0].new_zeros(())
    pidx = 0
    for l in range(n_scales):
        for m in range(n_teachers):
            proj = projectors[pidx]
            pidx += 1
            total = total + scale_weights[l] * feature_distillation_loss(
                student_feats[l], teacher_feats_per_teacher[m][l], proj,
                stop_grad=True)
    return total


class Distiller:
    """Bundles the student, teacher(s), projector, and the combined objective.

    The teacher(s) are frozen. ``seg_loss`` is a :class:`SegLoss` instance used
    for the supervised term (it natively handles the ignore index for pseudo
    labels).
    """

    def __init__(self, student: nn.Module, teachers, seg_loss,
                 cfg: DistillConfig, teacher_feat_ch: int, student_feat_ch: int,
                 device: Optional[torch.device] = None):
        self.student = student
        self.teachers = teachers if isinstance(teachers, (list, tuple)) else [teachers]
        for t in self.teachers:
            t.eval()
            for p in t.parameters():
                p.requires_grad_(False)
        self.seg_loss = seg_loss
        self.cfg = cfg
        self.projector = FeatureProjector(student_feat_ch, teacher_feat_ch)
        if device is not None:
            self.projector = self.projector.to(device)
        self.device = device

    def parameters(self):
        """Trainable params = student + projector."""
        return list(self.student.parameters()) + list(self.projector.parameters())

    @torch.no_grad()
    def _teacher_forward(self, image: torch.Tensor):
        probs = None
        feat_accum = None
        for t in self.teachers:
            out = t(image)
            if isinstance(out, (list, tuple)):
                out = out[0]
            p = torch.softmax(out.float(), dim=1)
            probs = p if probs is None else probs + p
            f = t.features()
            feat_accum = f if feat_accum is None else feat_accum + f
        probs = probs / len(self.teachers)
        feat = feat_accum / len(self.teachers)
        return probs, feat

    def compute_loss(self, image: torch.Tensor, hard_label: torch.Tensor,
                     reliability: Optional[torch.Tensor] = None):
        """Return ``(total_loss, parts_dict)`` for one batch.

        ``reliability`` is the per-voxel weight rho_v (paper Eq. kd): pass 1 on
        labeled batches and the pseudo-label weight w_v on unlabeled batches. If
        None, KD is unweighted.
        """
        cfg = self.cfg
        self.student.train()
        s_out = self.student(image)
        s_logits = s_out[0] if isinstance(s_out, (list, tuple)) else s_out
        s_feat = self.student.features()

        teacher_probs, teacher_feat = self._teacher_forward(image)

        # supervised term (hard GT or ignore-masked pseudo-label)
        l_sup = self.seg_loss(s_out, hard_label)
        # logit KD (stabilized + reliability-weighted)
        l_kd = logit_distillation_loss(s_logits, teacher_probs, cfg.temperature,
                                       reliability=reliability)
        # feature KD (stop-gradient on teacher)
        l_feat = feature_distillation_loss(s_feat, teacher_feat, self.projector,
                                           stop_grad=True)

        total = cfg.w_sup * l_sup + cfg.w_kd * l_kd + cfg.w_feat * l_feat
        parts = dict(sup=float(l_sup.detach()), kd=float(l_kd.detach()),
                     feat=float(l_feat.detach()), total=float(total.detach()))
        return total, parts
