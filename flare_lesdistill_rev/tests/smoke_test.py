"""End-to-end smoke test on tiny synthetic phantoms.

Exercises every component quickly (CPU, seconds): synthetic data -> teacher
training -> ensemble sliding-window inference -> lesion-first cascade ->
uncertainty-gated pseudo-labeling -> distillation step -> metrics -> ONNX export.
This is NOT a benchmark; it only verifies the pipeline runs and shapes line up.
"""
import os
import sys
import tempfile

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from flare_lesdistill.data import PhantomConfig, make_splits
from flare_lesdistill.models import build_model
from flare_lesdistill.losses import SegLoss
from flare_lesdistill.metrics import MetricAccumulator
from flare_lesdistill.cascade import CascadeConfig, LesionFirstCascade, HardNegativeBank
from flare_lesdistill.pseudo_label import PseudoLabelConfig, PseudoLabelStore, generate_pseudo_label
from flare_lesdistill.distill import DistillConfig, Distiller
from flare_lesdistill.deploy import benchmark_latency, count_parameters_mb, export_onnx, deployment_report
from flare_lesdistill.trainer import TrainConfig, Trainer
from flare_lesdistill.utils import seed_everything, get_device, EfficiencyLogger
from torch.utils.data import DataLoader


def main():
    seed_everything(0)
    device = get_device(prefer_cuda=False)  # force CPU for the smoke test
    print(f"device = {device}")

    # tiny phantoms for speed
    cfg = PhantomConfig(shape=(32, 48, 48), num_organs=3)
    NUM_CLASSES = cfg.num_classes               # bg + 3 organs + lesion = 5
    ORGAN_LABELS = [1, 2, 3]
    LESION_LABEL = cfg.resolved_lesion_id()     # = 4
    print(f"num_classes={NUM_CLASSES} organ_labels={ORGAN_LABELS} lesion={LESION_LABEL}")

    splits = make_splits(cfg, n_labeled=4, n_val=2, n_unlabeled=3)
    train_loader = DataLoader(splits["labeled"], batch_size=2, shuffle=True)
    val_loader = DataLoader(splits["val"], batch_size=1, shuffle=False)

    # ---- 1) train two small teachers briefly ----
    print("\n[1] training teachers (few steps)...")
    loss_fn = SegLoss(NUM_CLASSES, lesion_class_id=LESION_LABEL,
                      w_focal=0.5, w_tversky=0.5)
    teachers = []
    for name, preset in [("resenc", "tiny"), ("mednext", "tiny")]:
        model = build_model(name, NUM_CLASSES, preset=preset, deep_supervision=True)
        tc = TrainConfig(max_steps=4, batch_size=2, amp=False, val_every=4,
                         num_classes=NUM_CLASSES, organ_labels=ORGAN_LABELS,
                         lesion_label=LESION_LABEL, patch_size=(32, 48, 48),
                         out_dir=tempfile.mkdtemp(), log_every=2)
        trainer = Trainer(model, loss_fn, tc, device)
        trainer.train(train_loader, val_loader)
        teachers.append(model)
        print(f"   {name} params = {model.num_parameters()/1e6:.2f}M")

    # ---- 2) ensemble cascade inference ----
    print("\n[2] lesion-first cascade...")
    refine = build_model("resenc", NUM_CLASSES, preset="tiny", in_channels=3,
                         deep_supervision=False).to(device)
    ccfg = CascadeConfig(num_classes=NUM_CLASSES, organ_labels=ORGAN_LABELS,
                         lesion_label=LESION_LABEL, patch_size=(32, 48, 48),
                         refine_patch=(16, 24, 24))
    cascade = LesionFirstCascade(teachers, refine, ccfg, device=device)
    logger = EfficiencyLogger()
    hnb = HardNegativeBank()
    batch = next(iter(val_loader))
    out = cascade.run(batch["image"], logger=logger, case_id=batch["case_id"][0])
    print(f"   seg unique={np.unique(out['seg'])} n_candidates={out['n_candidates']} "
          f"used_refine={out['used_refine']}")
    hnb.update_from_case(batch["case_id"][0], out["seg"], batch["label"][0].numpy(), ccfg)
    print(f"   hard negatives banked = {len(hnb)}")
    print(f"   efficiency = {logger.summary()}")

    # ---- 3) metrics ----
    print("\n[3] metrics...")
    acc = MetricAccumulator(ORGAN_LABELS, LESION_LABEL, spacing=cfg.spacing)
    row = acc.add_case(out["seg"], batch["label"][0].numpy(), cfg.spacing)
    print(f"   organ_dice_mean={row.get('organ_dice_mean'):.3f} "
          f"dice_lesion={row.get('dice_lesion')}")
    print(f"   aggregate keys: {len(acc.aggregate())}")

    # ---- 4) uncertainty-gated pseudo-labeling ----
    print("\n[4] pseudo-labeling on unlabeled pool...")
    pcfg = PseudoLabelConfig(num_classes=NUM_CLASSES, organ_labels=ORGAN_LABELS,
                             lesion_label=LESION_LABEL, patch_size=(32, 48, 48))
    store = PseudoLabelStore()
    for ub in DataLoader(splits["unlabeled"], batch_size=1):
        res = generate_pseudo_label(teachers, ub["image"], pcfg, device=device)
        store.put(ub["case_id"][0], res["pseudo_label"], res["ignore_mask"])
        print(f"   {ub['case_id'][0]}: accept_fraction={res['accept_fraction']:.3f}")
    print(f"   pseudo-label store size = {len(store)}")
    lab = store.labels_with_ignore(list(store._store.keys())[0])
    print(f"   labels_with_ignore unique={np.unique(lab)} (should include -1)")

    # ---- 4b) REVISED: component-level uncertainty-gated pseudo-labeling ----
    print("\n[4b] component-level pseudo-labeling (revised, Sec. C2)...")
    from flare_lesdistill.pseudo_label import (ComponentPLConfig,
                                               generate_component_pseudo_label,
                                               ComponentPseudoLabelStore)
    from flare_lesdistill.cascade import anatomy_proximity_prior
    cpl_cfg = ComponentPLConfig(num_classes=NUM_CLASSES, organ_labels=ORGAN_LABELS,
                                lesion_label=LESION_LABEL, patch_size=(32, 48, 48),
                                quorum=1, min_anatomy_frac=0.0)
    cstore = ComponentPseudoLabelStore()
    for ub in DataLoader(splits["unlabeled"], batch_size=1):
        res = generate_component_pseudo_label(teachers, ub["image"], cpl_cfg,
                                              device=device)
        cstore.put(ub["case_id"][0], res["pseudo_label"], res["weight"],
                   res["core_mask"])
        print(f"   {ub['case_id'][0]}: accepted_components={res['n_accepted_components']} "
              f"weight_support={(res['weight']>0).mean():.3f}")
    print(f"   component pseudo-label store size = {len(cstore)}")
    assert res["weight"].max() <= 1.0 and res["weight"].min() >= 0.0

    # ---- 4c) calibration / effectual metrics ----
    print("\n[4c] calibration metrics (effectual head)...")
    from flare_lesdistill.metrics import (expected_calibration_error, brier_score,
                                          conformal_fnr_threshold)
    probs_demo = res["soft_target"]
    conf = probs_demo.max(0).ravel()
    pred = probs_demo.argmax(0).ravel()
    # use the pseudo-label as a stand-in reference (plumbing only)
    ref = res["pseudo_label"].ravel()
    ece = expected_calibration_error(conf, (pred == ref), n_bins=10)
    t_fnr = conformal_fnr_threshold(probs_demo[LESION_LABEL].ravel(),
                                    (ref == LESION_LABEL).ravel(), alpha=0.1)
    print(f"   ECE={ece:.3f}  conformal lesion threshold(alpha=0.1)={t_fnr:.3f}")

    # ---- 5) distillation step ----
    print("\n[5] distillation step...")
    student = build_model("student", NUM_CLASSES, width=16).to(device)
    # infer feature channel dims
    with torch.no_grad():
        student(batch["image"].to(device))
        s_ch = student.features().shape[1]
        teachers[0](batch["image"].to(device))
        t_ch = teachers[0].features().shape[1]
    distiller = Distiller(student, teachers, loss_fn, DistillConfig(),
                          teacher_feat_ch=t_ch, student_feat_ch=s_ch, device=device)
    opt = torch.optim.AdamW(distiller.parameters(), lr=1e-3)
    # revised: per-voxel reliability weight rho_v (1 on labeled batch)
    rho = torch.ones((1,) + tuple(batch["image"].shape[2:]), device=device)
    total, parts = distiller.compute_loss(batch["image"].to(device),
                                          batch["label"].to(device),
                                          reliability=rho)
    total.backward()
    opt.step()
    print(f"   student params = {student.num_parameters()/1e6:.2f}M | loss parts = {parts}")

    # ---- 6) deployment ----
    print("\n[6] deployment (benchmark + ONNX export)...")
    bench = benchmark_latency(student, input_shape=(1, 1, 32, 48, 48), n_iter=3, device=device)
    print(f"   student latency = {bench['latency_ms']:.2f} ms | size = {count_parameters_mb(student):.2f} MB")
    onnx_path = os.path.join(tempfile.mkdtemp(), "student.onnx")
    try:
        export_onnx(student, onnx_path, input_shape=(1, 1, 32, 48, 48))
        print(f"   ONNX exported: {os.path.getsize(onnx_path)} bytes")
    except Exception as e:
        print(f"   ONNX export skipped: {type(e).__name__}: {e}")
    rep = deployment_report(teachers[0], student, input_shape=(1, 1, 32, 48, 48), device=device)
    print(f"   deployment report keys = {list(rep.keys())}")

    print("\n==== SMOKE TEST PASSED ====")


if __name__ == "__main__":
    main()
