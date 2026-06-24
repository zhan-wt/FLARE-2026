"""Run the entire FLARE-LesDistill pipeline end to end on synthetic data.

This is the single-command demonstration: it trains two small teachers, builds
the lesion-first cascade, generates uncertainty-gated pseudo-labels, distills the
fast student, evaluates, and exports ONNX -- writing all artifacts under --out.

It is intentionally short (small phantoms, few steps) so it finishes quickly on a
CPU. Increase the budget via the config for a real run. NOTE: all metrics are
synthetic placeholders, not challenge results.

Example
-------
    python scripts/run_pipeline.py --config configs/quick.yaml --out runs/demo --cpu
"""
import argparse
import os

import numpy as np
import torch
from torch.utils.data import DataLoader

from _common import add_common_args, build_splits, class_layout, setup
from flare_lesdistill.models import build_model
from flare_lesdistill.losses import SegLoss
from flare_lesdistill.trainer import TrainConfig, Trainer
from flare_lesdistill.cascade import CascadeConfig, LesionFirstCascade
from flare_lesdistill.pseudo_label import PseudoLabelConfig, generate_pseudo_label
from flare_lesdistill.distill import DistillConfig, Distiller
from flare_lesdistill.metrics import MetricAccumulator
from flare_lesdistill.deploy import deployment_report, export_onnx
from flare_lesdistill.utils import EfficiencyLogger, save_json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    add_common_args(p)
    args = p.parse_args()
    ctx = setup(args)
    cfg, device = ctx["cfg"], ctx["device"]
    (splits, pc) = build_splits(cfg)
    num_classes, organ_labels, lesion_label = class_layout(pc)
    patch = tuple(cfg.get("data", {}).get("shape", [64, 96, 96]))
    tcfg = cfg.get("train", {})
    print(f"[pipeline] classes={num_classes} organs={organ_labels} lesion={lesion_label} device={device}")

    loss_fn = SegLoss(num_classes, lesion_class_id=lesion_label, w_focal=0.5, w_tversky=0.5)
    labeled_loader = DataLoader(splits["labeled"], batch_size=tcfg.get("batch_size", 2), shuffle=True)
    val_loader = DataLoader(splits["val"], batch_size=1, shuffle=False)

    # 1) teachers
    teachers = []
    for name, preset in [("resenc", tcfg.get("resenc_preset", "tiny")),
                         ("mednext", tcfg.get("mednext_preset", "tiny"))]:
        m = build_model(name, num_classes, preset=preset, deep_supervision=True)
        tc = TrainConfig(max_steps=tcfg.get("max_steps", 60), batch_size=tcfg.get("batch_size", 2),
                         amp=tcfg.get("amp", False), val_every=tcfg.get("max_steps", 60),
                         num_classes=num_classes, organ_labels=organ_labels,
                         lesion_label=lesion_label, patch_size=patch,
                         out_dir=os.path.join(args.out, f"teacher_{name}"))
        Trainer(m, loss_fn, tc, device).train(labeled_loader, val_loader)
        teachers.append(m)
        print(f"[pipeline] trained teacher {name} ({m.num_parameters()/1e6:.2f}M)")

    # 2) pseudo-labels
    pcfg = PseudoLabelConfig(num_classes=num_classes, organ_labels=organ_labels,
                             lesion_label=lesion_label, patch_size=patch)
    pseudo_store = {}
    for b in DataLoader(splits["unlabeled"], batch_size=1):
        res = generate_pseudo_label(teachers, b["image"], pcfg, device=device)
        lab = res["pseudo_label"].copy(); lab[res["ignore_mask"].astype(bool)] = -1
        pseudo_store[b["case_id"][0]] = lab
    print(f"[pipeline] generated {len(pseudo_store)} pseudo-labels")

    # 3) distillation
    student = build_model("student", num_classes, width=cfg.get("student", {}).get("width", 16)).to(device)
    sample = next(iter(labeled_loader))["image"].to(device)
    with torch.no_grad():
        student(sample); s_ch = student.features().shape[1]
        teachers[0](sample); t_ch = teachers[0].features().shape[1]
    distiller = Distiller(student, teachers, loss_fn, DistillConfig(),
                          teacher_feat_ch=t_ch, student_feat_ch=s_ch, device=device)
    opt = torch.optim.AdamW(distiller.parameters(), lr=1e-3)
    unl = DataLoader(splits["unlabeled"], batch_size=tcfg.get("batch_size", 2), shuffle=True)
    def cyc(l):
        while True:
            for x in l:
                yield x
    lg, ug = cyc(labeled_loader), cyc(unl)
    for step in range(1, cfg.get("student", {}).get("max_steps", 60) + 1):
        use_unl = step % 2 == 0
        b = next(ug) if use_unl else next(lg)
        image = b["image"].to(device)
        if use_unl:
            labs = [pseudo_store.get(c, -np.ones(image.shape[2:], np.int64)) for c in b["case_id"]]
            label = torch.from_numpy(np.stack(labs)).long().to(device)
        else:
            label = b["label"].to(device)
        opt.zero_grad(set_to_none=True)
        total, parts = distiller.compute_loss(image, label)
        total.backward(); opt.step()
    print(f"[pipeline] distilled student ({student.num_parameters()/1e6:.2f}M)")

    # 4) evaluate cascade + student
    ccfg = CascadeConfig(num_classes=num_classes, organ_labels=organ_labels,
                         lesion_label=lesion_label, patch_size=patch)
    refine = build_model("resenc", num_classes, preset="tiny", in_channels=3, deep_supervision=False).to(device)
    results = {}
    for tag, (models, ref) in {
        "ensemble_cascade": (teachers, refine),
        "student_single": ([student], None),
    }.items():
        cascade = LesionFirstCascade(models, ref, ccfg, device=device)
        acc = MetricAccumulator(organ_labels, lesion_label, spacing=pc.spacing)
        logger = EfficiencyLogger()
        for b in val_loader:
            out = cascade.run(b["image"], logger=logger, case_id=b["case_id"][0])
            acc.add_case(out["seg"], b["label"][0].numpy(), tuple(b["spacing"][0].tolist()))
        results[tag] = {"metrics": acc.aggregate(), "efficiency": logger.summary()}
        print(f"[pipeline] evaluated {tag}: "
              f"organ_dice={results[tag]['metrics'].get('organ_dice_mean__mean', float('nan')):.3f}")

    # 5) deploy
    onnx_path = os.path.join(args.out, "student.onnx")
    try:
        export_onnx(student, onnx_path, input_shape=(1, 1, *patch))
    except Exception as e:
        print(f"[pipeline] onnx export skipped: {e}")
    results["deploy"] = deployment_report(teachers[0], student, input_shape=(1, 1, *patch), device=device)

    results["note"] = "All metrics are synthetic placeholders for pipeline verification, not FLARE results."
    save_json(results, os.path.join(args.out, "pipeline_report.json"))
    print(f"[pipeline] DONE. Artifacts in {args.out}/")


if __name__ == "__main__":
    main()
