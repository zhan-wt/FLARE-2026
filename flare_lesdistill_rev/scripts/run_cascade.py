"""Evaluate a model (single, ensemble, or full cascade) on the validation split.

Reports FLARE-style metrics (organ DSC/NSD/HD95, lesion DSC, lesion-wise recall,
small-lesion recall, FP/case) and efficiency (latency, peak GPU memory).

Example
-------
    # full lesion-first cascade with two teachers + refinement net
    python scripts/run_cascade.py --config configs/default.yaml \
        --coarse runs/teacher_resenc/best_organ_dice.pt runs/teacher_mednext/best_organ_dice.pt \
        --coarse-models resenc mednext --out runs/eval_cascade

    # single fast student (no cascade)
    python scripts/run_cascade.py --config configs/default.yaml \
        --coarse runs/student/student.pt --coarse-models student --single --out runs/eval_student
"""
import argparse
import os

import numpy as np
import torch
from torch.utils.data import DataLoader

from _common import add_common_args, build_splits, class_layout, setup
from flare_lesdistill.models import build_model
from flare_lesdistill.cascade import CascadeConfig, LesionFirstCascade, HardNegativeBank
from flare_lesdistill.metrics import MetricAccumulator
from flare_lesdistill.utils import EfficiencyLogger, save_json


def _load(name, ckpt, num_classes, preset, device, in_channels=1, ds=True):
    m = build_model(name, num_classes, preset=preset, in_channels=in_channels,
                    deep_supervision=ds) if name != "student" else \
        build_model(name, num_classes, in_channels=in_channels)
    m = m.to(device)
    state = torch.load(ckpt, map_location=device)
    m.load_state_dict(state["model"] if "model" in state else state)
    m.eval()
    return m


def main():
    p = argparse.ArgumentParser(description=__doc__)
    add_common_args(p)
    p.add_argument("--coarse", nargs="+", required=True, help="coarse/ensemble checkpoints")
    p.add_argument("--coarse-models", nargs="+", required=True)
    p.add_argument("--coarse-presets", nargs="+", default=None)
    p.add_argument("--refine", type=str, default=None, help="refinement net checkpoint")
    p.add_argument("--single", action="store_true", help="single-stage (no lesion refinement)")
    args = p.parse_args()

    ctx = setup(args)
    cfg, device = ctx["cfg"], ctx["device"]
    (splits, pc) = build_splits(cfg)
    num_classes, organ_labels, lesion_label = class_layout(pc)
    presets = args.coarse_presets or ["M"] * len(args.coarse_models)

    coarse = [_load(n, c, num_classes, pr, device)
              for n, c, pr in zip(args.coarse_models, args.coarse, presets)]
    refine = None
    if args.refine and not args.single:
        refine = _load("resenc", args.refine, num_classes, "tiny", device, in_channels=3, ds=False)

    ccfg = CascadeConfig(
        num_classes=num_classes, organ_labels=organ_labels, lesion_label=lesion_label,
        patch_size=tuple(cfg.get("data", {}).get("shape", [64, 96, 96])),
        amp=cfg.get("eval", {}).get("amp", True),
    )
    cascade = LesionFirstCascade(coarse, None if args.single else refine, ccfg, device=device)

    acc = MetricAccumulator(organ_labels, lesion_label, spacing=pc.spacing)
    logger = EfficiencyLogger()
    hnb = HardNegativeBank()
    val_loader = DataLoader(splits["val"], batch_size=1, shuffle=False)
    for batch in val_loader:
        gt = batch["label"][0].numpy()
        spacing = tuple(batch["spacing"][0].tolist())
        out = cascade.run(batch["image"], logger=logger, case_id=batch["case_id"][0])
        acc.add_case(out["seg"], gt, spacing)
        hnb.update_from_case(batch["case_id"][0], out["seg"], gt, ccfg)

    agg = acc.aggregate()
    eff = logger.summary()
    report = {"metrics": agg, "efficiency": eff, "n_hard_negatives": len(hnb),
              "note": "Synthetic-data placeholders. Real FLARE numbers are TBD."}
    os.makedirs(args.out, exist_ok=True)
    save_json(report, os.path.join(args.out, "eval_report.json"))
    print("=== Headline metrics (synthetic placeholders) ===")
    for k in ["organ_dice_mean__mean", "dice_lesion__mean", "lesion_recall__mean",
              "small_lesion_recall__mean", "fp_per_case__mean"]:
        if k in agg:
            print(f"  {k} = {agg[k]:.4f}")
    print(f"  latency_mean_s = {eff.get('total_s_mean', float('nan')):.3f}")
    print(f"Saved full report to {args.out}/eval_report.json")


if __name__ == "__main__":
    main()
