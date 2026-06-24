"""Generate uncertainty-gated pseudo-labels for the unlabeled pool.

Loads one or more trained teachers, runs the ensemble over the unlabeled split,
and writes pseudo-labels + ignore masks into a store (here, an .npz per case).

Example
-------
    python scripts/make_pseudo_labels.py --config configs/default.yaml \
        --teachers runs/teacher_resenc/best_organ_dice.pt runs/teacher_mednext/best_organ_dice.pt \
        --models resenc mednext --out runs/pseudo
"""
import argparse
import os

import numpy as np
import torch
from torch.utils.data import DataLoader

from _common import add_common_args, build_splits, class_layout, setup
from flare_lesdistill.models import build_model
from flare_lesdistill.pseudo_label import (PseudoLabelConfig, generate_pseudo_label,
    ComponentPLConfig, generate_component_pseudo_label, ComponentPseudoLabelStore)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    add_common_args(p)
    p.add_argument("--teachers", nargs="+", required=True, help="checkpoint paths")
    p.add_argument("--models", nargs="+", required=True, help="model names matching --teachers")
    p.add_argument("--presets", nargs="+", default=None)
    p.add_argument("--component", action="store_true",
                   help="use revised component-level pseudo-labeling (Sec. C2)")
    args = p.parse_args()

    ctx = setup(args)
    cfg, device = ctx["cfg"], ctx["device"]
    (splits, pc) = build_splits(cfg)
    num_classes, organ_labels, lesion_label = class_layout(pc)
    presets = args.presets or ["M"] * len(args.models)

    teachers = []
    for ckpt, name, preset in zip(args.teachers, args.models, presets):
        m = build_model(name, num_classes, preset=preset, deep_supervision=True).to(device)
        state = torch.load(ckpt, map_location=device)
        m.load_state_dict(state["model"] if "model" in state else state)
        m.eval()
        teachers.append(m)
    print(f"Loaded {len(teachers)} teacher(s).")

    pcfg = PseudoLabelConfig(
        num_classes=num_classes, organ_labels=organ_labels, lesion_label=lesion_label,
        tau_conf=cfg.get("pseudo", {}).get("tau_conf", 0.90),
        tau_entropy=cfg.get("pseudo", {}).get("tau_entropy", 0.35),
        tau_lesion_conf=cfg.get("pseudo", {}).get("tau_lesion_conf", 0.60),
        patch_size=tuple(cfg.get("data", {}).get("shape", [64, 96, 96])),
    )
    os.makedirs(args.out, exist_ok=True)
    fractions = []
    loader = DataLoader(splits["unlabeled"], batch_size=1, shuffle=False)

    if args.component:
        # revised component-level pseudo-labeling (Sec. C2)
        cpl = ComponentPLConfig(
            num_classes=num_classes, organ_labels=organ_labels,
            lesion_label=lesion_label,
            patch_size=tuple(cfg.get("data", {}).get("shape", [64, 96, 96])),
            quorum=cfg.get("pseudo", {}).get("quorum", 1),
        )
        for batch in loader:
            res = generate_component_pseudo_label(teachers, batch["image"], cpl,
                                                  device=device)
            cid = batch["case_id"][0]
            np.savez_compressed(os.path.join(args.out, f"{cid}.npz"),
                                pseudo=res["pseudo_label"].astype(np.int16),
                                weight=res["weight"].astype(np.float32),
                                core=res["core_mask"].astype(np.uint8))
            fractions.append((res["weight"] > 0).mean())
            print(f"  {cid}: accepted_components={res['n_accepted_components']} "
                  f"weight_support={(res['weight']>0).mean():.3f}")
        print(f"Wrote {len(fractions)} component pseudo-labels to {args.out}. "
              f"mean weighted-support={np.mean(fractions):.3f}")
        return

    for batch in loader:
        res = generate_pseudo_label(teachers, batch["image"], pcfg, device=device)
        cid = batch["case_id"][0]
        np.savez_compressed(os.path.join(args.out, f"{cid}.npz"),
                            pseudo=res["pseudo_label"].astype(np.int16),
                            ignore=res["ignore_mask"].astype(np.uint8))
        fractions.append(res["accept_fraction"])
        print(f"  {cid}: accept_fraction={res['accept_fraction']:.3f}")
    print(f"Wrote {len(fractions)} pseudo-labels to {args.out}. "
          f"mean accept_fraction={np.mean(fractions):.3f}")


if __name__ == "__main__":
    main()
