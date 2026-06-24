"""Train a single teacher (ResEnc U-Net or MedNeXt U-Net) on labeled data.

Example
-------
    python scripts/train_teacher.py --config configs/default.yaml \
        --model resenc --preset M --out runs/teacher_resenc
"""
import argparse
import os

from torch.utils.data import DataLoader

from _common import add_common_args, build_splits, class_layout, setup
from flare_lesdistill.models import build_model
from flare_lesdistill.losses import SegLoss
from flare_lesdistill.trainer import TrainConfig, Trainer


def main():
    p = argparse.ArgumentParser(description=__doc__)
    add_common_args(p)
    p.add_argument("--model", choices=["resenc", "mednext"], default="resenc")
    p.add_argument("--preset", type=str, default="M")
    args = p.parse_args()

    ctx = setup(args)
    cfg, device = ctx["cfg"], ctx["device"]
    (splits, pc) = build_splits(cfg)
    num_classes, organ_labels, lesion_label = class_layout(pc)

    tcfg = cfg.get("train", {})
    train_loader = DataLoader(splits["labeled"], batch_size=tcfg.get("batch_size", 2),
                              shuffle=True, num_workers=tcfg.get("num_workers", 0))
    val_loader = DataLoader(splits["val"], batch_size=1, shuffle=False)

    model = build_model(args.model, num_classes, preset=args.preset, deep_supervision=True)
    loss_fn = SegLoss(num_classes, lesion_class_id=lesion_label,
                      w_dice=1.0, w_ce=1.0,
                      w_focal=tcfg.get("w_focal", 0.5),
                      w_tversky=tcfg.get("w_tversky", 0.5),
                      tversky_beta=tcfg.get("tversky_beta", 0.7))
    train_config = TrainConfig(
        max_steps=tcfg.get("max_steps", 200),
        batch_size=tcfg.get("batch_size", 2),
        lr=tcfg.get("lr", 1e-3),
        amp=tcfg.get("amp", True),
        val_every=tcfg.get("val_every", 50),
        num_classes=num_classes,
        organ_labels=organ_labels,
        lesion_label=lesion_label,
        patch_size=tuple(cfg.get("data", {}).get("shape", [64, 96, 96])),
        out_dir=args.out,
    )
    trainer = Trainer(model, loss_fn, train_config, device)
    print(f"Training {args.model}-{args.preset}: {model.num_parameters()/1e6:.2f}M params on {device}")
    trainer.train(train_loader, val_loader)
    print(f"Done. Checkpoints + history in {args.out}")
    print(f"Best: {trainer.best}")


if __name__ == "__main__":
    main()
