"""Distill the teacher ensemble into the fast student.

Trains the student on labeled data (hard GT) + the unlabeled pool (ignore-masked
pseudo-labels), with logit + feature distillation from the frozen teacher ensemble.

Example
-------
    python scripts/distill_student.py --config configs/default.yaml \
        --teachers runs/teacher_resenc/best_organ_dice.pt runs/teacher_mednext/best_organ_dice.pt \
        --models resenc mednext --pseudo runs/pseudo --out runs/student
"""
import argparse
import glob
import os

import numpy as np
import torch
from torch.utils.data import DataLoader

from _common import add_common_args, build_splits, class_layout, setup
from flare_lesdistill.models import build_model
from flare_lesdistill.losses import SegLoss
from flare_lesdistill.distill import DistillConfig, Distiller
from flare_lesdistill.utils import save_json


def _load_pseudo(pseudo_dir):
    store = {}
    for f in glob.glob(os.path.join(pseudo_dir, "*.npz")):
        cid = os.path.splitext(os.path.basename(f))[0]
        d = np.load(f)
        lab = d["pseudo"].astype(np.int64)
        lab[d["ignore"].astype(bool)] = -1
        store[cid] = lab
    return store


def main():
    p = argparse.ArgumentParser(description=__doc__)
    add_common_args(p)
    p.add_argument("--teachers", nargs="+", required=True)
    p.add_argument("--models", nargs="+", required=True)
    p.add_argument("--presets", nargs="+", default=None)
    p.add_argument("--pseudo", type=str, default=None, help="dir of pseudo-label npz")
    p.add_argument("--steps", type=int, default=None)
    args = p.parse_args()

    ctx = setup(args)
    cfg, device = ctx["cfg"], ctx["device"]
    (splits, pc) = build_splits(cfg)
    num_classes, organ_labels, lesion_label = class_layout(pc)
    presets = args.presets or ["M"] * len(args.models)

    # teachers
    teachers = []
    for ckpt, name, preset in zip(args.teachers, args.models, presets):
        m = build_model(name, num_classes, preset=preset, deep_supervision=True).to(device)
        state = torch.load(ckpt, map_location=device)
        m.load_state_dict(state["model"] if "model" in state else state)
        m.eval()
        teachers.append(m)

    # student
    scfg = cfg.get("student", {})
    student = build_model("student", num_classes, width=scfg.get("width", 16)).to(device)

    # feature channel dims
    sample = next(iter(DataLoader(splits["labeled"], batch_size=1)))["image"].to(device)
    with torch.no_grad():
        student(sample); s_ch = student.features().shape[1]
        teachers[0](sample); t_ch = teachers[0].features().shape[1]

    loss_fn = SegLoss(num_classes, lesion_class_id=lesion_label, w_focal=0.5, w_tversky=0.5)
    dcfg = DistillConfig(temperature=scfg.get("temperature", 2.0),
                         w_sup=scfg.get("w_sup", 1.0),
                         w_kd=scfg.get("w_kd", 1.0),
                         w_feat=scfg.get("w_feat", 0.5))
    distiller = Distiller(student, teachers, loss_fn, dcfg,
                          teacher_feat_ch=t_ch, student_feat_ch=s_ch, device=device)
    opt = torch.optim.AdamW(distiller.parameters(), lr=scfg.get("lr", 1e-3), weight_decay=3e-5)

    pseudo_store = _load_pseudo(args.pseudo) if args.pseudo else {}
    labeled_loader = DataLoader(splits["labeled"], batch_size=scfg.get("batch_size", 2), shuffle=True)
    unlabeled_loader = DataLoader(splits["unlabeled"], batch_size=scfg.get("batch_size", 2), shuffle=True)
    max_steps = args.steps or scfg.get("max_steps", 200)

    def cycle(loader):
        while True:
            for b in loader:
                yield b

    lab_gen = cycle(labeled_loader)
    unl_gen = cycle(unlabeled_loader) if pseudo_store else None
    history = []
    for step in range(1, max_steps + 1):
        # alternate labeled (GT) and unlabeled (pseudo) batches
        use_unlabeled = unl_gen is not None and step % 2 == 0
        batch = next(unl_gen) if use_unlabeled else next(lab_gen)
        image = batch["image"].to(device)
        if use_unlabeled:
            labs = []
            for cid in batch["case_id"]:
                pl = pseudo_store.get(cid)
                labs.append(pl if pl is not None else -np.ones(image.shape[2:], dtype=np.int64))
            label = torch.from_numpy(np.stack(labs)).long().to(device)
        else:
            label = batch["label"].to(device)

        opt.zero_grad(set_to_none=True)
        total, parts = distiller.compute_loss(image, label)
        total.backward()
        torch.nn.utils.clip_grad_norm_(distiller.parameters(), 12.0)
        opt.step()
        if step % 25 == 0:
            print(f"[step {step:5d}/{max_steps}] {'(pseudo)' if use_unlabeled else '(label) '} "
                  f"sup={parts['sup']:.3f} kd={parts['kd']:.3f} feat={parts['feat']:.3f}")
            history.append({"step": step, **parts})

    os.makedirs(args.out, exist_ok=True)
    torch.save({"model": student.state_dict()}, os.path.join(args.out, "student.pt"))
    save_json(history, os.path.join(args.out, "distill_history.json"))
    print(f"Saved student to {args.out}/student.pt ({student.num_parameters()/1e6:.2f}M params)")


if __name__ == "__main__":
    main()
