"""Generic supervised trainer used for teachers, the refinement net, and the
from-scratch student baseline.

Features:
* AMP (autocast + GradScaler) on CUDA.
* Deep-supervision-aware loss (delegated to :class:`SegLoss`).
* Ignore-index support so the *same* trainer handles pseudo-labels.
* Metric-aware checkpoint selection: tracks best organ Dice, best lesion Dice,
  and best small-lesion recall separately (the paper keeps multiple checkpoints
  because a single "best overall" hides lesion regressions).
"""
from __future__ import annotations

import dataclasses
import os
from typing import Callable, Dict, List, Optional

import numpy as np
import torch
from torch.utils.data import DataLoader

from .cascade.inference import sliding_window_inference
from .metrics.seg_metrics import MetricAccumulator
from .utils.common import save_json


@dataclasses.dataclass
class TrainConfig:
    max_steps: int = 200
    batch_size: int = 2
    lr: float = 1e-3
    weight_decay: float = 3e-5
    amp: bool = True
    val_every: int = 50
    num_classes: int = 6
    organ_labels: Optional[List[int]] = None
    lesion_label: Optional[int] = None
    patch_size: tuple = (64, 96, 96)
    overlap: float = 0.5
    grad_clip: float = 12.0
    out_dir: str = "runs/exp"
    log_every: int = 25


class Trainer:
    def __init__(self, model, loss_fn, cfg: TrainConfig, device: torch.device):
        self.model = model.to(device)
        self.loss_fn = loss_fn
        self.cfg = cfg
        self.device = device
        self.opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr,
                                     weight_decay=cfg.weight_decay)
        use_amp = cfg.amp and device.type == "cuda"
        try:
            self.scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
        except (AttributeError, TypeError):  # older torch
            self.scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
        self.history: List[Dict] = []
        self.best: Dict[str, float] = {}
        os.makedirs(cfg.out_dir, exist_ok=True)

    def _infinite(self, loader: DataLoader):
        while True:
            for batch in loader:
                yield batch

    def train(self, train_loader: DataLoader, val_loader: Optional[DataLoader] = None):
        cfg = self.cfg
        gen = self._infinite(train_loader)
        self.model.train()
        for step in range(1, cfg.max_steps + 1):
            batch = next(gen)
            image = batch["image"].to(self.device)
            label = batch["label"].to(self.device)
            self.opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=self.device.type,
                                enabled=cfg.amp and self.device.type == "cuda",
                                dtype=torch.float16):
                out = self.model(image)
                loss = self.loss_fn(out, label)
            self.scaler.scale(loss).backward()
            if cfg.grad_clip > 0:
                self.scaler.unscale_(self.opt)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), cfg.grad_clip)
            self.scaler.step(self.opt)
            self.scaler.update()

            if step % cfg.log_every == 0:
                print(f"[step {step:5d}/{cfg.max_steps}] loss={float(loss):.4f}")
            if val_loader is not None and step % cfg.val_every == 0:
                metrics = self.validate(val_loader)
                metrics["step"] = step
                self.history.append(metrics)
                self._update_checkpoints(metrics)
                self.model.train()
        save_json(self.history, os.path.join(cfg.out_dir, "train_history.json"))
        return self.history

    @torch.no_grad()
    def validate(self, val_loader: DataLoader) -> Dict[str, float]:
        cfg = self.cfg
        self.model.eval()
        organ_labels = cfg.organ_labels or list(range(1, cfg.num_classes - 1))
        acc = MetricAccumulator(organ_labels, cfg.lesion_label, spacing=(2.5, 1.5, 1.5))
        for batch in val_loader:
            image = batch["image"]
            label = batch["label"][0].numpy()
            spacing = tuple(batch["spacing"][0].tolist()) if "spacing" in batch else (2.5, 1.5, 1.5)
            probs, _ = sliding_window_inference(
                image, self.model, cfg.num_classes, patch_size=cfg.patch_size,
                overlap=cfg.overlap, device=self.device, amp=cfg.amp,
            )
            pred = probs[0].argmax(0).cpu().numpy()
            acc.add_case(pred, label, spacing)
        agg = acc.aggregate()
        # surface a few headline scalars
        out = {
            "organ_dice": agg.get("organ_dice_mean__mean", float("nan")),
        }
        if "dice_lesion__mean" in agg:
            out["lesion_dice"] = agg["dice_lesion__mean"]
        if "small_lesion_recall__mean" in agg:
            out["small_lesion_recall"] = agg["small_lesion_recall__mean"]
        if "lesion_recall__mean" in agg:
            out["lesion_recall"] = agg["lesion_recall__mean"]
        return out

    def _update_checkpoints(self, metrics: Dict[str, float]) -> None:
        cfg = self.cfg
        tracked = {
            "best_organ_dice": ("organ_dice", "max"),
            "best_lesion_dice": ("lesion_dice", "max"),
            "best_small_lesion_recall": ("small_lesion_recall", "max"),
        }
        for ckpt_name, (key, mode) in tracked.items():
            if key not in metrics or np.isnan(metrics[key]):
                continue
            cur = metrics[key]
            prev = self.best.get(ckpt_name, -np.inf if mode == "max" else np.inf)
            better = cur > prev if mode == "max" else cur < prev
            if better:
                self.best[ckpt_name] = cur
                torch.save(
                    {"model": self.model.state_dict(), "metric": cur, "key": key},
                    os.path.join(cfg.out_dir, f"{ckpt_name}.pt"),
                )
