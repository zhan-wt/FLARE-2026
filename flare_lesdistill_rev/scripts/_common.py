"""Shared helpers for the command-line scripts.

All scripts read a single YAML config (see ``configs/default.yaml``) so that the
labeled/unlabeled split, model presets, class layout, and training budget stay
consistent across stages. When the real FLARE data is available, point the data
section at the NIfTI adapter instead of the synthetic generator -- nothing else
changes.
"""
from __future__ import annotations

import argparse
import os
import sys
from typing import Dict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from flare_lesdistill.data import PhantomConfig, make_splits
from flare_lesdistill.utils import load_config, seed_everything, get_device


def add_common_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--out", type=str, default="runs/exp")
    parser.add_argument("--cpu", action="store_true", help="force CPU")
    parser.add_argument("--seed", type=int, default=1234)


def setup(args) -> Dict:
    seed_everything(args.seed)
    cfg = load_config(args.config)
    device = get_device(prefer_cuda=not args.cpu)
    os.makedirs(args.out, exist_ok=True)
    return {"cfg": cfg, "device": device}


def build_phantom_cfg(cfg: Dict) -> PhantomConfig:
    d = cfg.get("data", {})
    pc = PhantomConfig(
        shape=tuple(d.get("shape", [64, 96, 96])),
        spacing=tuple(d.get("spacing", [2.5, 1.5, 1.5])),
        num_organs=d.get("num_organs", 4),
    )
    return pc


def build_splits(cfg: Dict):
    d = cfg.get("data", {})
    pc = build_phantom_cfg(cfg)
    return make_splits(
        pc,
        n_labeled=d.get("n_labeled", 24),
        n_val=d.get("n_val", 8),
        n_unlabeled=d.get("n_unlabeled", 48),
    ), pc


def class_layout(pc: PhantomConfig):
    organ_labels = list(range(1, pc.num_organs + 1))
    lesion_label = pc.resolved_lesion_id()
    return pc.num_classes, organ_labels, lesion_label
