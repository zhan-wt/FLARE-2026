"""FLARE-LesDistill: Resource-aware, lesion-first cascade with uncertainty-gated
pseudo-labeling and distillation for fast, robust abdominal CT segmentation.

This package is the *reference implementation* accompanying the paper

    "FLARE-LesDistill: A Resource-Aware Lesion-First Cascade with
     Uncertainty-Gated Pseudo-Labeling and Distillation for Fast and
     Robust Abdominal CT Segmentation."

IMPORTANT -- SCOPE AND HONESTY NOTE
-----------------------------------
The MICCAI FLARE 2026 official data / evaluation code were not available to the
authors at the time of writing. Therefore this repository ships with a fully
self-contained *synthetic* abdominal-CT phantom generator (``flare_lesdistill.data``)
so that every component -- teacher training, lesion-first cascade, uncertainty-gated
pseudo-labeling, and distillation to a fast student -- can be executed end-to-end on
a laptop with no external downloads. All numbers produced by the synthetic harness
are placeholders for pipeline verification only and must NOT be interpreted as real
challenge results. Tables in the paper that depend on real data are explicitly
marked ``TBD``.

When the official FLARE 2026 datasets become available, replace the synthetic
``Dataset`` in ``flare_lesdistill.data`` with a NIfTI-backed dataset (a thin adapter
stub is provided) and re-run the same training / evaluation scripts unchanged.
"""

__version__ = "0.2.0"
__all__ = [
    "models",
    "data",
    "losses",
    "metrics",
    "cascade",
    "pseudo_label",
    "distill",
    "deploy",
    "utils",
]
