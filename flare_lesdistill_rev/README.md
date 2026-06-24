# FLARE-LesDistill

Reference implementation for

> **FLARE-LesDistill: Budgeted Lesion-Risk Refinement and Component-Level
> Uncertainty-Gated Distillation for Fast and Robust Abdominal CT Lesion
> Segmentation.**

A resource-aware pipeline for abdominal CT **organ + pan-cancer (lesion)**
segmentation, targeting the *Fast, Low-resource, Accurate, Robust, Effectual*
(FLARE) criteria. It combines a strong CNN **teacher ensemble**, a **lesion-first
cascade** that spends compute where lesions are, **uncertainty-gated
pseudo-labeling** to exploit unlabeled data, and **distillation** into a single
**fast student** that is exported for accelerated INT8 deployment.

> ### ⚠️ Honesty / scope note
> The official **MICCAI FLARE 2026** data and evaluation code were not available
> to us at the time of writing. To keep the entire pipeline runnable and testable
> with no downloads, this repo ships a **synthetic abdominal-CT phantom generator**.
> **Every number produced by the synthetic harness is a placeholder for pipeline
> verification only and is NOT a challenge result.** Tables in the paper that
> depend on real data are marked `TBD`. When the real data is released, swap in the
> NIfTI adapter (`flare_lesdistill.data.NiftiCTDataset`) and re-run the same scripts
> unchanged.

---

## What's new in v0.2 (revised method)

This release refactors the system around **two formal contributions** (the rest is
supporting implementation):

1. **Budgeted lesion-risk refinement** (`flare_lesdistill.cascade.budgeted`).
   Refinement ROIs are chosen by **expected recall gain under an explicit
   latency/memory budget** (a 0/1 knapsack solved greedily), replacing the unsafe
   "refine only if there are more than *k* candidates" rule. A **recall-safety
   guarantee** always refines the highest-risk ROI whenever a high-risk candidate
   exists, so the one or two small lesions that most need refinement are never
   skipped. The ROI risk score uses `max` + `top-q mean` probability + boundary
   entropy + anatomy proximity − incompactness (never the unstable mean lesion
   probability).

2. **Component-level uncertainty-gated pseudo-labeling**
   (`flare_lesdistill.pseudo_label.component_gated`). Lesion pseudo-labels are
   accepted/weighted at the **connected-component** level under a **soft teacher
   quorum** and an **anatomy proximity prior**, instead of per-voxel strict
   agreement. Accepted components get a **hard target on the core**, a **soft target
   on the boundary**, and a per-voxel weight `w_v = 1 − entropy`; rejected regions
   get weight 0 (the ignore case). Teacher disagreement becomes a *training weight*,
   not a binary veto, preserving small lesions.

Supporting upgrades:

- **Soft anatomy prior** (`cascade.anatomy.anatomy_proximity_prior`) replaces the
  hard "lesions inside organs only" constraint with a graded `A(v)∈[0,1]`
  (inside-organ → near-boundary decay → intra-abdominal → air).
- **Class-specific topology-aware post-processing**
  (`cascade.anatomy.topology_aware_postprocess`): largest-CC only for solid organs,
  per-side for paired organs, top-k for tubular structures, conservative for small
  organs, and **no fixed-size pruning for lesions**.
- **Stabilized, reliability-weighted distillation** (`distill.kd`): teacher softened
  via `(p+ε)^(1/T)` (no `log 0`), per-voxel reliability weight `ρ_v`, averaged over
  effective support; **per-teacher, per-scale feature distillation with
  stop-gradient** for heterogeneous teachers.
- **Calibration / effectual metrics** (`metrics`): ECE, Brier score, and a conformal
  lesion threshold that controls the false-negative rate (guaranteed sensitivity).
- **INT8 small-lesion-recall guardrail** documented in `deploy`.

---

## Installation

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# For real-scale GPU training, install a CUDA build of torch from pytorch.org.
```

The synthetic harness runs on **CPU**. A GPU (target: **NVIDIA A800 80GB**) is
recommended only for real-scale teacher training.

## Quick start (end-to-end, minutes on CPU)

```bash
python scripts/run_pipeline.py --config configs/quick.yaml --out runs/demo --cpu
```

This trains two small teachers, builds the lesion-first cascade, generates
uncertainty-gated pseudo-labels, distills the fast student, evaluates, and exports
ONNX -- writing all artifacts (checkpoints, JSON reports, `student.onnx`) under
`runs/demo/`.

## Step-by-step

```bash
# 1) Train teachers (ResEnc U-Net and MedNeXt U-Net)
python scripts/train_teacher.py --model resenc  --preset M --out runs/teacher_resenc
python scripts/train_teacher.py --model mednext --preset B --out runs/teacher_mednext

# 2) Uncertainty-gated pseudo-labels for the unlabeled pool
python scripts/make_pseudo_labels.py \
    --teachers runs/teacher_resenc/best_organ_dice.pt runs/teacher_mednext/best_organ_dice.pt \
    --models resenc mednext --out runs/pseudo

# 3) Distill the teacher ensemble into the fast student
python scripts/distill_student.py \
    --teachers runs/teacher_resenc/best_organ_dice.pt runs/teacher_mednext/best_organ_dice.pt \
    --models resenc mednext --pseudo runs/pseudo --out runs/student

# 4) Evaluate (full lesion-first cascade with the teacher ensemble)
python scripts/run_cascade.py \
    --coarse runs/teacher_resenc/best_organ_dice.pt runs/teacher_mednext/best_organ_dice.pt \
    --coarse-models resenc mednext --out runs/eval_cascade

# 5) Export ONNX + deployment report for the fast student
python scripts/export_deploy.py --student runs/student/student.pt --out runs/deploy
```

## Tests

```bash
pytest tests/test_components.py -v     # fast unit tests (seconds)
python tests/smoke_test.py             # full end-to-end smoke test
```

---

## Method overview

| Stage | Module | What it does |
|-------|--------|--------------|
| Teacher ensemble | `models/` (`ResEncUNet`, `MedNeXtUNet`) | Strong CNN upper bound; representation diversity (residual encoder + ConvNeXt/GRN blocks), deep supervision. |
| Lesion-first cascade | `cascade/` | Coarse organ/lesion pass → organ-conditioned **high-recall** lesion candidates (gated by probability + uncertainty) → high-res patch **refinement** with hard-negative mining → **lesion-preserving** post-processing. Case-adaptive compute skips refinement on easy cases. |
| Uncertainty-gated pseudo-labeling | `pseudo_label/` | Teacher-ensemble pseudo-labels filtered by confidence, **ensemble agreement**, entropy, and **anatomy constraints**, producing an **ignore mask**. A lower confidence bar for lesions preserves small-lesion recall. |
| Distillation | `distill/` | Frozen teacher ensemble → fast student via **logit KD** (temperature KL) + **feature KD** (projected MSE) + supervised loss (GT or ignore-masked pseudo-labels). |
| Deployment | `deploy/` | AMP/latency benchmarking, **ONNX export** (dynamic spatial axes), and an **INT8 TensorRT** post-training-quantization calibrator scaffold (unlabeled calibration set). |
| Metrics | `metrics/` | FLARE-style organ **DSC/NSD/HD95**, lesion **DSC**, **lesion-wise recall**, **small-lesion recall**, FP/case, volume error -- with NaN-aware aggregation. |
| Efficiency | `utils/EfficiencyLogger` | Per-case latency breakdown + peak GPU memory (FLARE resource scoring). |

### Design choices worth highlighting
- **Lesion-preserving post-processing.** Organs are cleaned by keeping the largest
  connected component; **lesions are never pruned by a fixed size threshold**,
  because that destroys recall on small / multifocal tumors.
- **Recall-first candidates.** Candidate generation is deliberately high-recall;
  false positives are removed downstream by the refinement net + hard-negative
  mining, not by deleting small components.
- **Ignore masks over loss re-weighting.** Low-confidence pseudo-label voxels are
  *ignored* (label `-1`) rather than trusted, which is more stable than globally
  up-weighting tumors.

## Repository layout

```
flare_lesdistill/
  data/         synthetic phantom generator + real NIfTI adapter stub
  models/       ResEnc U-Net, MedNeXt U-Net, fast student, shared blocks (GRN, etc.)
  losses/       Dice / CE / Focal / Tversky / Focal-Tversky + compound SegLoss
  metrics/      DSC, NSD, HD95, lesion detection metrics, NaN-aware accumulator
  cascade/      sliding-window inference, lesion-first cascade, hard-negative bank
  pseudo_label/ uncertainty-gated pseudo-labeling with anatomy constraints
  distill/      logit + feature knowledge distillation
  deploy/       ONNX export, latency benchmark, INT8 calibrator scaffold
  utils/        seeding, config I/O, efficiency logging
  trainer.py    AMP + deep-supervision + ignore-mask trainer
configs/        default.yaml (real-scale), quick.yaml (CPU demo)
scripts/        train_teacher / make_pseudo_labels / distill_student /
                run_cascade / export_deploy / run_pipeline
tests/          unit tests + end-to-end smoke test
```

## Using real FLARE data

1. Implement `flare_lesdistill.data.NiftiCTDataset` (a documented stub) with NIfTI
   loading + nnU-Net-style preprocessing (resample to target spacing, orientation
   fix, HU window, foreground crop).
2. Point the `data` section of the config at it.
3. Run the same scripts. Increase `max_steps` and use `--preset L`/`XL` teachers on
   the A800.

## License & citation

Research/demonstration code. If the FLARE 2026 challenge data is used, follow the
challenge's data-usage terms. A `CITATION`/BibTeX entry should be added once the
paper has a venue/DOI.
