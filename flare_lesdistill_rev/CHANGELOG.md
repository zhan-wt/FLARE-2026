# Changelog

## v0.2.0 — Peer-review revision

Refactored the method around **two formal contributions** and addressed all ten
items of the method review.

### Added
- `cascade/budgeted.py` — **budgeted lesion-risk refinement** (C1): ROI risk score
  (`score_candidates`), expected-recall map (`expected_recall_gain`), greedy knapsack
  selection under a latency/memory budget with a recall-safety rule
  (`select_budgeted`).
- `cascade/anatomy.py` — **soft anatomy proximity prior** (`anatomy_proximity_prior`,
  `soft_gated_candidates`) replacing the hard organ constraint, and **class-specific
  topology-aware post-processing** (`topology_aware_postprocess`,
  `default_topology_table`) replacing uniform largest-CC pruning (lesions never
  pruned).
- `pseudo_label/component_gated.py` — **component-level uncertainty-gated
  pseudo-labeling** (C2): `generate_component_pseudo_label`,
  `ComponentPseudoLabelStore` with hard-core / soft-boundary targets and per-voxel
  weights `w_v = 1 − entropy`.
- `metrics/seg_metrics.py` — calibration / effectual metrics:
  `expected_calibration_error`, `brier_score`, `conformal_fnr_threshold`.
- `distill/kd.py` — `multiteacher_feature_distillation` (per-teacher, per-scale,
  stop-gradient).
- Unit tests for every new component; smoke-test sections [4b], [4c] for the new
  paths; `--component` flag in `scripts/make_pseudo_labels.py`.

### Changed
- `cascade/lesion_first.py` — `run()` now uses soft prior → soft-gated candidates →
  budgeted risk selection → `_refine_selected` → topology-aware post-processing;
  legacy count-based fast path kept for ablation A4. Returns a `budget_report`.
- `distill/kd.py` — `logit_distillation_loss` now uses `(p+ε)^(1/T)` softening
  (no `log 0`) and a per-voxel reliability weight `ρ_v` averaged over effective
  support; feature distillation detaches the teacher (stop-gradient).
- Deployment: INT8 acceptance gated by a small-lesion-recall guardrail.

### Notes
- No fabricated results: all real-data metrics remain `TBD`; the synthetic harness
  validates plumbing only. A license-aware external validation plan is documented.

## v0.1.0
- Initial reference implementation (teacher ensemble, lesion-first cascade,
  uncertainty-gated pseudo-labeling, distillation, INT8 export, synthetic harness).
