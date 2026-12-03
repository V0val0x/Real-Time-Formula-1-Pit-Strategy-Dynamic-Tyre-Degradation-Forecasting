# Phase II — Pair A Workspace (Human-Only)

White-box investigation: **"What did the model learn?"**
Continuing directly from Phase I findings (zero-label shortcut, race-specific errors,
driver flag question, compound cliff question).

- **Pair:** Kirill Zaitsev & Daniel Vuksan
- **Protocol:** this pair conducts Phase II **without Generative AI** — no AI-assisted
  analysis or code generation. IDE completion and reading official library
  documentation are allowed.
- **Rule:** shared core (`src/`, `data/`, `scripts/`) is not modified. Retrained
  models are written to `artifacts/` (git-ignored); the original
  `src/models/trained_tyre_model.joblib` is never overwritten.

## Scripts

| Script | Task | Hypotheses | Main outputs |
|---|---|---|---|
| `k_model_inventory.py` | K1 — model anatomy sanity check | all (prerequisite) | `model_inventory.md` |
| `k_global_importance.py` | K2 — impurity + permutation importance, per group | H1, H2, H3 | `figures/fig_k2_permutation_groups.png` |
| `k_pdp_ice.py` | K3 — partial dependence + ICE curves | H2, H3, H4 | `figures/fig_k3_*.png` |
| `k_tree_census.py` | K4 — split usage/thresholds across all trees | H1, H2, H4 | `figures/fig_k4_*.png` |
| `k_surrogate.py` | K5 — shallow surrogate tree + plain-language rules | all | `figures/fig_k5_surrogate_tree.png` |
| `d_reproduce_baseline.py` | D1 — reproduce reported training | H1 baseline | `artifacts/baseline_retrained.joblib`, `d1_baseline_report.md` |
| `d_ablation_zero_labels.py` | D2 — retrain without zero-label rows | **H1 headline** | `figures/fig_d2_*.png` |
| `d_ablation_drop_flags.py` | D3 — retrain without the three flags | H1, H2 | `figures/fig_d3_importance_shift.png` |
| `d_ablation_driver_flag.py` | D4 — retrain without `IsVerstappen` | H3 | `figures/fig_d4_driver_ablation.png` |
| `d_race_replay_fixed_model.py` | D5 (stretch) — race replay with fixed model | strategy impact | `figures/fig_d5_race_replay_comparison.png` |
| `common.py` | D0 — shared data-loading conventions (single source of truth) | — | — |

## Conventions

- `common.py` holds the agreed feature order (from K1) and the Phase I clean-filter
  logic, so K-scripts and D-scripts cannot drift apart on definitions.
- Every figure is reproducible by running its script from the repository root.
- Verdicts on H1–H4 are consolidated in `pair_a_findings.md` (joint document).

*This file is updated as scripts are implemented (run instructions will be added per script).*
