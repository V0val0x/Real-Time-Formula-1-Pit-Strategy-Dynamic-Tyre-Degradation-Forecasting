"""
K4 — Tree-split census across all estimators — Pair A (human-only), Phase II white-box analysis.

Research question: What did the model learn?
Hypotheses: H1 (flag shortcut made visible), H2 (TrackTemp thresholds vs race temps), H4.

Purpose:
    Walk every tree in the ensemble (mind the estimator structure of
GradientBoostingRegressor), read tree_.feature / tree_.threshold /
node depths, and aggregate: feature x depth split-count heatmap,
histogram of TrackTemp split thresholds annotated with the 8 races'
actual temperature ranges, and for flag splits what the left/right
branches predict.

Expected outputs:
    - figures/fig_k4_split_census_heatmap.png
    - figures/fig_k4_tracktemp_thresholds.png
    - figures/fig_k4_flag_split_context.png

Constraints (human-only protocol):
    - No GenAI assistance for this analysis or its code; official documentation
      and IDE completion are allowed. Implementation is written manually.
    - Shared core (src/, data/, scripts/) is never modified; work here only.
    - Retrained artifacts go to artifacts/; never overwrite
      src/models/trained_tyre_model.joblib.

Status: SKELETON — implementation TODO (see checklist below).
"""

# TODO checklist (from PAIR_A_KIRILL_DANIEL_TASKS.md):
#   [ ] Inspect the estimators_ attribute structure (docs first)
#   [ ] Aggregate split usage per feature per depth level
#   [ ] TrackTemp threshold histogram + race temperature ranges overlay
#   [ ] For flag splits: report what the child branches predict (~0 => shortcut)
#   [ ] Write H1/H2 evidence with counts into pair_a_findings.md

# Shared conventions: feature order and clean-filter live in common.py (D0/K1).

if __name__ == "__main__":
    raise NotImplementedError("Skeleton — implement manually (human-only protocol).")
