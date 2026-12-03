"""
K2 — Global and per-group permutation importance — Pair A (human-only), Phase II white-box analysis.

Research question: What did the model learn?
Hypotheses: H1 (flag shortcut), H2 (TrackTemp as race proxy), H3 (driver flag).

Purpose:
    Baseline impurity importances (known caveats) followed by
sklearn.inspection.permutation_importance, computed per group:
all laps / VER only / PER only / each of the 8 races / dry compounds only.
Finding target: does the ranking flip between groups, and do the flags
dominate everywhere or only on caution laps?

Expected outputs:
    - figures/fig_k2_permutation_groups.png (grouped ranking plot)
    - figures/k2_importance_values.csv

Constraints (human-only protocol):
    - No GenAI assistance for this analysis or its code; official documentation
      and IDE completion are allowed. Implementation is written manually.
    - Shared core (src/, data/, scripts/) is never modified; work here only.
    - Retrained artifacts go to artifacts/; never overwrite
      src/models/trained_tyre_model.joblib.

Status: SKELETON — implementation TODO (see checklist below).
"""

# TODO checklist (from PAIR_A_KIRILL_DANIEL_TASKS.md):
#   [ ] Compute impurity-based feature_importances_ as the baseline column
#   [ ] Implement permutation importance with repeats + fixed seed (official docs)
#   [ ] Split into groups: VER / PER / per-race / dry-only
#   [ ] Plot grouped rankings with visible sample sizes
#   [ ] Draft 3-sentence interpretation into pair_a_findings.md

# Shared conventions: feature order and clean-filter live in common.py (D0/K1).

if __name__ == "__main__":
    raise NotImplementedError("Skeleton — implement manually (human-only protocol).")
