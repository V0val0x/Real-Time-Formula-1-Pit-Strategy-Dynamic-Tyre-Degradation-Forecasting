"""
K5 — Surrogate decision tree + plain-language rules — Pair A (human-only), Phase II white-box analysis.

Research question: What did the model learn?
Hypotheses: All — one-image summary of what the model learned.

Purpose:
    Fit a shallow DecisionTreeRegressor (max_depth 3-4) on (X, model
predictions), report fidelity (R2 on a held-out slice of predictions),
plot the tree with plot_tree, and translate the top branches into 5-8
plain-language rules. Candidate presentation chart.

Expected outputs:
    - figures/fig_k5_surrogate_tree.png (+ fidelity in caption)
    - rules list in pair_a_findings.md

Constraints (human-only protocol):
    - No GenAI assistance for this analysis or its code; official documentation
      and IDE completion are allowed. Implementation is written manually.
    - Shared core (src/, data/, scripts/) is never modified; work here only.
    - Retrained artifacts go to artifacts/; never overwrite
      src/models/trained_tyre_model.joblib.

Status: SKELETON — implementation TODO (see checklist below).
"""

# TODO checklist (from PAIR_A_KIRILL_DANIEL_TASKS.md):
#   [ ] Fit surrogate on model predictions (train/held-out split)
#   [ ] Report fidelity R2 honestly
#   [ ] Plot the tree readably (feature names, not x[3])
#   [ ] Write the 5-8 plain-language rules

# Shared conventions: feature order and clean-filter live in common.py (D0/K1).

if __name__ == "__main__":
    raise NotImplementedError("Skeleton — implement manually (human-only protocol).")
