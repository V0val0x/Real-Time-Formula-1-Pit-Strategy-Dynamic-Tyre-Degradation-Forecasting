"""
D2 — Ablation 1: retrain without the zero-label rows (H1 headline) — Pair A (human-only), Phase II white-box analysis.

Research question: What did the model learn?
Hypotheses: H1 — did the model learn the flags as a shortcut to the zero-filled labels?

Purpose:
    Retrain with the zero-label rows EXCLUDED (SC/VSC/in-lap/out-lap rows
where the baseline was NaN-filled to 0). Compare against the D1 baseline:
flag importances before/after, predictions on the fixed SC-lap set
before/after, green-lap error before/after.

Expected outputs:
    - artifacts/ablation1_no_zero_labels.joblib
    - figures/fig_d2_sc_predictions_before_after.png (the money chart)
    - figures/fig_d2_importance_shift.png

Constraints (human-only protocol):
    - No GenAI assistance for this analysis or its code; official documentation
      and IDE completion are allowed. Implementation is written manually.
    - Shared core (src/, data/, scripts/) is never modified; work here only.
    - Retrained artifacts go to artifacts/; never overwrite
      src/models/trained_tyre_model.joblib.

Status: SKELETON — implementation TODO (see checklist below).
"""

# TODO checklist (from PAIR_A_KIRILL_DANIEL_TASKS.md):
#   [ ] Identify zero-label rows the same way Phase I did (baseline NaN -> 0)
#   [ ] Retrain without them; everything else identical to D1
#   [ ] Before/after: flag permutation importances + SC-lap predictions + green MAE
#   [ ] Numbers + verdict draft into pair_a_findings.md (H1 section)

# Shared conventions: feature order and clean-filter live in common.py (D0/K1).

if __name__ == "__main__":
    raise NotImplementedError("Skeleton — implement manually (human-only protocol).")
