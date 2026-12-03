"""
D3 — Ablation 2: retrain without the three flags — Pair A (human-only), Phase II white-box analysis.

Research question: What did the model learn?
Hypotheses: H1 continued; H2 (which features grow to compensate?).

Purpose:
    Retrain with IsSafetyCar / IsVSC / IsOutLap removed from the feature
set. Does green-lap error survive? Which features gain importance
(candidate: TrackTemp as race proxy)? How do caution laps behave now?

Expected outputs:
    - artifacts/ablation2_no_flags.joblib
    - figures/fig_d3_importance_shift.png

Constraints (human-only protocol):
    - No GenAI assistance for this analysis or its code; official documentation
      and IDE completion are allowed. Implementation is written manually.
    - Shared core (src/, data/, scripts/) is never modified; work here only.
    - Retrained artifacts go to artifacts/; never overwrite
      src/models/trained_tyre_model.joblib.

Status: SKELETON — implementation TODO (see checklist below).
"""

# TODO checklist (from PAIR_A_KIRILL_DANIEL_TASKS.md):
#   [ ] Retrain on the reduced feature set (update FEATURE_ORDER handling)
#   [ ] Green-lap error vs baseline (VER/PER separately)
#   [ ] Importance shift analysis; cross-check against K2 results
#   [ ] Verdict: flags matter only because of corrupted labels, or genuine signal

# Shared conventions: feature order and clean-filter live in common.py (D0/K1).

if __name__ == "__main__":
    raise NotImplementedError("Skeleton — implement manually (human-only protocol).")
