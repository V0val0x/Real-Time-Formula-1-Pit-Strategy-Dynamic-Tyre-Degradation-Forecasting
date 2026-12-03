"""
D1 — Reproduce baseline training (depends on K1) — Pair A (human-only), Phase II white-box analysis.

Research question: What did the model learn?
Hypotheses: H1 baseline ('before' picture).

Purpose:
    Run the training unmodified (faithful copy inside this directory if
parameterization is needed), confirm the reported in-sample metrics,
save the freshly trained baseline as artifacts/baseline_retrained.joblib
and use it for all before/after comparisons. Record its predictions on a
fixed set of SC laps (expected ~0 => the H1 'before').

Expected outputs:
    - artifacts/baseline_retrained.joblib
    - d1_baseline_report.md (metrics + SC-lap predictions table)

Constraints (human-only protocol):
    - No GenAI assistance for this analysis or its code; official documentation
      and IDE completion are allowed. Implementation is written manually.
    - Shared core (src/, data/, scripts/) is never modified; work here only.
    - Retrained artifacts go to artifacts/; never overwrite
      src/models/trained_tyre_model.joblib.

Status: SKELETON — implementation TODO (see checklist below).
"""

# TODO checklist (from PAIR_A_KIRILL_DANIEL_TASKS.md):
#   [ ] Use FEATURE_ORDER from common.py (K1 output)
#   [ ] Reproduce training, confirm metrics against the repo's reported numbers
#   [ ] Fix and save an SC-lap evaluation set (same rows reused in D2)
#   [ ] Write d1_baseline_report.md

# Shared conventions: feature order and clean-filter live in common.py (D0/K1).

if __name__ == "__main__":
    raise NotImplementedError("Skeleton — implement manually (human-only protocol).")
