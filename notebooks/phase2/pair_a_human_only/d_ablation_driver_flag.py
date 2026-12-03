"""
D4 — Ablation 3: retrain without IsVerstappen — Pair A (human-only), Phase II white-box analysis.

Research question: What did the model learn?
Hypotheses: H3 — real effect or proxy?

Purpose:
    Retrain without the driver flag; measure green-lap error change (VER
and PER separately, and per race — recall the Phase I finding that the
gap was Monaco-driven). Then the joint step with Kirill (K6): compare
PDPs baseline vs this model to see whether other features absorbed the
driver effect.

Expected outputs:
    - artifacts/ablation3_no_driver.joblib
    - figures/fig_d4_driver_ablation.png

Constraints (human-only protocol):
    - No GenAI assistance for this analysis or its code; official documentation
      and IDE completion are allowed. Implementation is written manually.
    - Shared core (src/, data/, scripts/) is never modified; work here only.
    - Retrained artifacts go to artifacts/; never overwrite
      src/models/trained_tyre_model.joblib.

Status: SKELETON — implementation TODO (see checklist below).
"""

# TODO checklist (from PAIR_A_KIRILL_DANIEL_TASKS.md):
#   [ ] Retrain without IsVerstappen
#   [ ] Green-lap error per driver and per race vs baseline
#   [ ] Joint PDP comparison with k_pdp_ice.py results (K6)
#   [ ] H3 verdict drafted jointly with Kirill

# Shared conventions: feature order and clean-filter live in common.py (D0/K1).

if __name__ == "__main__":
    raise NotImplementedError("Skeleton — implement manually (human-only protocol).")
