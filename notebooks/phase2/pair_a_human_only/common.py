"""Shared conventions for Pair A (human-only) Phase II scripts.

Single source of truth so K-scripts (Kirill) and D-scripts (Daniel) never drift
apart on data definitions. Agreed at task D0.

NOTE (human-only protocol): implement everything manually from the official
pandas/sklearn documentation. No GenAI-generated analysis code in this pair.

Conventions agreed for Phase II:

1. Feature order fed to the model MUST come from the saved artifact
   (`feature_names_in_`), confirmed once in K1 (`model_inventory.md`) and then
   hardcoded here as FEATURE_ORDER. Do not assume the README's order.

2. Clean filter (carried over from Phase I findings, applied where noted):
   - LapNumber > 1                       (standing start artifact)
   - no yellow-flag laps
   - dry compounds only                  (wet/intermediate were a Phase I failure case)
   - SC / VSC / in-lap / out-lap rows are handled per-experiment:
     * green-lap analyses exclude them
     * H1 experiments (D2, K4) explicitly include/exclude them as variables

3. Retrained models are saved to  artifacts/  with descriptive names.
   `src/models/trained_tyre_model.joblib` is read-only for this pair.
"""


FEATURE_ORDER = None  # TODO(K1): fill from model.feature_names_in_ after inventory


def load_curated_telemetry():
    """Load data/processed/f1_curated_telemetry.csv as a DataFrame.

    TODO(D0): implement manually (pandas). Keep dtypes and column names
    exactly as in the CSV; no silent reindexing.
    """
    raise NotImplementedError


def green_lap_mask(df):
    """Boolean mask of clean green-flag dry racing laps (convention #2).

    TODO(D0): implement manually. Used by K2/K3 group splits and D-scripts
    green-lap error metrics. Document sample size next to every figure.
    """
    raise NotImplementedError
