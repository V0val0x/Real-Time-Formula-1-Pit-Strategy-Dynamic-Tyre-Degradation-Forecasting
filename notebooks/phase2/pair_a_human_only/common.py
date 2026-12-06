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


import pandas as pd

DATA_PATH = "data/processed/f1_curated_telemetry.csv"
DRY_COMPOUNDS = ["SOFT", "MEDIUM", "HARD"]

# Provisional: copied from TyreDegradationModel.FEATURE_COLS (src/models/tyre_model.py).
# Kirill confirms against feature_names_in_ in K1.
FEATURE_ORDER = [
    "Compound_Code",
    "TyreLife",
    "EffectiveTyreLife",
    "TrackTemp",
    "FuelRemainingKg",
    "IsVerstappen",
    "IsSafetyCar",
    "IsVSC",
    "IsOutLap",
]


def load_curated_telemetry(path=DATA_PATH):
    """Load the curated CSV unchanged. Run scripts from the repo root."""
    return pd.read_csv(path)


def green_lap_mask(df):
    """Clean green-flag dry racing laps (convention #2)."""
    return (
        (df["LapNumber"] > 1)
        & ~df["IsYellow"]
        & ~df["IsSafetyCar"]
        & ~df["IsVSC"]
        & ~df["IsOutLap"]
        & ~df["IsInLap"]
        & df["Compound"].isin(DRY_COMPOUNDS)
    )


def zero_label_mask(df):
    """Rows whose DegradationDelta was NaN-filled to 0 in f1_data.py
    (no clean baseline lap -> BaselineLapTime is NaN)."""
    return df["BaselineLapTime"].isna()


if __name__ == "__main__":
    df = load_curated_telemetry()
    print("rows:", len(df))
    print("green laps:", green_lap_mask(df).sum())
    print("zero-label rows:", zero_label_mask(df).sum())
    print("zero-label rows with DegradationDelta == 0:",
          (df.loc[zero_label_mask(df), "DegradationDelta"] == 0).sum())