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

import os
import sys
import joblib
import pandas as pd


THIS_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.abspath(os.path.join(THIS_DIR, "..", "..", ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

DATA_PATH = "data/processed/f1_curated_telemetry.csv"
MODEL_PATH = os.path.join(ROOT_DIR, "src", "models", "trained_tyre_model.joblib")
FIG_DIR = os.path.join(THIS_DIR, "figures")
DRY_COMPOUNDS = ["SOFT", "MEDIUM", "HARD"]

# Confirmed against model.model.feature_names_in_ in K1 (model_inventory.md).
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
    if not os.path.isabs(path) and not os.path.exists(path):
        path = os.path.join(ROOT_DIR, path)
    return pd.read_csv(path)


def load_model():
    """Load the pre-trained TyreDegradationModel wrapper from src/models/."""
    return joblib.load(MODEL_PATH)


def green_lap_mask(df):
    """Clean green-flag dry racing laps (convention #2)."""
    return (
        (df["LapNumber"] > 1)
        & ~df["IsYellow"].astype(bool)
        & ~df["IsSafetyCar"].astype(bool)
        & ~df["IsVSC"].astype(bool)
        & ~df["IsOutLap"].astype(bool)
        & ~df["IsInLap"].astype(bool)
        & df["Compound"].isin(DRY_COMPOUNDS)
        & df["LapTimeSeconds"].notna()
        & df["DegradationDelta"].notna()
    )


def zero_label_mask(df):
    """Rows whose DegradationDelta was NaN-filled to 0 in f1_data.py
    (no clean baseline lap -> BaselineLapTime is NaN)."""
    return df["BaselineLapTime"].isna()


def prepare_X(df, model):
    """Build feature matrix in exact FEATURE_ORDER using the wrapper helper."""
    X = model._prepare_features(df)
    return X[FEATURE_ORDER]


def race_key(df):
    """Combine Year and Race because Bahrain appears in both 2023 and 2024."""
    return df["Year"].astype(str) + " " + df["Race"]


if __name__ == "__main__":
    df = load_curated_telemetry()
    print("rows:", len(df))
    print("green laps:", green_lap_mask(df).sum())
    print("zero-label rows:", zero_label_mask(df).sum())
    print("zero-label rows with DegradationDelta == 0:",
          (df.loc[zero_label_mask(df), "DegradationDelta"] == 0).sum())
