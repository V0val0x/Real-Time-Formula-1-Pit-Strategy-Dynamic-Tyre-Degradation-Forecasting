"""Shared loading for Pair B Phase II (AI-only): data, model, features, SHAP values."""

import os
import sys

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)
os.environ.setdefault("MPLCONFIGDIR", os.path.join(ROOT_DIR, ".matplotlib"))

import joblib
import numpy as np
import pandas as pd

DATA_PATH = os.path.join(ROOT_DIR, "data", "processed", "f1_curated_telemetry.csv")
MODEL_PATH = os.path.join(ROOT_DIR, "src", "models", "trained_tyre_model.joblib")
HERE = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.join(HERE, "figures")
CACHE = os.path.join(HERE, "artifacts", "shap_values.parquet")

DRY = ["SOFT", "MEDIUM", "HARD"]
LAP_TYPES = ["Green", "Out lap", "In lap", "Safety Car", "VSC"]
FLAGS = ["IsSafetyCar", "IsVSC", "IsOutLap"]


def lap_type(df):
    out = pd.Series("Green", index=df.index)
    out[df["IsInLap"]] = "In lap"
    out[df["IsOutLap"]] = "Out lap"
    out[df["IsVSC"]] = "VSC"
    out[df["IsSafetyCar"]] = "Safety Car"
    return out


def load():
    """Training rows (same filter as scripts/train_model.py) + model + feature matrix."""
    data = pd.read_csv(DATA_PATH)
    model = joblib.load(MODEL_PATH)
    rows = data[
        data["LapTimeSeconds"].notna() & data["DegradationDelta"].notna() & data["Compound"].isin(DRY)
    ].reset_index(drop=True)
    rows["LapType"] = lap_type(rows)
    rows["RaceEvent"] = rows["Year"].astype(str) + " " + rows["Race"]
    rows["DriverGroup"] = np.where(rows["Driver"].isin(["VER", "PER"]), rows["Driver"], "Other")
    X = model._prepare_features(rows).astype(float)
    rows["Prediction"] = model.model.predict(X)
    return rows, X, model


def shap_values(model, X):
    """TreeSHAP values for every row (cached, takes a few seconds)."""
    if os.path.exists(CACHE):
        cached = pd.read_parquet(CACHE)
        if len(cached) == len(X):
            return cached
    import shap

    explainer = shap.TreeExplainer(model.model)
    values = pd.DataFrame(explainer.shap_values(X), columns=X.columns)
    values.attrs["base"] = float(np.ravel(explainer.expected_value)[0])
    os.makedirs(os.path.dirname(CACHE), exist_ok=True)
    values.to_parquet(CACHE)
    return values


def base_value(model, X, values):
    # prediction = base + sum(SHAP); recover base without re-running the explainer
    return float(np.median(model.model.predict(X) - values.sum(axis=1)))


if __name__ == "__main__":
    rows, X, model = load()
    values = shap_values(model, X)
    base = base_value(model, X, values)
    err = np.abs(base + values.sum(axis=1) - rows["Prediction"]).max()
    print(f"{len(rows)} training rows, {X.shape[1]} features, base={base:.3f} s, max additivity error={err:.2e}")
    print(rows["LapType"].value_counts().to_dict())
