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

import os
import sys

import joblib
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, ROOT)

from src.models.tyre_model import TyreDegradationModel
from common import load_curated_telemetry, green_lap_mask, DRY_COMPOUNDS

ARTIFACTS = os.path.join(HERE, "artifacts")
SC_INDEX_PATH = os.path.join(ARTIFACTS, "sc_eval_index.csv")


def training_rows(df):
    """Same filter as scripts/train_model.py."""
    mask = (
        df["LapTimeSeconds"].notna()
        & df["DegradationDelta"].notna()
        & df["Compound"].isin(DRY_COMPOUNDS)
    )
    return df[mask].copy()


def make_model():
    """TyreDegradationModel forced to the GBR branch (matches the saved artifact)."""
    model = TyreDegradationModel()
    model.model = GradientBoostingRegressor(
        n_estimators=100, learning_rate=0.08, max_depth=4, random_state=42
    )
    return model


def predict(model, rows):
    return model.model.predict(model._prepare_features(rows))


if __name__ == "__main__":
    os.makedirs(ARTIFACTS, exist_ok=True)
    df = load_curated_telemetry()
    train = training_rows(df)
    print("training rows:", len(train))

    model = make_model()
    metrics = model.fit(train)
    print("in-sample metrics:", metrics)
    print("model class:", type(model.model).__name__)

    # Fixed SC-lap evaluation set, reused in D2
    sc = train[train["IsSafetyCar"]]
    sc.index.to_series().to_csv(SC_INDEX_PATH, index=False, header=["row"])
    sc_pred = predict(model, sc)
    print(f"SC laps: n={len(sc)}  pred mean={sc_pred.mean():.3f}  "
          f"min={sc_pred.min():.3f}  max={sc_pred.max():.3f}")

    # Green-lap MAE
    green = train[green_lap_mask(train)]
    green_mae = mean_absolute_error(green["DegradationDelta"], predict(model, green))
    print(f"green laps: n={len(green)}  MAE={green_mae:.3f}")

    # Does the retrained model match the original artifact?
    original = joblib.load(os.path.join(ROOT, "src", "models", "trained_tyre_model.joblib"))
    print("original artifact class:", type(original.model).__name__)
    diff = abs(predict(original, train) - predict(model, train)).max()
    print(f"max |prediction difference| vs original artifact: {diff:.6f}")

    importances = model.get_feature_importance()
    joblib.dump(model, os.path.join(ARTIFACTS, "baseline_retrained.joblib"))

    with open(os.path.join(HERE, "d1_baseline_report.md"), "w") as f:
        f.write("# D1 — Baseline report\n\n")
        f.write("Model: `GradientBoostingRegressor` (n_estimators=100, learning_rate=0.08, "
                "max_depth=4, random_state=42), forced to match the saved artifact "
                "(`train_model.py` would pick LightGBM when it is installed).\n\n")
        f.write(f"Training rows: {len(train)}\n\n")
        f.write("| Metric (in-sample, all training rows) | Value |\n|---|---|\n")
        for k, v in metrics.items():
            f.write(f"| {k.upper()} | {v:.3f} |\n")
        f.write(f"| Green-lap MAE (n={len(green)}) | {green_mae:.3f} |\n\n")
        f.write(f"## SC-lap predictions (n={len(sc)}, actual DegradationDelta = 0)\n\n")
        f.write(f"mean {sc_pred.mean():.3f} s, min {sc_pred.min():.3f} s, max {sc_pred.max():.3f} s\n\n")
        f.write(f"Max prediction difference vs original artifact: {diff:.6f} s\n\n")
        f.write("## Impurity feature importances\n\n| Feature | Importance |\n|---|---|\n")
        for feat, imp in sorted(importances.items(), key=lambda x: -x[1]):
            f.write(f"| {feat} | {imp:.4f} |\n")
    print("saved artifact + d1_baseline_report.md")