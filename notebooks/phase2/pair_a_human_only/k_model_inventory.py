"""
K1 — Model inventory (sanity check) — Pair A (human-only), Phase II white-box analysis.

Research question: What did the model learn?
Hypotheses: Prerequisite for all hypotheses; H1-H4 depend on the artifact's true parameters.

Purpose:
    Load src/models/trained_tyre_model.joblib and record the ACTUAL class,
n_estimators, max_depth, learning_rate and feature order (feature_names_in_).
Verify with one real CSV row that the recorded feature order reproduces
a pipeline prediction. Output goes to model_inventory.md; the feature order
is copied into common.py: FEATURE_ORDER.

Expected outputs:
    - model_inventory.md (all fields filled)

Constraints (human-only protocol):
    - No GenAI assistance for this analysis or its code; official documentation
      and IDE completion are allowed. Implementation is written manually.
    - Shared core (src/, data/, scripts/) is never modified; work here only.
    - Retrained artifacts go to artifacts/; never overwrite
      src/models/trained_tyre_model.joblib.
"""

import os
import sys

# Make sure imports work when running from repo root
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import common


def main():
    # 1. Load saved model artifact and CSV
    wrapper = common.load_model()
    gbr = wrapper.model
    df = common.load_curated_telemetry()

    print("=== K1: Model Inventory ===")
    print(f"Wrapper class: {type(wrapper).__module__}.{type(wrapper).__name__}")
    print(f"Inner estimator class: {type(gbr).__module__}.{type(gbr).__name__}")

    # 2. Check main hyperparameters of the GradientBoostingRegressor
    params = gbr.get_params()
    print(f"n_estimators: {params['n_estimators']}")
    print(f"max_depth: {params['max_depth']}")
    print(f"learning_rate: {params['learning_rate']}")
    print(f"random_state: {params['random_state']}")
    print(f"subsample: {params['subsample']}")
    print(f"criterion: {params['criterion']}")
    print(f"loss: {params['loss']}")
    print(f"n_features_in_: {gbr.n_features_in_}")
    print(f"estimators_ shape: {gbr.estimators_.shape}")
    print(f"baseline_times: {wrapper.baseline_times}")

    feat_names = list(gbr.feature_names_in_)
    print(f"feature_names_in_: {feat_names}")
    print(f"Matches common.FEATURE_ORDER: {feat_names == common.FEATURE_ORDER}")

    # 3. Check how many training rows train_model.py would have used
    train_mask = (
        df["LapTimeSeconds"].notna()
        & df["DegradationDelta"].notna()
        & df["Compound"].isin(common.DRY_COMPOUNDS)
    )
    print(f"Total CSV rows: {len(df)} | Dry training rows (train_model.py filter): {int(train_mask.sum())}")

    # 4. Sanity check on one real clean VER row: wrapper.predict_delta vs raw gbr.predict
    ver_clean = df[common.green_lap_mask(df) & (df["Driver"] == "VER")]
    row = ver_clean.iloc[0]
    row_idx = int(ver_clean.index[0])

    pred_wrapper = wrapper.predict_delta(
        compound=row["Compound"],
        tyre_life=row["TyreLife"],
        effective_tyre_life=row["EffectiveTyreLife"],
        track_temp=row["TrackTemp"],
        fuel_remaining_kg=row["FuelRemainingKg"],
        driver=row["Driver"],
        is_sc=bool(row["IsSafetyCar"]),
        is_vsc=bool(row["IsVSC"]),
        is_out_lap=bool(row["IsOutLap"]),
    )

    X_row = common.prepare_X(ver_clean.iloc[[0]], wrapper)
    pred_direct = float(max(0.0, gbr.predict(X_row)[0]))

    assert abs(pred_wrapper - pred_direct) < 1e-9, f"Mismatch: {pred_wrapper} vs {pred_direct}"

    print("\n=== Single-Row Prediction Check ===")
    print(f"CSV row index: {row_idx} ({row['Year']} {row['Race']}, {row['Driver']}, Lap {int(row['LapNumber'])}, {row['Compound']})")
    print(f"True DegradationDelta: {row['DegradationDelta']:.6f} s")
    print(f"wrapper.predict_delta: {pred_wrapper:.6f} s")
    print(f"gbr.predict (FEATURE_ORDER): {pred_direct:.6f} s")
    print("Verification passed: exact match.")


if __name__ == "__main__":
    main()
