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

import os
import sys

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from common import load_curated_telemetry, green_lap_mask, zero_label_mask, FEATURE_ORDER
from d_reproduce_baseline import training_rows, make_model, predict, ARTIFACTS, SC_INDEX_PATH

FIGURES = os.path.join(HERE, "figures")
FLAGS = ["IsSafetyCar", "IsVSC", "IsOutLap"]


def perm_importance(model, rows):
    X = model._prepare_features(rows)
    y = rows["DegradationDelta"].values
    result = permutation_importance(model.model, X, y, n_repeats=10, random_state=42,
                                    scoring="neg_mean_absolute_error")
    return pd.Series(result.importances_mean, index=FEATURE_ORDER)


if __name__ == "__main__":
    os.makedirs(FIGURES, exist_ok=True)
    df = load_curated_telemetry()
    train = training_rows(df)

    baseline = joblib.load(os.path.join(ARTIFACTS, "baseline_retrained.joblib"))

    # --- Ablation: drop zero-label rows, train identically ---
    train_a1 = train[~zero_label_mask(train)]
    print(f"training rows: baseline={len(train)}  ablation={len(train_a1)}  "
          f"(removed {len(train) - len(train_a1)})")
    print("flag rows left in ablation training data:",
          {f: int(train_a1[f].sum()) for f in FLAGS})
    ablation = make_model()
    ablation.fit(train_a1)
    joblib.dump(ablation, os.path.join(ARTIFACTS, "ablation1_no_zero_labels.joblib"))

    # --- 1. SC-lap predictions on the fixed D1 set ---
    sc_rows = pd.read_csv(SC_INDEX_PATH)["row"]
    sc = df.loc[sc_rows]
    sc_base = predict(baseline, sc)
    sc_abl = predict(ablation, sc)
    # actual time lost: SC lap time minus the driver's clean baseline for that race+compound
    ref = df.groupby(["Year", "Race", "Driver", "Compound"])["BaselineLapTime"].transform("max")
    sc_actual = (sc["LapTimeSeconds"] - ref.loc[sc_rows]).dropna()
    print(f"\nSC laps (n={len(sc)}):")
    print(f"  baseline prediction  mean={sc_base.mean():.3f} s")
    print(f"  ablation prediction  mean={sc_abl.mean():.3f} s")
    print(f"  actual time lost     mean={sc_actual.mean():.3f} s  (n={len(sc_actual)})")

    # --- 2. Green-lap error ---
    green = train[green_lap_mask(train)]
    mae_base = mean_absolute_error(green["DegradationDelta"], predict(baseline, green))
    mae_abl = mean_absolute_error(green["DegradationDelta"], predict(ablation, green))
    print(f"\nGreen-lap MAE (n={len(green)}): baseline={mae_base:.3f}  ablation={mae_abl:.3f}")

    # --- 3. Permutation importance, both models on the same rows (baseline training set) ---
    imp_base = perm_importance(baseline, train)
    imp_abl = perm_importance(ablation, train)
    imp = pd.DataFrame({"baseline": imp_base, "ablation": imp_abl})
    print("\nPermutation importance (increase in MAE, s):")
    print(imp.round(4).sort_values("baseline", ascending=False))
    imp.to_csv(os.path.join(FIGURES, "d2_importance_values.csv"))

    # --- Figure 1: SC predictions before/after vs reality ---
    fig, ax = plt.subplots(figsize=(8, 5))
    groups = [sc_base, sc_abl, sc_actual.values]
    labels = ["Baseline model\n(trained on zero labels)",
              "Ablation model\n(zero-label rows removed)",
              "Actual time lost\n(lap time − clean baseline)"]
    ax.boxplot(groups, showfliers=False)
    rng = np.random.default_rng(0)
    for i, values in enumerate(groups, start=1):
        ax.scatter(i + rng.uniform(-0.15, 0.15, len(values)), values, s=8, alpha=0.4)
        ax.text(i, np.max(values), f"mean {np.mean(values):.2f} s", ha="center", va="bottom")
    ax.set_xticks([1, 2, 3], labels)
    ax.set_ylabel("Degradation delta (s)")
    ax.set_title(f"Safety Car laps (n={len(sc)}): the model predicts ~0 because it was taught ~0")
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES, "fig_d2_sc_predictions_before_after.png"), dpi=150)

    # --- Figure 2: importance shift ---
    order = imp.sort_values("baseline").index
    y = np.arange(len(order))
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(y - 0.2, imp.loc[order, "baseline"], height=0.4, label="Baseline")
    ax.barh(y + 0.2, imp.loc[order, "ablation"], height=0.4, label="Ablation (no zero labels)")
    ax.set_yticks(y, order)
    ax.set_xlabel("Permutation importance (increase in MAE, s)")
    ax.set_title(f"Feature importance before vs after removing zero-label rows\n"
                 f"(evaluated on the same {len(train)} laps, 10 repeats)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES, "fig_d2_importance_shift.png"), dpi=150)
    print("\nsaved ablation artifact + 2 figures + d2_importance_values.csv")