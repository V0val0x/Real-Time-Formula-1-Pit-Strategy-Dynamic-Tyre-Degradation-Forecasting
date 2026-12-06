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

from common import load_curated_telemetry, green_lap_mask, FEATURE_ORDER
from d_reproduce_baseline import training_rows, make_model, predict, ARTIFACTS

FIGURES = os.path.join(HERE, "figures")
FLAGS = ["IsSafetyCar", "IsVSC", "IsOutLap"]
NO_FLAG_FEATURES = [f for f in FEATURE_ORDER if f not in FLAGS]


def perm_importance(model, rows):
    X = model._prepare_features(rows)
    y = rows["DegradationDelta"].values
    result = permutation_importance(model.model, X, y, n_repeats=10, random_state=42,
                                    scoring="neg_mean_absolute_error")
    return pd.Series(result.importances_mean, index=model.FEATURE_COLS)


if __name__ == "__main__":
    os.makedirs(FIGURES, exist_ok=True)
    df = load_curated_telemetry()
    train = training_rows(df)

    baseline = joblib.load(os.path.join(ARTIFACTS, "baseline_retrained.joblib"))

    # --- Ablation 2: same rows, flags removed from the feature set ---
    ablation = make_model()
    ablation.FEATURE_COLS = NO_FLAG_FEATURES   # instance override; _prepare_features uses it
    metrics = ablation.fit(train)
    print("features used:", ablation.FEATURE_COLS)
    print("in-sample metrics (all rows):", {k: round(v, 3) for k, v in metrics.items()})
    joblib.dump(ablation, os.path.join(ARTIFACTS, "ablation2_no_flags.joblib"))

    # --- 1. Green-lap error ---
    green = train[green_lap_mask(train)]
    mae_base = mean_absolute_error(green["DegradationDelta"], predict(baseline, green))
    mae_abl = mean_absolute_error(green["DegradationDelta"], predict(ablation, green))
    print(f"\nGreen-lap MAE (n={len(green)}): baseline={mae_base:.3f}  no flags={mae_abl:.3f}")

    # --- 2. Caution laps: can the model still find them without the flags? ---
    caution = train[train[FLAGS].any(axis=1)]
    p_base = predict(baseline, caution)
    p_abl = predict(ablation, caution)
    print(f"\nCaution laps (SC/VSC/out-lap, n={len(caution)}, label = 0):")
    print(f"  baseline  mean={p_base.mean():.3f}  MAE vs label={np.abs(p_base).mean():.3f}")
    print(f"  no flags  mean={p_abl.mean():.3f}  MAE vs label={np.abs(p_abl).mean():.3f}")

    # --- 3. Importance shift (same rows) ---
    imp = pd.DataFrame({"baseline": perm_importance(baseline, train),
                        "no_flags": perm_importance(ablation, train)}).fillna(0.0)
    print("\nPermutation importance (increase in MAE, s):")
    print(imp.round(4).sort_values("baseline", ascending=False))
    imp.to_csv(os.path.join(FIGURES, "d3_importance_values.csv"))

    # --- Figure: importance shift + caution-lap predictions ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5), gridspec_kw={"width_ratios": [3, 2]})
    order = imp.sort_values("baseline").index
    y = np.arange(len(order))
    ax1.barh(y - 0.2, imp.loc[order, "baseline"], height=0.4, label="Baseline")
    ax1.barh(y + 0.2, imp.loc[order, "no_flags"], height=0.4, label="No flags")
    ax1.set_yticks(y, order)
    ax1.set_xlabel("Permutation importance (increase in MAE, s)")
    ax1.set_title(f"Which features take over without the flags?\n(same {len(train)} laps, 10 repeats)")
    ax1.legend()

    ax2.boxplot([p_base, p_abl], showfliers=False)
    rng = np.random.default_rng(0)
    for i, values in enumerate([p_base, p_abl], start=1):
        ax2.scatter(i + rng.uniform(-0.15, 0.15, len(values)), values, s=6, alpha=0.3)
        ax2.text(i, np.max(values), f"mean {np.mean(values):.2f} s", ha="center", va="bottom")
    ax2.axhline(0, color="grey", linestyle="--", linewidth=1)
    ax2.set_xticks([1, 2], ["Baseline", "No flags"])
    ax2.set_ylabel("Predicted degradation delta (s)")
    ax2.set_title(f"Caution laps (n={len(caution)}), training label = 0\n"
                  f"Green-lap MAE: {mae_base:.3f} → {mae_abl:.3f} s (n={len(green)})")
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES, "fig_d3_importance_shift.png"), dpi=150)
    print("\nsaved ablation artifact + figure + d3_importance_values.csv")
