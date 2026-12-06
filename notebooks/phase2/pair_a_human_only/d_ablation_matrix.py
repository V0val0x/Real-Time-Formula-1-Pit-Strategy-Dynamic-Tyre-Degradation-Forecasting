"""
D6 — Ablation results table — Pair A, Phase II.
One consolidated figure: baseline / A1 / A2 / A3 × green-lap MAE, SC-lap predictions,
flag importances, top-5 importances. Every number is computed here from the saved artifacts.
"""
import os
import sys

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from common import load_curated_telemetry, green_lap_mask, FEATURE_ORDER
from d_reproduce_baseline import training_rows, predict, ARTIFACTS, SC_INDEX_PATH

FIGURES = os.path.join(HERE, "figures")
FLAGS = ["IsSafetyCar", "IsVSC", "IsOutLap"]
MODELS = {
    "Baseline": "baseline_retrained.joblib",
    "A1: no zero labels": "ablation1_no_zero_labels.joblib",
    "A2: no flags": "ablation2_no_flags.joblib",
    "A3: no IsVerstappen": "ablation3_no_driver.joblib",
}


def perm_importance(model, rows):
    X = model._prepare_features(rows)
    result = permutation_importance(model.model, X, rows["DegradationDelta"].values,
                                    n_repeats=10, random_state=42,
                                    scoring="neg_mean_absolute_error")
    return pd.Series(result.importances_mean, index=model.FEATURE_COLS)


if __name__ == "__main__":
    df = load_curated_telemetry()
    train = training_rows(df)
    green = train[green_lap_mask(train)]
    sc = df.loc[pd.read_csv(SC_INDEX_PATH)["row"]]

    rows = {}
    importances = {}
    for name, filename in MODELS.items():
        model = joblib.load(os.path.join(ARTIFACTS, filename))
        imp = perm_importance(model, train).reindex(FEATURE_ORDER).fillna(0.0)
        importances[name] = imp
        top5 = imp.sort_values(ascending=False).head(5)
        rows[name] = {
            "Green-lap MAE (s)": f"{mean_absolute_error(green['DegradationDelta'], predict(model, green)):.3f}",
            "SC-lap prediction, mean (s)": f"{predict(model, sc).mean():.2f}",
            "Flag importance (sum)": f"{imp[FLAGS].sum():.3f}",
            "Top-5 features": "\n".join(f"{f} {v:.3f}" for f, v in top5.items()),
        }
        print(name, rows[name])

    table = pd.DataFrame(rows)
    table.to_csv(os.path.join(FIGURES, "d6_ablation_matrix.csv"))
    pd.DataFrame(importances).to_csv(os.path.join(FIGURES, "d6_importances_all_models.csv"))

    fig, ax = plt.subplots(figsize=(13, 5.2))
    ax.axis("off")
    tbl = ax.table(cellText=table.values, rowLabels=table.index, colLabels=table.columns,
                   cellLoc="center", loc="center")
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9)
    for (r, c), cell in tbl.get_celld().items():
        if r == 4:                      # top-5 row needs room for 5 lines
            cell.set_height(0.42)
        elif r >= 0:
            cell.set_height(0.09)
        if r == 0:
            cell.set_text_props(weight="bold")
    ax.set_title(f"Ablation summary — green laps n={len(green)}, SC laps n={len(sc)} "
                 f"(actual SC time lost ≈ 42 s), importances on {len(train)} laps (in-sample)",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES, "fig_d6_ablation_matrix.png"), dpi=150, bbox_inches="tight")
    print("saved fig_d6_ablation_matrix.png + 2 CSVs")
    