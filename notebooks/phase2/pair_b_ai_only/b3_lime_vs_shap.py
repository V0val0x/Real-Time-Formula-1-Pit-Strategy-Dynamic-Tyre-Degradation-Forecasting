"""B3: LIME vs SHAP on the same laps (25 random laps per lap type).

Do the two local explanation methods name the same driving feature?
Run from repo root: python notebooks/phase2/pair_b_ai_only/b3_lime_vs_shap.py
"""

import os
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lime.lime_tabular import LimeTabularExplainer
from scipy.stats import spearmanr

from common import FIG_DIR, FLAGS, LAP_TYPES, load, shap_values

warnings.filterwarnings("ignore")
PER_TYPE = 25


def explain(rows, X, model, S, discretize):
    categorical = [X.columns.get_loc(c) for c in ["Compound_Code", "IsVerstappen"] + FLAGS]
    explainer = LimeTabularExplainer(X.values, feature_names=list(X.columns), categorical_features=categorical,
                                     mode="regression", discretize_continuous=discretize, random_state=0)
    rng = np.random.default_rng(0)
    out = []
    for lap_type in LAP_TYPES:
        for i in rng.choice(np.where(rows["LapType"] == lap_type)[0], PER_TYPE, replace=False):
            e = explainer.explain_instance(X.values[i], model.model.predict, num_features=X.shape[1], num_samples=3000)
            lime_w = np.zeros(X.shape[1])
            for k, v in e.as_map()[0]:
                lime_w[k] = v
            shap_w = S.iloc[i].values
            out.append({
                "LapType": lap_type,
                "top LIME": X.columns[np.argmax(np.abs(lime_w))],
                "top SHAP": X.columns[np.argmax(np.abs(shap_w))],
                "rank corr": spearmanr(np.abs(lime_w), np.abs(shap_w)).correlation,
                "LIME R2": e.score,
            })
    d = pd.DataFrame(out)
    d["same top feature"] = d["top LIME"] == d["top SHAP"]
    return d


def main():
    os.makedirs(FIG_DIR, exist_ok=True)
    rows, X, model = load()
    S = shap_values(model, X)

    d = explain(rows, X, model, S, discretize=False)
    default = explain(rows, X, model, S, discretize=True)  # LIME's default settings, for reference
    summary = d.groupby("LapType")[["same top feature", "rank corr", "LIME R2"]].mean().reindex(LAP_TYPES)
    summary_default = default.groupby("LapType")[["same top feature", "LIME R2"]].mean().reindex(LAP_TYPES)

    fig, axes = plt.subplots(1, 3, figsize=(20, 5.5))
    summary[["same top feature", "LIME R2"]].plot.bar(ax=axes[0], rot=20, color=["#3F51B5", "#BDBDBD"])
    axes[0].set_ylim(0, 1)
    axes[0].set_title(f"LIME vs SHAP agreement ({PER_TYPE} laps per type)")
    axes[0].set_xlabel("")
    for ax, col, title in [(axes[1], "top SHAP", "SHAP: top feature per lap"),
                           (axes[2], "top LIME", "LIME: top feature per lap")]:
        counts = pd.crosstab(d["LapType"], d[col]).reindex(LAP_TYPES)
        colors = dict(zip(X.columns, plt.get_cmap("tab10").colors))  # same colour per feature in both panels
        counts.plot.barh(ax=ax, stacked=True, color=[colors[c] for c in counts.columns])
        ax.set_title(title)
        ax.set_xlabel("laps")
        ax.set_ylabel("")
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig_b3_lime_vs_shap.png"), dpi=160)
    plt.close(fig)

    pd.set_option("display.width", 200)
    print("LIME (continuous) vs SHAP:\n", summary.round(2), "\n")
    print("LIME default (discretised) vs SHAP:\n", summary_default.round(2), "\n")
    print(pd.crosstab(d["LapType"], d["top LIME"]), "\n")
    print(pd.crosstab(d["LapType"], d["top SHAP"]))


if __name__ == "__main__":
    main()
