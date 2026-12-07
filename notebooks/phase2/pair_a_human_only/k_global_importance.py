"""
K2 — Global and per-group permutation importance — Pair A (human-only), Phase II white-box analysis.

Research question: What did the model learn?
Hypotheses: H1 (flag shortcut), H2 (TrackTemp as race proxy), H3 (driver flag).

Purpose:
    Baseline impurity importances (known caveats) followed by
sklearn.inspection.permutation_importance, computed per group:
all laps / VER only / PER only / each of the 8 races / green vs caution-out laps.
Finding target: does the ranking flip between groups, and do the flags
dominate everywhere or only on caution laps?

Expected outputs:
    - figures/fig_k2_permutation_groups.png (grouped ranking plot)
    - figures/k2_importance_values.csv

Constraints (human-only protocol):
    - No GenAI assistance for this analysis or its code; official documentation
      and IDE completion are allowed. Implementation is written manually.
    - Shared core (src/, data/, scripts/) is never modified; work here only.
    - Retrained artifacts go to artifacts/; never overwrite
      src/models/trained_tyre_model.joblib.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

import common


def main():
    os.makedirs(common.FIG_DIR, exist_ok=True)

    # Load saved model and curated CSV
    wrapper = common.load_model()
    gbr = wrapper.model
    df = common.load_curated_telemetry()
    df["RaceKey"] = common.race_key(df)

    # Match the training filter from train_model.py (dry compounds, valid target)
    dry_mask = (
        df["LapTimeSeconds"].notna()
        & df["DegradationDelta"].notna()
        & df["Compound"].isin(common.DRY_COMPOUNDS)
    )
    dry_df = df[dry_mask].copy()

    # Impurity-based baseline importances from the GBR artifact
    impurity = dict(zip(common.FEATURE_ORDER, gbr.feature_importances_))
    print("=== Impurity-based feature_importances_ (GBR baseline) ===")
    for feat in sorted(common.FEATURE_ORDER, key=lambda f: impurity[f], reverse=True):
        print(f"  {feat:<20s}: {impurity[feat]:.4f}")

    # Define the input groups we want to compare
    green_mask = common.green_lap_mask(dry_df)
    caution_out_mask = (
        dry_df["IsSafetyCar"].astype(bool)
        | dry_df["IsVSC"].astype(bool)
        | dry_df["IsOutLap"].astype(bool)
    )

    groups = [
        ("All dry laps", dry_df),
        ("Green laps", dry_df[green_mask]),
        ("Caution/Out laps", dry_df[caution_out_mask]),
        ("VER only", dry_df[dry_df["Driver"] == "VER"]),
        ("PER only", dry_df[dry_df["Driver"] == "PER"]),
    ]

    races = sorted(dry_df["RaceKey"].unique())
    for r in races:
        groups.append((r, dry_df[dry_df["RaceKey"] == r]))

    # Compute permutation importance (MAE increase in seconds) for each group
    rows = []
    for group_name, sub_df in groups:
        X_g = common.prepare_X(sub_df, wrapper)
        y_g = sub_df["DegradationDelta"].values
        res = permutation_importance(
            gbr,
            X_g,
            y_g,
            n_repeats=10,
            random_state=42,
            scoring="neg_mean_absolute_error",
        )
        for i, feat in enumerate(common.FEATURE_ORDER):
            rows.append({
                "group": group_name,
                "n_laps": len(sub_df),
                "feature": feat,
                "perm_mae_mean": float(res.importances_mean[i]),
                "perm_mae_std": float(res.importances_std[i]),
                "impurity_importance": float(impurity[feat]),
            })

    res_df = pd.DataFrame(rows)
    csv_out = os.path.join(common.FIG_DIR, "k2_importance_values.csv")
    res_df.to_csv(csv_out, index=False)
    print(f"\nSaved table: {csv_out}")

    # Print key groups so numbers can be checked directly
    for gname in ["All dry laps", "Green laps", "Caution/Out laps", "VER only", "PER only"]:
        sub = res_df[res_df["group"] == gname].sort_values("perm_mae_mean", ascending=False)
        n_val = int(sub["n_laps"].iloc[0])
        print(f"\n--- {gname} (n={n_val}) ---")
        for _, r in sub.iterrows():
            print(f"  {r['feature']:<20s}: {r['perm_mae_mean']:+.4f} +/- {r['perm_mae_std']:.4f} s")

    print("\n--- Per-race top-3 features (Permutation MAE increase) ---")
    for r in races:
        sub = res_df[res_df["group"] == r].sort_values("perm_mae_mean", ascending=False)
        n_val = int(sub["n_laps"].iloc[0])
        top3 = ", ".join(f"{row['feature']}={row['perm_mae_mean']:.3f}" for _, row in sub.head(3).iterrows())
        print(f"  {r:<20s} (n={n_val:>4d}): {top3}")

    # Order features by overall permutation importance on all dry laps
    all_dry = res_df[res_df["group"] == "All dry laps"].set_index("feature")["perm_mae_mean"]
    feat_order = list(all_dry.sort_values(ascending=True).index)

    # Build 3-panel figure:
    #   Left: Impurity feature_importances_
    #   Middle: Permutation MAE importance for All dry / Green / Caution+Out
    #   Right: Heatmap across VER, PER, and all 8 races
    fig, axes = plt.subplots(
        1, 3, figsize=(16, 6.2), gridspec_kw={"width_ratios": [1.0, 1.5, 2.2]}
    )

    y_pos = np.arange(len(feat_order))

    # Panel A: Impurity importance
    ax0 = axes[0]
    imp_vals = [impurity[f] * 100.0 for f in feat_order]
    ax0.barh(y_pos, imp_vals, color="#6c7a89", edgecolor="#333333", linewidth=0.5)
    for idx, val in enumerate(imp_vals):
        ax0.text(val + 0.6, idx, f"{val:.1f}%", va="center", fontsize=8)
    ax0.set_yticks(y_pos)
    ax0.set_yticklabels(feat_order, fontsize=9)
    ax0.set_xlim(0, max(imp_vals) * 1.22)
    ax0.set_xlabel("Impurity importance (%)")
    ax0.set_title("Baseline: GBR Impurity\n(train split gain, unitless)")
    ax0.grid(axis="x", alpha=0.3)

    # Panel B: Permutation importance on All dry vs Green vs Caution/Out
    ax1 = axes[1]
    slice_specs = [
        ("All dry laps", "#2952cc"),
        ("Green laps", "#2e8b57"),
        ("Caution/Out laps", "#d6262b"),
    ]
    bar_h = 0.26
    for k, (gname, col) in enumerate(slice_specs):
        sub = res_df[res_df["group"] == gname].set_index("feature")
        n_val = int(sub["n_laps"].iloc[0])
        vals = [sub.loc[f, "perm_mae_mean"] for f in feat_order]
        errs = [sub.loc[f, "perm_mae_std"] for f in feat_order]
        offset = (k - 1) * bar_h
        ax1.barh(
            y_pos + offset,
            vals,
            height=bar_h,
            xerr=errs,
            color=col,
            alpha=0.88,
            label=f"{gname} (n={n_val})",
        )
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([])
    ax1.set_xlabel("Permutation importance (MAE increase, s)")
    ax1.set_title("Permutation Importance by Lap Type\n(flags matter mainly on Caution/Out)")
    ax1.legend(loc="lower right", fontsize=8, frameon=True)
    ax1.grid(axis="x", alpha=0.3)

    # Panel C: Heatmap across VER, PER, and the 8 races (features top-to-bottom = highest first)
    ax2 = axes[2]
    heat_features = list(reversed(feat_order))
    heat_groups = ["VER only", "PER only"] + races
    mat = np.zeros((len(heat_features), len(heat_groups)))
    x_labels = []
    for j, gname in enumerate(heat_groups):
        sub = res_df[res_df["group"] == gname].set_index("feature")
        n_val = int(sub["n_laps"].iloc[0])
        short = gname.replace("Great Britain", "UK").replace(" only", "")
        x_labels.append(f"{short}\n(n={n_val})")
        for i, feat in enumerate(heat_features):
            mat[i, j] = sub.loc[feat, "perm_mae_mean"]

    im = ax2.imshow(mat, aspect="auto", cmap="YlOrRd")
    ax2.set_xticks(np.arange(len(heat_groups)))
    ax2.set_xticklabels(x_labels, rotation=35, ha="right", fontsize=8)
    ax2.set_yticks(np.arange(len(heat_features)))
    ax2.set_yticklabels(heat_features, fontsize=8)
    ax2.set_title("Per-Group Permutation MAE Increase (s)\n(TrackTemp drops near 0 inside single races)")

    # Write numbers inside heatmap cells
    vmax = float(mat.max()) if mat.size else 1.0
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            val = mat[i, j]
            txt_color = "white" if val > 0.55 * vmax else "black"
            ax2.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=7, color=txt_color)

    cbar = fig.colorbar(im, ax=ax2, fraction=0.04, pad=0.03)
    cbar.set_label("MAE increase (s)", fontsize=8)

    fig.suptitle(
        "K2: Global & Per-Group Feature Importance (GradientBoostingRegressor, 10 permutation repeats)",
        fontsize=12,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])

    fig_out = os.path.join(common.FIG_DIR, "fig_k2_permutation_groups.png")
    fig.savefig(fig_out, dpi=180)
    plt.close(fig)
    print(f"Saved figure: {fig_out}")


if __name__ == "__main__":
    main()
