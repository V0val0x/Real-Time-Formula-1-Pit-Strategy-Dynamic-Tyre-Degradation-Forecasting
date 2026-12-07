"""
K4 — Tree-split census across all estimators — Pair A (human-only), Phase II white-box analysis.

Research question: What did the model learn?
Hypotheses: H1 (flag shortcut made visible), H2 (TrackTemp thresholds vs race temps), H4.

Purpose:
    Walk every tree in gbr.estimators_, read tree_.feature, tree_.threshold,
and node depths, and aggregate:
    1) feature x depth split-count heatmap,
    2) histogram of TrackTemp split thresholds with actual 8-race temp ranges,
    3) flag split counts + leaf value shifts + ensemble predictions on flag rows.

Expected outputs:
    - figures/fig_k4_split_census_heatmap.png
    - figures/fig_k4_tracktemp_thresholds.png
    - figures/fig_k4_flag_split_context.png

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

import common


def collect_splits(gbr):
    """Traverse all trees in GradientBoostingRegressor and return a DataFrame of internal splits."""
    records = []
    n_trees = gbr.estimators_.shape[0]

    for tree_idx in range(n_trees):
        tree = gbr.estimators_[tree_idx, 0].tree_
        stack = [(0, 0)]  # (node_id, depth)
        while stack:
            node_id, depth = stack.pop()
            feat_idx = int(tree.feature[node_id])
            if feat_idx >= 0:  # internal split node (-2 means leaf)
                left_id = int(tree.children_left[node_id])
                right_id = int(tree.children_right[node_id])
                records.append({
                    "tree_idx": tree_idx,
                    "node_id": node_id,
                    "depth": depth,
                    "feature_idx": feat_idx,
                    "feature": common.FEATURE_ORDER[feat_idx],
                    "threshold": float(tree.threshold[node_id]),
                    "left_val": float(tree.value[left_id][0, 0]),
                    "right_val": float(tree.value[right_id][0, 0]),
                    "n_samples": int(tree.n_node_samples[node_id]),
                })
                stack.append((left_id, depth + 1))
                stack.append((right_id, depth + 1))

    return pd.DataFrame(records)


def plot_split_heatmap(splits_df, n_trees):
    """Plot feature x depth split count heatmap across all 100 trees."""
    max_depth = int(splits_df["depth"].max())
    depths = list(range(max_depth + 1))

    # Order features by total splits descending
    totals = splits_df["feature"].value_counts()
    features_ordered = sorted(common.FEATURE_ORDER, key=lambda f: int(totals.get(f, 0)), reverse=True)

    mat = np.zeros((len(features_ordered), len(depths)), dtype=int)
    for i, feat in enumerate(features_ordered):
        sub = splits_df[splits_df["feature"] == feat]
        for j, d in enumerate(depths):
            mat[i, j] = int((sub["depth"] == d).sum())

    fig, ax = plt.subplots(figsize=(8.2, 5.4))
    im = ax.imshow(mat, aspect="auto", cmap="Blues")

    ax.set_xticks(range(len(depths)))
    ax.set_xticklabels([f"Depth {d}" for d in depths], fontsize=10)
    ax.set_yticks(range(len(features_ordered)))
    ax.set_yticklabels([f"{f} (total={int(totals.get(f, 0))})" for f in features_ordered], fontsize=9)

    vmax = mat.max() if mat.size else 1
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            val = mat[i, j]
            color = "white" if val > 0.55 * vmax else "black"
            ax.text(j, i, str(val), ha="center", va="center", fontsize=9, fontweight="bold", color=color)

    cbar = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.03)
    cbar.set_label("Number of split nodes", fontsize=9)
    ax.set_title(
        f"K4: Tree-Split Census Across All {n_trees} Trees (total splits = {len(splits_df)})",
        fontsize=11,
        fontweight="bold",
    )
    plt.tight_layout()
    out_path = os.path.join(common.FIG_DIR, "fig_k4_split_census_heatmap.png")
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    print(f"Saved figure: {out_path}")


def plot_tracktemp_thresholds(splits_df, dry_df):
    """H2: histogram of TrackTemp split thresholds vs actual race temperature ranges."""
    tt_splits = splits_df[splits_df["feature"] == "TrackTemp"]["threshold"].values
    races = sorted(dry_df["RaceKey"].unique())
    palette = ["#2952cc", "#d6262b", "#0e9a9a", "#8e44ad", "#e07b00", "#2e8b57", "#b03a76", "#4f5b66"]

    fig, (ax_top, ax_bot) = plt.subplots(
        2, 1, figsize=(11, 6.8), sharex=True, gridspec_kw={"height_ratios": [1.6, 1.2]}
    )

    bins = np.arange(20, 47, 1.0)
    ax_top.hist(tt_splits, bins=bins, color="#2952cc", edgecolor="white", alpha=0.88)
    ax_top.set_ylabel("Split count")
    ax_top.set_title(
        f"K4 (H2): TrackTemp Split Thresholds in 100 Trees (n={len(tt_splits)} splits) vs Race Temp Ranges",
        fontsize=11,
        fontweight="bold",
    )
    ax_top.grid(axis="y", alpha=0.3)

    # Mark top threshold clusters on the histogram
    hist_counts, hist_edges = np.histogram(tt_splits, bins=bins)
    top_bins = np.argsort(hist_counts)[::-1][:4]
    print("\n=== K4: TrackTemp Split Threshold Clusters (H2) ===")
    for b_idx in top_bins:
        c = int(hist_counts[b_idx])
        lo, hi = hist_edges[b_idx], hist_edges[b_idx + 1]
        print(f"  [{lo:.0f}, {hi:.0f}) C : {c} splits")
        ax_top.text((lo + hi) / 2, c + 1.0, f"{c}", ha="center", va="bottom", fontsize=8, fontweight="bold")

    # Bottom subplot: actual TrackTemp [min, max] and median per race
    for idx, (race, col) in enumerate(zip(races, palette)):
        sub = dry_df[dry_df["RaceKey"] == race]
        t_min, t_med, t_max = sub["TrackTemp"].min(), sub["TrackTemp"].median(), sub["TrackTemp"].max()
        ax_bot.plot([t_min, t_max], [idx, idx], color=col, lw=4.5, solid_capstyle="round")
        ax_bot.plot(t_med, idx, "o", color="white", markeredgecolor=col, markersize=6, markeredgewidth=1.5)

    ax_bot.set_yticks(range(len(races)))
    ax_bot.set_yticklabels(races, fontsize=9)
    ax_bot.set_xlabel("TrackTemp (C)")
    ax_bot.set_xlim(20, 46)
    ax_bot.grid(axis="x", alpha=0.3)

    plt.tight_layout()
    out_path = os.path.join(common.FIG_DIR, "fig_k4_tracktemp_thresholds.png")
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    print(f"Saved figure: {out_path}")


def plot_flag_split_context(splits_df, dry_df, wrapper, gbr):
    """H1: show how flag splits push predictions negative and pull caution/out laps near 0."""
    flags = ["IsSafetyCar", "IsVSC", "IsOutLap"]
    fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(13.5, 5.2))

    # Left panel: number of trees splitting on each flag + shallow (depth <= 2) + mean branch delta
    total_trees = []
    shallow_trees = []
    mean_deltas = []

    print("\n=== K4: Flag Split Census (H1) ===")
    for fl in flags:
        sub = splits_df[splits_df["feature"] == fl]
        n_trees_any = int(sub["tree_idx"].nunique())
        n_trees_d2 = int(sub[sub["depth"] <= 2]["tree_idx"].nunique())
        # Right branch corresponds to flag > 0.5 (i.e. flag == 1)
        delta_lr = (sub["right_val"] - sub["left_val"]).mean() if len(sub) else 0.0
        total_trees.append(n_trees_any)
        shallow_trees.append(n_trees_d2)
        mean_deltas.append(float(delta_lr))
        print(
            f"  {fl:<12s}: {len(sub):>2d} splits across {n_trees_any:>2d}/100 trees "
            f"({n_trees_d2:>2d} trees at depth <= 2) | mean(right - left leaf) = {delta_lr:+.3f}"
        )

    x = np.arange(len(flags))
    w = 0.35
    ax_left.bar(x - w / 2, total_trees, width=w, color="#2952cc", label="Trees with split (any depth)")
    ax_left.bar(x + w / 2, shallow_trees, width=w, color="#e07b00", label="Trees with split at depth <= 2")
    for i in range(len(flags)):
        ax_left.text(x[i] - w / 2, total_trees[i] + 0.6, str(total_trees[i]), ha="center", fontsize=9)
        ax_left.text(x[i] + w / 2, shallow_trees[i] + 0.6, str(shallow_trees[i]), ha="center", fontsize=9)
        ax_left.text(
            x[i],
            max(total_trees[i], shallow_trees[i]) + 4.5,
            f"leaf shift:\n{mean_deltas[i]:+.2f}",
            ha="center",
            fontsize=8,
            color="#8b0000",
        )

    ax_left.set_xticks(x)
    ax_left.set_xticklabels(flags, fontsize=10)
    ax_left.set_ylim(0, max(total_trees) + 14)
    ax_left.set_ylabel("Number of trees (out of 100)")
    ax_left.set_title("Flag Split Counts & Branch Shift (flag=1 vs flag=0)\n(before learning_rate=0.08 scaling)")
    ax_left.legend(loc="upper left", fontsize=8, frameon=True)
    ax_left.grid(axis="y", alpha=0.3)

    # Right panel: actual predicted vs true DegradationDelta on flag==1 rows vs green laps
    X_all = common.prepare_X(dry_df, wrapper)
    preds = np.clip(gbr.predict(X_all), 0.0, None)
    dry_df = dry_df.copy()
    dry_df["Pred"] = preds

    green_sub = dry_df[common.green_lap_mask(dry_df)]
    slices = [
        ("Green laps", green_sub),
        ("IsOutLap=1", dry_df[dry_df["IsOutLap"].astype(bool)]),
        ("IsVSC=1", dry_df[dry_df["IsVSC"].astype(bool)]),
        ("IsSafetyCar=1", dry_df[dry_df["IsSafetyCar"].astype(bool)]),
    ]

    labels = []
    pred_lists = []
    print("\n=== K4: Actual Predictions on Flag=1 Rows vs Green Laps ===")
    for name, s in slices:
        labels.append(f"{name}\n(n={len(s)})")
        pred_lists.append(s["Pred"].values)
        zero_share = float((s["DegradationDelta"] == 0).mean() * 100.0)
        print(
            f"  {name:<15s} (n={len(s):>4d}): true_zero={zero_share:5.1f}% | "
            f"mean_pred={s['Pred'].mean():.3f} s | median_pred={s['Pred'].median():.3f} s"
        )

    bp = ax_right.boxplot(pred_lists, tick_labels=labels, patch_artist=True, showfliers=False)
    box_colors = ["#2e8b57", "#d6262b", "#e07b00", "#8e44ad"]
    for patch, c in zip(bp["boxes"], box_colors):
        patch.set_facecolor(c)
        patch.set_alpha(0.65)
    for i, vals in enumerate(pred_lists, start=1):
        y_txt = np.percentile(vals, 75) + 0.08
        ax_right.text(i, y_txt, f"med={np.median(vals):.2f}s", ha="center", va="bottom", fontsize=8)

    ax_right.set_ylabel("Predicted DegradationDelta (s)")
    ax_right.set_title("Model Output Distribution by Flag Group\n(outliers hidden; caution/out laps collapse near 0 s)")
    ax_right.grid(axis="y", alpha=0.3)

    fig.suptitle(
        "K4 (H1): How the Flag Shortcut Appears Inside the 100 GBR Trees",
        fontsize=12,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out_path = os.path.join(common.FIG_DIR, "fig_k4_flag_split_context.png")
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    print(f"Saved figure: {out_path}")


def main():
    os.makedirs(common.FIG_DIR, exist_ok=True)
    wrapper = common.load_model()
    gbr = wrapper.model
    df = common.load_curated_telemetry()
    df["RaceKey"] = common.race_key(df)

    dry_df = df[
        df["LapTimeSeconds"].notna()
        & df["DegradationDelta"].notna()
        & df["Compound"].isin(common.DRY_COMPOUNDS)
    ].copy()

    splits_df = collect_splits(gbr)
    n_trees = gbr.estimators_.shape[0]
    print(f"=== K4: Tree-Split Census ({n_trees} trees, {len(splits_df)} total split nodes) ===")
    for feat, cnt in splits_df["feature"].value_counts().items():
        n_t = int(splits_df[splits_df["feature"] == feat]["tree_idx"].nunique())
        print(f"  {feat:<20s}: {cnt:>4d} splits ({n_t:>3d}/100 trees)")

    # Print quantiles of TyreLife / EffectiveTyreLife thresholds for H4 check
    for tf in ["EffectiveTyreLife", "TyreLife"]:
        vals = splits_df[splits_df["feature"] == tf]["threshold"].values
        q25, q50, q75 = np.percentile(vals, [25, 50, 75])
        print(f"  {tf:<20s} thresholds: min={vals.min():.1f}, Q25={q25:.1f}, med={q50:.1f}, Q75={q75:.1f}, max={vals.max():.1f}")

    plot_split_heatmap(splits_df, n_trees)
    plot_tracktemp_thresholds(splits_df, dry_df)
    plot_flag_split_context(splits_df, dry_df, wrapper, gbr)


if __name__ == "__main__":
    main()
