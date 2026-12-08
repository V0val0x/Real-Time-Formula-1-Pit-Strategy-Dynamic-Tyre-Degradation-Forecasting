"""B1: SHAP (TreeSHAP, exact for the GBR) grouped by lap type, race, driver and tyre age.

H1 zero-label shortcut | H2 TrackTemp as race proxy | H3 driver flag | H4 tyre cliff
Run from repo root: python notebooks/phase2/pair_b_ai_only/b1_shap.py
"""

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import FIG_DIR, FLAGS, LAP_TYPES, base_value, load, shap_values

RACE_COLORS = dict(zip(
    ["2023 Austria", "2023 Bahrain", "2023 Great Britain", "2023 Monaco",
     "2023 Monza", "2023 Spain", "2024 Bahrain", "2024 Japan"],
    plt.get_cmap("tab10").colors,
))


def h1_lap_types(rows, S, base):
    mean_shap = S.groupby(rows["LapType"]).mean().reindex(LAP_TYPES)
    summary = rows.groupby("LapType")[["Prediction", "DegradationDelta"]].mean().reindex(LAP_TYPES)
    summary["n"] = rows["LapType"].value_counts()

    fig, axes = plt.subplots(1, 2, figsize=(17, 5.5), gridspec_kw={"width_ratios": [2.2, 1]})
    lim = np.abs(mean_shap.values).max()
    im = axes[0].imshow(mean_shap.values, cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="auto")
    axes[0].set_xticks(range(S.shape[1]), S.columns, rotation=30, ha="right")
    axes[0].set_yticks(range(len(LAP_TYPES)), [f"{t} (n={summary.loc[t, 'n']})" for t in LAP_TYPES])
    for i in range(len(LAP_TYPES)):
        for j in range(S.shape[1]):
            v = mean_shap.values[i, j]
            if abs(v) >= 0.05:
                axes[0].text(j, i, f"{v:+.2f}", ha="center", va="center", fontsize=9)
    fig.colorbar(im, ax=axes[0], label="mean SHAP (s)")
    axes[0].set_title("Which features push the prediction, per lap type")

    x = np.arange(len(LAP_TYPES))
    axes[1].bar(x - 0.2, summary["DegradationDelta"], 0.4, label="label (mean)", color="#9E9E9E")
    axes[1].bar(x + 0.2, summary["Prediction"], 0.4, label="prediction (mean)", color="#FF9800")
    axes[1].axhline(base, color="black", ls="--", lw=1, label=f"SHAP base value {base:.2f} s")
    axes[1].set_xticks(x, LAP_TYPES, rotation=20)
    axes[1].set_ylabel("seconds")
    axes[1].set_title("Label vs prediction")
    axes[1].legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig_b1_h1_shap_by_laptype.png"), dpi=160)
    plt.close(fig)
    mean_shap.round(3).to_csv(os.path.join(FIG_DIR, "b1_h1_mean_shap_by_laptype.csv"))
    return mean_shap


def h2_tracktemp(rows, S):
    green = rows["LapType"] == "Green"
    fig, axes = plt.subplots(1, 2, figsize=(16, 5.5))
    for race, color in RACE_COLORS.items():
        m = green & (rows["RaceEvent"] == race)
        axes[0].scatter(rows.loc[m, "TrackTemp"], S.loc[m, "TrackTemp"], s=6, alpha=0.5, color=color, label=race)
    axes[0].axhline(0, color="black", lw=0.8)
    axes[0].set_xlabel("TrackTemp (°C)")
    axes[0].set_ylabel("SHAP of TrackTemp (s)")
    hidden = (green & ~S["TrackTemp"].between(-2, 4)).sum()
    axes[0].set_ylim(-2, 4)
    axes[0].set_title(f"TrackTemp effect: one cloud per race ({hidden} laps outside view)")
    axes[0].legend(markerscale=3, fontsize=8, ncol=2)

    per_race = pd.DataFrame({"shap": S.loc[green, "TrackTemp"], "race": rows.loc[green, "RaceEvent"],
                             "temp": rows.loc[green, "TrackTemp"]})
    order = per_race.groupby("race")["temp"].median().sort_values().index
    axes[1].boxplot([per_race.loc[per_race["race"] == r, "shap"] for r in order], showfliers=False)
    axes[1].set_xticks(range(1, len(order) + 1),
                       [f"{r}\n{per_race.loc[per_race['race'] == r, 'temp'].median():.0f}°C" for r in order],
                       rotation=30, ha="right", fontsize=8)
    axes[1].axhline(0, color="black", lw=0.8)
    axes[1].set_ylabel("SHAP of TrackTemp (s)")
    axes[1].set_title("Per race, sorted by median track temp: not monotonic")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig_b1_h2_tracktemp_by_race.png"), dpi=160)
    plt.close(fig)
    return per_race.groupby("race").agg(mean=("shap", "mean"), std=("shap", "std"),
                                        tmin=("temp", "min"), tmax=("temp", "max"))


def h3_driver(rows, S):
    rb = rows["Driver"].isin(["VER", "PER"]) & (rows["LapType"] == "Green")
    ver = rows["Driver"] == "VER"
    by_race = S.loc[ver, "IsVerstappen"].groupby(rows.loc[ver, "RaceEvent"]).mean()
    abs_by_driver = S[rb].abs().groupby(rows.loc[rb, "Driver"]).mean().T

    fig, axes = plt.subplots(1, 2, figsize=(16, 5))
    axes[0].bar(by_race.index, by_race.values, color=["#E10600" if v > 0 else "#0600EF" for v in by_race])
    axes[0].axhline(0, color="black", lw=0.8)
    axes[0].set_ylabel("mean SHAP of IsVerstappen on VER laps (s)")
    axes[0].set_title("Driver flag: ~-0.15 s everywhere, flips sign in 2024 Bahrain")
    axes[0].tick_params(axis="x", rotation=30)
    abs_by_driver[["VER", "PER"]].plot.barh(ax=axes[1], color={"VER": "#0600EF", "PER": "#E10600"})
    axes[1].set_xlabel("mean |SHAP| on green laps (s)")
    axes[1].set_title("How much each feature matters, VER vs PER")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig_b1_h3_driver_flag.png"), dpi=160)
    plt.close(fig)
    return by_race


def h4_tyre_age(rows, S):
    green = rows["LapType"] == "Green"
    age_shap = S["TyreLife"] + S["EffectiveTyreLife"]
    fig, ax = plt.subplots(figsize=(10, 5.5))
    for comp, color in [("SOFT", "#E10600"), ("MEDIUM", "#F5C400"), ("HARD", "#555555")]:
        m = green & (rows["Compound"] == comp)
        curve = age_shap[m].groupby(rows.loc[m, "TyreLife"]).mean()
        n = rows.loc[m, "TyreLife"].value_counts()
        curve = curve[n.reindex(curve.index) >= 10]  # ages with at least 10 laps
        ax.plot(curve.index, curve.values, marker=".", color=color, label=comp)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xlabel("tyre age (laps, ages with >= 10 green laps)")
    ax.set_ylabel("SHAP of TyreLife + EffectiveTyreLife (s)")
    ax.set_title("What tyre age adds to the prediction: no smooth wear curve")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig_b1_h4_tyre_age.png"), dpi=160)
    plt.close(fig)


def main():
    os.makedirs(FIG_DIR, exist_ok=True)
    rows, X, model = load()
    S = shap_values(model, X)
    base = base_value(model, X, S)

    mean_shap = h1_lap_types(rows, S, base)
    temp = h2_tracktemp(rows, S)
    driver = h3_driver(rows, S)
    h4_tyre_age(rows, S)

    pd.set_option("display.width", 200)
    print(f"base value {base:.3f} s, {len(rows)} training laps\n")
    print("H1 mean SHAP by lap type:\n", mean_shap.round(2).T, "\n")
    for f in FLAGS:
        print(f"  mean SHAP of {f} on laps where it is on: {S.loc[rows[f], f].mean():+.2f} s")
    print("\nH2 TrackTemp SHAP per race (green laps):\n", temp.round(2), "\n")
    print("H3 IsVerstappen SHAP on VER laps by race:\n", driver.round(3))


if __name__ == "__main__":
    main()
