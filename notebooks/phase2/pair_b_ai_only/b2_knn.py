"""B2: k-nearest neighbours in the model's (standardised) feature space.

A tree ensemble predicts roughly what similar training laps were labelled.
So: who are a lap's neighbours, what labels do they carry, and which race do they come from?
Run from repo root: python notebooks/phase2/pair_b_ai_only/b2_knn.py
"""

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from common import FIG_DIR, FLAGS, LAP_TYPES, load, shap_values

K = 10


def neighbours(X, cols, k=K):
    Z = StandardScaler().fit_transform(X[cols])
    _, idx = NearestNeighbors(n_neighbors=k + 1).fit(Z).kneighbors(Z)
    return idx[:, 1:]  # drop the lap itself


def h1_zero_neighbours(rows, X):
    """Share of zero-label neighbours, with and without the three flags in the space."""
    out = {}
    for name, cols in [("all 9 features", list(X.columns)),
                       ("without the 3 flags", [c for c in X.columns if c not in FLAGS])]:
        labels = rows["DegradationDelta"].values[neighbours(X, cols)]
        out[name] = pd.Series((labels == 0).mean(axis=1)).groupby(rows["LapType"]).mean()
    table = pd.DataFrame(out).reindex(LAP_TYPES)
    table["prediction"] = rows.groupby("LapType")["Prediction"].mean()

    fig, ax = plt.subplots(figsize=(10, 5))
    table[["all 9 features", "without the 3 flags"]].plot.bar(ax=ax, rot=0, color=["#3F51B5", "#9FA8DA"])
    ax.set_ylabel(f"share of the {K} nearest training laps with label = 0")
    ax.set_ylim(0, 1.05)
    ax.set_title("Caution laps sit among zero-label laps even when the flags are removed")
    ax.set_xlabel("")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig_b2_h1_zero_label_neighbours.png"), dpi=160)
    plt.close(fig)
    return table


def h2_race_purity(rows, X):
    """How often a lap's neighbours come from the same race, with and without TrackTemp."""
    out = {}
    for name, cols in [("with TrackTemp", list(X.columns)),
                       ("without TrackTemp", [c for c in X.columns if c != "TrackTemp"])]:
        race = rows["RaceEvent"].values
        same = (race[neighbours(X, cols)] == race[:, None]).mean(axis=1)
        out[name] = pd.Series(same).groupby(rows["RaceEvent"]).mean()
    table = pd.DataFrame(out)
    overall = {k: float(np.mean(v)) for k, v in table.items()}

    fig, ax = plt.subplots(figsize=(11, 5))
    table.plot.bar(ax=ax, rot=30, color=["#E65100", "#FFCC80"])
    ax.axhline(1 / 8, color="black", ls=":", lw=1, label="chance (1 of 8 races)")
    ax.set_ylabel(f"share of {K} neighbours from the same race")
    ax.set_title("TrackTemp alone makes neighbourhoods race-pure "
                 f"({overall['without TrackTemp']:.0%} -> {overall['with TrackTemp']:.0%})")
    ax.set_xlabel("")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig_b2_h2_race_purity.png"), dpi=160)
    plt.close(fig)
    return table


def h3_ver_offset(rows, X, S):
    """VER green laps vs their nearest non-VER green laps: what offset does the data show?"""
    cols = [c for c in X.columns if c not in FLAGS + ["IsVerstappen"]]
    green = rows["LapType"] == "Green"
    ref, ver = green & (rows["Driver"] != "VER"), green & (rows["Driver"] == "VER")
    scaler = StandardScaler().fit(X.loc[green, cols])
    nn = NearestNeighbors(n_neighbors=K).fit(scaler.transform(X.loc[ref, cols]))
    _, idx = nn.kneighbors(scaler.transform(X.loc[ver, cols]))
    ref_labels = rows.loc[ref, "DegradationDelta"].values[idx].mean(axis=1)
    table = pd.DataFrame({
        "race": rows.loc[ver, "RaceEvent"].values,
        "offset in data (kNN)": rows.loc[ver, "DegradationDelta"].values - ref_labels,
        "offset learned (SHAP)": S.loc[ver, "IsVerstappen"].values,
    }).groupby("race").mean()

    fig, ax = plt.subplots(figsize=(11, 5))
    table.plot.bar(ax=ax, rot=30, color=["#90CAF9", "#0600EF"])
    ax.axhline(0, color="black", lw=0.8)
    ax.set_ylabel("VER minus similar non-VER laps (s)")
    ax.set_title("Real VER offset changes by race; the model learned one constant (except 2024 Bahrain)")
    ax.set_xlabel("")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig_b2_h3_ver_offset.png"), dpi=160)
    plt.close(fig)
    return table


def main():
    os.makedirs(FIG_DIR, exist_ok=True)
    rows, X, model = load()
    S = shap_values(model, X)
    pd.set_option("display.width", 200)
    h1 = h1_zero_neighbours(rows, X)
    h2 = h2_race_purity(rows, X)
    h3 = h3_ver_offset(rows, X, S)
    print("H1 share of zero-label neighbours:\n", h1.round(2), "\n")
    print("H2 same-race neighbour share:\n", h2.round(2), "\n overall:", h2.mean().round(2).to_dict(), "\n")
    print("H3 VER offset, data vs learned:\n", h3.round(2))
    print(" correlation across races:", round(h3.corr().iloc[0, 1], 2))


if __name__ == "__main__":
    main()
