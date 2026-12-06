"""
D4 — Ablation 3: retrain without IsVerstappen — Pair A (human-only), Phase II white-box analysis.

Research question: What did the model learn?
Hypotheses: H3 — real effect or proxy?

Purpose:
    Retrain without the driver flag; measure green-lap error change (VER
and PER separately, and per race — recall the Phase I finding that the
gap was Monaco-driven). Then the joint step with Kirill (K6): compare
PDPs baseline vs this model to see whether other features absorbed the
driver effect.

Expected outputs:
    - artifacts/ablation3_no_driver.joblib
    - figures/fig_d4_driver_ablation.png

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

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from common import load_curated_telemetry, green_lap_mask, FEATURE_ORDER
from d_reproduce_baseline import training_rows, make_model, predict, ARTIFACTS

FIGURES = os.path.join(HERE, "figures")
NO_DRIVER_FEATURES = [f for f in FEATURE_ORDER if f != "IsVerstappen"]


def mae_table(rows, pred_base, pred_abl, by):
    err = pd.DataFrame({
        by: rows[by].values,
        "baseline": np.abs(rows["DegradationDelta"].values - pred_base),
        "no_driver": np.abs(rows["DegradationDelta"].values - pred_abl),
    })
    table = err.groupby(by).agg(n=("baseline", "size"),
                                baseline=("baseline", "mean"),
                                no_driver=("no_driver", "mean"))
    table["change"] = table["no_driver"] - table["baseline"]
    return table


if __name__ == "__main__":
    os.makedirs(FIGURES, exist_ok=True)
    df = load_curated_telemetry()
    train = training_rows(df)

    baseline = joblib.load(os.path.join(ARTIFACTS, "baseline_retrained.joblib"))

    ablation = make_model()
    ablation.FEATURE_COLS = NO_DRIVER_FEATURES
    ablation.fit(train)
    joblib.dump(ablation, os.path.join(ARTIFACTS, "ablation3_no_driver.joblib"))

    green = train[green_lap_mask(train)].copy()
    green["Group"] = np.where(green["Driver"] == "VER", "VER",
                              np.where(green["Driver"] == "PER", "PER", "Other drivers"))
    p_base = predict(baseline, green)
    p_abl = predict(ablation, green)

    by_group = mae_table(green, p_base, p_abl, "Group").loc[["VER", "PER", "Other drivers"]]
    print(f"Green-lap MAE by driver group (n={len(green)}):")
    print(by_group.round(3))

    ver = green[green["Group"] == "VER"]
    ver_mask = (green["Group"] == "VER").values
    by_race = mae_table(ver, p_base[ver_mask], p_abl[ver_mask], "Race")
    print("\nVER green-lap MAE by race:")
    print(by_race.round(3))

    # Direct size of the learned driver effect: flip the flag on VER's laps
    flipped = ver.copy()
    flipped["IsVerstappen"] = 0
    effect = predict(baseline, ver) - predict(baseline, flipped)
    print(f"\nBaseline what-if on VER laps (n={len(ver)}): prediction(VER) - prediction(not VER)")
    print(f"  mean={effect.mean():.3f} s  min={effect.min():.3f}  max={effect.max():.3f}")

    by_group.to_csv(os.path.join(FIGURES, "d4_mae_by_group.csv"))
    by_race.to_csv(os.path.join(FIGURES, "d4_ver_mae_by_race.csv"))

    # --- Figure ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5), gridspec_kw={"width_ratios": [2, 3]})
    x = np.arange(len(by_group))
    ax1.bar(x - 0.2, by_group["baseline"], width=0.4, label="Baseline")
    ax1.bar(x + 0.2, by_group["no_driver"], width=0.4, label="Without IsVerstappen")
    ax1.set_xticks(x, [f"{g}\n(n={n})" for g, n in by_group["n"].items()])
    ax1.set_ylabel("Green-lap MAE (s)")
    ax1.set_title("Error by driver group")
    ax1.legend()

    x = np.arange(len(by_race))
    ax2.bar(x, by_race["change"],
            color=["tab:red" if c > 0 else "tab:green" for c in by_race["change"]])
    ax2.axhline(0, color="grey", linewidth=1)
    ax2.set_xticks(x, [f"{r}\n(n={n})" for r, n in by_race["n"].items()], fontsize=8)
    ax2.set_ylabel("Change in VER MAE (s)  — positive = worse without flag")
    ax2.set_title(f"VER: effect of removing the driver flag, per race\n"
                  f"(what-if on baseline: VER flag adds {effect.mean():.3f} s on average)")
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES, "fig_d4_driver_ablation.png"), dpi=150)
    print("\nsaved ablation artifact + figure + 2 CSVs")
