"""
D5 (stretch) — Race replay with the 'fixed' model — Pair A (human-only), Phase II white-box analysis.

Research question: What did the model learn?
Hypotheses: Impact on the strategy engine (the closing arc of the story).

Purpose:
    Only if D2-D4 are clean: run the test_pipeline.py race replay with the
D2 'fixed' model and show whether the pit-stop recommendation changes.
Read src/simulation/race_simulator.py first to see how the model is
injected — copy the mechanism into this directory, never modify core.
If the replay cannot be reused, document why (counts as a failed
approach — allowed in the presentation if explained).

Expected outputs:
    - figures/fig_d5_race_replay_comparison.png (before/after strategy call)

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
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

from src.simulation.race_simulator import RaceSimulator
from common import load_curated_telemetry
from d_reproduce_baseline import ARTIFACTS

FIGURES = os.path.join(HERE, "figures")
DRIVER = "VER"
FOCUS = (2024, "Japan")     # race with the most changed calls


def replay(race_df, model):
    sim = RaceSimulator(race_df=race_df, target_driver=DRIVER, model=model)
    return sim.run_replay().set_index("LapNumber")


def box_laps(result):
    return [lap for lap, action in result["PrimaryAction"].items() if "BOX" in str(action)]


def as_ranges(laps):
    """[24, 25, 26, 33] -> '24-26, 33' (the engine repeats BOX on consecutive laps)."""
    if not laps:
        return "none"
    parts, start, prev = [], laps[0], laps[0]
    for lap in laps[1:] + [None]:
        if lap is not None and lap == prev + 1:
            prev = lap
            continue
        parts.append(f"{start}" if start == prev else f"{start}-{prev}")
        if lap is not None:
            start = prev = lap
    return ", ".join(parts)


if __name__ == "__main__":
    df = load_curated_telemetry()
    baseline = joblib.load(os.path.join(ARTIFACTS, "baseline_retrained.joblib"))
    fixed = joblib.load(os.path.join(ARTIFACTS, "ablation1_no_zero_labels.joblib"))

    summary = []
    focus_results = None
    for (year, race), race_df in df.groupby(["Year", "Race"]):
        if DRIVER not in race_df["Driver"].values:
            continue
        r_base = replay(race_df.copy(), baseline)
        r_fixed = replay(race_df.copy(), fixed)
        changed = (r_base["PrimaryAction"] != r_fixed["PrimaryAction"]).sum()
        summary.append({
            "Race": f"{year} {race}",
            "Laps": len(r_base),
            "BOX calls baseline": as_ranges(box_laps(r_base)),
            "BOX calls fixed": as_ranges(box_laps(r_fixed)),
            "Laps with different action": int(changed),
            "Mean laps-to-cliff baseline": round(r_base["LapsToCliff"].mean(), 1),
            "Mean laps-to-cliff fixed": round(r_fixed["LapsToCliff"].mean(), 1),
        })
        if (year, race) == FOCUS:
            focus_results = (r_base, r_fixed)

    summary = pd.DataFrame(summary)
    pd.set_option("display.width", 200)
    print(summary.to_string(index=False))
    summary.to_csv(os.path.join(FIGURES, "d5_replay_summary.csv"), index=False)

    # --- Figure: focus race, laps-to-cliff + BOX calls for both models ---
    r_base, r_fixed = focus_results
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(r_base.index, r_base["LapsToCliff"], label="Baseline model", drawstyle="steps-mid")
    ax.plot(r_fixed.index, r_fixed["LapsToCliff"], label="Fixed model (A1: no zero labels)",
            drawstyle="steps-mid", linestyle="--")
    for laps, color, y, name in [(box_laps(r_base), "tab:blue", 1.02, "baseline BOX"),
                                 (box_laps(r_fixed), "tab:orange", 1.08, "fixed BOX")]:
        for lap in laps:
            ax.axvline(lap, color=color, alpha=0.3)
        ax.text(0.01, y, f"{name}: laps {as_ranges(laps)}", transform=ax.transAxes,
                color=color, fontsize=9)
    sc = r_base[r_base["TrackStatus"].astype(str).str.contains("4")].index
    if len(sc):
        ax.axvspan(sc.min() - 0.5, sc.max() + 0.5, color="gold", alpha=0.2, label="Safety Car")
    ax.set_xlabel("Lap")
    ax.set_ylabel("Predicted laps until tyre cliff")
    ax.set_title(f"{FOCUS[0]} {FOCUS[1]} replay for {DRIVER}: does the fixed model change the strategy call?",
                 pad=30)
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES, "fig_d5_race_replay_comparison.png"), dpi=150)
    print("saved fig_d5_race_replay_comparison.png + d5_replay_summary.csv")