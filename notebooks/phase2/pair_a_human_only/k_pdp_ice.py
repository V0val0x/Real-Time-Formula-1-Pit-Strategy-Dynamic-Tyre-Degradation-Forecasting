"""
K3 — Partial dependence (PDP) + ICE curves — Pair A (human-only), Phase II white-box analysis.

Research question: What did the model learn?
Hypotheses: H4 (learned vs engineered cliff), H2 (TrackTemp by race), H3 (driver split).

Purpose:
    Compute ICE and PDP curves manually by sweeping one feature while holding
other features fixed (the Phase I what-if idea applied to white-box curves).
Compare learned TyreLife curves against the strategy engine's cliff detector,
check whether TrackTemp ICE curves separate by race, and compare VER vs PER.

Expected outputs:
    - figures/fig_k3_pdp_tyrelife_by_compound.png (H4: cliff? at what age?)
    - figures/fig_k3_ice_tracktemp_by_race.png (H2: race separation?)
    - figures/fig_k3_pdp_ver_vs_per.png (H3 support)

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

import common


def compute_ice(gbr, X_sub, cols_to_set, grid):
    """Sweep one feature (or linked pair of features) across grid values."""
    ice = np.zeros((len(X_sub), len(grid)))
    X_tmp = X_sub.copy()
    for j, val in enumerate(grid):
        for col in cols_to_set:
            X_tmp[col] = val
        ice[:, j] = gbr.predict(X_tmp)
    return ice


def plot_tyrelife_by_compound(wrapper, gbr, green_df):
    """H4: compare learned TyreLife/EffectiveTyreLife curves with detect_tyre_cliff."""
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8), sharey=True)
    age_grid = np.arange(1, 41, dtype=float)
    comp_colors = {"SOFT": "#d6262b", "MEDIUM": "#d4a000", "HARD": "#4f5b66"}

    print("\n=== K3: Compound Tyre-Age PDP vs Engineered Cliff (H4) ===")
    for ax, comp in zip(axes, common.DRY_COMPOUNDS):
        sub = green_df[green_df["Compound"] == comp]
        X_sub = common.prepare_X(sub, wrapper)

        # Joint sweep: on green laps TyreLife and EffectiveTyreLife grow 1-for-1
        ice_joint = compute_ice(gbr, X_sub, ["TyreLife", "EffectiveTyreLife"], age_grid)
        pdp_joint = ice_joint.mean(axis=0)
        q25 = np.percentile(ice_joint, 25, axis=0)
        q75 = np.percentile(ice_joint, 75, axis=0)

        # Single-feature sweep of EffectiveTyreLife alone (holding TyreLife fixed)
        ice_eff = compute_ice(gbr, X_sub, ["EffectiveTyreLife"], age_grid)
        pdp_eff = ice_eff.mean(axis=0)

        col = comp_colors[comp]
        ax.fill_between(age_grid, q25, q75, color=col, alpha=0.18, label="ICE IQR (25-75%)")
        ax.plot(age_grid, pdp_joint, color=col, lw=2.5, label="PDP (TyreLife + Eff. jointly)")
        ax.plot(age_grid, pdp_eff, color="#222222", lw=1.5, ls="--", label="PDP (Eff.TyreLife only)")

        # Check engineered cliff detector from median green conditions of this compound
        med_temp = float(sub["TrackTemp"].median())
        med_fuel = float(sub["FuelRemainingKg"].median())
        cliff_lap, cliff_deg = wrapper.detect_tyre_cliff(comp, 1.0, med_temp, med_fuel)
        if cliff_lap < 35:
            ax.axvline(cliff_lap + 1, color="#8b0000", ls=":", lw=1.8)
            ax.text(
                cliff_lap + 1.5,
                0.86,
                f"Engine cliff\nlap {cliff_lap + 1}",
                transform=ax.get_xaxis_transform(),
                color="#8b0000",
                fontsize=8,
                va="top",
            )

        # Check largest single-lap jump on the learned PDP curve
        diffs = np.diff(pdp_joint)
        max_jump = float(diffs.max())
        max_jump_age = int(age_grid[np.argmax(diffs) + 1])
        print(
            f"  {comp:<6s} (n={len(sub):>4d}): PDP range {pdp_joint.min():.2f} -> {pdp_joint.max():.2f} s | "
            f"max 1-lap PDP step = {max_jump:+.3f} s at age {max_jump_age} | "
            f"detect_tyre_cliff (from age 1, T={med_temp:.1f}C, fuel={med_fuel:.0f}kg) = {cliff_lap} laps (deg={cliff_deg}s)"
        )

        ax.set_title(f"{comp} (n={len(sub):,} green laps)")
        ax.set_xlabel("Tyre age (laps)")
        ax.grid(alpha=0.3)
        ax.legend(loc="upper left", fontsize=8, frameon=True)

    axes[0].set_ylabel("Predicted DegradationDelta (s)")
    fig.suptitle(
        "K3 (H4): Learned Tyre-Age PDP Curves vs Strategy Engine Cliff Detector",
        fontsize=12,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out_path = os.path.join(common.FIG_DIR, "fig_k3_pdp_tyrelife_by_compound.png")
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    print(f"Saved figure: {out_path}")


def plot_tracktemp_by_race(wrapper, gbr, green_df):
    """H2: plot TrackTemp ICE curves colored by race + actual race temperature ranges."""
    rng = np.random.RandomState(42)
    races = sorted(green_df["RaceKey"].unique())
    temp_grid = np.linspace(20.0, 46.0, 53)  # 0.5 C steps
    palette = ["#2952cc", "#d6262b", "#0e9a9a", "#8e44ad", "#e07b00", "#2e8b57", "#b03a76", "#4f5b66"]

    fig, (ax_top, ax_bot) = plt.subplots(
        2, 1, figsize=(11.5, 7.6), sharex=True, gridspec_kw={"height_ratios": [2.4, 1.0]}
    )

    all_sampled_X = []
    print("\n=== K3: TrackTemp ICE by Race (H2) ===")
    for idx, (race, col) in enumerate(zip(races, palette)):
        sub = green_df[green_df["RaceKey"] == race]
        n_take = min(25, len(sub))
        sample_idx = rng.choice(sub.index.values, size=n_take, replace=False)
        sub_sample = sub.loc[sample_idx]
        X_sub = common.prepare_X(sub_sample, wrapper)
        all_sampled_X.append(X_sub)

        ice = compute_ice(gbr, X_sub, ["TrackTemp"], temp_grid)
        for row_curve in ice:
            ax_top.plot(temp_grid, row_curve, color=col, alpha=0.22, lw=0.9)

        race_mean = ice.mean(axis=0)
        t_min, t_med, t_max = sub["TrackTemp"].min(), sub["TrackTemp"].median(), sub["TrackTemp"].max()
        ax_top.plot(
            temp_grid,
            race_mean,
            color=col,
            lw=2.2,
            label=f"{race} (n={len(sub)}, T={t_min:.0f}-{t_max:.0f}C)",
        )

        # Bottom subplot: actual temperature span per race
        ax_bot.plot([t_min, t_max], [idx, idx], color=col, lw=4.0, solid_capstyle="round")
        ax_bot.plot(t_med, idx, "o", color="white", markeredgecolor=col, markersize=6, markeredgewidth=1.5)

        print(
            f"  {race:<20s} (n={len(sub):>4d}): TrackTemp [{t_min:.1f}, {t_max:.1f}] C (med {t_med:.1f} C) | "
            f"mean ICE span [{race_mean.min():.2f}, {race_mean.max():.2f}] s"
        )

    # Overall PDP across the balanced race sample
    X_all = np.vstack([x.values for x in all_sampled_X])
    import pandas as pd
    X_all_df = pd.DataFrame(X_all, columns=common.FEATURE_ORDER)
    pdp_all = compute_ice(gbr, X_all_df, ["TrackTemp"], temp_grid).mean(axis=0)
    ax_top.plot(temp_grid, pdp_all, color="black", lw=2.4, ls="--", label="Overall PDP (balanced sample)")

    # Print biggest step jumps in overall TrackTemp PDP
    diffs = np.diff(pdp_all)
    top_jumps = np.argsort(np.abs(diffs))[::-1][:4]
    print("  Largest TrackTemp PDP jumps:")
    for j in top_jumps:
        print(f"    T = {temp_grid[j]:.1f} -> {temp_grid[j+1]:.1f} C : {diffs[j]:+.3f} s")

    ax_top.set_ylabel("Predicted DegradationDelta (s)")
    ax_top.set_ylim(-0.3, 6.2)
    ax_top.set_title("K3 (H2): TrackTemp ICE Curves Colored by Race (25 green laps/race; y zoomed to 6.2s)")
    ax_top.legend(loc="upper left", fontsize=8, ncol=2, frameon=True)
    ax_top.grid(alpha=0.3)

    ax_bot.set_yticks(range(len(races)))
    ax_bot.set_yticklabels(races, fontsize=9)
    ax_bot.set_xlabel("TrackTemp (C)")
    ax_bot.set_title("Actual TrackTemp range per race in the dataset (dot = median)")
    ax_bot.grid(axis="x", alpha=0.3)

    plt.tight_layout()
    out_path = os.path.join(common.FIG_DIR, "fig_k3_ice_tracktemp_by_race.png")
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    print(f"Saved figure: {out_path}")


def plot_ver_vs_per(wrapper, gbr, green_df):
    """H3: compare ICE/PDP for VER vs PER green laps across 3 continuous features."""
    rb_df = green_df[green_df["Driver"].isin(["VER", "PER"])].copy()
    ver_df = rb_df[rb_df["Driver"] == "VER"]
    per_df = rb_df[rb_df["Driver"] == "PER"]

    X_ver = common.prepare_X(ver_df, wrapper)
    X_per = common.prepare_X(per_df, wrapper)

    specs = [
        ("EffectiveTyreLife", np.arange(1, 41, dtype=float), "EffectiveTyreLife (laps)"),
        ("TrackTemp", np.linspace(20.0, 46.0, 53), "TrackTemp (C)"),
        ("FuelRemainingKg", np.linspace(5.0, 105.0, 41), "FuelRemainingKg (kg)"),
    ]

    rng = np.random.RandomState(42)
    ver_sample_idx = rng.choice(len(X_ver), size=min(40, len(X_ver)), replace=False)
    per_sample_idx = rng.choice(len(X_per), size=min(40, len(X_per)), replace=False)

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8), sharey=True)
    print("\n=== K3: VER vs PER PDP Comparison (H3) ===")

    for ax, (feat, grid, xlabel) in zip(axes, specs):
        ice_v = compute_ice(gbr, X_ver, [feat], grid)
        ice_p = compute_ice(gbr, X_per, [feat], grid)
        pdp_v = ice_v.mean(axis=0)
        pdp_p = ice_p.mean(axis=0)

        for row in ice_v[ver_sample_idx]:
            ax.plot(grid, row, color="#2952cc", alpha=0.10, lw=0.8)
        for row in ice_p[per_sample_idx]:
            ax.plot(grid, row, color="#0e9a9a", alpha=0.10, lw=0.8)

        ax.plot(grid, pdp_v, color="#2952cc", lw=2.6, label=f"VER PDP (n={len(X_ver)})")
        ax.plot(grid, pdp_p, color="#0e9a9a", lw=2.6, label=f"PER PDP (n={len(X_per)})")

        mean_gap = float((pdp_v - pdp_p).mean())
        print(f"  {feat:<18s}: mean(VER - PER) = {mean_gap:+.4f} s")

        ax.text(
            0.04,
            0.94,
            f"mean(VER - PER) = {mean_gap:+.3f} s",
            transform=ax.transAxes,
            va="top",
            fontsize=9,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.85),
        )
        ax.set_xlabel(xlabel)
        ax.set_title(feat)
        ax.grid(alpha=0.3)
        ax.legend(loc="lower right", fontsize=8, frameon=True)

    axes[0].set_ylabel("Predicted DegradationDelta (s)")
    axes[0].set_ylim(-0.3, 8.5)
    fig.suptitle(
        "K3 (H3): Red Bull VER vs PER PDP & Sampled ICE on Clean Green Laps (y zoomed to 8.5s)",
        fontsize=12,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out_path = os.path.join(common.FIG_DIR, "fig_k3_pdp_ver_vs_per.png")
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    print(f"Saved figure: {out_path}")


def main():
    os.makedirs(common.FIG_DIR, exist_ok=True)
    wrapper = common.load_model()
    gbr = wrapper.model
    df = common.load_curated_telemetry()
    df["RaceKey"] = common.race_key(df)

    green_df = df[common.green_lap_mask(df)].copy()
    print(f"Loaded {len(green_df):,} clean green-flag dry laps across {green_df['RaceKey'].nunique()} races.")

    plot_tyrelife_by_compound(wrapper, gbr, green_df)
    plot_tracktemp_by_race(wrapper, gbr, green_df)
    plot_ver_vs_per(wrapper, gbr, green_df)


if __name__ == "__main__":
    main()
