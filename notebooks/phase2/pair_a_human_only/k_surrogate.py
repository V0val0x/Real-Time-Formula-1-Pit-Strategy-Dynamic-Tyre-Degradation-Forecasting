"""
K5 — Surrogate decision tree + plain-language rules — Pair A (human-only), Phase II white-box analysis.

Research question: What did the model learn?
Hypotheses: All — one-image summary of what the model learned.

Purpose:
    Fit a shallow DecisionTreeRegressor (max_depth 3-4) on (X, model
predictions), report fidelity (R2 on a held-out slice of predictions),
plot the tree with plot_tree, and translate the top branches into 5-8
plain-language rules. Candidate presentation chart.

Expected outputs:
    - figures/fig_k5_surrogate_tree.png (+ fidelity in title/caption)
    - rules list in pair_a_findings.md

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
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor, export_text, plot_tree

import common


def main():
    os.makedirs(common.FIG_DIR, exist_ok=True)

    # Load saved model and dry-compound telemetry
    wrapper = common.load_model()
    gbr = wrapper.model
    df = common.load_curated_telemetry()

    dry_df = df[
        df["LapTimeSeconds"].notna()
        & df["DegradationDelta"].notna()
        & df["Compound"].isin(common.DRY_COMPOUNDS)
    ].copy()

    X = common.prepare_X(dry_df, wrapper)
    y_hat = gbr.predict(X)

    # 80/20 split so fidelity R2 is checked on a held-out slice of predictions
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_hat, test_size=0.2, random_state=42
    )

    print("=== K5: Surrogate DecisionTreeRegressor Fidelity ===")
    models = {}
    for depth in [3, 4]:
        dt = DecisionTreeRegressor(max_depth=depth, min_samples_leaf=20, random_state=42)
        dt.fit(X_train, y_train)
        r2_tr = r2_score(y_train, dt.predict(X_train))
        r2_te = r2_score(y_test, dt.predict(X_test))
        mae_te = mean_absolute_error(y_test, dt.predict(X_test))
        print(
            f"  max_depth={depth}: train R2={r2_tr:.4f} | held-out R2={r2_te:.4f} | "
            f"held-out MAE vs GBR={mae_te:.3f} s"
        )
        models[depth] = (dt, r2_tr, r2_te, mae_te)

    # Use max_depth=3 for the clean readable diagram if R2 >= 0.45, otherwise max_depth=4
    chosen_depth = 3 if models[3][2] >= 0.45 else 4
    surrogate, r2_tr, r2_te, mae_te = models[chosen_depth]

    print(f"\nChosen depth for figure: max_depth={chosen_depth} (held-out R2={r2_te:.4f})")
    print("\n=== Surrogate Tree Rules (export_text) ===")
    print(export_text(surrogate, feature_names=common.FEATURE_ORDER))

    # Plot tree wide enough so node boxes never overlap
    fig, ax = plt.subplots(figsize=(20, 8.5))
    plot_tree(
        surrogate,
        feature_names=common.FEATURE_ORDER,
        filled=True,
        rounded=True,
        precision=2,
        fontsize=8,
        ax=ax,
    )
    ax.set_title(
        f"K5: Surrogate Decision Tree (max_depth={chosen_depth}, n_train={len(X_train):,}, n_test={len(X_test):,}) "
        f"| Held-out Fidelity R2 = {r2_te:.3f}, MAE vs GBR = {mae_te:.3f} s",
        fontsize=12,
        fontweight="bold",
        pad=12,
    )
    plt.tight_layout()
    out_path = os.path.join(common.FIG_DIR, "fig_k5_surrogate_tree.png")
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    print(f"Saved figure: {out_path}")


if __name__ == "__main__":
    main()
