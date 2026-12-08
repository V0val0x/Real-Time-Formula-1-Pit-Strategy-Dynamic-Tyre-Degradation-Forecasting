"""B4: interactive SHAP explorer (single HTML file, opens in any browser).

View 1: every training lap placed by its SHAP vector (PCA to 2D), so laps that the model
        explains the same way sit together. Recolour by lap type / race / driver.
View 2: SHAP dependence for any feature (dropdown), coloured by race.
Hover shows the lap, label, prediction and its three biggest SHAP contributions.
Run from repo root: python notebooks/phase2/pair_b_ai_only/b4_explorer.py
"""

import os

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from sklearn.decomposition import PCA

from common import FIG_DIR, load, shap_values

OUT = os.path.join(FIG_DIR, "b4_shap_explorer.html")
GROUPINGS = {"Lap type": "LapType", "Race": "RaceEvent", "Driver": "DriverGroup"}


def hover_text(rows, S):
    top = np.argsort(-S.abs().values, axis=1)[:, :3]
    cols = S.columns.values
    lines = []
    for i in range(len(rows)):
        r = rows.iloc[i]
        contrib = "<br>".join(f"  {cols[j]}: {S.values[i, j]:+.2f} s" for j in top[i])
        lines.append(
            f"{r.RaceEvent} | {r.Driver} lap {int(r.LapNumber)} | {r.Compound} age {r.TyreLife:.0f}<br>"
            f"{r.LapType} | label {r.DegradationDelta:.2f} s | prediction {r.Prediction:.2f} s<br>"
            f"top SHAP:<br>{contrib}"
        )
    return np.array(lines)


def map_view(rows, S, text):
    xy = PCA(n_components=2, random_state=0).fit_transform(S.values).round(3)
    fig = go.Figure()
    visibility = []
    for gname, col in GROUPINGS.items():
        groups = sorted(rows[col].unique())
        for g in groups:
            m = (rows[col] == g).values
            fig.add_trace(go.Scattergl(
                x=xy[m, 0], y=xy[m, 1], mode="markers", name=str(g), text=text[m],
                hovertemplate="%{text}<extra></extra>", marker=dict(size=4, opacity=0.6),
                visible=(gname == "Lap type"),
            ))
        visibility.append((gname, len(groups)))
    buttons, start = [], 0
    total = sum(n for _, n in visibility)
    for gname, n in visibility:
        vis = [False] * total
        vis[start:start + n] = [True] * n
        buttons.append(dict(label=gname, method="update", args=[{"visible": vis}]))
        start += n
    fig.update_layout(
        title="Laps placed by how the model explains them (PCA of SHAP values)",
        xaxis_title="SHAP PC1", yaxis_title="SHAP PC2", height=650,
        updatemenus=[dict(buttons=buttons, x=1.0, y=1.12, xanchor="right", direction="right")],
        legend=dict(itemsizing="constant"),
    )
    return fig


def dependence_view(rows, X, S):
    # short hover here: the full text x 9 features would make the file huge
    text = (rows["RaceEvent"] + " | " + rows["Driver"] + " lap " + rows["LapNumber"].astype(int).astype(str)
            + " | " + rows["LapType"]).values
    fig = go.Figure()
    races = sorted(rows["RaceEvent"].unique())
    features = list(S.columns)
    for f in features:
        for race in races:
            m = (rows["RaceEvent"] == race).values
            fig.add_trace(go.Scattergl(
                x=X[f].values[m].round(2), y=S[f].values[m].round(3), mode="markers", name=race, text=text[m],
                hovertemplate="%{text}<extra></extra>", marker=dict(size=4, opacity=0.6),
                visible=(f == "TrackTemp"), legendgroup=race, showlegend=True,
            ))
    buttons = []
    for i, f in enumerate(features):
        vis = [False] * (len(features) * len(races))
        vis[i * len(races):(i + 1) * len(races)] = [True] * len(races)
        buttons.append(dict(label=f, method="update",
                            args=[{"visible": vis}, {"xaxis": {"title": f}, "yaxis": {"title": f"SHAP of {f} (s)"}}]))
    fig.update_layout(
        title="SHAP dependence: feature value vs its contribution, coloured by race",
        xaxis_title="TrackTemp", yaxis_title="SHAP of TrackTemp (s)", height=600,
        updatemenus=[dict(buttons=buttons, x=1.0, y=1.12, xanchor="right", direction="down")],
    )
    return fig


def main():
    os.makedirs(FIG_DIR, exist_ok=True)
    rows, X, model = load()
    S = shap_values(model, X)
    text = hover_text(rows, S)
    parts = [
        "<h2>Pair B, Phase II: SHAP explorer for the tyre-degradation model</h2>",
        f"<p>{len(rows):,} training laps, exact TreeSHAP. Use the buttons to recolour or switch feature; "
        "hover a point for the lap and its top three SHAP contributions.</p>",
        map_view(rows, S, text).to_html(full_html=False, include_plotlyjs="cdn"),
        dependence_view(rows, X, S).to_html(full_html=False, include_plotlyjs=False),
    ]
    with open(OUT, "w", encoding="utf-8") as fh:
        fh.write("<!doctype html><html><head><meta charset='utf-8'><title>SHAP explorer</title>"
                 "<style>body{font-family:sans-serif;max-width:1200px;margin:auto;padding:16px}</style>"
                 "</head><body>" + "\n".join(parts) + "</body></html>")
    print(f"Saved: {OUT} ({os.path.getsize(OUT) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
