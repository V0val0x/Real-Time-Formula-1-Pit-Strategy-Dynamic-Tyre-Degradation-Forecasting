# Phase II, Pair B workspace (AI-only)

**Pair B:** Artur Garipov, Maxim Kalpin. Phase II work here was done with Claude (Claude Code); see [`ai-interactions/phase2_ai_log.md`](../../../ai-interactions/phase2_ai_log.md).

Question: *what did the model learn?* We check the four hypotheses agreed after Phase I (H1 zero-label shortcut, H2 TrackTemp as race proxy, H3 driver flag, H4 tyre cliff) with SHAP, k-NN and LIME. Results and the comparison with Pair A: [`pair_b_findings.md`](pair_b_findings.md).

## Run (from the repo root)

```bash
pip install -r requirements.txt        # adds shap, lime, plotly, pyarrow
python notebooks/phase2/pair_b_ai_only/b1_shap.py          # SHAP by lap type / race / driver / tyre age
python notebooks/phase2/pair_b_ai_only/b2_knn.py           # nearest-neighbour checks for H1-H3
python notebooks/phase2/pair_b_ai_only/b3_lime_vs_shap.py  # LIME vs SHAP on 25 laps per lap type
python notebooks/phase2/pair_b_ai_only/b4_explorer.py      # interactive HTML explorer
```

| Script | Technique | Hypotheses | Output in `figures/` |
|---|---|---|---|
| `common.py` | data, model, TreeSHAP values (cached in `artifacts/`, git-ignored) | | |
| `b1_shap.py` | SHAP | H1-H4 | `fig_b1_*.png`, `b1_h1_mean_shap_by_laptype.csv` |
| `b2_knn.py` | k-NN | H1-H3 | `fig_b2_*.png` |
| `b3_lime_vs_shap.py` | LIME vs SHAP | method comparison | `fig_b3_lime_vs_shap.png` |
| `b4_explorer.py` | interactive SHAP explorer | all | `b4_shap_explorer.html` (open in a browser) |

The original `src/models/trained_tyre_model.joblib` is only read, never retrained or changed.
