# AI interaction record, Phase II (Pair B, AI-only)

**Pair:** Artur Garipov (k12146699), Maxim Kalpin (k12140222)
**Tool:** Claude (Claude Code, in VS Code), working directly in the repository
**Code:** [`notebooks/phase2/pair_b_ai_only/`](../notebooks/phase2/pair_b_ai_only/)

## Prompt log

| # | Date | What we asked | What the AI did | Decision | Why |
|---|---|---|---|---|---|
| 1 | 2026-11-07 | Early Phase II prototype | Built built-in importance, permutation importance, partial dependence and one-feature perturbations | Rejected for the final version | Pair A covered permutation importance and PDP in more depth with their own methods. Keeping ours would have duplicated their work instead of adding a second view. |
| 2 | 2026-12-08 | "What's the status, how do we complete Phase II?" | Read Pair A's `pair-a/phase2-whitebox` branch and found the plan from the team sync: Pair B covers H1-H4 with SHAP, LIME and k-NN | Accepted | Gave us a clear scope that complements Pair A instead of overlapping. |
| 3 | 2026-12-08 | "Kick off our part" | Computed exact TreeSHAP for all 8,706 training laps and checked additivity (max error 4e-14) before any plotting | Accepted | An exactness check first means every later number can be trusted as the model's own decomposition. |
| 4 | 2026-12-08 | (same session) | Grouped SHAP by lap type and noticed that on SC laps `EffectiveTyreLife` (−0.70 s) outweighs the SC flag (−0.22 s); traced it to the SC wear factor in the feature | Accepted after checking | We checked the ratio EffectiveTyreLife/TyreLife ourselves (≈0.2 on SC laps vs ≈0.9 on green). This became our main new finding and explains Pair A's A2 ablation result. |
| 5 | 2026-12-08 | (same session) | Proposed k-NN in two feature spaces (with/without flags), a race-purity test with/without TrackTemp, and a VER-vs-similar-non-VER comparison | Accepted | Turns k-NN from "show neighbours of one lap" into group-level tests for H1, H2 and H3. |
| 6 | 2026-12-08 | (same session) | Ran LIME vs SHAP; LIME named a flag as top feature on almost every lap with R² ≈ 0.3. Re-ran LIME with its default discretised settings before drawing conclusions (R² ≈ 0.1, worse) | Accepted as a negative result | Checking the default setting first meant we didn't blame LIME for a bad configuration choice. |
| 7 | 2026-12-08 | (same session) | Built an interactive Plotly explorer (SHAP-space map + dependence view with dropdowns) | Modified | First version was 27 MB because the full hover text was repeated for 9 features; shortened the hover text in the second view (11.6 MB). |

## AI failure modes we hit

1. **Silent dependency change.** Installing `shap` upgraded numpy from the pinned 2.0.2 to 2.2.6 without saying so. We noticed it when checking versions against `requirements.txt`, reinstalled 2.0.2, and re-ran every script to confirm identical results.
2. **Misleading axis choices.** The first tyre-age plot used `clip(upper=50)`, lumping all very old stints into one point and drawing a line out to it that looked like a cliff. The first TrackTemp dependence plot was flattened by a few 10-13 s outliers. Both were only visible in the rendered images.
3. **Inconsistent colours.** In the LIME-vs-SHAP chart the same feature had different colours in the two panels, which made the two methods look more different than they are. Fixed with one colour per feature.
4. **A fix that didn't work.** Rounding values to shrink the HTML file had no effect (Plotly already stores numbers in binary). The real cause was the hover text.
5. **Inferring team agreements.** The AI only knew what was agreed at the team sync from Pair A's findings file, not from the meeting itself. The scope it reconstructed (SHAP, LIME, k-NN on H1-H4) has to be checked against what was actually agreed.

## What we would tell another AI-only pair

- Ask the AI to verify exactness or fit (SHAP additivity, LIME R²) before interpreting any explanation.
- Look at every rendered figure; three of the five problems above were invisible in the code.
- Pin and check dependency versions after every install the AI runs.
- Use the AI's speed to add group-level tests (k-NN in several feature spaces), not just more plots.
