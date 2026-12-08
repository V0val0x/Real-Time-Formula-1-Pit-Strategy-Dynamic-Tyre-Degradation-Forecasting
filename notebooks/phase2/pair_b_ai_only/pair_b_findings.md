# Pair B findings, Phase II (AI-only)

Artur Garipov & Maxim Kalpin. All Phase II work in this folder was done with Claude (Claude Code); the interaction record is in [`ai-interactions/phase2_ai_log.md`](../../../ai-interactions/phase2_ai_log.md).

We explain the original `trained_tyre_model.joblib` (scikit-learn `GradientBoostingRegressor`, 100 trees) on its 8,706 training laps, with three techniques:

- **SHAP** (`b1_shap.py`): exact TreeSHAP for every lap. The values add up to the prediction (max error 4e-14). Grouped by lap type, race, driver and tyre age.
- **k-nearest neighbours** (`b2_knn.py`): the 10 closest training laps in the standardised feature space. A tree model predicts roughly what similar laps were labelled, so the neighbours' labels and races show *where* a prediction comes from.
- **LIME** (`b3_lime_vs_shap.py`): local linear surrogates on 25 random laps per lap type, compared with SHAP on the same laps.

Plus `b4_explorer.py`, an interactive HTML explorer of all SHAP values (`figures/b4_shap_explorer.html`).

## H1: zero-label shortcut

*Figures: `fig_b1_h1_shap_by_laptype.png`, `fig_b2_h1_zero_label_neighbours.png`*

The model's average prediction (SHAP base value) is 1.22 s. On out-laps, SC and VSC laps it predicts 0.11 to 0.21 s, matching the zero labels.

The flag is the main carrier only for out-laps (`IsOutLap` −1.22 s) and VSC laps (`IsVSC` −0.67 s). **On Safety Car laps it isn't.** The SC flag contributes only −0.22 s, while `EffectiveTyreLife` contributes −0.70 s. The reason is in the feature engineering: `EffectiveTyreLife` is tyre age scaled down by an SC wear factor, so on SC laps it is only about 20% of nominal tyre age (about 91% on green laps). The model reads "SC lap" from that ratio.

k-NN shows the same from the data side. With all features, 100% of the 10 nearest neighbours of out, SC and VSC laps have a zero label. Remove the three flags from the space and it's still 78% for SC laps, 64% for out-laps and 59% for VSC laps. The shortcut doesn't need the flags.

**Verdict: confirmed, and it explains Pair A's A2 result** (dropping the flags didn't fix SC predictions). SHAP names the feature that takes over: `EffectiveTyreLife`.

## H2: track temperature as a race proxy

*Figures: `fig_b1_h2_tracktemp_by_race.png`, `fig_b2_h2_race_purity.png`*

The SHAP dependence plot for `TrackTemp` is not a curve but a set of per-race clouds. Sorted by median track temperature, the race effects are not monotonic: the coldest race (2024 Bahrain, 23 °C) gets +0.13 s, the hottest (2023 Monza, 43 °C) gets −0.31 s, and the big positive values sit in 2024 Japan and 2023 Monaco. Sharp jumps appear around 35 °C and 39 °C, the same places where Pair A found most temperature split thresholds.

k-NN makes the proxy explicit. Without `TrackTemp`, 48% of a lap's 10 nearest neighbours come from the same race. With it, 87% do (2024 Bahrain 99%, Monza 98%). One temperature reading is almost enough to tell which race a lap is from.

**Verdict: confirmed.** Within-race SHAP spread is large only in Monaco and Japan, the two races with a wide temperature range, which agrees with Pair A's caveat.

## H3: driver flag

*Figures: `fig_b1_h3_driver_flag.png`, `fig_b2_h3_ver_offset.png`*

SHAP of `IsVerstappen` on VER laps is about −0.15 s in seven of eight races and +0.17 s in 2024 Bahrain. The model therefore learned close to one constant "Verstappen is a bit faster on old tyres" offset.

k-NN compares each VER green lap with its 10 most similar non-VER laps, with no driver feature. The real offset in the data varies a lot by race: −0.75 s in 2023 Bahrain, −0.46 s in Spain, +0.76 s in 2024 Bahrain. Across races the learned and real offsets correlate (r = 0.75), mostly because 2024 Bahrain stands out in both. The biggest mismatches are 2023 Bahrain and Spain, where the data says VER is much better than the model's constant gives him credit for.

**Verdict: a real but oversimplified effect.** This lines up with Pair A's D4 ablation: removing the flag hurt VER most in Bahrain and Spain, the races where the real offset is largest.

## H4: tyre cliff

*Figure: `fig_b1_h4_tyre_age.png`*

What tyre age adds to the prediction (SHAP of `TyreLife` + `EffectiveTyreLife` on green laps) is almost flat from 10 to 30 laps (≈0 to +0.1 s for all compounds). There's a +0.4 to +0.9 s bump at age 1 (standing starts and first laps on a set), a small Hard spike at age 33, and then negative values for very old Hards. There's no gradual wear curve and no sustained cliff.

**Verdict: no learned physical cliff**, agreeing with Pair A's PDP and tree census.

## LIME vs SHAP: the method that misled

*Figure: `fig_b3_lime_vs_shap.png`*

LIME and SHAP name the same top feature on 60% of VSC and out-laps, but on 0% of green laps, 0% of in-laps and 8% of SC laps. LIME picks `IsOutLap` or `IsVSC` as the top feature for almost every lap, including green laps where the flag is off. Its local linear fit is poor (R² ≈ 0.32), and with LIME's default discretised settings it gets worse (R² ≈ 0.1, `IsVSC` top almost everywhere).

The reason: LIME samples perturbed laps from the training distribution, which flips the rare flags, and the model reacts to a flipped flag with a 1+ s drop. The linear surrogate ends up describing "what happens if this were an out-lap", not this lap. SHAP is exact for tree models and doesn't have this problem. Our takeaway is to not trust LIME on tree models with strong binary shortcuts, and always to check its R².

## Comparison with Pair A (human-aided)

| | Pair A | Pair B (this folder) |
|---|---|---|
| Methods | permutation importance, PDP/ICE, tree-split census, surrogate tree, retraining ablations, race replay | SHAP, k-NN, LIME, interactive explorer |
| H1 | flags are a shortcut; retraining without zero labels fixes SC predictions (0.11 → 5.0 s); dropping flags does not | same shortcut; SHAP shows `EffectiveTyreLife` carries it on SC laps, which explains why dropping flags fails |
| H2 | ~half of TrackTemp splits sit at race-boundary temperatures | TrackTemp alone raises same-race neighbours from 48% to 87%; SHAP effect not monotonic in temperature |
| H3 | removing the flag hurts VER, mainly in Bahrain and Spain | model learned a near-constant −0.15 s; the real offset varies by race, largest in Bahrain 2023 and Spain |
| H4 | 1-lap spikes, no physical cliff | flat SHAP from 10–30 laps, same conclusion |

The pairs reached the same verdicts on all four hypotheses by different routes. Pair A's retraining ablations are the stronger causal evidence. Our SHAP and k-NN results explain *which feature* and *which training laps* produce each behaviour.

## Limits

- SHAP explains the model, not reality. With correlated features (tyre age, fuel, temperature), credit is split in ways that can look odd for single laps, so we only interpret group averages.
- k-NN uses Euclidean distance on standardised features, which treats every feature as equally important. It shows the data's structure, not the model's internal distance.
- Out-lap counts differ slightly from Pair A's (245 vs 298) because we label overlapping laps (e.g. out-lap under SC) by the caution flag first.
- Like the original model, everything here is in-sample (training laps only).
