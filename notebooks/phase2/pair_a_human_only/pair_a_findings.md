# Pair A Findings — Phase II (Human-Only)

> Kirill Zaitsev & Daniel Vuksan — consolidated verdicts on H1–H4.
> Combines Kirill's white-box anatomy & explanation track (K1–K5) with Daniel's
> causal retraining ablations & race replay (D1–D6).
> Every claim traces to a figure in `figures/` and a script in this directory.

## H1 — Zero-label shortcut (lead: Daniel; tree/permutation side: Kirill)

- **Phase I observation:** Both pairs saw in Phase I (`phase1_interactive_dashboard.html` Safety Car / Pit tabs and `phase1_black_box_analysis.py`) that SC, VSC, in-lap and out-lap rows are 13–43 s slower than green laps, yet have `DegradationDelta = 0` in the CSV and receive ~0 s predictions.
- **What we tested in Phase II:**
  - *Kirill (K2 + K4):* Computed permutation importance (10 repeats, MAE increase) separately on `All dry laps` (`n=8,706`), `Green laps` (`n=7,673`), and `Caution/Out laps` (`n=501`); traversed all 100 trees in `GradientBoostingRegressor` (`estimators_`, `max_depth=4`, 1,435 split nodes total) to count flag splits, depth, and leaf-value shifts.
  - *Daniel (D1–D3, D5):* Reproduced the exact baseline (`0.000000 s` max diff vs `trained_tyre_model.joblib`), then retrained without zero-label rows (`A1: ablation1_no_zero_labels.joblib`), retrained without the three flag columns while keeping zero-label rows (`A2: ablation2_no_flags.joblib`), and replayed all 8 races with A1 (`d_race_replay_fixed_model.py`).
- **Evidence:**
  - `figures/fig_k2_permutation_groups.png` (`k2_importance_values.csv`): Impurity importance makes the three flags look tiny (`IsOutLap` 1.35%, `IsSafetyCar` 0.34%, `IsVSC` 0.30%), and on `Green laps` their permutation importance is `0.0000 s`. On `Caution/Out laps` (`n=501`), `IsOutLap` jumps to rank #1 (`+0.529 s`), `IsVSC` rises to `+0.105 s`, and `IsSafetyCar` rises to `+0.051 s`.
  - `figures/fig_k4_flag_split_context.png`: Inside the 100 trees, `IsOutLap` appears in `38/100` trees (`50` splits, `22` trees at `depth <= 2`, mean branch delta `-1.576`), `IsVSC` in `18/100` trees (`19` splits, `16` at `depth <= 2`, mean delta `-0.397`), and `IsSafetyCar` in `15/100` trees (`17` splits, `11` at `depth <= 2`, mean delta `-0.411`). On rows where `IsOutLap=1` (`n=298`), `IsVSC=1` (`n=109`), or `IsSafetyCar=1` (`n=165`), `100.0%` of training labels are `0` and median model predictions collapse to `0.066 s`, `0.075 s`, and `0.098 s` (vs `1.036 s` on green laps).
  - `figures/fig_d2_sc_predictions_before_after.png`, `fig_d2_importance_shift.png`, `fig_d3_importance_shift.png`, `fig_d6_ablation_matrix.png`:
    - **A1 (drop zero-label rows):** green-lap MAE improves slightly (`0.660 -> 0.643 s`), flag permutation importance sum drops from `0.093 s` to `0.000 s`, and mean SC-lap prediction (`n=165`) rises from `0.11 s` to `5.02 s` (much closer to the real slowdown).
    - **A2 (drop the 3 flags, keep zero labels):** green-lap MAE is `0.650 s`, yet mean SC-lap prediction stays `0.21 s` — the model reconstructs the zero-label shortcut using tyre-age/fuel features.
    - **D5 race replay (`fig_d5_race_replay_comparison.png`, `d5_replay_summary.csv`):** Using the fixed A1 model changes pit-stop `BOX` actions in `4` of `8` races (`2023 Austria` 2 laps, `2023 Great Britain` 2 laps, `2023 Monza` 3 laps, `2024 Japan` 4 laps) and shortens mean laps-to-cliff across races (e.g. `2024 Japan` `17.7 -> 13.2` laps).
- **Verdict:** **Confirmed.** Both the internal tree splits and the causal ablations prove the model uses the flags as a shortcut to predict ~`0 s` on caution/out laps — and A2 proves the root cause is the zero-filled training labels, not just the flag columns.
- **Caveats:** `IsInLap` is not an input feature (`FEATURE_ORDER` has 9 features), so in-laps do not get a dedicated shortcut flag. Tree-census leaf shifts are single-tree values before `learning_rate=0.08` scaling.

## H2 — TrackTemp as race proxy (lead: Kirill, PDP/ICE + tree census; ablation link: Daniel)

- **Phase I observation:** Errors concentrated in `2023 Monaco` and `2024 Bahrain` (`phase1_pair_b_overview.png`), and the Phase I temperature sweep (`phase1_interactive_dashboard.html` Pit + temp tab) moved predictions sharply even though each race had a narrow temperature band.
- **What we tested in Phase II:**
  - Per-race permutation importance (`k_global_importance.py`) across all 8 sessions (`Year + Race`, since `Bahrain` appears in both 2023 and 2024).
  - Manual `TrackTemp` ICE curves (`k_pdp_ice.py`) over `20–46 °C` on 25 sampled green laps per race (`200` curves total) alongside each race's actual `TrackTemp` range.
  - Histogram of all 348 `TrackTemp` split thresholds across the 100 trees (`k_tree_census.py`) aligned against the 8 races' actual `[min, max]` temperatures, plus importance shift in Daniel's A1/A2 ablations.
- **Evidence:**
  - `figures/fig_k2_permutation_groups.png`: Globally (`n=8,706`), `TrackTemp` is #3 in permutation importance (`+0.169 s`) and #2 in impurity (`27.9%`). Inside single races, `TrackTemp` permutation importance collapses near zero in 6 of 8 sessions (`2023 Bahrain` `+0.01 s`, `2024 Bahrain` `+0.01 s`, `2023 Spain` `+0.02 s`, `2023 Great Britain` `+0.03 s`, `2023 Austria` `+0.05 s`, `2023 Monza` `+0.07 s`), staying high only in `2023 Monaco` (`+0.31 s`, range `34.9–42.8 °C`) and `2024 Japan` (`+0.28 s`, range `31.3–39.0 °C`).
  - `figures/fig_k3_ice_tracktemp_by_race.png`: Instead of a smooth thermal wear curve, the balanced PDP stays near `1.2–1.5 s` from `20` to `33 °C`, then spikes `+1.044 s` at `34.5 -> 35.0 °C`, drops `-0.721 s` at `35.0 -> 35.5 °C`, and drops `-0.465 s` at `38.5 -> 39.0 °C`. Moreover, `2023 Monaco` ICE curves sit systematically higher (~`2.0–3.1 s`) than other races.
  - `figures/fig_k4_tracktemp_thresholds.png`: Out of `348` `TrackTemp` splits across `99/100` trees, `170` splits (`48.9%`) pack into three 1-degree threshold bins: `[34, 35) °C` (`58` splits), `[35, 36) °C` (`57` splits), and `[38, 39) °C` (`55` splits), plus `[31, 32) °C` (`30` splits). Those narrow bins line up with race boundaries (`2024 Bahrain` is isolated at `21.9–23.8 °C`; `2023 Monaco` starts at `34.9 °C`; `2024 Japan` spans `31.3–39.0 °C`).
  - `figures/d2_importance_values.csv` & `d6_ablation_matrix.csv`: When zero-label rows are removed in A1, `TrackTemp` permutation importance rises from `0.165 s` to `0.289 s` (tied #1 with `EffectiveTyreLife`), confirming the model still leans heavily on `TrackTemp` to distinguish sessions.
- **Verdict:** **Confirmed.** `TrackTemp` acts largely as a race/session boundary proxy inside the GBR: nearly half of its splits sit at narrow inter-race thresholds (`34–36 °C` and `38–39 °C`), producing sharp non-physical step spikes rather than smooth temperature-driven degradation.
- **Caveats:** `2023 Monaco` (`34.9–42.8 °C`) and `2024 Japan` (`31.3–39.0 °C`) do have wider within-race temperature variation (~`8 °C`), so `TrackTemp` also absorbs within-stint time/weather drift inside those two sessions.

## H3 — Driver flag: real effect or proxy? (joint Kirill + Daniel)

- **Phase I observation:** What-if driver-flag flips in `phase1_interactive_dashboard.html` showed non-zero differences, while Pair B (`phase1_pair_b_overview.png`) showed the VER vs PER error gap was concentrated in `2023 Monaco`.
- **What we tested in Phase II:**
  - *Kirill (K2–K4):* Impurity and permutation importance of `IsVerstappen` globally and on `Green laps`, separate permutation profiles for `VER` (`n=459`) vs `PER` (`n=458`), green-lap PDP/ICE comparison (`VER` `n=405` vs `PER` `n=401`), and split count across all 100 trees.
  - *Daniel (D4):* Retrained without `IsVerstappen` (`A3: ablation3_no_driver.joblib`) and measured green-lap MAE separately for `VER`, `PER`, and `Other drivers`, plus per-race `VER` MAE (`d4_mae_by_group.csv`, `d4_ver_mae_by_race.csv`).
- **Evidence:**
  - `figures/fig_k2_permutation_groups.png` & `fig_k4_split_census_heatmap.png`: `IsVerstappen` has only `0.31%` impurity importance, `28` splits across `26/100` trees, and `+0.0117 s` global permutation MAE (`+0.0111 s` on `Green laps`). Still, `VER` and `PER` differ in how strongly other features affect them (`EffectiveTyreLife` is `+0.310 s` for VER vs `+0.081 s` for PER; `TrackTemp` is `+0.276 s` for VER vs `+0.098 s` for PER).
  - `figures/fig_k3_pdp_ver_vs_per.png`: Across clean Red Bull green laps, `VER` predictions run slightly lower than `PER`: `mean(VER - PER) = -0.156 s` over `EffectiveTyreLife`, `-0.085 s` over `TrackTemp`, and `-0.118 s` over `FuelRemainingKg`.
  - `figures/fig_d4_driver_ablation.png` (`d4_mae_by_group.csv`, `d4_ver_mae_by_race.csv`): Removing `IsVerstappen` barely changes `PER` green MAE (`0.620 -> 0.611 s`, `-0.009 s`) or `Other drivers` (`0.674 -> 0.672 s`, `-0.003 s`), while `VER` green MAE worsens from `0.449 -> 0.624 s` (`+0.175 s`). By race, the VER degradation comes primarily from `Bahrain` (`0.614 -> 1.084 s`, `+0.470 s`) and `Spain` (`0.396 -> 0.602 s`, `+0.205 s`), not Monaco (`+0.047 s`).
- **Verdict:** **Real VER-specific pace offset, not a pure proxy (H3 clarified).** Although `IsVerstappen` looks tiny globally (`+0.012 s`) because VER is only ~5% of all laps, removing it degrades VER's own error by `+0.175 s` (`+0.470 s` in Bahrain) without hurting PER or the rest of the field.
- **Caveats:** In the training set, `IsVerstappen == 0` groups Perez together with the rest of the 18-car field (`8,743` non-VER laps vs `459` VER laps), so the flag separates "VER vs everyone else", not specifically "VER vs PER".

## H4 — Learned cliff or engineered cliff? (lead: Kirill)

- **Phase I observation:** `phase1_interactive_dashboard.html` (Compounds tab) showed cliff timings around late stint ages using `TyreDegradationModel.detect_tyre_cliff()`, which checks when predicted 1-lap loss exceeds `0.22 s/lap`.
- **What we tested in Phase II:**
  - Compound-specific PDPs (`SOFT` `n=1,306`, `MEDIUM` `n=2,282`, `HARD` `n=4,085` green laps) sweeping `TyreLife` and `EffectiveTyreLife` jointly from age 1 to 40 (plus `EffectiveTyreLife` alone), overlaid with `detect_tyre_cliff()` from age 1 at each compound's median green `TrackTemp` and `FuelRemainingKg`.
  - Tree-split census for `EffectiveTyreLife` (`269` splits) and `TyreLife` (`139` splits).
- **Evidence:**
  - `figures/fig_k3_pdp_tyrelife_by_compound.png`: Between ages 3 and 27, the learned PDPs for all three compounds are nearly flat (`~1.0–1.4 s` on `SOFT`, `~0.8–1.1 s` on `MEDIUM`, `~0.8–1.3 s` on `HARD`). Then each curve exhibits a **narrow 1-lap upward spike followed by an immediate drop back down**:
    - `SOFT`: `+1.624 s` spike at age `28` (then drops below `0.4 s`); `detect_tyre_cliff` triggers at lap `27` (`age 28`, `deg=3.255 s`).
    - `MEDIUM`: `+3.201 s` spike at age `33` (then drops to `~0.1 s`); `detect_tyre_cliff` triggers at lap `32` (`age 33`, `deg=1.305 s`).
    - `HARD`: `+2.761 s` spike at age `33` (then drops to `~0.9 s`); `detect_tyre_cliff` triggers at lap `32` (`age 33`, `deg=1.630 s`).
  - There is also an unphysical `3.0–4.5 s` spike at `TyreLife = 1` when both age features are swept together (caused by Lap 1 standing-start rows in the training set).
  - `k_tree_census.py`: Splits on `EffectiveTyreLife` (`Q25=2.5`, `med=17.9`, `Q75=48.6`) and `TyreLife` (`Q25=2.5`, `med=18.5`, `Q75=42.5`) mainly isolate very fresh tyres (`<= 2.5` laps) and very old outlier stints (`> 42–48` laps) rather than encoding a compound-specific monotonic wear cliff.
- **Verdict:** **Mostly engineered / artifact-driven (H4 confirmed as non-physical).** The GBR does not learn a smooth, sustained physical degradation cliff; instead, `detect_tyre_cliff()` fires on isolated 1-lap GBR tree-split spikes at ages `28` (`SOFT`) and `33` (`MEDIUM`/`HARD`) where predictions jump for a single lap and immediately drop afterward.
- **Caveats:** High-tyre-age green laps (`> 30`) are sparse and race-specific (e.g., long Hard/Medium stints in Austria/Bahrain/Monza), so narrow GBR leaves at those ages overfit specific stints.

## Surrogate Decision Tree Summary (K5)

- **Model & fidelity (`k_surrogate.py`, `figures/fig_k5_surrogate_tree.png`):** Fitted `DecisionTreeRegressor(max_depth=4, min_samples_leaf=20)` to the GBR's predictions on all `8,706` dry laps (`n_train=6,964`, `n_test=1,742`). Held-out fidelity is `R² = 0.362` (`MAE vs GBR = 0.364 s`; `max_depth=3` gives `R² = 0.309`, `MAE = 0.432 s`). Fidelity is moderate because a single shallow tree cannot capture all 100 additive depth-4 GBR trees, yet it exposes the model's top decision regimes clearly:
  1. **Standing-start / heavy-fuel regime (`FuelRemainingKg > 102.29`):** predicts `6.37–9.30 s` (`7.12 s` when `TrackTemp <= 31.6 °C`; `9.30 s` when `TrackTemp > 42.65 °C`), unless `EffectiveTyreLife <= 0.80` (`0.60 s`). This isolates Lap 1 standing-start slowdowns rather than tyre wear.
  2. **Extreme tyre-age outlier regime (`FuelRemainingKg <= 102.29` and `EffectiveTyreLife > 49.60`):** predicts `11.34 s` (`22` training samples).
  3. **Normal racing, lower fuel (`Fuel <= 59.88` and `EffectiveTyreLife <= 5.97`):** predicts `0.43 s` (fresh tyres late in race).
  4. **Normal racing, lower fuel (`Fuel <= 59.88` and `EffectiveTyreLife > 5.97`):** predicts `0.99 s` (worn tyres late in race).
  5. **Normal racing, higher fuel (`59.88 < Fuel <= 102.29`) and `IsOutLap == 0`:** predicts `1.42 s`.
  6. **Out-lap shortcut (`59.88 < Fuel <= 102.29` and `IsOutLap == 1`):** predicts `0.11 s` (`109` training samples) — directly showing the H1 flag shortcut inside the surrogate rules.

## Same or different direction vs Pair B

- *Cross-check prepared (`d_check_pairb_flags.py`); full sync with Pair B (SHAP/LIME/k-NN) to be finalized at the Sunday team sync:*
  - Both pairs converged on H1: `d_check_pairb_flags.py` directly verifies how much turning `IsOutLap` (`n=298`, mean `0.15 -> 1.72 s`), `IsVSC` (`n=109`), and `IsSafetyCar` (`n=165`) on/off moves predictions on caution laps, matching our K2/K4 tree evidence and D2 causal ablation.
  - At the sync meeting we will align our K3/K4 `TrackTemp` race-boundary spikes against Pair B's SHAP `TrackTemp`-by-race distributions, and our D4 `IsVerstappen` result against Pair B's grouped SHAP/LIME.

## Approaches that did not work as expected

- **Impurity-based `feature_importances_` alone hid H1:** GBR's built-in `feature_importances_` gave `IsOutLap=1.35%`, `IsSafetyCar=0.34%`, and `IsVSC=0.30%`, making the flags look negligible overall. Only splitting permutation importance by lap type (`Green` vs `Caution/Out`) and inspecting tree leaves revealed that `IsOutLap` is actually the #1 feature (`+0.529 s`) on caution/out laps.
- **Dropping the flags (A2) did not fix the shortcut:** Simply removing `IsSafetyCar`, `IsVSC`, and `IsOutLap` without removing the zero-filled rows left SC-lap predictions at `0.21 s` because the GBR reconstructed the shortcut from `FuelRemainingKg` and tyre-age features.
- **Unzoomed ICE plots were crushed by 1–2 extreme Lap-1/high-age curves:** Raw ICE plots on `TrackTemp` and `VER vs PER` initially stretched the y-axis to `28–30 s` because of two outlier laps, hiding the `0.5–3.5 s` race and driver differences until we zoomed the y-axis (`0–6.2 s` and `0–8.5 s`).
- **Sweeping `EffectiveTyreLife` alone vs jointly with `TyreLife` (H4):** In `fig_k3_pdp_tyrelife_by_compound.png`, sweeping both `TyreLife` and `EffectiveTyreLife` together uncovered the `3.0–4.5 s` spike at age `1` (driven by `TyreLife = 1` Lap-1 training rows) that sweeping `EffectiveTyreLife` alone masked.
