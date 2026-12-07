# Model Inventory (K1)

> Sanity check of the saved artifact — **before** any analysis.
> Rule from Phase I: trust the artifact, not the code's preferred branch
> (`train_model.py` suggests LightGBM; the saved file was a
> `GradientBoostingRegressor`). Every field below was read directly from
> `src/models/trained_tyre_model.joblib` via `k_model_inventory.py`.

- **Actual class:** `sklearn.ensemble._gb.GradientBoostingRegressor` (wrapped inside `src.models.tyre_model.TyreDegradationModel`)
- **`n_estimators`:** `100` (`estimators_.shape = (100, 1)`)
- **`max_depth`:** `4`
- **`learning_rate`:** `0.08`
- **Other params worth noting:** `random_state=42`, `subsample=1.0`, `criterion='friedman_mse'`, `loss='squared_error'`, `n_features_in_=9`; wrapper `baseline_times = {'SOFT': 78.5775, 'MEDIUM': 69.649, 'HARD': 70.151}`
- **Training filter count (from `train_model.py`):** 8,706 dry-compound rows with non-null `LapTimeSeconds` and `DegradationDelta` out of 9,202 total CSV rows
- **Feature order (`feature_names_in_`):** `['Compound_Code', 'TyreLife', 'EffectiveTyreLife', 'TrackTemp', 'FuelRemainingKg', 'IsVerstappen', 'IsSafetyCar', 'IsVSC', 'IsOutLap']` — copied into `common.py: FEATURE_ORDER`
- **Verification:** yes — CSV row index `40` (`2023 Bahrain`, `VER`, Lap `3`, `SOFT`): `wrapper.predict_delta(...) = 1.654502 s`, direct `gbr.predict(X_row) = 1.654502 s` (exact match; true `DegradationDelta = 0.634000 s`).

## Notes

- `src/models/tyre_model.py` checks `import lightgbm` and only falls back to `sklearn.ensemble.GradientBoostingRegressor` when LightGBM is not installed. The pre-packaged `trained_tyre_model.joblib` was saved from the `GradientBoostingRegressor` fallback branch, so Phase II white-box tools (`estimators_`, `tree_`, `TreeExplainer`) operate on a scikit-learn GBR with 100 depth-4 trees, not LightGBM.
- `Compound_Code` (`HARD=0, MEDIUM=1, SOFT=2`) and `IsVerstappen` (`1` if `Driver == 'VER'` else `0`) are not raw CSV columns; they are derived in `TyreDegradationModel._prepare_features`.
