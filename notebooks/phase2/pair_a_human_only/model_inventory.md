# Model Inventory (K1)

> Sanity check of the saved artifact — **before** any analysis.
> Rule from Phase I: trust the artifact, not the code's preferred branch
> (`train_model.py` suggests LightGBM; the saved file was a
> `GradientBoostingRegressor`). Fill every field by loading the model.

- **Actual class:** TODO (expected: `sklearn.ensemble.GradientBoostingRegressor` — verify)
- **`n_estimators`:** TODO
- **`max_depth`:** TODO
- **`learning_rate`:** TODO
- **Other params worth noting:** TODO
- **Feature order (`feature_names_in_`):** TODO — copy into `common.py: FEATURE_ORDER`
- **Verification:** one real CSV row predicted through the artifact with these
  features reproduces the pipeline's output: TODO (yes/no, which row)

## Notes

- Anything surprising about the artifact goes here (this becomes part of the
  presentation's "Problem Context — model type" slide).
