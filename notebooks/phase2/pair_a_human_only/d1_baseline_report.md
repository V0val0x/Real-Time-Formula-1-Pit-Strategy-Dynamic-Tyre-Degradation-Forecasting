# D1 — Baseline report

Model: `GradientBoostingRegressor` (n_estimators=100, learning_rate=0.08, max_depth=4, random_state=42), forced to match the saved artifact (`train_model.py` would pick LightGBM when it is installed).

Training rows: 8706

| Metric (in-sample, all training rows) | Value |
|---|---|
| RMSE | 1.084 |
| MAE | 0.681 |
| R2 | 0.724 |
| Green-lap MAE (n=7673) | 0.660 |

## SC-lap predictions (n=165, actual DegradationDelta = 0)

mean 0.110 s, min -0.490 s, max 1.124 s

Max prediction difference vs original artifact: 0.000000 s

## Impurity feature importances

| Feature | Importance |
|---|---|
| FuelRemainingKg | 0.3758 |
| EffectiveTyreLife | 0.3117 |
| TrackTemp | 0.2460 |
| Compound_Code | 0.0223 |
| TyreLife | 0.0213 |
| IsOutLap | 0.0135 |
| IsSafetyCar | 0.0034 |
| IsVerstappen | 0.0031 |
| IsVSC | 0.0030 |
