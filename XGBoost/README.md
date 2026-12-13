# XGBoost · NYC Yellow Taxi demand

The model forecasts log(1 + pickups) for each of 263 NYC taxi zones one hour ahead. It uses the 24 shared tree features, including historical demand profiles, pickup lags, rolling means, nearby demand, recent completed trips and lagged weather. Each forecast uses observations available before that hour.

[Executed notebook](Member5_XGBoost_v2.ipynb) · [2024 predictions](results/predictions_2024_xgboost.parquet) · [Saved model](results/model.ubj) · [Q4 evaluation](results/q4/summary.md)

## 2024 results

The holdout covers 2,309,929 zone-hours. MAE and RMSE use the log target. MASE divides log MAE by the weekly seasonal forecast's 2023 log MAE (0.240495).

| Forecast | MAE | RMSE | MASE |
|---|---:|---:|---:|
| XGBoost | 0.2422 | 0.3610 | 1.0070 |
| XGBoost with MAE calibration | 0.2161 | 0.3911 | 0.8984 |

Calibration sets log forecasts below 0.425 to zero. This improved MAE for zero-demand observations but increased RMSE and average underprediction. Join the Parquet file on **hour** and **LocationID**. The columns **pred_xgboost** and **pred_xgboost_mae** both contain log forecasts. Apply numpy.expm1 to recover predicted counts.

## Model selection and experiments

- [Five expanding windows](results/cv.csv) validate July through November 2023. Among 40, 80 and 160 trees, 160 minimized mean validation RMSE. The [calibration threshold](results/cv_calibration.csv) minimizes mean validation MAE at that tree count. [Training settings](results/selection.json) include the ordered predictors.
- Training excludes missing weekly lags and the September 21, 13:00 through September 24, 23:00 reporting outage in 2023. Selection excludes outage hours from validation. Both validation subsets are reported. Historical inputs after the outage can still reflect undercounted trips.
- [Feature experiments](results/feature_experiment/comparison.csv) use the same five folds. Removing profiles raised MAE by 3.65%. Adding ride-hailing lags reduced RMSE in all five months. The exported 2024 model uses the shared 24 features.
- [Training history and parameter sensitivity](results/boosting_analysis.csv) use November 2023 for validation. [Q4 results](results/q4/) include busy periods, grouped errors and paired bootstrap comparisons using the December 7 Member 2 reference forecasts.

## Reproduce

Run from this directory with Python 3.12. The executed notebook and tables can be viewed directly. The scripts use the team's shared input files from the repository's Data/Cleaned directory or the directory specified by NYC_CLEANED_DIR.

| Shared input | Used for |
|---|---|
| yellow_final_2023_2024_v2.parquet | Training, verification and evaluation |
| predictions_2024_all_models.parquet | Reference models and paired comparisons |
| hvfhv_final_2023_2024.parquet | Cross-source feature experiment |

```bash
python -m pip install -r requirements.txt
export NYC_CLEANED_DIR="/path/to/Data/Cleaned"
python train_v2.py
python boosting_analysis.py
python verify_v2.py
python feature_experiment.py
python build_report.py
```

Training writes to results/. Verification reloads the model and checks both forecast columns against every test row. The final command rebuilds the notebook from the saved tables. The shared feature and evaluation modules are included alongside the training scripts.
