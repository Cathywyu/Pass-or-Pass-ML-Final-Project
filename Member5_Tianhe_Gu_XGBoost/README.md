# XGBoost · NYC Yellow Taxi demand

The model forecasts log(1 + pickups) for each of 263 NYC taxi zones one hour ahead. It uses the 24 shared tree features, including historical demand profiles, pickup lags, rolling means, nearby demand, recent completed trips and lagged weather. Each forecast uses observations available before that hour.

[Executed notebook](Member5_XGBoost_v2.ipynb) · [2024 predictions](results/predictions_2024_xgboost.parquet) · [Saved model](results/model.ubj) · [Q4 evaluation](results/q4/summary.md)

## Results

### 2024 holdout

The holdout covers 2,309,929 zone-hours. MAE and RMSE use the log target. MASE divides log MAE by the weekly seasonal forecast's 2023 log MAE (0.240495).

| Forecast | MAE | RMSE | MASE |
|---|---:|---:|---:|
| XGBoost | 0.2422 | 0.3610 | 1.0070 |
| XGBoost with MAE calibration | 0.2161 | 0.3911 | 0.8984 |

Calibration sets log forecasts below 0.425 to zero. This improved MAE for zero-demand observations but increased RMSE and average underprediction. Join the Parquet file on **hour** and **LocationID**. The columns **pred_xgboost** and **pred_xgboost_mae** both contain log forecasts. Apply numpy.expm1 to recover predicted counts.

The [Q4 tables](results/q4/) compare busy periods, grouped errors and paired bootstrap results using the December 7 Member 2 reference forecasts.

### Hyperparameter tuning · five-fold validation

Each fold trains on an expanding window starting in January 2023 and scores the next month, from July through November. The table gives each month equal weight. Training excludes rows missing the weekly lag. Training and model selection exclude the September 21–24 reporting outage. Later lagged inputs can still reflect undercounted trips. [Per-fold results with and without the outage](results/cv.csv)

| Boosting rounds | MAE | RMSE | MASE |
|---:|---:|---:|---:|
| 40 | 0.204109 | 0.313718 | 0.898916 |
| 80 | 0.199292 | 0.311713 | 0.877731 |
| **160** | **0.197781** | **0.310198** | **0.871088** |

**160 trees** achieved the lowest mean RMSE among the three candidates. With the tree count fixed, we compared 33 thresholds on the same out-of-fold forecasts. Setting predictions below **0.425** to zero reduced mean validation MAE from 0.197781 to **0.166950**. [Threshold search](results/cv_calibration.csv) · [Final settings](results/selection.json)

### Parameter sensitivity · November 2023

Each experiment changed one setting while keeping 160 trees and the full January–October training history. Negative Δ RMSE indicates improvement over the reference on this single validation month.

| Parameter | Reference → trial | MAE | RMSE | Δ RMSE |
|---|---|---:|---:|---:|
| Reference model | — | 0.201773 | 0.316355 | — |
| Learning rate | 0.12 → 0.06 | 0.203035 | 0.317677 | +0.001321 |
| Maximum depth | 7 → 4 | 0.204920 | 0.320379 | +0.004024 |
| Minimum child weight | 5 → 20 | 0.201689 | 0.316342 | −0.000013 |
| Row sampling | 0.85 → 1.00 | 0.201702 | 0.316193 | −0.000162 |
| Feature sampling per tree | 0.90 → 1.00 | 0.201597 | 0.316379 | +0.000024 |
| L1 penalty | 0 → 1 | 0.201927 | 0.316437 | +0.000082 |
| L2 penalty | 5 → 20 | 0.201675 | 0.316305 | −0.000050 |

Reducing tree depth produced the largest increase in RMSE. Changes to sampling and regularization moved RMSE by less than 0.0002 each. [Sensitivity and training-cost results](results/boosting_analysis.csv)

### Feature ablation and additions · five-fold validation

Each trial changes one group of predictors relative to the shared 24-feature model. All trials use the same five folds, 160 trees and uncalibrated predictions. The last column counts months with lower RMSE than the reference. Deltas use unrounded values.

| Feature change | Columns | MAE | RMSE | MASE | Δ RMSE | Months improved |
|---|---:|---:|---:|---:|---:|---:|
| Shared features | 24 | 0.197781 | 0.310198 | 0.871088 | — | — |
| Remove historical demand profiles | 21 | 0.204994 | 0.319166 | 0.903079 | +0.008968 | 0/5 |
| Remove lagged temperature, precipitation and weather group | 21 | 0.197470 | **0.309610** | 0.869736 | −0.000589 | 4/5 |
| Add hourly, daily and weekly trends | 27 | 0.197651 | 0.309894 | 0.870497 | −0.000305 | 4/5 |
| Add ride-hailing demand lags (1, 24 and 168 hours) | 27 | **0.197297** | 0.309687 | **0.868995** | −0.000512 | 5/5 |

Removing the three historical profiles increased MAE by **3.65%** and worsened RMSE in every month. Removing weather yielded the lowest mean RMSE. Adding ride-hailing lags yielded the lowest MAE and improved RMSE in all five months. Both gains in mean RMSE were below 0.2%. The 2024 holdout results above use the shared 24 features. [Comparison](results/feature_experiment/comparison.csv) · [Monthly results](results/feature_experiment/folds.csv)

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
