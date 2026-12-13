# Member 2 · Linear regression · NYC Yellow Taxi demand

**Author:** Riley (Member 2: linear regression, feature encoding, coefficient analysis)

The model forecasts `log(1 + pickups)` one hour ahead for each of the 263 NYC taxi zones. This part also **defines the shared feature set** that the Lasso (Member 3), random forest (Member 4) and XGBoost (Member 5) models use, together with the shared evaluation code (`Code/shared_features.py`, `Code/evaluate_all_models.py`).

Main notebook: [`Notebooks/Member2_Linear_Regression.ipynb`](Notebooks/Member2_Linear_Regression.ipynb) (executed, with all outputs). Its first cell is a one-page executive summary.

## Final model (LR v6)

OLS on 387 standardised columns, trained on 2023 without the September 2023 data outage. All features use only information available before the forecast hour.

| Group | Columns |
|---|---|
| Seasonal profiles (new, leakage-free) | `prof_dowhour_4w`, `prof_dowhour_all`, `prof_hour_7d`: same zone / weekday / hour, past observations only |
| Demand history | lags 1, 2, 3, 24, 168 h; rolling means over 3, 24, 168 h |
| Neighbourhood and supply | nearby-zone demand, recent drop-offs (1 h, 3 h), recent trip durations, no-drop-off indicators |
| Weather and calendar | lagged temperature and precipitation, 27 weather codes grouped into 7, holiday flag |
| One-hot | zone (262), hour (23), day of week (6), weather group (6), hour × weekend (23) |
| Varying slopes | `log_lag_1` and `prof_dowhour_all` interacted with hour of day (2 × 23) |

**Removed:** month (the validation month is never seen in training, so CV cannot judge it, and it is worse on 2024), trend features (no CV gain), borough (perfectly collinear with the zone dummies).

## Results · 2024 test year

Trained on 2023 and tested on all 2,309,929 zone-hours of 2024. MAE and RMSE are on the log scale. MASE divides the log MAE by the 2023 MAE of the weekly seasonal forecast `log1p(lag_168)`.

| Model | MAE | RMSE | MASE | MAE in trips |
|---|---|---|---|---|
| Historical mean (baseline, Member 1) | 0.2708 | 0.4283 | 1.126 | 4.33 |
| Weekly naive (lag 168) | 0.2974 | 0.5094 | 1.237 | 4.49 |
| LR v3 (OLS, selected features) | 0.2533 | 0.3673 | 1.053 | 3.21 |
| LR v5 (+ hour-specific slopes) | 0.2512 | 0.3660 | 1.044 | 3.19 |
| **LR v6 (final)** | **0.2502** | **0.3657** | **1.041** | 3.22 |
| **LR v6 + MAE calibration** (forecasts < 0.45 → 0) | **0.2188** | 0.3921 | **0.910** | **3.18** |

* Against the historical mean, v6 lowers MAE by **7.6 %** and RMSE by **14.6 %**. The MAE difference is significant: −0.0205, 95 % CI [−0.025, −0.016] from a 7-day block bootstrap, and v6 is better on 85 % of days.
* With the MAE calibration, the MAE drops by **19 %** against the baseline. The threshold c = 0.45 is chosen on CV, never on 2024.

### How the model was built (v0 → v6)

| Step | Change | CV MAE | Test MAE |
|---|---|---|---|
| v0 | Historical mean (baseline) | 0.2183 | 0.2708 |
| v1 | OLS on Member 1's features | 0.2239 | 0.2634 |
| v2 | + three seasonal-profile features | 0.2172 | 0.2533 |
| v3 | Backward elimination on CV: − month, − trend | 0.2108 | 0.2533 |
| v4 | Ridge: CV chooses λ ≈ 0 on the selected set | 0.2108 | 0.2533 |
| v5 | + hour-specific slopes | 0.2085 | 0.2512 |
| v6 | Trained without the Sept 2023 outage | 0.2079 | 0.2502 |

Every decision was made on the 5-fold time-series CV (expanding window, validation months July to November 2023). The 2024 test is reported once per version.

## Main findings

1. **A plain linear model is not enough.** Additive zone + hour + weekday dummies miss the zone × weekday × hour pattern, and v1 is worse than the baseline in MAE. Three seasonal-profile features fix this.
2. **Regularisation.** Accuracy is flat up to λ ≈ 1e-3 and then falls. CV picks λ ≈ 0, because n (about 2 million rows) is much larger than p (387 columns). Ridge helps only when bad features are left in (FULL set: CV MAE 0.2172 → 0.2138). It shrinks the zone dummies first and halves coefficient instability at λ = 1e-2.
3. **Encoding.** Zone one-hot beats borough one-hot on CV. Cyclical (sin/cos) hour encoding is no better than one-hot. The weather encoding hardly matters once lags are included.
4. **Data quality.** From 21 Sept 2023 13:00 to 24 Sept 23:00 (83 hours), the yellow data falls to 4.8 % of normal while Uber/Lyft demand is normal: it is a reporting gap, not real demand. v6 excludes these hours from training. A full repair of the history features after the gap fixes the following week but changes the 2024 MAE by only +0.0009 (notebook Section 15.2).
5. **Where it wins.** The gains are where the trips are: Manhattan −18 %, 100+ pickup hours −34 %. Empty zone-hours and night hours are about equal to the baseline or slightly worse. Unexpected surges are under-predicted by every model.
6. **Cost.** Training takes about 8 s, predicting all of 2024 about 3 s, and peak memory is under 1 GB. About 2 % of a year's data already gives near-full accuracy. Retraining monthly on the last 3 months gains a further 0.8 %.
7. **Yellow vs. ride-hailing.** City-wide hourly totals are strongly correlated (0.95), but adding ride-hailing data changes the yellow forecast error by at most 0.2 %.

## Files

| Path | Content |
|---|---|
| `Notebooks/Member2_Linear_Regression.ipynb` | Full analysis, executed: Part A features and selection · B Ridge, encoding, coefficients · C improvements and data quality · D evaluation (Q4) · E summary, report draft, slide outline |
| `Notebooks/build/` | `cells.py` (notebook source), `execute_nb.py`, `attach_figures.py`: scripts that regenerate the notebook |
| `Code/shared_features.py` | **Shared by the team:** feature builders (`make_linear_features`, `make_tree_features`), CV and test splits, metrics, `mase_scale`, `outage_mask`, busy-period definitions, Gram-matrix Lasso |
| `Code/evaluate_all_models.py` | **Shared Q4 evaluation:** overall metrics, error by borough / hour / demand level, busy periods, block-bootstrap significance |
| `Code/add_features_for_team.py` | Builds `yellow_final_2023_2024_v2.parquet` (the cleaned panel + profile features) |
| `Code/outage_feature_repair.py` | Section 15.2 experiment (full repair of the history features after the outage) |
| `Code/convert_parquet_to_npy.py` | Optional: converts the parquet panel to `.npy` columns if `pyarrow` is missing |
| `Results/Member2/` | 34 CSV tables (ablation, Ridge path, encoding, coefficients, evolution, 2024 evaluation, significance, busy periods, cost, learning curves, walk-forward, outage, ride-hailing) and `selected_features.json` (final columns, λ, calibration threshold, outage window) |
| `Results/Member2/figures/` | Key figures: model evolution, MAE calibration, the Sept 2023 outage, error by demand level, walk-forward |
| `Data/Predictions/predictions_2024_lr_v6.csv.gz` | 2024 log forecasts: `pred_lr_v6` and `pred_lr_v6_mae` (calibrated). Join on `hour` and `LocationID`; use `numpy.expm1` for counts |

## Reproducing

Put the notebook in a folder that contains `yellow_final_2023_2024.parquet`, `baseline_performance_comparison.csv`, `baseline_predictions_2024.parquet` and (for Section 21) `hvfhv_final_2023_2024.parquet` from the Data Cleaning step, then run all cells. A full run takes about 15 minutes. Outputs are written to `outputs/linear_regression/`.

To use the shared features in another model:

```python
import shared_features as sf
X, names = sf.make_linear_features(df, hour_slopes=True)   # linear models: the 387 columns of LR v6
X_tree = sf.make_tree_features(df)                         # tree models: 24 columns, no one-hot
train, test = sf.final_test_masks(df)
train &= ~sf.outage_mask(df)                               # exclude the Sept 2023 outage from training
```
