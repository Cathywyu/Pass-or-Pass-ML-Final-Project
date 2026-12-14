# Cathy — Data Preparation, Feature Engineering and Baseline Forecasting
note that the original data is very large and it's stored in drive: https://drive.google.com/drive/folders/1nlZuzq2eBmctdHHpGbemKx4dQdIuansO?usp=drive_link
## 1. Overview

This component prepares the shared datasets for the NYC taxi-demand forecasting project and establishes five reference forecasting models. The objective is to forecast hourly Yellow Taxi pickups by taxi zone using information available before the prediction hour.

The target is `log_pickups = log(1 + pickups)`. The study covers January 2023 through December 2024, with expanding-window validation in 2023 and a final holdout in 2024.

## 2. Data sources and coverage

- [NYC TLC Trip Record Data](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page): monthly Yellow Taxi and High Volume For-Hire Vehicle (HVFHV) records, 24 months per market.
- TLC taxi-zone lookup and geographic shapefile: zone identifiers, boroughs and spatial adjacency.
- Meteostat: hourly NYC temperature, precipitation and weather conditions.
- Python `holidays`: US federal holiday indicators, including observed holidays.

| Dataset characteristic | Value |
|---|---:|
| Cleaned Yellow Taxi trip records | 78,995,745 |
| HVFHV pickups retained in the aligned panel | 471,888,805 |
| Taxi zones | 263 |
| Hourly timestamps | 17,542 |
| Zone-hour observations | 4,613,546 |
| Original Yellow Taxi panel columns | 41 |
| 2024 holdout observations | 2,309,929 |

## 3. Data cleaning

Yellow Taxi records are processed month by month using Pandas and PyArrow to limit memory usage. Cleaning retains the essential pickup and drop-off timestamps, zone identifiers, distance and derived trip duration.

| Issue | Treatment |
|---|---|
| Dates outside the study period | Remove records with pickup or drop-off outside 2023–2024 |
| Invalid duration | Remove trips with duration at most zero or above 180 minutes |
| Invalid distance | Set distances at most zero or above 30 miles to missing; retain otherwise valid trips |
| Invalid zone | Treat identifiers outside 1–263 as missing; remove records when both endpoints are invalid |
| Exact duplicate records | Remove within each monthly Yellow Taxi input |
| Missing demand after aggregation | Fill absent zone-hour pickup and drop-off counts with zero |
| No completed trips | Leave average trip duration missing |

The duration and distance thresholds are project-specific cleaning decisions, not TLC requirements. Pickup and drop-off aggregation use valid endpoints independently. Monthly cleaning logs document the impact of the rules. Cross-file duplicate checking was not exhaustive.

The complete panel retains all 263 official zone IDs, including zones with little or no recorded demand and Newark Airport. Nonexistent spring daylight-saving hours are excluded.

## 4. Feature engineering

The original Yellow Taxi panel contains 41 columns, including identifiers, observed quantities, candidate predictors and the target. Not all columns are intended as model inputs.

| Feature group | Definition |
|---|---|
| Spatial | LocationID, Borough |
| Calendar | Hour, weekday, month, weekend and holiday indicators |
| Pickup lags | 1, 2, 3, 24 and 168 previous hourly observations |
| Rolling demand | Means over 2, 3, 24 and 168 preceding observations |
| Trends | Differences between short-term lags and rolling demand averages |
| Nearby demand | Previous-hour pickup sum and mean in neighboring zones; neighbor count |
| Weather | Previous-hour temperature, precipitation and weather condition |
| Recent drop-offs | Completed drop-off counts over the preceding 1, 2 and 3 hours |
| Recent duration | Trip-count-weighted mean duration of trips completed over the preceding 1, 2 and 3 hours |
| Target | log(1 + pickups) |

Neighboring zones are defined using polygon distances of at most 100 US survey feet (approximately 30 meters), excluding the zone itself. This is a geographic proximity measure rather than a road-network travel-time measure. Six zones have no neighbors under this definition; their nearby-demand summaries are set to zero.

The original 41-column dataset was subsequently extended by Member 2 (Riley) into the shared 46-column v2 dataset, adding historical demand profiles, grouped weather conditions and zone activity tiers.

## 5. HVFHV preparation

HVFHV records are processed in batches using pickup and drop-off timestamps and pickup zone IDs. The same study-period and duration rules are applied, and invalid pickup zones are excluded. Exact duplicate detection is not performed across the full HVFHV records because only essential columns are read.

The hourly pickup counts are aligned to the Yellow Taxi panel using `hour` and `LocationID`. The resulting dataset includes `hvfhv_pickups`, five demand lags (1, 2, 3, 24 and 168 observations), and `hvfhv_log_pickups`.

This dataset supports cross-market forecasting and feature experiments. Member 2 and Member 5 use it in their respective Linear Regression and XGBoost analyses.

## 6. Baseline forecasting models

| Model | Method |
|---|---|
| Historical Mean | Average training-period log demand by zone, weekday and hour |
| Holiday-aware Baseline | Historical mean additionally grouped by holiday status; fallback to the standard historical mean when a group is unavailable |
| Weekly Seasonal Baseline | `log(1 + lag_168)` for the same zone |
| Historical Median | Median instead of mean in each zone × weekday × hour cell; the MAE-optimal point forecast |
| Level-adjusted Mean | Historical mean plus the zone's average error over the previous 168 hours (at least 24 hours needed); follows slow changes in demand |

Historical averages are estimated separately using only the training observations of each fold. The weekly baseline uses previously observed demand rather than recursively predicted demand.

### Evaluation design

| Fold | Training | Validation |
|---|---|---|
| 1 | Jan–Jun 2023 | Jul 2023 |
| 2 | Jan–Jul 2023 | Aug 2023 |
| 3 | Jan–Aug 2023 | Sep 2023 |
| 4 | Jan–Sep 2023 | Oct 2023 |
| 5 | Jan–Oct 2023 | Nov 2023 |
| Final | Jan–Dec 2023 | Jan–Dec 2024 |

MAE, RMSE and MASE are evaluated on the log-demand scale, and bias is the mean of (prediction − actual). CV results are equally weighted across the five folds. MASE uses the shared `sf.mase_scale` denominators, computed on the full panel before the outage is removed: January–June 2023 for CV (0.2207) and all of 2023 for the 2024 test (0.2405). The 2024 MASE values are therefore directly comparable with the shared evaluation of the other models.

### Baseline results after outage exclusion

| Model | CV MAE | CV RMSE | CV MASE | 2024 MAE | 2024 RMSE | 2024 MASE | 2024 Bias |
|---|---:|---:|---:|---:|---:|---:|---:|
| Historical Mean | 0.2063 | 0.3295 | 0.9344 | 0.2692 | 0.4267 | 1.1195 | −0.1056 |
| Holiday-aware Baseline | 0.2058 | 0.3291 | 0.9324 | 0.2676 | 0.4249 | 1.1126 | −0.1054 |
| Weekly Seasonal Baseline | 0.2481 | 0.4806 | 1.1240 | 0.2974 | 0.5094 | 1.2367 | −0.0017 |
| Historical Median | 0.1781 | 0.3572 | 0.8070 | 0.2543 | 0.4669 | 1.0573 | −0.1565 |
| Level-adjusted Mean | 0.2052 | 0.3237 | 0.9296 | 0.2677 | 0.3873 | 1.1132 | −0.0004 |

The historical averaging models outperform the weekly seasonal baseline. Holiday information gives only a small improvement. The weekly baseline is particularly sensitive to the September data anomaly, with a September validation MAE of 0.2975 even after directly affected rows are excluded.

The historical median has the lowest MAE but a higher RMSE and a strong negative bias, so it should be compared with the MAE-calibrated versions of the other models. The level-adjusted mean removes the bias of the historical mean and lowers the 2024 RMSE by 9 %, but barely changes MAE.

Every baseline is 20–43 % worse on 2024 than in CV. The weekly seasonal baseline has no fitted parameters, yet its MAE is 20–35 % higher in every month of 2024 than in the same month of 2023. The CV-to-test gap is therefore mainly a property of the 2024 data, not overfitting.

## 7. Shared data handover

The shared Google Drive folder is [Pass or Pass NYC Taxi Project](https://drive.google.com/drive/folders/1nlZuzq2eBmctdHHpGbemKx4dQdIuansO). Add a shortcut to My Drive if necessary. Large raw and processed datasets are maintained in Drive rather than duplicated in GitHub.

```python
import pandas as pd
from google.colab import drive

drive.mount('/content/drive')
PROJECT_DIR = '/content/drive/MyDrive/Pass or Pass NYC Taxi Project/'
CLEANED_DIR = PROJECT_DIR + 'Data/Cleaned/'

taxi = pd.read_parquet(CLEANED_DIR + 'yellow_final_2023_2024_v2.parquet')
```

| File in Data/Cleaned | Purpose |
|---|---|
| `yellow_cleaned_2023_2024.parquet` | Cleaned trip-level records |
| `yellow_hourly_panel.parquet` | Complete hourly panel before feature engineering |
| `yellow_final_2023_2024.parquet` | Original 41-column feature-engineered panel |
| `yellow_final_2023_2024_v2.parquet` | Member 2's extended shared modeling panel |
| `hvfhv_hourly_pickups.parquet` | Aggregated ride-hailing demand |
| `hvfhv_final_2023_2024.parquet` | Aligned ride-hailing panel with lags and target |
| `weather_hourly_2023_2024.parquet` | Hourly weather data |
| `yellow_cleaning_log.csv` | Monthly Yellow Taxi cleaning statistics |
| `hvfhv_cleaning_log.csv` | Monthly HVFHV cleaning statistics |
| `baseline_performance_comparison.csv` | Baseline CV and test metrics |
| `baseline_predictions_2024.parquet` | Baseline log forecasts for the holdout |
| `predictions_2024_baselines.parquet` | All five baselines with the team's column names, for `evaluate_all_models.py` |

### Modeling guidelines

- Use `hour` and `LocationID` as the unique join keys. Preserve the common 2024 holdout rows.
- Use `log_pickups` as the Yellow Taxi target. Do not use contemporaneous `pickups`, `dropoffs`, `total_duration`, `avg_trip_duration`, observed `temperature`, `precipitation` or `weather_condition` as predictors.
- Use lagged weather and historical demand features. Encode categorical variables and fit any imputation or scaling using training data only.
- Initial lag and rolling-window missing values are retained in the shared panel. Handle them consistently with the chosen modeling pipeline.
- Use chronological splits, not random train/test splits. Apply the shared outage mask to training rows and report the validation treatment explicitly.
- Predictions should remain on the log scale for shared evaluation. Apply `numpy.expm1` when predicted pickup counts are needed.
- Baseline prediction columns in `baseline_predictions_2024.parquet` are `pred_log_mean`, `pred_holiday`, `pred_weekly`, `pred_median` and `pred_level`. `predictions_2024_baselines.parquet` holds the same forecasts as `pred_hist_mean`, `pred_holiday_mean`, `pred_weekly_naive`, `pred_hist_median` and `pred_hist_mean_level`, ready for the shared evaluation.

## 8. Data quality and limitations

### September 2023 suspected reporting outage

A sharp decline in recorded Yellow Taxi demand was identified from September 21, 2023, 13:00 through September 24, 2023, 23:00 (inclusive). The raw TLC records contain 18,857 pickups during this interval compared with 407,101 during the corresponding previous-week interval (4.63%). This confirms that the anomaly was present before our cleaning process, although its exact cause has not been officially established.

Following Member 2's shared outage-mask approach, the baseline notebook excludes the affected 83 hours (21,829 zone-hour rows) from both training and validation. Other team models use the shared training exclusion and may report validation results both with and without the outage.

The shared feature-engineered datasets are retained unchanged. Removing affected rows does not repair the previously computed lags, rolling means, trends, nearby demand or historical demand profiles. For example, the weekly lag can still reference abnormally low recorded demand approximately one week later. Expanding historical profiles can retain effects for longer.

A comprehensive correction would treat affected observations as missing, regenerate dependent features on the complete time grid, reconsider missing-value handling and retrain all models. However, the anomaly was identified after substantial feature selection, training and tuning had already been completed. To maintain consistent shared inputs and avoid extensive duplicated computational work, the team adopted outage exclusion rather than rebuilding the entire feature pipeline. This is a practical methodological compromise, not a complete correction. Results around and following the outage should therefore be interpreted cautiously.

### Daylight saving time

Local timestamps omit the nonexistent spring hour and combine the repeated autumn hour. Consequently, row-based daily and weekly lags may not align exactly with the intended local clock hour around DST transitions. A timezone-aware reconstruction would improve temporal alignment.

### Other limitations

- Retrospective trip filtering uses completed-trip information, which would not always be available at pickup time in a live forecasting system.
- City-level weather is shared across zones; actual historical weather availability may differ from real-time reporting availability.
- Geographic adjacency does not capture road-network accessibility or travel times.
- The historical mean assumes recurring demand patterns; limited holiday samples and changing travel behavior may reduce forecast accuracy.
- The baseline notebook includes available early training rows, whereas the shared advanced-model pipeline excludes rows missing the weekly lag. This distinction should be considered when comparing model training protocols.

## 9. Reproducibility and version policy

This README documents the existing dataset versions and executed baseline results. The shared datasets are unchanged; the baseline notebook only adds its own prediction and metric files.

Run the notebooks in the following order with the shared Drive folder available:

1. `Part1_Data_Collection_and_Cleaning.ipynb` — Yellow Taxi cleaning, aggregation and feature engineering.
2. `Part1_HVFHV_Preparation.ipynb` — ride-hailing aggregation and lag features.
3. `Part_1_Outage_Fix.ipynb` (kept in the shared Drive folder, not in this repository) — outage investigation and adjustment exploration; do not overwrite the shared panel without team agreement.
4. `2_1_Historical_Mean.ipynb` — baseline estimation, validation, holdout evaluation and result export using the shared `shared_features.py` outage mask.

The baseline notebook requires Pandas, NumPy, Matplotlib, a Parquet engine and the shared feature module. Data preparation additionally uses GeoPandas, Meteostat and holidays. Keep the shared data version fixed when reproducing the team's final modeling results.
