# Member 4 – Random Forest

[JoyE-0705](https://github.com/JoyE-0705) forecasts next-hour log(1 + yellow taxi pickups) across 263 zones.

## Updated model and 2024 predictions

[Sampling study notebook](Notebooks/RF_Sampling_Study.ipynb) · [2024 predictions](Data/Predictions/predictions_2024_rf_study.parquet) · [Fold scores](Results/Sampling/folds.csv) · [CV summary](Results/Sampling/summary.csv) · [Test results](Results/Sampling/test.csv)

Use **pred_rf** for the updated uncalibrated model in the [team evaluation](../Member2_Riley_Linear_Regression/Code/evaluate_all_models.py). Join on **hour** and **LocationID** with one-to-one validation. All three forecast columns predict log(1 + pickups). The file covers all 2,309,929 test rows. The original and calibrated predictions are included for comparison.

| Forecast column | Configuration | CV MAE | Test MAE | Test RMSE | Team MASE |
|---|---|---:|---:|---:|---:|
| pred_rf_base60 | Original, 60k draws | 0.21246 | 0.25749 | 0.37413 | 1.07067 |
| pred_rf | 120k draws with profiles | 0.20164 | 0.24859 | 0.37446 | 1.03366 |
| pred_rf_cal | Same forest, log predictions below 0.45 set to zero | 0.16907 | 0.22580 | 0.41148 | 0.93888 |

The updated forest reduced test MAE by 3.46% relative to the original, with a small increase in RMSE. Thresholding reduced MAE by 12.31% relative to the original but increased RMSE substantially. The original 2024 results were already known when this follow-up was designed, so the test comparison is retrospective.

### Sampling and historical demand profiles

Each forest used 64 trees, maximum depth 18, minimum leaf size 9, 75% feature sampling, squared-error splits and seed 4525. We selected by equally weighted mean log MAE across July–November 2023 expanding validation folds. At 60k, 120k and 250k bootstrap draws per tree, the original features produced CV MAEs of 0.21246, 0.21067 and 0.20888. Adding three profiles at 120k draws won all five uncalibrated folds. Average fit time was 146 seconds versus 224 seconds at 250k.

The profiles average prior log demand within a zone for the same hour of day, the same hour and weekday, and the same hour and weekend status. Each excludes the current row and the September outage. They update as earlier outcomes become available during one-hour-ahead forecasting. The final design has 25 source features and 45 encoded columns. Threshold selection used eight candidate cutoffs including zero on the same 2023 folds.

### Reproduce the update

Run the sampling notebook in Colab with the cleaned yellow panel described below. It writes a new timestamped RF_sampling folder under My Drive/Colab Notebooks. It reuses the corrected baseline archive when available and otherwise refits that baseline. The saved experiment ran with scikit-learn 1.6.1 and two CPU workers. Each fold contains eight evaluations per fitted forest, so timing values repeat across thresholds.

The three CSVs are original Colab outputs. In test.csv, team_MASE uses the full-year scale and MASE uses valid outage-screened pairs. The repository Parquet uses lossless Zstandard compression and renames pred_base60, pred_profile120 and pred_profile120_cal to the three table entries in order. All three predictions were checked against the original panel and test metrics.

## Original 60k study

The reports, feature importance, peak checks and cross-service analysis below describe the original outage-corrected forest. Those diagnostics have not been recomputed for the updated forest.

[Training notebook](Notebooks/NYC_Taxi_Random_Forest_Outage_Corrected.ipynb) · [Prediction checks](Notebooks/RF_Postrun_Checks.ipynb) · [English report](Reports/RF_Final_Report_EN.docx) · [中文报告](Reports/RF_Final_Report_ZH.docx)

### Reproduce the original model in Colab

1. Put the team shortcut in My Drive. The training notebook reads `Pass or Pass NYC Taxi Project/Data/Cleaned/yellow_final_2023_2024.parquet`. Include `hvfhv_final_2023_2024.parquet` for the cross-service comparison. Use a CPU runtime with pandas, numpy, pyarrow, scikit-learn, matplotlib, psutil and IPython.
2. Run the training notebook in order. It selects the lowest average log MAE over five expanding validation windows (July–November 2023), refits on eligible 2023 data and evaluates 2024. It writes `nyc_random_forest_outage_clean_results.zip` in My Drive/Colab Notebooks. Back up a previous archive before repeating the run.
3. Run the checks notebook against that archive. It checks the 2024 keys, observed counts, busy labels and aggregate scores, then exports `/content/rf_peak_checks.csv` and `/content/predictions_2024_rf.parquet`. The latter also works with the original corrected archive. Download these before disconnecting. The raw panels and detailed diagnostic archive are excluded.

### Original Q4 export

For the original experiment alone, join **predictions_2024_rf.parquet** on `hour` and `LocationID` with one-to-one validation. Its legacy `pred_rf` column corresponds to `pred_rf_base60` in the updated file. Use only one export to avoid a naming collision. Do not pass the diagnostic file `random_forest_predictions_2024.parquet` directly to the [team evaluator](../Member2_Riley_Linear_Regression/Code/evaluate_all_models.py), which selects every pred_* field including inverse-transformed counts.

The corrected run used the documented 83-hour interval because the shared module was unavailable in Colab. The repository version also discovers [shared_features.py](../Member2_Riley_Linear_Regression/Code/shared_features.py) when launched at the project root. Its mask was checked against the same 21,829 excluded rows. Contaminated histories are masked before targets are removed.

| 2024 RF metric | RF diagnostic report | Shared Q4 convention |
|---|---:|---:|
| MAE | 0.25749 | 0.25749 |
| RMSE | 0.37413 | 0.37413 |
| Weekly training scale | 0.230888 | 0.240495 |
| MASE | 1.11522 | ≈1.07067 |

The rightmost MASE is recomputed from the displayed RF MAE (0.257491) and full-year training scale. The report excludes invalid weekly pairs and refits baselines after removing the outage. For the combined comparison, use the shared evaluator for all models, including its full-year scale, demand bins, busy definitions and prediction-minus-actual bias. The diagnostic residual below has the opposite sign.

### Original evidence

The [model comparison](Results/comparison.csv), [tuning results](Results/tuning.csv) and [peak checks](Results/peak_checks.csv) are rounded summaries transcribed from the verified Colab outputs. [Feature impact](Results/outage_impact.csv) was reproduced with the team mask. At scheduled peaks defined using 2023 only, mean actual minus predicted log demand was −0.00740. Conditioning instead on realized pickups above each zone’s historical 95th percentile gave +0.60874. These groups answer different questions.
