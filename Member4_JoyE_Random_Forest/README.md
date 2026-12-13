# Member 4 – Random Forest

[JoyE-0705](https://github.com/JoyE-0705) forecasts next-hour log(1 + yellow taxi pickups) across 263 zones.

[Training notebook](Notebooks/NYC_Taxi_Random_Forest_Outage_Corrected.ipynb) · [Prediction checks](Notebooks/RF_Postrun_Checks.ipynb) · [English report](Reports/RF_Final_Report_EN.docx) · [中文报告](Reports/RF_Final_Report_ZH.docx)

## Reproduce in Colab

1. Put the team shortcut in My Drive. The training notebook reads `Pass or Pass NYC Taxi Project/Data/Cleaned/yellow_final_2023_2024.parquet`. Include `hvfhv_final_2023_2024.parquet` for the cross-service comparison. Use a CPU runtime with pandas, numpy, pyarrow, scikit-learn, matplotlib, psutil and IPython.
2. Run the training notebook in order. It selects the lowest average log MAE over five expanding validation windows (July–November 2023), refits on eligible 2023 data and evaluates 2024. It writes `nyc_random_forest_outage_clean_results.zip` in My Drive/Colab Notebooks. Back up a previous archive before repeating the run.
3. Run the checks notebook against that archive. It checks the 2024 keys, observed counts, busy labels and aggregate scores, then exports `/content/rf_peak_checks.csv` and `/content/predictions_2024_rf.parquet`. The latter also works with the original corrected archive. Download these before disconnecting. The large row-level files and input panels are excluded from this folder.

## Shared Q4 evaluation

Join **predictions_2024_rf.parquet** on `hour` and `LocationID` with one-to-one validation. It contains only the log prediction `pred_rf` besides the keys. Do not pass the diagnostic file `random_forest_predictions_2024.parquet` directly to the [team evaluator](../Member2_Riley_Linear_Regression/Code/evaluate_all_models.py), which selects every pred_* field including inverse-transformed counts.

The corrected run used the documented 83-hour interval because the shared module was unavailable in Colab. The repository version also discovers [shared_features.py](../Member2_Riley_Linear_Regression/Code/shared_features.py) when launched at the project root. Its mask was checked against the same 21,829 excluded rows. Contaminated histories are masked before targets are removed.

| 2024 RF metric | RF diagnostic report | Shared Q4 convention |
|---|---:|---:|
| MAE | 0.25749 | 0.25749 |
| RMSE | 0.37413 | 0.37413 |
| Weekly training scale | 0.230888 | 0.240495 |
| MASE | 1.11522 | ≈1.07067 |

The rightmost MASE is recomputed from the displayed RF MAE (0.257491) and full-year training scale. The report excludes invalid weekly pairs and refits baselines after removing the outage. For the combined comparison, use the shared evaluator for all models, including its full-year scale, demand bins, busy definitions and prediction-minus-actual bias. The diagnostic residual below has the opposite sign.

## Evidence

The [model comparison](Results/comparison.csv), [tuning results](Results/tuning.csv) and [peak checks](Results/peak_checks.csv) are rounded summaries transcribed from the verified Colab outputs. [Feature impact](Results/outage_impact.csv) was reproduced with the team mask. At scheduled peaks defined using 2023 only, mean actual minus predicted log demand was −0.00740. Conditioning instead on realized pickups above each zone’s historical 95th percentile gave +0.60874. These groups answer different questions.
