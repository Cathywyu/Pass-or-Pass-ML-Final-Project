# Member 3 · Lasso regression · NYC Yellow Taxi demand

**Author:** Yi Yang (UNI: yy3768)

The model forecasts log(1 + pickups) for each of 263 NYC taxi zones one hour ahead. It uses the team's 387 shared linear features, the same design as the final linear regression (LR v6):
- seasonal demand profiles;
- pickup lags and rolling means;
- nearby-zone demand, recent drop-offs and trip durations;
- lagged weather;
- one-hot zone, hour, day-of-week and weather dummies;
- hour × weekend interactions and hour-specific slopes.

Every feature uses only information available before the forecast hour. The question is whether the L1 penalty improves on plain least squares, and which features it keeps.

[Main notebook](Notebooks/Member3_Lasso.ipynb) · [Feature-selection notebook](Notebooks/Member3_Lasso_FeatureSelection.ipynb) · [2024 predictions](Data/Predictions/predictions_2024_lasso.parquet) · [Q4 evaluation](Results/Member3/q4_evaluation/summary.md)

## Solver

sklearn's `Lasso` does not converge in reasonable time on 1–2 million training rows. We solve the same objective, $\frac{1}{2n}\lVert y-b_0-Xb\rVert^2+\alpha\lVert b\rVert_1$, exactly.
1. Compute the 387 × 387 Gram matrix once per fold.
2. Run coordinate descent with soft-thresholding on that small matrix, over a path of α from large to small with warm starts.

The cost per sweep does not depend on the number of rows. On every path, the maximum violation of the Lasso optimality (KKT) conditions is below 2.4e-7 ([check](Results/Member3/kkt_check.csv)). At α = 0 the solver reproduces LR v6 exactly: CV MAE 0.2030, and 2024 forecasts within 5e-6.

We compare two penalty versions:
- **(a)** 0/1 dummies unscaled, as in sklearn.
- **(b)** every column standardised before the penalty, as in glmnet. A rare zone dummy then is not penalised more heavily than a numeric feature, as it is under (a).

## Results

### 2024 holdout

The model is trained on 2023, with the September 21–24 reporting outage excluded, and tested on all 2,309,929 zone-hours of 2024. MAE and RMSE use the log target. MASE divides log MAE by the 2023 log MAE of the weekly seasonal forecast, log1p(lag_168).

| Forecast | Non-zero coefficients | MAE | RMSE | MASE | Bias |
|---|---:|---:|---:|---:|---:|
| **Lasso**, version (b), α = 1e-4 | 367 / 387 | **0.2489** | 0.3703 | 1.0350 | −0.031 |
| Lasso sparse, version (a), 1-SE rule, α = 1e-4 | 128 / 387 | 0.2498 | 0.3735 | 1.0386 | −0.037 |
| LR v6 (OLS, α = 0) | 387 | 0.2502 | **0.3657** | 1.0405 | −0.009 |
| Lasso + MAE calibration | 367 | 0.2227 | 0.4006 | 0.9262 | −0.107 |
| LR v6 + MAE calibration | 387 | **0.2188** | 0.3921 | 0.9096 | −0.089 |

**Raw MAE.** The Lasso's raw MAE is 0.0013 lower than LR v6. This is significant: the 95% CI from a 7-day block bootstrap is [0.0008, 0.0018] ([significance](Results/Member3/q4_evaluation/significance.csv)). But the gain is a side effect of shrinkage, not better information.
- The Lasso forecasts lower, with bias −0.031 versus −0.009. That helps on the many empty zone-hours: MAE 0.146 versus 0.163 at 0 pickups.
- It hurts wherever demand is real: MAE is higher in the 5–19, 20–99 and 100+ pickup bins, and in all three busy-period definitions. For zone extreme hours, MAE is 0.639 versus 0.587.

**After calibration, LR v6 is better.** MAE calibration sets forecasts below **c = 0.45** to zero. The threshold is chosen on the clean CV forecasts, never on 2024. After applying the same calibration to both models, LR v6 is better: 0.2188 versus 0.2227 ([calibration](Results/Member3/mae_calibration.csv)).

### Choosing α · five-fold validation

Each fold trains on an expanding window from January 2023 and scores the next month, from July through November. The outage is excluded from training and scoring. The table averages the five months. α ranges over 29 values from 1e-8 to 1e-1. [Full path](Results/Member3/cv_summary.csv) · [Per fold](Results/Member3/cv_by_fold_alpha.csv)

| Model | Rule | α | Non-zero (mean) | CV MAE | CV RMSE | CV MASE |
|---|---|---:|---:|---:|---:|---:|
| Lasso (a) | minimum CV MAE | 1e-8 | 386 | 0.20304 | 0.31810 | 0.8942 |
| Lasso (a) | 1-SE rule | 1e-4 | 121 | 0.20372 | 0.31961 | 0.8972 |
| **Lasso (b)** | minimum CV MAE (= 1-SE) | **1e-4** | 357 | **0.20299** | 0.31856 | 0.8940 |
| OLS (= LR v6) | – | 0 | 387 | 0.20304 | 0.31809 | 0.8942 |

**The penalty barely matters.** Each fold has 1.1–1.9 million training rows but only 387 columns, so there is little overfitting for it to remove. Version (a) chooses α → 0, which is OLS. Version (b) ties OLS (−0.03%). Member 2 found the same for Ridge, where the chosen λ was ≈ 0.

The 1-SE rule uses the standard error of the *paired* per-fold differences to the best α. This removes month-to-month variation that has nothing to do with α. [Selection](Results/Member3/alpha_selection.csv)

![CV path](Results/Member3/cv_path.png)

### Accuracy versus sparsity

What the Lasso does offer is a much smaller model at little cost ([table](Results/Member3/accuracy_vs_sparsity.csv)):

| Non-zero coefficients | α | CV MAE | vs. OLS |
|---:|---:|---:|---:|
| 5 | 1e-1 | 0.2491 | +22.7% |
| **9** | 1e-2 | 0.2091 | **+3.0%** |
| 18 | 5.6e-3 | 0.2071 | +2.0% |
| **30** | 3.2e-3 | 0.2056 | **+1.3%** |
| 79 | 1.8e-3 | 0.2045 | +0.7% |
| 189 | 5.6e-4 | 0.2036 | +0.3% |
| 357 | 1e-4 | 0.2030 | 0.0% |

### Which features enter first

We fitted the path on 2023 and recorded, for each feature, the largest α at which it becomes non-zero ([order](Results/Member3/feature_entry_order.csv), [count by group](Results/Member3/nonzero_by_group.csv)). The features enter in this order:
1. **First, at α = 0.1:** the three seasonal profiles (`prof_dowhour_4w`, `prof_dowhour_all`, `prof_hour_7d`), `log_lag_1` and `log_lag_24`.
2. **Next:** `log_lag_2`, then the 24-hour rolling mean, nearby-zone demand and recent drop-offs.
3. **Then:** early-morning effects, namely hour 5–8 dummies, weekend × hour 5–7 interactions, and hour-specific slopes on lag_1 and the profile. The holiday flag enters here too.
4. **Last:** the zone dummies, because the profiles already carry each zone's level. Weather dummies also enter late, and only a few of them.

![Coefficient paths](Results/Member3/coef_paths_numeric.png)

### Extra analysis · Lasso as an automatic feature selector

The shared feature set leaves out several candidates, for three different reasons:
- Member 2 removed **month** and **trend** by CV-based backward elimination.
- He tested **slope interactions by zone tier and by borough** as CV additions and did not keep them, because they did not lower CV MAE.
- **Borough** dummies and **near-duplicate history columns** were excluded by design before any fitting. Borough is an exact linear combination of the zone dummies, and the others duplicate included columns.

We added all of them back, giving **433 candidate columns**, standardised them all, and let the Lasso choose. [Notebook](Notebooks/Member3_Lasso_FeatureSelection.ipynb) · [Results](Results/Member3/feature_selection/)

| Feature set | α (CV) | Non-zero | CV MAE | 2024 MAE |
|---|---:|---:|---:|---:|
| Shared 387 features | 1e-4 | 357 | **0.20299** | **0.2489** |
| All 433 candidates | 5.6e-4 | 246 | 0.20612 | 0.2513 |
| All 433 candidates, month removed | 5.6e-4 | 250 | – | 0.2515 |

**What the Lasso keeps.** It keeps all four trend features in every fold, and most tier slope interactions. It keeps only a few of the month and borough dummies ([stability](Results/Member3/feature_selection/selection_stability_by_group.csv)).

**What happens to accuracy.** Out-of-sample accuracy gets worse in **all five folds** and on 2024. The Lasso selects features by their penalised fit to the *training* data, and CV only tunes one global α. So it cannot reject a single feature that fits the training months but does not carry over to a new month. For borough and the near-duplicates, which were excluded by design, this is the first out-of-sample test, and adding them back does not help either.

**Conclusion.** The Lasso confirms the core of the shared feature set. The excluded candidates lower out-of-sample accuracy when added back, so the shared set remains the better choice, and the L1 penalty is not a substitute for out-of-sample selection.

### Yellow vs. ride-hail data

This comparison is not repeated for the Lasso. The project poses it as a team-level question, and it is answered by [Member 2's linear regression (Section 21)](../Member2_Riley_Linear_Regression/Notebooks/Member2_Linear_Regression.ipynb) and [Member 4's random forest](../Member4_JoyE_Random_Forest/README.md). The linear-regression result: yellow and ride-hail demand are highly correlated city-wide (≈ 0.95), but adding the other service's lags and profiles changes either forecast's MAE by at most 0.2%. On identical features the Lasso ties the linear regression in accuracy, so it would not change this conclusion.

### Cost and amount of training data

We trained on the last k months of 2023 and tested on 2024, at α = 1e-4 ([learning curve](Results/Member3/learning_curve.csv), [cost](Results/Member3/cost_time_memory.csv)).

| Training months | Rows | Gram matrix (s) | Peak memory (MB) | Lasso 2024 MAE | OLS 2024 MAE |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.20 M | 0.2 | 134 | 0.2583 | 0.2623 |
| 3 | 0.58 M | 0.8 | 396 | 0.2508 | 0.2538 |
| 6 | 1.14 M | 1.5 | 777 | 0.2499 | 0.2512 |
| 12 | 2.24 M | 3.3 | 1,527 | 0.2489 | 0.2502 |

- **Time and memory.** The Gram matrix and peak memory grow linearly with the number of rows. The coordinate-descent path takes about 2 minutes for 13 α values regardless of n. Predicting all of 2024 takes 0.05 s.
- **Data size.** The Lasso's advantage over OLS shrinks as data grows: −1.5% with one month, −0.5% with twelve.

## Files

| Path | Content |
|---|---|
| `Notebooks/Member3_Lasso.ipynb` | Main model, executed with all outputs |
| `Notebooks/Member3_Lasso_FeatureSelection.ipynb` | Extra analysis on 433 candidates, executed |
| `Notebooks/build_notebook.py`, `build_fs_notebook.py` | Scripts that generate the two notebooks |
| `Results/Member3/` | CSV tables and figures; `q4_evaluation/` holds the shared evaluation (by borough, hour, demand level, busy periods, significance) |
| `Data/Predictions/predictions_2024_lasso.parquet` | 2024 log forecasts: `pred_lasso`, `pred_lasso_mae` (calibrated), `pred_lasso_sparse`. Join on `hour` and `LocationID`; apply `numpy.expm1` for counts |

The notebooks import Member 2's `shared_features.py` and `evaluate_all_models.py` (identical copies are in [`XGBoost/`](../XGBoost/)). They read the cleaned panel `yellow_final_2023_2024_v2.parquet`.

The historical-mean baseline is Member 1's deliverable and is not recomputed here. Trained without the outage, its 2024 MAE is 0.2692.
