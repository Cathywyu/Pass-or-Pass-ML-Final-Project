# Member 3 — Lasso (Yi Yang, yy3768)

Lasso regression for next-hour `log(1 + pickups)` per NYC taxi zone.

| Path | Content |
|---|---|
| `Notebooks/Member3_Lasso.ipynb` | Main model (executed): common 387 linear features, 5-fold expanding CV over α, 2024 test, MAE calibration, cost / learning curve, shared Q4 evaluation |
| `Notebooks/Member3_Lasso_FeatureSelection.ipynb` | Extra analysis (executed): Lasso on all 433 candidate features |
| `Notebooks/build_notebook.py`, `build_fs_notebook.py` | Scripts that generate the two notebooks |
| `Results/Member3/` | Tables and figures; `q4_evaluation/` = shared evaluation; `feature_selection/` = extra analysis |
| `Data/Predictions/predictions_2024_lasso.parquet` | 2024 forecasts (`pred_lasso`, `pred_lasso_mae`, `pred_lasso_sparse`, log scale) |

The notebooks use Member 2's `shared_features.py` and `evaluate_all_models.py` and the cleaned panel `yellow_final_2023_2024_v2.parquet`.
