"""Build and execute the English Member 5 report from saved results."""
from pathlib import Path

import nbformat as nb
from nbclient import NotebookClient

root = Path(__file__).resolve().parent
doc = nb.v4.new_notebook()
md = nb.v4.new_markdown_cell
code = nb.v4.new_code_cell

doc.cells = [
    md("""# Member 5 · NYC Yellow Taxi demand forecasting with XGBoost

**Tianhe Gu** · One-hour-ahead forecasts for 263 taxi zones

Each row represents one zone and one hour. The model predicts `log(1 + pickups)` using demand observed before the forecast hour, weather from the previous hour and recently completed trips."""),
    code("""from pathlib import Path
import json
import pandas as pd
from IPython.display import display, Image
import shared_features as sf
out=Path('results')
selected=json.loads((out/'selection.json').read_text())
print('Training and test rows',selected['train_rows'],selected['test_rows'])
print('24 shared predictors',sf.TREE_FEATURES)"""),
    md("""## Features and the September reporting outage

Three profiles summarize historical log demand within each zone. For the same weekday and hour, we average the last four observations and, separately, all prior observations. A third profile averages the last seven observations at the same hour across weekdays.

Short lags capture recent changes. The 24- and 168-step lags capture daily and weekly patterns. Rolling averages, nearby demand, drop-offs, trip duration and lagged weather provide additional context.

We excluded training rows with missing `lag_168` and the 83 hours from September 21 at 13:00 through September 24 at 23:00, 2023. We kept the shared panel's precomputed features, so later lags and rolling averages may still reflect undercounted trips. For each fold, `sf.mase_scale` computes the weekly baseline error over the full training period."""),
    md("""## How the team selected the shared predictors

Riley removed one feature group at a time from the linear model across five expanding windows in 2023. Removing historical profiles produced the largest increase in mean validation MAE, from 0.21717 to 0.22394 (+0.00678). The XGBoost analysis below reports split gain and tests the same profile group in a separate ablation.

The 24 tree predictors cover zone, hour, weekday, weekend and holiday indicators, three profiles, pickup lags of 1, 2, 3, 24 and 168 steps, rolling means over 3, 24 and 168 steps, nearby demand, recent drop-offs and trip duration, and lagged temperature, precipitation and weather group. The team consolidated 27 weather codes into seven groups. Trees can learn interactions between hour and weekend status through successive splits.

Each validation month was absent from its training window, so the team excluded month. Removing trends reduced the linear model's validation MAE by about 0.00014. Zone identifies borough, so the model uses zone for prediction and reserves borough and zone tier for grouped evaluation. The team reserved 2024 for final evaluation."""),
    md("""## Five-fold validation and boosting rounds

Each fold expands the training window and validates on one month from July through November 2023. Each new tree corrects the current log-demand forecast. We compared 40, 80 and 160 trees at a maximum depth of 7 and a learning rate of 0.12.

We selected the tree count with the lowest mean RMSE across the five months after excluding outage hours. At that tree count, we used out-of-fold predictions to select the threshold that minimized mean MAE. The tables show both validation subsets and the ten highest-ranked features by normalized split gain."""),
    code("""cv=pd.read_csv(out/'cv.csv')
display(cv.groupby(['subset','rounds'])[['MAE','RMSE','MASE']].mean())
display(cv[cv['rounds']==selected['rounds']])
print('Selected boosting rounds',selected['rounds'],'Calibration threshold',round(selected['c'], 3))
display(pd.read_csv(out/'importance.csv').head(10))"""),
    md("""## 2024 holdout and Q4 evaluation

Both forecasts clip negative values to zero. The calibrated forecast also sets log predictions below the selected threshold to zero.

- **A · Citywide peaks** include all zones during hours when total pickups exceeded the 2023 citywide 95th percentile.
- **B · Zone extremes** require at least 10 pickups and demand above the zone's 2023 99th percentile.
- **C · Unexpected surges** require at least 10 pickups and observed log demand at least `log(2)` above the historical weekday-hour profile.

The significance tables subtract each model's daily MAE from the reference model's daily MAE. A positive difference favors the model being compared. The first table uses LR v6 as the reference. The paired calibration table uses calibrated LR v6."""),
    code("""for name in ['overall','significance','significance_calibrated_pair','busy_mae','busy_bias','by_borough','by_demand_level']:
    print(name)
    display(pd.read_csv(out/'q4'/f'{name}.csv',index_col=0).round(4))
display(Image(filename=str(out/'q4/by_hour.png')))"""),
    md("""## Computational cost and parameter sensitivity

All runs use November 2023 for validation. The training-history experiment starts with the most recent quarter of the available history and progressively adds earlier observations. We record training time, prediction time and peak resident memory for the Python process. Each sensitivity trial changes one parameter relative to the full-history run (`history_fraction = 1`)."""),
    code("""display(pd.read_csv(out/'boosting_analysis.csv').round(4))"""),
    md("""## Main findings

XGBoost achieved a 2024 log MAE of **0.2422**, compared with **0.2502** for LR v6. Calibration reduced XGBoost MAE to **0.2161** but raised RMSE from **0.3610** to **0.3911**.

Calibration also reduced MAE during citywide peaks (A). MAE rose slightly during zone extremes (B) and unexpected surges (C). The calibrated model performed better on average absolute error, while the base model performed better when large errors received more weight."""),
    md("""## XGBoost feature ablation and additions

We compared uncalibrated log forecasts using the same 160 trees, hyperparameters, random seed and training rows in each 2023 fold. We removed the three profiles or the three weather variables as a group. Other trials added hourly, daily and weekly trends or same-zone ride-hailing demand at lags of 1, 24 and 168 steps.

The first table gives equal weight to each validation month and excludes outage hours. Each delta equals the trial error minus the shared 24-feature model's error. Negative values indicate improvement. The second table shows the RMSE difference for each month."""),
    code("""exp = out/'feature_experiment'
display(pd.read_csv(exp/'comparison.csv', index_col=0).round(6))
fold = pd.read_csv(exp/'folds.csv').query("subset=='without_outage'")
rmse = fold.pivot(index='month', columns='variant', values='RMSE')
display(rmse.sub(rmse.shared24, axis=0).round(6))"""),
    md("""## Reproducing the results

Follow the [setup instructions](README.md#reproduce) for the shared input files. From this directory, run `train_v2.py`, then `boosting_analysis.py`, `verify_v2.py` and `feature_experiment.py`. Run `build_report.py` last to regenerate this notebook from the saved results.

Training imports `shared_features.py` and `evaluate_all_models.py`. Join `results/predictions_2024_xgboost.parquet` to the team's predictions using `hour` and `LocationID` together."""),
]
doc.metadata.kernelspec = {"name": "python3", "language": "python", "display_name": "Python 3"}
NotebookClient(doc, timeout=120, resources={"metadata": {"path": str(root)}}).execute()
nb.write(doc, root / "Member5_XGBoost_v2.ipynb")
