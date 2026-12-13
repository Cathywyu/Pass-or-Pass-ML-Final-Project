"""Train Member 5 on the shared v2 panel, then evaluate against Riley's forecasts."""
from pathlib import Path
import json
import os
import time
import numpy as np
import pandas as pd
from xgboost import XGBRegressor
import shared_features as sf
import evaluate_all_models as q4

ROOT = Path(__file__).resolve().parent
DATA = Path(os.environ.get("NYC_CLEANED_DIR", ROOT.parent / "Data" / "Cleaned")).expanduser()
OUT = ROOT / 'results'
KEY = ['hour', 'LocationID']
ROUNDS = [40, 80, 160]
THRESHOLDS = np.arange(0, .81, .025)

def forecast(model, features, rounds):
    return np.maximum(0, model.predict(features, iteration_range=(0, rounds))).astype(float)

def fit(X, y, mask, rounds):
    model = XGBRegressor(n_estimators=rounds, learning_rate=.12, max_depth=7,
                         min_child_weight=5, subsample=.85, colsample_bytree=.9,
                         reg_lambda=5, tree_method='hist', max_bin=128, n_jobs=6, random_state=4525)
    model.fit(X.loc[mask], y[mask])
    return model

def main():
    OUT.mkdir(exist_ok=True)
    panel_path = DATA / 'yellow_final_2023_2024_v2.parquet'
    cols = list(dict.fromkeys(KEY + sf.TREE_FEATURES + ['pickups','log_pickups','zone_tier','Borough']))
    panel = pd.read_parquet(panel_path, columns=cols).sort_values(['LocationID','hour']).reset_index(drop=True)
    assert not panel.duplicated(KEY).any()
    X = sf.make_tree_features(panel)
    assert list(X)==sf.TREE_FEATURES and X.index.equals(panel.index)
    outage = sf.outage_mask(panel)
    y = panel.log_pickups.to_numpy(dtype=float)
    rows, thresholds = [], []
    for fold,(train,valid) in enumerate(sf.cv_masks(panel)):
        start, month, _ = sf.FOLDS[fold]
        scale = sf.mase_scale(panel,start,month)
        train = train & ~outage
        before=time.monotonic()
        model = fit(X,y,train,max(ROUNDS))
        for n in ROUNDS:
            p=forecast(model,X.loc[valid],n)
            clean=~outage[valid]
            for subset, keep in [('all',np.ones(len(p),bool)),('without_outage',clean)]:
                rows.append(dict(month=month,rounds=n,subset=subset,train_rows=int(train.sum()),valid_rows=int(keep.sum()),
                                 **sf.evaluate(y[valid][keep],p[keep],scale=scale)))
            for c in THRESHOLDS:
                adjusted=np.where(p<c,0,p)
                thresholds.append(dict(month=month,rounds=n,c=c,MAE=np.abs(adjusted[clean]-y[valid][clean]).mean()))
        pd.DataFrame(rows).to_csv(OUT/'cv.csv',index=False)
        print(month,round(time.monotonic()-before,1),'seconds',flush=True)
    cv=pd.DataFrame(rows)
    n=int(cv[cv.subset=='without_outage'].groupby('rounds').RMSE.mean().idxmin())
    scores=pd.DataFrame(thresholds)
    scores.to_csv(OUT/'cv_calibration.csv',index=False)
    c=float(scores[scores.rounds==n].groupby('c').MAE.mean().idxmin())
    train,test=sf.final_test_masks(panel)
    train = train & ~outage
    model=fit(X,y,train,n)
    model.save_model(OUT/'model.ubj')
    p=forecast(model,X.loc[test],n)
    pred=panel.loc[test,KEY].copy()
    pred['pred_xgboost']=p
    pred['pred_xgboost_mae']=np.where(p<c,0,p)
    pred.to_parquet(OUT/'predictions_2024_xgboost.parquet',index=False)
    scale=sf.mase_scale(panel)
    info=dict(rounds=n,c=c,features=list(X),train_rows=int(train.sum()),test_rows=len(p),
              outage_zone_hours=int(outage.sum()),scale=scale,params=model.get_xgb_params())
    (OUT/'selection.json').write_text(json.dumps(info,indent=2,default=str))
    pd.Series(model.feature_importances_,index=X.columns,name='normalized_gain').sort_values(ascending=False).to_csv(OUT/'importance.csv')
    ref=pd.read_parquet(DATA/'predictions_2024_all_models.parquet')
    merged=ref[KEY+q4.model_columns(ref)].merge(pred,on=KEY,how='outer',indicator=True,validate='one_to_one')
    assert merged.pop('_merge').eq('both').all() and len(merged)==len(p)
    res=q4.run(merged,panel,OUT/'q4',ref='pred_lr_v6')
    for col in ['pred_xgboost','pred_xgboost_mae']:
        direct=sf.evaluate(y[test],pred[col],scale=scale)
        for metric,value in direct.items():
            np.testing.assert_allclose(value,res['overall'].loc[q4.label(col),metric])
    print(res['overall'].round(5))

if __name__=='__main__':
    main()
