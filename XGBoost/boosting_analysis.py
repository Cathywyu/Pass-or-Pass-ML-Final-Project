"""One-at-a-time sensitivity and training-history analysis on the November CV fold."""
import time
import threading
import psutil
import json
import numpy as np
import pandas as pd
from xgboost import XGBRegressor
from train_v2 import DATA, OUT, KEY, sf, forecast

def main():
    selected=json.loads((OUT/'selection.json').read_text())
    cols=list(dict.fromkeys(KEY+sf.TREE_FEATURES+['log_pickups','zone_tier']))
    df=pd.read_parquet(DATA/'yellow_final_2023_2024_v2.parquet',columns=cols)
    df=df.sort_values(['LocationID','hour']).reset_index(drop=True)
    X=sf.make_tree_features(df)
    train,valid=list(sf.cv_masks(df))[-1]
    train=train & ~sf.outage_mask(df)
    hours=np.sort(df.loc[train,'hour'].unique())
    y=df.log_pickups.to_numpy(dtype=float)
    rows=[]
    experiments=[('history_fraction',f) for f in [.25,.5,.75,1]]
    experiments+=list(dict(learning_rate=.06,max_depth=4,min_child_weight=20,subsample=1.,
                           colsample_bytree=1.,reg_alpha=1.,reg_lambda=20.).items())
    for param,value in experiments:
        mask=train
        args=dict(selected['params'])
        if param=='history_fraction':
            cutoff=hours[-int(len(hours)*value)]
            mask=train & (df.hour>=cutoff).to_numpy()
        else:
            args[param]=value
        # Only explicit constructor settings are needed; omit XGBoost's unset defaults.
        args={k:v for k,v in args.items() if v is not None and v!='nan'}
        args['missing']=np.nan
        model=XGBRegressor(**args,n_estimators=selected['rounds'])
        rss=[]
        stop=threading.Event()
        def sample():
            while not stop.wait(.05):rss.append(psutil.Process().memory_info().rss)
        monitor=threading.Thread(target=sample);monitor.start()
        try:
            start=time.monotonic()
            model.fit(X.loc[mask],y[mask])
            fit_seconds=time.monotonic()-start
        finally:
            stop.set();monitor.join()
        start=time.monotonic()
        p=forecast(model,X.loc[valid],selected['rounds'])
        pred_seconds=time.monotonic()-start
        rows.append(dict(parameter=param,value=value,train_rows=int(mask.sum()),fit_seconds=fit_seconds,
                         prediction_seconds=pred_seconds,peak_process_MiB=max(rss)/2**20,
                         **sf.evaluate(y[valid],p,scale=sf.mase_scale(df,'2023-01-01','2023-11-01'))))
        pd.DataFrame(rows).to_csv(OUT/'boosting_analysis.csv',index=False)

if __name__=='__main__':
    main()
