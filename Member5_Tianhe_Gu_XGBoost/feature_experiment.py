"""Five paired 2023 validation months, frozen v2 settings, uncalibrated log forecasts."""
import numpy as np
import pandas as pd
from train_v2 import DATA, OUT, KEY, fit, forecast, sf

PROFILES = ['prof_dowhour_all','prof_dowhour_4w','prof_hour_7d']
WEATHER = ['temperature_lag_1','precipitation_lag_1','weather_group']
TRENDS = ['trend_1_hour','trend_daily','trend_weekly']
HV = ['hvfhv_lag_1','hvfhv_lag_24','hvfhv_lag_168']

def main():
    target = OUT/'feature_experiment'
    target.mkdir(exist_ok=True)
    filters=[('hour','>=',pd.Timestamp('2023-01-01')),('hour','<',pd.Timestamp('2024-01-01'))]
    cols=list(dict.fromkeys(KEY+sf.TREE_FEATURES+TRENDS+['zone_tier','log_pickups']))
    df=pd.read_parquet(DATA/'yellow_final_2023_2024_v2.parquet',columns=cols,filters=filters)
    hv=pd.read_parquet(DATA/'hvfhv_final_2023_2024.parquet',columns=KEY+HV,filters=filters)
    df=df.merge(hv,on=KEY,how='left',validate='one_to_one',indicator=True)
    assert df.pop('_merge').eq('both').all()
    df=df.sort_values(['LocationID','hour']).reset_index(drop=True)
    base=sf.make_tree_features(df)
    y=df.log_pickups.to_numpy(dtype=float)
    outage=sf.outage_mask(df)
    rows=[]
    variants={'shared24':base,'drop_profiles':base.drop(columns=PROFILES),'drop_weather':base.drop(columns=WEATHER),
              'add_trends':base.join(df[TRENDS]),'add_hvfhv_lags':base.join(df[HV])}
    for name,X in variants.items():
        for i,(train,valid) in enumerate(sf.cv_masks(df)):
            start,month,_=sf.FOLDS[i]
            scale=sf.mase_scale(df,start,month)
            model=fit(X,y,train & ~outage,160)
            p=forecast(model,X[valid],160)
            for subset,keep in [('all',np.ones(len(p),bool)),('without_outage',~outage[valid])]:
                rows.append(dict(variant=name,features=X.shape[1],month=month,subset=subset,n=int(keep.sum()),
                                 **sf.evaluate(y[valid][keep],p[keep],scale=scale)))
        pd.DataFrame(rows).to_csv(target/'folds.csv',index=False)
        print(name,flush=True)
    clean=pd.DataFrame(rows).query("subset=='without_outage'")
    metrics=['MAE','RMSE','MASE']
    original=pd.read_csv(OUT/'cv.csv').query("rounds==160 and subset=='without_outage'").set_index('month')
    control=clean.query("variant=='shared24'").set_index('month')
    np.testing.assert_allclose(control[metrics],original.loc[control.index,metrics],atol=1e-8)
    means=clean.groupby('variant')[metrics].mean()
    for metric in metrics:
        means['delta_'+metric]=means[metric]-means.loc['shared24',metric]
    paired=clean.pivot(index='month',columns='variant',values='RMSE')
    means['months_lower_RMSE']=paired.lt(paired.shared24,axis=0).sum()
    means.sort_values('RMSE').to_csv(target/'comparison.csv')

if __name__=='__main__':
    main()
