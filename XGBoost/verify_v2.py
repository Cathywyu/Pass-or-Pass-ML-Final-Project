"""Replay saved model on the complete test set and compare calibrated models in pairs."""
import json
import numpy as np
import pandas as pd
from xgboost import XGBRegressor
from train_v2 import sf, q4, forecast, DATA, OUT, KEY

def main():
    selected=json.loads((OUT/'selection.json').read_text())
    cols=list(dict.fromkeys(KEY+sf.TREE_FEATURES+['zone_tier','log_pickups']))
    test=pd.read_parquet(DATA/'yellow_final_2023_2024_v2.parquet',columns=cols,
                         filters=[('hour','>=',pd.Timestamp('2024-01-01'))])
    test=test.sort_values(['LocationID','hour']).reset_index(drop=True)
    saved=pd.read_parquet(OUT/'predictions_2024_xgboost.parquet').sort_values(['LocationID','hour']).reset_index(drop=True)
    pd.testing.assert_frame_equal(test[KEY],saved[KEY])
    model=XGBRegressor()
    model.load_model(OUT/'model.ubj')
    pred=forecast(model,sf.make_tree_features(test),selected['rounds'])
    np.testing.assert_array_equal(pred,saved.pred_xgboost)
    np.testing.assert_array_equal(np.where(pred<selected['c'],0,pred),saved.pred_xgboost_mae)
    ref=pd.read_parquet(DATA/'predictions_2024_all_models.parquet',columns=KEY+['pred_lr_v6_mae'])
    paired=test[KEY+['log_pickups']].merge(ref,on=KEY,validate='one_to_one').merge(saved[KEY+['pred_xgboost_mae']],on=KEY,validate='one_to_one')
    assert len(paired)==len(saved)
    for col in q4.model_columns(paired):
        paired['err_'+col]=paired[col]-paired.log_pickups
    q4.significance(paired,'pred_lr_v6_mae').to_csv(OUT/'q4/significance_calibrated_pair.csv')
    print('Verified both prediction columns on',len(saved),'test rows')

if __name__=='__main__':
    main()
