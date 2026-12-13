"""Run ONCE on the Mac with anaconda (has pyarrow + internet):
    cd ~/Desktop/"ml final project" && ~/anaconda3/bin/python team_package/add_features_for_team.py

Creates in the project folder:
  1. yellow_final_2023_2024_v2.parquet   = Member 1's file + prof_dowhour_4w, prof_dowhour_all, prof_hour_7d, weather_group, zone_tier
  2. taxi_zone_lookup.csv                 (official TLC zone names, for the zone fixed-effect tables)
  3. predictions_2024_all_models.parquet = 2024 predictions of the 3 baselines + 3 linear models, with Borough, hour, demand etc.
"""
import os, sys, time, urllib.request
import numpy as np, pandas as pd
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE, "team_package"))
import shared_features as sf

t = time.time()
taxi = pd.read_parquet(os.path.join(BASE, "yellow_final_2023_2024.parquet"))
print("loaded", taxi.shape)
taxi = sf.add_profile_features(taxi)
out = os.path.join(BASE, "yellow_final_2023_2024_v2.parquet")
taxi.to_parquet(out, index=False)
print(f"[1] wrote {out}  shape={taxi.shape}  ({time.time()-t:.0f}s)")
print("    new columns:", ["prof_dowhour_4w", "prof_dowhour_all", "prof_hour_7d", "weather_group", "zone_tier"])

lk = os.path.join(BASE, "taxi_zone_lookup.csv")
if not os.path.exists(lk):
    for url in ["https://d37ci6vzurychx.cloudfront.net/misc/taxi_zone_lookup.csv",
                "https://raw.githubusercontent.com/fivethirtyeight/uber-tlc-foil-response/master/uber-trip-data/taxi-zone-lookup.csv"]:
        try:
            urllib.request.urlretrieve(url, lk); break
        except Exception as e:
            print("    download failed:", url, e)
if os.path.exists(lk):
    z = pd.read_csv(lk); print(f"[2] {lk}: {len(z)} zones, e.g.", z.iloc[131].to_dict())
else:
    print("[2] could not download taxi_zone_lookup.csv - zone names will show as IDs")

pred_csv = os.path.join(BASE, "outputs", "linear_regression", "predictions_2024_all_models.csv.gz")
if os.path.exists(pred_csv):
    m = pd.read_csv(pred_csv, parse_dates=["hour"])
    if os.path.exists(lk):
        m["Zone"] = m["LocationID"].map(pd.read_csv(lk).set_index("LocationID")["Zone"])
    out3 = os.path.join(BASE, "predictions_2024_all_models.parquet"); m.to_parquet(out3, index=False)
    print(f"[3] wrote {out3}  shape={m.shape}  (baselines + linear models, aligned by hour & LocationID)")
    for c in [c for c in m.columns if c.startswith("pred")]:
        print(f"    {c:22s} 2024 MAE = {np.abs(m['log_pickups'] - m[c]).mean():.4f}")
else:
    print("[3] skipped: run Member2_Linear_Regression.ipynb first (it writes outputs/linear_regression/predictions_2024_all_models.csv.gz)")
print("DONE")
