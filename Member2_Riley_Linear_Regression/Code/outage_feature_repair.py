"""Section 15.2 of Member2_Linear_Regression.ipynb: does a full repair of the outage-contaminated history features matter?

V2 (as delivered, used for v6): features computed from the recorded data; the 83 outage hours are only excluded as training rows.
V3 (full repair): every history feature is recomputed with the outage hours treated as missing
    - lag_1/2/3/24/168 whose source hour lies in the outage -> missing (imputed with the training mean, as all missing values)
    - rolling_mean_3/24/168 -> mean over the non-outage hours of the window
    - nearby_demand_mean and recent drop-offs whose window touches the outage -> missing
    - prof_dowhour_4w / prof_dowhour_all / prof_hour_7d -> computed from log_pickups with the outage hours left out
Both versions train the v6 specification (hour slopes, outage rows excluded) with exact OLS.

Run from the project folder (about 3-6 minutes, ~5 GB RAM):
    python scripts/outage_feature_repair.py
Writes outputs/linear_regression/outage_feature_repair.csv
"""
import os, sys, json, time, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")

PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT, "team_package"))
import shared_features as sf

NEED = ["hour", "LocationID", "pickups", "log_pickups", "day_of_week", "hour_of_day", "is_weekend", "is_holiday",
        "weather_condition_lag_1", "lag_1", "lag_2", "lag_3", "lag_24", "lag_168", "rolling_mean_3", "rolling_mean_24",
        "rolling_mean_168", "nearby_demand_mean", "dropoffs_recent_1h", "dropoffs_recent_3h", "avg_duration_recent_1h",
        "avg_duration_recent_3h", "temperature_lag_1", "precipitation_lag_1"]


def load_panel():
    pq = os.path.join(PROJECT, "yellow_final_2023_2024.parquet")
    npy = os.path.join(PROJECT, "npy", "yellow_final_2023_2024")
    try:
        import pyarrow  # noqa: F401
        df = pd.read_parquet(pq, columns=NEED)
    except ImportError:
        meta = json.load(open(os.path.join(npy, "meta.json")))
        cols = {}
        for c in NEED:
            a = np.load(os.path.join(npy, c + ".npy")); k = meta["columns"][c]
            if k == "datetime_ns": a = a.astype("datetime64[ns]")
            elif k == "bool": a = a.astype(bool)
            cols[c] = a
        df = pd.DataFrame(cols)
    df["hour"] = pd.to_datetime(df["hour"])
    if not sf._is_sorted(df):
        df = df.sort_values(["LocationID", "hour"]).reset_index(drop=True)
    return df


def repaired_columns(df):
    """Recomputes the history features with the outage hours treated as missing. Returns {column: array}."""
    h = df["hour"].to_numpy(); out = sf.outage_mask(df)
    OS, OE, H = np.datetime64(sf.OUTAGE_START), np.datetime64(sf.OUTAGE_END), np.timedelta64(1, "h")
    def in_out(t): return (t >= OS) & (t <= OE)
    new = {}
    for k in (1, 2, 3, 24, 168):
        v = df[f"lag_{k}"].to_numpy(dtype="float64").copy(); v[in_out(h - k * H)] = np.nan; new[f"lag_{k}"] = v
    pk = df["pickups"].astype("float64").where(~out)
    gz = pk.groupby(df["LocationID"], sort=False)
    for w in (3, 24, 168):
        hit = np.zeros(len(h), bool)
        for k in range(1, w + 1): hit |= in_out(h - k * H)
        r = gz.transform(lambda x: x.shift(1).rolling(w, min_periods=1).mean()).to_numpy()
        v = df[f"rolling_mean_{w}"].to_numpy(dtype="float64").copy(); v[hit] = r[hit]; new[f"rolling_mean_{w}"] = v
    v = df["nearby_demand_mean"].to_numpy(dtype="float64").copy(); v[in_out(h - H)] = np.nan; new["nearby_demand_mean"] = v
    v = df["dropoffs_recent_1h"].to_numpy(dtype="float64").copy(); v[in_out(h - H)] = np.nan; new["dropoffs_recent_1h"] = v
    v = df["dropoffs_recent_3h"].to_numpy(dtype="float64").copy()
    v[in_out(h - H) | in_out(h - 2 * H) | in_out(h - 3 * H)] = np.nan; new["dropoffs_recent_3h"] = v
    # seasonal profiles without the outage hours
    yl = df["log_pickups"].astype("float64").where(~out)
    keys = [df["LocationID"], df["day_of_week"], df["hour_of_day"]]
    g = yl.groupby(keys, sort=False)
    sh = np.column_stack([g.shift(k).to_numpy() for k in range(1, 5)])
    new["prof_dowhour_4w"] = np.nanmean(sh, axis=1).astype("float32"); del sh
    csum = yl.fillna(0).groupby(keys, sort=False).cumsum().to_numpy() - yl.fillna(0).to_numpy()
    obs = yl.notna().astype("float64")
    cnt = obs.groupby(keys, sort=False).cumsum().to_numpy() - obs.to_numpy()
    new["prof_dowhour_all"] = np.where(cnt > 0, csum / np.maximum(cnt, 1), np.nan).astype("float32")
    g2 = yl.groupby([df["LocationID"], df["hour_of_day"]], sort=False)
    sh2 = np.column_stack([g2.shift(k).to_numpy() for k in range(1, 8)])
    new["prof_hour_7d"] = np.nanmean(sh2, axis=1).astype("float32")
    return new


def ols(X, y, m):
    Xm = X[m]; n = Xm.shape[0]
    XtX = (Xm.T @ Xm).toarray(); Xty = Xm.T @ y[m]; s = np.asarray(Xm.sum(0)).ravel()
    G = np.zeros((XtX.shape[0] + 1,) * 2); G[0, 0] = n; G[0, 1:] = G[1:, 0] = s; G[1:, 1:] = XtX
    b = np.r_[y[m].sum(), Xty]; live = np.diag(G) > 0; live[0] = True
    beta = np.zeros(len(b)); beta[live] = np.linalg.solve(G[np.ix_(live, live)], b[live]); return beta


def evaluate_v6(df):
    y = df["log_pickups"].to_numpy(dtype="float64"); h = df["hour"].to_numpy(); out = sf.outage_mask(df)
    after = (h > np.datetime64(sf.OUTAGE_END)) & (h <= np.datetime64(sf.OUTAGE_END) + np.timedelta64(7, "D"))
    X, _ = sf.make_linear_features(df, hour_slopes=True)
    def pred(b, m): return np.maximum(b[0] + X[m] @ b[1:], 0)
    folds = list(sf.cv_masks(df)); r = {}
    tr3, va3 = folds[2]; m3 = va3 & after; p = pred(ols(X, y, tr3), m3)     # fold 3: trained on Jan-Aug, before the outage
    r["7 days after outage: MAE (fold 3)"] = np.abs(y[m3] - p).mean()
    r["7 days after outage: bias (fold 3)"] = (p - y[m3]).mean()
    for k in (4, 5):                                                        # folds whose training data contain the outage
        tr, va = folds[k - 1]; p = pred(ols(X, y, tr & ~out), va)
        r[f"fold {k} MAE"] = np.abs(y[va] - p).mean()
    tr, te = sf.final_test_masks(df); p = pred(ols(X, y, tr & ~out), te)
    r["test 2024 MAE"] = np.abs(y[te] - p).mean(); r["test 2024 RMSE"] = np.sqrt(((y[te] - p) ** 2).mean())
    del X
    return r


if __name__ == "__main__":
    t0 = time.time()
    df = load_panel(); print(f"panel {df.shape} loaded in {time.time() - t0:.0f}s", flush=True)
    new = repaired_columns(df)
    df = sf.add_profile_features(df)
    d_all = np.abs(new["prof_dowhour_all"] - df["prof_dowhour_all"].to_numpy())[df["hour"].to_numpy() >= np.datetime64("2024-01-01")]
    print(f"prof_dowhour_all in 2024: mean |change| {np.nanmean(d_all):.4f}, max {np.nanmax(d_all):.4f}", flush=True)
    res = {"V2: outage rows excluded, features as recorded (= v6 delivered)": evaluate_v6(df)}
    print("V2 done", f"{time.time() - t0:.0f}s", flush=True)
    for c, v in new.items():
        df[c] = v
    del new
    res["V3: lags, rolling, nearby, drop-offs, profiles recomputed without the outage"] = evaluate_v6(df)
    tab = pd.DataFrame(res).T
    path = os.path.join(PROJECT, "outputs", "linear_regression", "outage_feature_repair.csv")
    tab.to_csv(path)
    print(tab.round(4).T.to_string()); print("saved", path, f"({time.time() - t0:.0f}s)")
