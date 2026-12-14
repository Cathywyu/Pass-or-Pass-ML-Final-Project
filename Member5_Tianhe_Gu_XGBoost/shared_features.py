"""
shared_features.py  —  common feature construction for the NYC taxi project (Member 2 / Riley)

Use the SAME features in every model so results are comparable.

    import sys; sys.path.append("/content/drive/MyDrive/Pass or Pass NYC Taxi Project/Code")   # wherever this file is
    import pandas as pd, shared_features as sf
    taxi = pd.read_parquet(CLEANED_DIR + "yellow_final_2023_2024_v2.parquet")   # v2 already has the profile columns
    taxi = sf.add_profile_features(taxi)        # no-op if the columns already exist

    # linear models (OLS / Ridge / Lasso): sparse one-hot design, numeric features standardised on Jan-Jun 2023
    X, names = sf.make_linear_features(taxi)          # scipy.sparse CSR float64, 341 columns (= v3); hour_slopes=True -> v5/v6 (387)
    b0, b = sf.fit_ols(X, y, train_mask)              # exact OLS (lam > 0 -> Ridge); predict with sf.predict_linear(X[valid_mask], b0, b)
    y = taxi["log_pickups"].to_numpy()

    # tree models (Random Forest / XGBoost): no one-hot, no log needed
    Xt = sf.make_tree_features(taxi)                  # pandas DataFrame, integer-coded categoricals

    for k, (train_mask, valid_mask) in enumerate(sf.cv_masks(taxi), 1): ...
    train_mask, test_mask = sf.final_test_masks(taxi)
    sf.evaluate(y_true, y_pred, scale=sf.mase_scale(taxi, "2023-01-01", "2023-07-01"))   # MAE, RMSE, MASE (log scale, pred clipped at 0)

    # Lasso / Ridge paths in seconds (exact, same objective as sklearn):
    st = sf.gram_stats(X, y, train_mask); path = sf.fit_lasso_path(st, np.logspace(-6, -1, 11))
"""
import warnings
import numpy as np
import pandas as pd

# ------------------------------------------------------------------ constants
WEATHER_GROUPS = ["Clear/Fair", "Cloudy/Overcast", "Fog", "Light rain/shower",
                  "Rain/heavy/freezing rain", "Snow/sleet", "Thunderstorm/storm"]
_WMAP = {1: 0, 2: 0, 3: 1, 4: 1, 5: 2, 6: 2, 7: 3, 17: 3, 8: 4, 9: 4, 10: 4, 11: 4, 18: 4,
         12: 5, 13: 5, 14: 5, 15: 5, 16: 5, 19: 5, 20: 5, 21: 5, 22: 5, 23: 6, 24: 6, 25: 6, 26: 6, 27: 6}

# numeric features of the selected linear model v3: (output name, source column, transform)
LINEAR_NUMERIC = [
    ("prof_dowhour_4w", "prof_dowhour_4w", "raw"), ("prof_dowhour_all", "prof_dowhour_all", "raw"),
    ("prof_hour_7d", "prof_hour_7d", "raw"),
    ("log_lag_1", "lag_1", "log1p"), ("log_lag_2", "lag_2", "log1p"), ("log_lag_3", "lag_3", "log1p"),
    ("log_lag_24", "lag_24", "log1p"), ("log_lag_168", "lag_168", "log1p"),
    ("log_roll_3", "rolling_mean_3", "log1p"), ("log_roll_24", "rolling_mean_24", "log1p"),
    ("log_roll_168", "rolling_mean_168", "log1p"),
    ("log_nearby_mean", "nearby_demand_mean", "log1p"),
    ("log_dropoffs_1h", "dropoffs_recent_1h", "log1p"), ("log_dropoffs_3h", "dropoffs_recent_3h", "log1p"),
    ("log_avg_dur_1h", "avg_duration_recent_1h", "log"), ("log_avg_dur_3h", "avg_duration_recent_3h", "log"),
    ("no_dropoff_1h", "avg_duration_recent_1h", "isnan"), ("no_dropoff_3h", "avg_duration_recent_3h", "isnan"),
    ("temp_lag_1", "temperature_lag_1", "raw"), ("log_precip_lag_1", "precipitation_lag_1", "log1p"),
]
# one-hot blocks (first level dropped): (prefix, source, n_levels)
LINEAR_ONEHOT = [("zone", "LocationID", 263), ("hour", "hour_of_day", 24), ("dow", "day_of_week", 7),
                 ("weather", "weather_group", 7), ("hourXwkend", "_hour_x_weekend", 24)]

# features for tree models (same information, no log / one-hot needed)
TREE_FEATURES = ["LocationID", "hour_of_day", "day_of_week", "is_weekend", "is_holiday",
                 "prof_dowhour_4w", "prof_dowhour_all", "prof_hour_7d",
                 "lag_1", "lag_2", "lag_3", "lag_24", "lag_168",
                 "rolling_mean_3", "rolling_mean_24", "rolling_mean_168",
                 "nearby_demand_mean", "dropoffs_recent_1h", "dropoffs_recent_3h",
                 "avg_duration_recent_1h", "avg_duration_recent_3h",
                 "temperature_lag_1", "precipitation_lag_1", "weather_group"]

# never use as predictors (same-hour information = leakage)
LEAKY = ["pickups", "dropoffs", "total_duration", "avg_trip_duration", "temperature", "precipitation",
         "weather_condition", "log_pickups"]

FOLDS = [("2023-01-01", "2023-07-01", "2023-08-01"), ("2023-01-01", "2023-08-01", "2023-09-01"),
         ("2023-01-01", "2023-09-01", "2023-10-01"), ("2023-01-01", "2023-10-01", "2023-11-01"),
         ("2023-01-01", "2023-11-01", "2023-12-01")]


# ------------------------------------------------------------------ derived columns
def add_profile_features(df):
    """Adds prof_dowhour_4w, prof_dowhour_all, prof_hour_7d, weather_group, zone_tier (if missing).
    Profiles use only observations strictly before the target hour (no leakage)."""
    df = df.sort_values(["LocationID", "hour"]).reset_index(drop=True) if not _is_sorted(df) else df
    if "weather_group" not in df:
        df["weather_group"] = df["weather_condition_lag_1"].astype(int).map(_WMAP).astype("int8")
    if "prof_dowhour_all" not in df:
        y = df["log_pickups"].astype("float64")
        g = y.groupby([df["LocationID"], df["day_of_week"], df["hour_of_day"]], sort=False)
        sh = np.column_stack([g.shift(k).to_numpy() for k in range(1, 5)])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            df["prof_dowhour_4w"] = np.nanmean(sh, axis=1).astype("float32")
        csum = g.cumsum().to_numpy() - y.to_numpy(); cnt = g.cumcount().to_numpy().astype(float)
        df["prof_dowhour_all"] = np.where(cnt > 0, csum / np.maximum(cnt, 1), np.nan).astype("float32")
        g2 = y.groupby([df["LocationID"], df["hour_of_day"]], sort=False)
        sh2 = np.column_stack([g2.shift(k).to_numpy() for k in range(1, 8)])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            df["prof_hour_7d"] = np.nanmean(sh2, axis=1).astype("float32")
    if "zone_tier" not in df:   # activity tier from Jan-Jun 2023 (inside every training window)
        early = df["hour"] < "2023-07-01"
        zm = df.loc[early].groupby("LocationID")["pickups"].mean()
        tier = pd.Series(np.where(zm >= 10, 2, np.where(zm >= 1, 1, 0)), index=zm.index)
        df["zone_tier"] = df["LocationID"].map(tier).fillna(0).astype("int8")
    return df

def _is_sorted(df):
    z = df["LocationID"].to_numpy(); h = df["hour"].to_numpy()
    return bool(np.all((np.diff(z) > 0) | ((np.diff(z) == 0) & (np.diff(h) > np.timedelta64(0, "s")))))


# ------------------------------------------------------------------ linear design
def _numeric_block(df):
    cols = []
    for _, src, tf in LINEAR_NUMERIC:
        v = df[src].to_numpy(dtype="float64")
        if tf == "log1p": v = np.log1p(v)
        elif tf == "log": v = np.log(v)
        elif tf == "isnan": v = np.isnan(v).astype(float)
        cols.append(v)
    return np.column_stack(cols)

def make_linear_features(df, hour_slopes=False, sparse=True, scaler_period=("2023-01-01", "2023-07-01"), dtype=np.float64):
    """Design matrix of the selected linear model (v3), or v5 with hour_slopes=True.
    Numeric features are standardised with mean/SD of Jan-Jun 2023 (inside every training window);
    missing numeric values -> 0 after standardisation (= training mean), missingness is carried by the indicators.
    No intercept column (sklearn adds one). Returns (X, column_names).
    dtype: keep float64 (default). With float32, X'X summed over ~2 M rows loses precision and the OLS solution drifts
    (we measured test MAE 0.265 instead of 0.253)."""
    from scipy import sparse as sp
    df = add_profile_features(df)
    A = _numeric_block(df)
    m = ((df["hour"] >= scaler_period[0]) & (df["hour"] < scaler_period[1]) & df["lag_168"].notna()).to_numpy()
    mu = np.nanmean(A[m], axis=0); sd = np.nanstd(A[m], axis=0); sd[sd == 0] = 1
    A = (A - mu) / sd; A[np.isnan(A)] = 0.0
    A_hs = {f: A[:, [nm for nm, _, _ in LINEAR_NUMERIC].index(f)].copy() for f in ["log_lag_1", "prof_dowhour_all"]} if hour_slopes else {}
    names = [n for n, _, _ in LINEAR_NUMERIC] + ["is_holiday"]
    blocks = [sp.csr_matrix(np.column_stack([A, df["is_holiday"].to_numpy(dtype=float)]).astype(dtype))]
    del A
    n = len(df); rows = np.arange(n)
    hod = df["hour_of_day"].to_numpy().astype(int)
    src = {"LocationID": df["LocationID"].to_numpy().astype(int) - 1, "hour_of_day": hod,
           "day_of_week": df["day_of_week"].to_numpy().astype(int), "weather_group": df["weather_group"].to_numpy().astype(int),
           "_hour_x_weekend": np.where(df["is_weekend"].to_numpy().astype(int) == 1, hod, 0)}
    for prefix, s, L in LINEAR_ONEHOT:
        c = src[s]; keep = c > 0
        blocks.append(sp.csr_matrix((np.ones(keep.sum(), dtype=dtype), (rows[keep], c[keep] - 1)), shape=(n, L - 1)))
        names += [_level_name(prefix, k) for k in range(1, L)]
    if hour_slopes:   # v5: slopes of lag_1 and the expanding profile vary by hour of day
        for f in ["log_lag_1", "prof_dowhour_all"]:
            v = A_hs[f]
            keep = hod > 0
            blocks.append(sp.csr_matrix((v[keep].astype(dtype), (rows[keep], hod[keep] - 1)), shape=(n, 23)))
            names += [f"{f}_x_hour{h}" for h in range(1, 24)]
    X = sp.hstack(blocks, format="csr")
    return (X if sparse else X.toarray()), names


def _level_name(prefix, k):
    """readable names for one-hot columns (base levels are dropped: LocationID 1, hour 0, Monday, Clear/Fair, hour 0 x weekend)"""
    if prefix == "zone": return f"LocationID_{k + 1}"
    if prefix == "dow": return "dow_" + ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"][k]
    if prefix == "weather": return "weather_" + WEATHER_GROUPS[k]
    if prefix == "hourXwkend": return f"hour_{k}_x_weekend"
    return f"{prefix}_{k}"


def fit_ols(X, y, train_mask, lam=0.0):
    """Exact OLS / Ridge on the normal equations (float64), the same estimator as Member 2's notebook.
    lam is per observation: minimises (1/n)||y - b0 - Xb||^2 + lam*||b||^2 (intercept not penalised);
    sklearn's Ridge(alpha) corresponds to lam = alpha / n_train. Columns that are all zero in the training rows get coefficient 0.
    Returns (intercept, coef)."""
    Xm = X[train_mask]
    Xm = Xm.astype(np.float64) if Xm.dtype != np.float64 else Xm
    ym = np.asarray(y, dtype=np.float64)[train_mask]; n = Xm.shape[0]
    XtX = Xm.T @ Xm; XtX = XtX.toarray() if hasattr(XtX, "toarray") else np.asarray(XtX)
    s = np.asarray(Xm.sum(0)).ravel(); p = XtX.shape[0]
    G = np.empty((p + 1, p + 1)); G[0, 0] = n; G[0, 1:] = G[1:, 0] = s; G[1:, 1:] = XtX
    b = np.r_[ym.sum(), Xm.T @ ym]
    live = np.diag(G) > 0; live[0] = True
    P = np.ones(live.sum()); P[0] = 0
    beta = np.zeros(p + 1); beta[live] = np.linalg.solve(G[np.ix_(live, live)] + lam * n * np.diag(P), b[live])
    return beta[0], beta[1:]


def gram_stats(X, y, train_mask):
    """Centered Gram matrix for fast exact Lasso/Ridge paths: returns dict(Gc, Xyc, xbar, ybar, n). Compute once per fold."""
    Xm = X[train_mask]
    Xm = Xm.astype(np.float64) if Xm.dtype != np.float64 else Xm
    ym = np.asarray(y, dtype=np.float64)[train_mask]; n = Xm.shape[0]
    XtX = Xm.T @ Xm; XtX = XtX.toarray() if hasattr(XtX, "toarray") else np.asarray(XtX)
    xbar = np.asarray(Xm.sum(0)).ravel() / n; ybar = ym.mean()
    Gc = XtX - n * np.outer(xbar, xbar); Xyc = Xm.T @ ym - n * xbar * ybar
    return dict(Gc=Gc, Xyc=np.asarray(Xyc).ravel(), xbar=xbar, ybar=ybar, n=n)


def fit_lasso_path(stats, alphas, tol=1e-7, max_sweeps=5000):
    """Exact Lasso by coordinate descent on the (centered) Gram matrix -- same objective as sklearn.linear_model.Lasso:
         (1/(2n)) ||y - b0 - Xb||^2 + alpha * ||b||_1      (intercept not penalised)
    Cost per sweep is O(p^2) (p = 341), independent of the 2 M rows, so a whole alpha path takes seconds.
    alphas are processed from large to small with warm starts. Returns list of (alpha, intercept, coef, n_nonzero)."""
    Gc, Xyc, n = stats["Gc"], stats["Xyc"], stats["n"]
    d = np.diag(Gc) / n; live = d > 1e-12
    b = np.zeros(len(d)); out = []
    for a in sorted(alphas, reverse=True):
        for _ in range(max_sweeps):
            max_step = 0.0
            for j in np.flatnonzero(live):
                rho = (Xyc[j] - Gc[j] @ b + Gc[j, j] * b[j]) / n
                new = np.sign(rho) * max(abs(rho) - a, 0.0) / d[j]
                if new != b[j]:
                    max_step = max(max_step, abs(new - b[j]) * np.sqrt(d[j])); b[j] = new
            if max_step < tol:
                break
        coef = b.copy(); out.append((a, stats["ybar"] - stats["xbar"] @ coef, coef, int((coef != 0).sum())))
    return out


def predict_linear(X, intercept, coef, clip=True):
    p = intercept + X @ coef
    return np.maximum(p, 0) if clip else p


def make_tree_features(df):
    df = add_profile_features(df)
    X = df[TREE_FEATURES].copy()
    for c in ["is_weekend", "is_holiday"]:
        X[c] = X[c].astype("int8")
    return X


# ------------------------------------------------------------------ splits and metrics
def cv_masks(df):
    for start, vstart, vend in FOLDS:
        train = (df["hour"] >= start) & (df["hour"] < vstart) & df["lag_168"].notna()
        valid = (df["hour"] >= vstart) & (df["hour"] < vend)
        yield train.to_numpy(), valid.to_numpy()

def final_test_masks(df):
    train = (df["hour"] >= "2023-01-01") & (df["hour"] < "2024-01-01") & df["lag_168"].notna()
    test = (df["hour"] >= "2024-01-01") & (df["hour"] < "2025-01-01")
    return train.to_numpy(), test.to_numpy()

def mase_scale(df, start="2023-01-01", end="2024-01-01"):
    """MASE denominator: MAE of the weekly seasonal naive forecast log1p(lag_168) over ALL rows of the training period.
    Use the same scale for every model (do not recompute it on a training set from which rows were removed)."""
    m = (df["hour"] >= start) & (df["hour"] < end)
    return float(np.nanmean(np.abs(df.loc[m, "log_pickups"] - np.log1p(df.loc[m, "lag_168"]))))

def evaluate(y_true, y_pred, train_df=None, clip=True, scale=None):
    """MAE, RMSE, MASE on the log scale. MASE denominator = training MAE of the weekly seasonal naive log1p(lag_168);
    pass scale=mase_scale(taxi, start, end) (recommended), or train_df (all rows of the training period)."""
    y_pred = np.maximum(y_pred, 0) if clip else y_pred
    e = np.asarray(y_true) - np.asarray(y_pred)
    if scale is None:
        scale = np.nanmean(np.abs(train_df["log_pickups"] - np.log1p(train_df["lag_168"])))
    mae = np.abs(e).mean()
    return {"MAE": mae, "RMSE": np.sqrt((e ** 2).mean()), "MASE": mae / scale}


# ------------------------------------------------------------------ evaluation conventions (Section 4 of the project)
# Yellow-taxi data outage detected in Member 2's notebook (Section 19): recorded pickups ~5% of normal.
OUTAGE_START, OUTAGE_END = "2023-09-21 13:00", "2023-09-24 23:00"

def outage_mask(df):
    """True for the hours of the September 2023 yellow-data outage (exclude them from training; report CV with and without them)."""
    return ((df["hour"] >= OUTAGE_START) & (df["hour"] <= OUTAGE_END)).to_numpy()

def demand_levels(pickups):
    """Demand-level bins of the actual zone-hour pickups, used for 'error by demand level'."""
    return pd.cut(pickups, [-0.5, 0.5, 4.5, 19.5, 99.5, np.inf], labels=["0", "1-4", "5-19", "20-99", "100+"])

def busy_period_masks(df):
    """Three 'unusually busy' definitions; thresholds come from 2023 only. df = full 2023-2024 panel
    (with the profile columns); returns boolean masks over the rows of df.
      A city-wide peak hours : city-wide total pickups in the hour > 2023 95th percentile of hourly totals
      B zone extreme hours   : pickups > the zone's own 2023 99th percentile and >= 10
      C unexpected surges    : (1+pickups) >= 2 x usual level (exp of prof_dowhour_all) and pickups >= 10"""
    df = add_profile_features(df)
    is23 = (df["hour"] < "2024-01-01").to_numpy()
    city = df.groupby("hour")["pickups"].sum()
    p95 = city[city.index < "2024-01-01"].quantile(0.95)
    zp99 = df.loc[is23].groupby("LocationID")["pickups"].quantile(0.99)
    return {
        "A_city_peak": (df["hour"].map(city) > p95).to_numpy(),
        "B_zone_extreme": ((df["pickups"] > df["LocationID"].map(zp99)) & (df["pickups"] >= 10)).to_numpy(),
        "C_unexpected_surge": (((df["log_pickups"] - df["prof_dowhour_all"]) >= np.log(2)) & (df["pickups"] >= 10)).to_numpy(),
    }
