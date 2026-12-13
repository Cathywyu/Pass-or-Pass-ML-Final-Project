"""
evaluate_all_models.py  —  shared evaluation for Question 4 (NYC taxi project, Member 2 / Riley)

Every team member adds the 2024 predictions of their model to ONE file (one column per model, named pred_<model>),
then runs this script. All models are evaluated on exactly the same 2,309,929 zone-hours with the same definitions.

Usage (Colab or a terminal):
    python evaluate_all_models.py \
        --pred  predictions_2024_all_models.parquet \
        --panel yellow_final_2023_2024_v2.parquet \
        --out   q4_evaluation \
        --ref   pred_lr_v6

  or from Python:
    import evaluate_all_models as ev
    results = ev.run(pred_df, panel_df, out_dir="q4_evaluation", ref="pred_lr_v6")

Predictions must be on the log scale (log(1 + pickups)), one row per (hour, LocationID) of 2024.

Outputs (CSV + PNG in out_dir, plus summary.md):
  overall.csv                 MAE, RMSE, MASE, bias, MAE in trips for every model
  significance.csv            daily-MAE difference to the reference model, 95% moving-block bootstrap CI (7-day blocks)
  by_borough.csv / by_hour.csv / by_demand_level.csv / by_zone_tier.csv   MAE (and bias) by group
  busy_periods_mae.csv / busy_periods_bias.csv   three 'unusually busy' definitions (thresholds from 2023 only)
  busy_city_totals.csv        % error of the city-wide total in city peak hours (sum of zone forecasts)
  *.png                       the corresponding charts
"""
import argparse
import os

import numpy as np
import pandas as pd

PRETTY = {"pred_hist_mean": "Historical mean", "pred_holiday_mean": "Holiday-aware mean", "pred_weekly_naive": "Weekly naive (lag 168)",
          "pred_lr_v3": "LR v3 (OLS)", "pred_lr_v4a": "LR v4a (Ridge)", "pred_lr_v5": "LR v5", "pred_lr_v6": "LR v6 (final)",
          "pred_hist_mean_mae": "Historical mean + MAE cal.", "pred_lr_v6_mae": "LR v6 + MAE cal."}
DEMAND_BINS = [-0.5, 0.5, 4.5, 19.5, 99.5, np.inf]
DEMAND_LABELS = ["0", "1-4", "5-19", "20-99", "100+"]
BOROUGHS = ["Bronx", "Brooklyn", "EWR", "Manhattan", "Queens", "Staten Island"]


# ----------------------------------------------------------------------------- loading
def _read(path, columns=None):
    if path.endswith(".parquet"):
        return pd.read_parquet(path, columns=columns)
    return pd.read_csv(path, usecols=columns, parse_dates=["hour"] if (columns is None or "hour" in columns) else None)

def load_inputs(pred_path, panel_path):
    pred = _read(pred_path)
    pred["hour"] = pd.to_datetime(pred["hour"])
    cols = ["hour", "LocationID", "Borough", "pickups", "log_pickups", "lag_168", "prof_dowhour_all", "zone_tier"]
    try:
        panel = _read(panel_path, cols)
    except Exception:                                    # v1 panel without the profile columns -> build them
        import shared_features as sf
        panel = sf.add_profile_features(_read(panel_path))[cols]
    panel["hour"] = pd.to_datetime(panel["hour"])
    return pred, panel


# ----------------------------------------------------------------------------- core
def model_columns(pred):
    return [c for c in pred.columns if c.startswith("pred_")]

def label(c):
    return PRETTY.get(c, c.replace("pred_", ""))

def prepare(pred, panel):
    """keep only hour, LocationID and the pred_* columns of the prediction file, then attach the 2024 rows of the panel"""
    p24 = panel[(panel["hour"] >= "2024-01-01") & (panel["hour"] < "2025-01-01")]
    df = pred[["hour", "LocationID"] + model_columns(pred)].merge(
        p24[["hour", "LocationID", "Borough", "pickups", "log_pickups", "prof_dowhour_all", "zone_tier"]],
        on=["hour", "LocationID"], how="inner", validate="one_to_one")
    assert len(df) == len(p24), f"prediction file covers {len(df)} rows, expected {len(p24)} (all 2024 zone-hours)"
    for c in model_columns(df):
        assert df[c].notna().all(), f"{c} has missing predictions"
        df["err_" + c] = df[c] - df["log_pickups"]
    df["hour_of_day"] = df["hour"].dt.hour
    df["demand_level"] = pd.cut(df["pickups"], DEMAND_BINS, labels=DEMAND_LABELS)
    return df

def mase_scale_2023(panel):
    m = (panel["hour"] >= "2023-01-01") & (panel["hour"] < "2024-01-01")
    return float(np.nanmean(np.abs(panel.loc[m, "log_pickups"] - np.log1p(panel.loc[m, "lag_168"]))))

def overall(df, scale):
    rows = {}
    for c in model_columns(df):
        e = df["err_" + c].to_numpy()
        rows[label(c)] = {"MAE": np.abs(e).mean(), "RMSE": np.sqrt((e ** 2).mean()), "MASE": np.abs(e).mean() / scale,
                          "bias (pred - actual)": e.mean(), "MAE in trips": np.abs(np.expm1(df[c].to_numpy()) - df["pickups"].to_numpy()).mean()}
    return pd.DataFrame(rows).T

def by_group(df, key, stat="MAE"):
    out = {}
    for c in model_columns(df):
        e = df["err_" + c]
        out[label(c)] = (e.abs() if stat == "MAE" else e).groupby(df[key], observed=True).mean()
    return pd.DataFrame(out)

def significance(df, ref, n_boot=5000, block=7, seed=42):
    """daily MAE difference (model - ref is reported as ref - model); moving-block bootstrap over days"""
    day = df["hour"].dt.floor("D").values
    daily = pd.DataFrame({c: df["err_" + c].abs().groupby(day).mean() for c in model_columns(df)})
    rng = np.random.default_rng(seed); D = len(daily)
    starts = rng.integers(0, D, size=(n_boot, int(np.ceil(D / block))))
    idx = ((starts[:, :, None] + np.arange(block)[None, None, :]).reshape(n_boot, -1)[:, :D]) % D
    rows = []
    for c in model_columns(df):
        if c == ref:
            continue
        d = (daily[ref] - daily[c]).to_numpy(); bs = d[idx].mean(1); lo, hi = np.percentile(bs, [2.5, 97.5])
        rows.append({"comparison": f"{label(ref)} − {label(c)}", "MAE difference": d.mean(), "95% CI low": lo, "95% CI high": hi,
                     f"{label(ref)} better on share of days": (d < 0).mean(), "significant (5%)": "yes" if (hi < 0 or lo > 0) else "no"})
    return pd.DataFrame(rows).set_index("comparison")

def busy_masks(df, panel):
    """A city-wide peak hours, B zone extreme hours, C unexpected surges -- thresholds from 2023 only"""
    city = panel.groupby("hour")["pickups"].sum()
    p95 = city[city.index < "2024-01-01"].quantile(0.95)
    p23 = panel[panel["hour"] < "2024-01-01"]
    zp99 = p23.groupby("LocationID")["pickups"].quantile(0.99)
    return {"A. city-wide peak hours": (df["hour"].map(city) > p95).to_numpy(),
            "B. zone extreme hours": ((df["pickups"] > df["LocationID"].map(zp99)) & (df["pickups"] >= 10)).to_numpy(),
            "C. unexpected surges (>=2x usual)": (((df["log_pickups"] - df["prof_dowhour_all"]) >= np.log(2)) & (df["pickups"] >= 10)).to_numpy()}, float(p95)

def busy_tables(df, masks):
    mae, bias = {}, {}
    for name, m in [("all 2024 zone-hours", np.ones(len(df), bool))] + list(masks.items()):
        sub = df[m]
        mae[name] = {label(c): sub["err_" + c].abs().mean() for c in model_columns(df)}
        bias[name] = {label(c): sub["err_" + c].mean() for c in model_columns(df)}
        mae[name]["zone-hours"] = int(m.sum()); mae[name]["share of trips"] = sub["pickups"].sum() / df["pickups"].sum()
    return pd.DataFrame(mae).T, pd.DataFrame(bias).T

def city_peak_totals(df, peak_mask):
    sub = df[peak_mask]
    tot = sub.groupby("hour").agg(actual=("pickups", "sum"), **{label(c): (c, lambda s: np.expm1(s).sum()) for c in model_columns(df)})
    ape = pd.DataFrame({k: (tot[k] - tot["actual"]) / tot["actual"] for k in tot.columns if k != "actual"})
    return pd.DataFrame({"mean % error of city total": ape.mean(), "mean |% error|": ape.abs().mean()})


# ----------------------------------------------------------------------------- charts
def _bar(ax, tab, title, ylabel="MAE (log scale)"):
    x = np.arange(len(tab)); k = tab.shape[1]; w = 0.8 / k
    for j, c in enumerate(tab.columns):
        ax.bar(x + (j - (k - 1) / 2) * w, tab[c], w, label=c)
    ax.set_xticks(x); ax.set_xticklabels(tab.index, fontsize=8); ax.set_title(title); ax.set_ylabel(ylabel); ax.grid(axis="y", alpha=.3)

def charts(out_dir, res):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for key, title in [("by_borough", "MAE by borough (2024)"), ("by_demand_level", "MAE by actual demand (2024)"), ("by_zone_tier", "MAE by zone activity tier (2024)")]:
        fig, ax = plt.subplots(figsize=(12, 4)); _bar(ax, res[key], title); ax.legend(fontsize=7, ncol=3)
        fig.tight_layout(); fig.savefig(os.path.join(out_dir, key + ".png"), dpi=110); plt.close(fig)
    fig, ax = plt.subplots(figsize=(12, 4))
    for c in res["by_hour"].columns:
        ax.plot(res["by_hour"].index, res["by_hour"][c], marker="o", ms=3, label=c)
    ax.set_xticks(range(24)); ax.set_xlabel("hour of day"); ax.set_ylabel("MAE (log scale)"); ax.set_title("MAE by hour of day (2024)")
    ax.grid(alpha=.3); ax.legend(fontsize=7, ncol=3); fig.tight_layout(); fig.savefig(os.path.join(out_dir, "by_hour.png"), dpi=110); plt.close(fig)
    fig, ax = plt.subplots(figsize=(12, 4)); _bar(ax, res["busy_bias"], "Bias in busy periods (2024)", "bias (log scale)")
    ax.axhline(0, color="k", lw=.6); ax.legend(fontsize=7, ncol=3); fig.tight_layout(); fig.savefig(os.path.join(out_dir, "busy_bias.png"), dpi=110); plt.close(fig)


# ----------------------------------------------------------------------------- main
def run(pred, panel, out_dir="q4_evaluation", ref=None, make_charts=True):
    os.makedirs(out_dir, exist_ok=True)
    df = prepare(pred, panel)
    cols = model_columns(df)
    ref = ref if ref in cols else cols[0]
    scale = mase_scale_2023(panel)
    res = {"overall": overall(df, scale), "significance": significance(df, ref),
           "by_borough": by_group(df, "Borough"), "by_hour": by_group(df, "hour_of_day"),
           "by_demand_level": by_group(df, "demand_level"), "by_zone_tier": by_group(df, "zone_tier")}
    res["bias_by_hour"] = by_group(df, "hour_of_day", "bias")
    masks, p95 = busy_masks(df, panel)
    res["busy_mae"], res["busy_bias"] = busy_tables(df, masks)
    res["busy_city_totals"] = city_peak_totals(df, masks["A. city-wide peak hours"])
    for k, v in res.items():
        v.to_csv(os.path.join(out_dir, k + ".csv"))
    if make_charts:
        charts(out_dir, res)
    with open(os.path.join(out_dir, "summary.md"), "w") as f:
        f.write(f"# Q4 evaluation on 2024 ({len(df):,} zone-hours, {len(cols)} models)\n\n")
        f.write(f"MASE scale (2023 weekly-naive MAE): {scale:.4f}; city peak-hour threshold (2023 p95): {p95:,.0f} pickups/hour\n\n")
        for k in ["overall", "significance", "by_borough", "by_demand_level", "by_zone_tier", "busy_mae", "busy_bias", "busy_city_totals"]:
            try:
                tab = res[k].round(4).to_markdown()
            except ImportError:
                tab = "```\n" + res[k].round(4).to_string() + "\n```"
            f.write(f"## {k}\n\n{tab}\n\n")
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True); ap.add_argument("--panel", required=True)
    ap.add_argument("--out", default="q4_evaluation"); ap.add_argument("--ref", default="pred_lr_v6")
    a = ap.parse_args()
    pred, panel = load_inputs(a.pred, a.panel)
    r = run(pred, panel, a.out, a.ref)
    pd.set_option("display.width", 200)
    print(r["overall"].round(4)); print(r["significance"].round(4))
    print(f"\nall tables and charts written to {a.out}/")
