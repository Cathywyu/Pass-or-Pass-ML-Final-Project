"""Builds Member3_Lasso_FeatureSelection.ipynb: Lasso on the FULL candidate set (extra analysis, not the main table)."""
import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# Member 3 — Lasso as a feature-selection tool on the full candidate set (extra analysis)

**Author:** Yi Yang (UNI: yy3768)

**Question.** The common linear feature set leaves out several candidates, for three different reasons:
* Member 2 removed `month` and `trend` by group-wise **backward elimination** on CV MAE.
* He tested slope interactions by zone tier and by borough as **CV additions** (his §14) and did not keep them.
* `borough` dummies and near-duplicate history columns were **excluded by design** before any fitting.

Does an automatic, data-driven selector, the Lasso, agree when it is given *all* of these candidates at once?

**Team rule.** The main comparison table uses the common 387 features for every model (`Member3_Lasso.ipynb`). This
notebook is **extra analysis**: it adds the dropped candidates back and lets the L1 penalty choose.

**Candidate set** = the 387 common columns, plus:

| added group | columns | transform | why it is not in the common set |
|---|---|---|---|
| month | 11 one-hot (base Jan) | – | backward elimination (validation month never seen in training → systematic bias) |
| trend | `trend_1_hour`, `trend_2_hour`, `trend_daily`, `trend_weekly` | asinh, standardised | backward elimination (differences of lags already included) |
| borough | 5 one-hot (base Bronx) | – | excluded by design: exact linear combination of the zone dummies |
| redundant history | `rolling_mean_2`, `dropoffs_recent_2h`, `nearby_demand_sum` | log1p, standardised | excluded by design: near-duplicates of included columns |
| duration 2h | `avg_duration_recent_2h` | log, standardised | excluded by design: near-duplicate |
| slope × zone tier | 6 features × 2 tiers | standardised feature × tier indicator | tested as a CV addition (Member 2 §14): no gain in CV MAE |
| slope × borough | `log_lag_1`, `prof_dowhour_all` × 5 boroughs | | tested as a CV addition (Member 2 §14): CV MAE worse |

All columns are standardised before the penalty (glmnet-style, version (b) of the main notebook), so the L1 penalty
treats every candidate equally. α is chosen on the clean CV, and the conventions are the same as in the main notebook.
""")

code(r"""
import os, sys, time, json, warnings
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from scipy import sparse as sp

IN_COLAB = os.path.isdir("/content")
if IN_COLAB:
    from google.colab import drive; drive.mount("/content/drive")
    PROJECT = "/content/drive/MyDrive/Pass or Pass NYC Taxi Project/"
    CODE_DIR, DATA_DIR, OUT_DIR = PROJECT + "Code/", PROJECT + "Data/Cleaned/", PROJECT + "Results/Member3/feature_selection/"
else:
    ROOT = os.path.abspath(os.path.join(os.getcwd(), "..", ".."))
    CODE_DIR = os.path.join(ROOT, "Member2_Riley_Linear_Regression", "Code") + "/"
    DATA_DIR = os.path.join(ROOT, "Member2_Riley_Linear_Regression", "Data", "Cleaned") + "/"
    OUT_DIR = os.path.join(ROOT, "Member3_Lasso", "Results", "Member3", "feature_selection") + "/"
os.makedirs(OUT_DIR, exist_ok=True)
sys.path.insert(0, CODE_DIR)
import shared_features as sf
pd.set_option("display.width", 200); pd.set_option("display.max_columns", 30); pd.set_option("display.max_rows", 120)
""")

md("## 1. Build the full candidate design")
code(r"""
t0 = time.time()
taxi = sf.add_profile_features(pd.read_parquet(DATA_DIR + "yellow_final_2023_2024_v2.parquet"))
y = taxi["log_pickups"].to_numpy()
X0, names0 = sf.make_linear_features(taxi, hour_slopes=True)          # the 387 common columns
OUT = sf.outage_mask(taxi); n = len(taxi); rows = np.arange(n)
scal = ((taxi["hour"] >= "2023-01-01") & (taxi["hour"] < "2023-07-01") & taxi["lag_168"].notna()).to_numpy()

def std(v):                     # standardise on Jan-Jun 2023, missing -> 0 (= training mean), same rule as sf
    mu, sd = np.nanmean(v[scal]), np.nanstd(v[scal]); v = (v - mu) / (sd if sd > 0 else 1); v[np.isnan(v)] = 0; return v

num_extra = {
    "asinh_trend_1h": np.arcsinh(taxi["trend_1_hour"].to_numpy(float)),
    "asinh_trend_2h": np.arcsinh(taxi["trend_2_hour"].to_numpy(float)),
    "asinh_trend_daily": np.arcsinh(taxi["trend_daily"].to_numpy(float)),
    "asinh_trend_weekly": np.arcsinh(taxi["trend_weekly"].to_numpy(float)),
    "log_roll_2": np.log1p(taxi["rolling_mean_2"].to_numpy(float)),
    "log_dropoffs_2h": np.log1p(taxi["dropoffs_recent_2h"].to_numpy(float)),
    "log_nearby_sum": np.log1p(taxi["nearby_demand_sum"].to_numpy(float)),
    "log_avg_dur_2h": np.log(taxi["avg_duration_recent_2h"].to_numpy(float)),
}
GROUP_EXTRA = {"asinh_trend_1h": "trend", "asinh_trend_2h": "trend", "asinh_trend_daily": "trend", "asinh_trend_weekly": "trend",
               "log_roll_2": "redundant history", "log_dropoffs_2h": "redundant history", "log_nearby_sum": "redundant history",
               "log_avg_dur_2h": "redundant history"}
cols, names_extra = [], []
for k, v in num_extra.items():
    cols.append(std(v)); names_extra.append(k)
blocks = [sp.csr_matrix(np.column_stack(cols))]

def onehot(codes, L, prefix, labels):
    keep = codes > 0
    blocks.append(sp.csr_matrix((np.ones(keep.sum()), (rows[keep], codes[keep] - 1)), shape=(n, L - 1)))
    names_extra.extend(f"{prefix}_{labels[k]}" for k in range(1, L))
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
onehot(taxi["month"].to_numpy().astype(int) - 1, 12, "month", MONTHS)
for nm in names_extra[-11:]: GROUP_EXTRA[nm] = "month"
BOROUGHS = ["Bronx", "Brooklyn", "EWR", "Manhattan", "Queens", "Staten Island"]
bcode = taxi["Borough"].map({b: i for i, b in enumerate(BOROUGHS)}).to_numpy().astype(int)
onehot(bcode, 6, "borough", BOROUGHS)
for nm in names_extra[-5:]: GROUP_EXTRA[nm] = "borough"

# slope interactions: the standardised feature x indicator
name_pos = {nm: j for j, nm in enumerate(names0)}
Xnum = X0[:, [name_pos[f] for f in ["prof_dowhour_all", "prof_hour_7d", "log_lag_1", "log_lag_2", "log_lag_24", "log_roll_24"]]].toarray()
tier = taxi["zone_tier"].to_numpy().astype(int)
inter = []
for j, f in enumerate(["prof_dowhour_all", "prof_hour_7d", "log_lag_1", "log_lag_2", "log_lag_24", "log_roll_24"]):
    for lv in (1, 2):
        inter.append(Xnum[:, j] * (tier == lv)); nm = f"{f}_x_tier{lv}"; names_extra.append(nm); GROUP_EXTRA[nm] = "slope x zone tier"
for j, f in [(2, "log_lag_1"), (0, "prof_dowhour_all")]:
    for b in range(1, 6):
        inter.append(Xnum[:, j] * (bcode == b)); nm = f"{f}_x_{BOROUGHS[b]}"; names_extra.append(nm); GROUP_EXTRA[nm] = "slope x borough"
blocks.append(sp.csr_matrix(np.column_stack(inter)))
X = sp.hstack([X0] + blocks, format="csr"); names = np.array(list(names0) + names_extra)
del Xnum, inter, cols
print(f"full candidate design: {X.shape[1]} columns ({len(names0)} common + {len(names_extra)} added), nnz {X.nnz:,}  ({time.time() - t0:.0f}s)")

def group_of(nm):
    if nm in GROUP_EXTRA: return "ADDED: " + GROUP_EXTRA[nm]
    if nm.startswith("LocationID_"): return "zone dummy"
    if nm.startswith("hour_") and "_x_weekend" in nm: return "hour x weekend"
    if nm.startswith("hour_"): return "hour dummy"
    if nm.startswith("dow_"): return "day-of-week dummy"
    if nm.startswith("weather_"): return "weather dummy"
    if "_x_hour" in nm: return "hour-specific slope"
    return "numeric / holiday"
GROUPS = np.array([group_of(nm) for nm in names])
display(pd.Series(GROUPS).value_counts().to_frame("columns"))
""")

md("## 2. Lasso path on standardised columns; CV over α (outage excluded from training, clean scoring)")
code(r"""
ALPHAS = np.logspace(-6, -1, 21)

def scaled_stats(st):
    sd = np.sqrt(np.maximum(np.diag(st["Gc"]) / st["n"], 0)); D = np.where(sd > 1e-12, sd, 1.0)
    return dict(Gc=st["Gc"] / np.outer(D, D), Xyc=st["Xyc"] / D, xbar=st["xbar"] / D, ybar=st["ybar"], n=st["n"]), D

def lasso_path_std(st, alphas=ALPHAS):
    st2, D = scaled_stats(st)
    return [(a, b0, c / D, nz) for a, b0, c, nz in sf.fit_lasso_path(st2, alphas)]

rows_cv, nonzero_by_fold, t0 = [], {}, time.time()
for k, (tr, va) in enumerate(sf.cv_masks(taxi), 1):
    tr = tr & ~OUT; vm = va & ~OUT
    Xv, yv = X[vm], y[vm]
    scale = sf.mase_scale(taxi, "2023-01-01", sf.FOLDS[k - 1][1])
    st = sf.gram_stats(X, y, tr)
    for a, b0, c, nz in lasso_path_std(st):
        r = sf.evaluate(yv, sf.predict_linear(Xv, b0, c), scale=scale)
        rows_cv.append({"fold": k, "alpha": a, "n_nonzero": nz, "MAE_clean": r["MAE"], "RMSE_clean": r["RMSE"]})
        nonzero_by_fold[(k, a)] = c != 0
    # reference: the same Lasso on the 387 common columns only (= main notebook, version b)
    for a, b0, c, nz in lasso_path_std(sf.gram_stats(X0, y, tr)):
        r = sf.evaluate(yv, sf.predict_linear(X0[vm], b0, c), scale=scale)
        rows_cv.append({"fold": k, "alpha": a, "n_nonzero": nz, "MAE_clean": r["MAE"], "RMSE_clean": r["RMSE"], "set": "common 387"})
    print(f"fold {k} done [{time.time() - t0:.0f}s]")
cv = pd.DataFrame(rows_cv); cv["set"] = cv["set"].fillna("full candidates")
summ = cv.groupby(["set", "alpha"])[["n_nonzero", "MAE_clean", "RMSE_clean"]].mean().reset_index()
piv = summ.pivot(index="alpha", columns="set", values=["MAE_clean", "n_nonzero"]).sort_index(ascending=False)
print(piv.round(5).to_string())
""")

code(r"""
A_FULL = summ[summ.set == "full candidates"].set_index("alpha").MAE_clean.idxmin()
A_COMMON = summ[summ.set == "common 387"].set_index("alpha").MAE_clean.idxmin()
best = summ.loc[summ.groupby("set").MAE_clean.idxmin()].set_index("set")
display(best.round(5))
d = (cv[(cv.set == "full candidates") & (cv.alpha == A_FULL)].set_index("fold").MAE_clean
     - cv[(cv.set == "common 387") & (cv.alpha == A_COMMON)].set_index("fold").MAE_clean)
print("per-fold CV MAE difference (full − common):", d.round(5).to_dict(), " mean", round(d.mean(), 5))

fig, ax = plt.subplots(figsize=(8, 4))
for s_, g in summ.groupby("set"):
    ax.semilogx(g.alpha, g.MAE_clean, marker="o", ms=3, label=s_)
ax.set(xlabel="α", ylabel="clean CV MAE", title="Lasso: full candidate set vs common features"); ax.grid(alpha=.3); ax.legend()
plt.tight_layout(); plt.savefig(OUT_DIR + "cv_full_vs_common.png", dpi=130); plt.show()
""")

md(r"""
## 3. What does the Lasso keep from the dropped groups?

**Selection stability**: for each column, the share of the 5 folds in which it is non-zero at the chosen α. A feature
that the Lasso keeps in every fold is a robust choice. A feature kept in only some folds is fragile.
""")
code(r"""
stab = np.mean([nonzero_by_fold[(k, A_FULL)] for k in range(1, 6)], axis=0)
grp = (pd.DataFrame({"group": GROUPS, "kept_share": stab, "kept_all_folds": stab == 1})
       .groupby("group").agg(columns=("kept_share", "size"), mean_share_kept=("kept_share", "mean"),
                             kept_in_all_5_folds=("kept_all_folds", "sum")))
display(grp.sort_index().round(2))
added = pd.DataFrame({"feature": names, "group": GROUPS, "share of folds non-zero": stab})
added = added[added.group.str.startswith("ADDED")].sort_values(["group", "feature"])
display(added.round(2).reset_index(drop=True))
""")

md("## 4. Path on all of 2023 (outage excluded): order of entry and coefficients of the added features")
code(r"""
tr_full, te = sf.final_test_masks(taxi); tr_full &= ~OUT
st_full = sf.gram_stats(X, y, tr_full)
path = lasso_path_std(st_full)
first = np.full(len(names), np.nan)
for a, _, c, _ in path:
    newly = (c != 0) & np.isnan(first); first[newly] = a
c_sel = next(c for a, _, c, _ in path if a == A_FULL)
entry = pd.DataFrame({"feature": names, "group": GROUPS, "enters_at_alpha": first, "coef_at_chosen_alpha": c_sel})
entry = entry.sort_values("enters_at_alpha", ascending=False, na_position="last").reset_index(drop=True)
entry["rank"] = np.arange(1, len(entry) + 1)
print("first 30 features to enter:"); display(entry.head(30).round(4))
print("added candidate features: rank of entry and coefficient at the chosen alpha"); display(entry[entry.group.str.startswith("ADDED")].round(4))
""")

md(r"""
## 5. 2024 test (reported once): full-candidate Lasso vs the common-feature Lasso and LR v6

The month dummies deserve a separate check. In 2024 every month *was* seen in the 2023 training data. So the month
effect that CV cannot measure becomes active on the test year.
""")
code(r"""
scale23 = sf.mase_scale(taxi, "2023-01-01", "2024-01-01")
yte = y[te]
a_, b0, c, nz = next(t for t in path if t[0] == A_FULL)
p_full = sf.predict_linear(X[te], b0, c)
a2, b02, c2, nz2 = next(t for t in lasso_path_std(sf.gram_stats(X0, y, tr_full)) if t[0] == A_COMMON)
p_common = sf.predict_linear(X0[te], b02, c2)
# variant: full candidates but month removed (month is the group whose effect CV cannot test)
keep = ~pd.Series(GROUPS).eq("ADDED: month").to_numpy()
Xk = X[:, np.flatnonzero(keep)]
a3, b03, c3, nz3 = next(t for t in lasso_path_std(sf.gram_stats(Xk, y, tr_full)) if t[0] == A_FULL)
p_nomonth = sf.predict_linear(Xk[te], b03, c3)
b0o, co = sf.fit_ols(X0, y, tr_full); p_ols = sf.predict_linear(X0[te], b0o, co)
res = {}
for nm, p, k_ in [("LR v6 (OLS, common 387)", p_ols, 387), (f"Lasso common 387 (α={A_COMMON:.0e})", p_common, nz2),
                  (f"Lasso full candidates (α={A_FULL:.0e})", p_full, nz), ("Lasso full candidates, month removed", p_nomonth, nz3)]:
    res[nm] = {**sf.evaluate(yte, p, scale=scale23), "bias": float((p - yte).mean()), "n_nonzero": k_}
test_tab = pd.DataFrame(res).T; display(test_tab.round(4))
""")

code(r"""
cv.to_csv(OUT_DIR + "cv_full_vs_common.csv", index=False); best.to_csv(OUT_DIR + "cv_best_alpha.csv")
grp.to_csv(OUT_DIR + "selection_stability_by_group.csv"); added.to_csv(OUT_DIR + "added_features_stability.csv", index=False)
entry.to_csv(OUT_DIR + "entry_order_full_candidates.csv", index=False); test_tab.to_csv(OUT_DIR + "test_2024_full_vs_common.csv")
json.dump({"alpha_full": A_FULL, "alpha_common": A_COMMON, "n_columns_full": int(X.shape[1])}, open(OUT_DIR + "selection.json", "w"), indent=2)
print(sorted(os.listdir(OUT_DIR)))
""")

md(r"""
## 6. Findings

1. **Giving the Lasso every candidate makes the forecasts worse, not better.** The full candidate set has 433 columns.
   Its best clean CV MAE is **0.2061** (α ≈ 5.6e-4, 246 non-zero coefficients). The common 387 columns reach **0.2030**.
   The full set is worse in **all 5 folds** (by +0.0006 to +0.0059 per fold). On the 2024 test it is also worse:
   0.2513 versus 0.2489 for the common-feature Lasso and 0.2502 for LR v6.
2. **The Lasso keeps many of the excluded candidates:**
   * all four **trend** features, in every fold;
   * most of the **slope × zone-tier** interactions;
   * a few **month** dummies (Mar, May, Jul);
   * `borough_Brooklyn` and `borough_Staten Island`;
   * `log_nearby_sum` and `log_avg_dur_2h`.

   These are kept because they improve the *in-sample* penalised fit. The Lasso picks features by how well they fit the
   training data. CV only tunes one global α, so it cannot drop a single feature that fits the training months but does
   not carry over to a new month. Month and trend, and the two slope groups, had already been judged on
   out-of-sample CV by Member 2. Borough and the near-duplicates were excluded by design and are tested out of sample
   for the first time here. Adding them back does not help either.
3. **Month is not the main culprit.** Removing the month dummies from the full set changes the 2024 MAE only from 0.2513
   to 0.2515. The damage comes mostly from trend and from the extra slope interactions, the groups that fit the training
   period best.
4. **Redundant columns.** `log_roll_2` is the average of lag_1 and lag_2. It is the very first feature to enter, then
   drops back to 0 once `log_lag_1` and `log_lag_2` are in. This is textbook Lasso behaviour with correlated features:
   the choice among near-duplicates is arbitrary and unstable, so the Lasso is a poor tool for deciding *which* of two
   correlated features matters.
5. **What the full-set Lasso agrees on.** The core is the same in both runs: the three profiles, lag_1, lag_24, the
   24-hour rolling mean, nearby demand and recent drop-offs enter first. The extra features only enter after them.

**Conclusion for the report.** The Lasso confirms the *core* of the common feature set. It does **not** confirm that
adding back month, trend, borough or the extra interactions helps: they lower the out-of-sample accuracy (CV and test).
So the common 387 features remain the better choice for every model. The Lasso
is useful for **ranking** features, not as an automatic selector for prediction here.
""")

nb = nbf.v4.new_notebook(); nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, "Member3_Lasso_FeatureSelection.ipynb"); print("written", len(cells), "cells")
