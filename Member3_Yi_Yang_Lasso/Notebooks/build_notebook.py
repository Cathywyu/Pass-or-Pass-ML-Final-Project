"""Builds Member3_Lasso.ipynb (run: python build_notebook.py; then execute the notebook)."""
import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# Member 3 — Lasso regression for next-hour taxi demand

**Author:** Yi Yang (UNI: yy3768)

**Target:** `log_pickups = log(1 + pickups)` per zone and hour. **Features:** the team's common linear design
`sf.make_linear_features(taxi, hour_slopes=True)`: the same 387 columns as the final linear regression (LR v6). The Lasso
is compared with LR v6 on exactly the same rows. (The historical-mean baseline is Member 1's deliverable; the report quotes
her official numbers, so it is not recomputed here.)

**Evaluation conventions (team rules, `shared_features.py`):**
* 5 expanding folds: train Jan–Jun 2023 → validate Jul, …, train Jan–Oct → validate Nov. Final test: train 2023, test 2024.
* The Sept 2023 yellow-data outage (2023-09-21 13:00 to 09-24 23:00, `sf.outage_mask`) is excluded from training.
  **Main CV number = clean CV** (outage hours not scored either). CV with the outage hours scored is reported alongside.
* MAE / RMSE / MASE on the log scale; the MASE denominator is `sf.mase_scale` over all rows of the training period.
* α is chosen on CV only. 2024 is used once, for reporting.

**Solver.** sklearn's `Lasso` does not converge in reasonable time on 2 M rows. `sf.fit_lasso_path` solves the same
objective, $\frac{1}{2n}\lVert y-b_0-Xb\rVert^2+\alpha\lVert b\rVert_1$, exactly by coordinate descent on the 387×387 Gram matrix.
Convergence is checked below with the KKT conditions.

**Two versions of the penalty.**
* **(a) "sklearn-style"**: the L1 penalty acts on the columns as built: numeric features standardised, 0/1 dummies not.
* **(b) "glmnet-style"**: every column, dummies included, is scaled to unit variance before the penalty, then the
  coefficients are scaled back. A rare zone dummy has a small SD, so under (a) it is penalised much harder than a
  numeric feature. (b) puts all columns on an equal footing.
""")

code(r"""
import os, sys, time, json, tracemalloc, warnings
import numpy as np, pandas as pd, matplotlib.pyplot as plt

IN_COLAB = os.path.isdir("/content")
if IN_COLAB:
    from google.colab import drive; drive.mount("/content/drive")
    PROJECT = "/content/drive/MyDrive/Pass or Pass NYC Taxi Project/"
    CODE_DIR, DATA_DIR = PROJECT + "Code/", PROJECT + "Data/Cleaned/"
    OUT_DIR, PRED_DIR = PROJECT + "Results/Member3/", PROJECT + "Data/Cleaned/"
else:   # local copy: project/Member3_Lasso/Notebooks -> project/
    ROOT = os.path.abspath(os.path.join(os.getcwd(), "..", ".."))
    CODE_DIR = os.path.join(ROOT, "Member2_Riley_Linear_Regression", "Code") + "/"
    DATA_DIR = os.path.join(ROOT, "Member2_Riley_Linear_Regression", "Data", "Cleaned") + "/"
    OUT_DIR = os.path.join(ROOT, "Member3_Lasso", "Results", "Member3") + "/"
    PRED_DIR = os.path.join(ROOT, "Member3_Lasso", "Data", "Predictions") + "/"
os.makedirs(OUT_DIR, exist_ok=True); os.makedirs(PRED_DIR, exist_ok=True)
sys.path.insert(0, CODE_DIR)
import shared_features as sf
pd.set_option("display.width", 200); pd.set_option("display.max_columns", 30)
print("shared_features from", sf.__file__)
""")

md("## 1. Data and design matrix")
code(r"""
t0 = time.time()
taxi = pd.read_parquet(DATA_DIR + "yellow_final_2023_2024_v2.parquet")
taxi = sf.add_profile_features(taxi)                       # no-op for v2 (profile columns already there)
y = taxi["log_pickups"].to_numpy()
X, names = sf.make_linear_features(taxi, hour_slopes=True)  # = LR v6 design
names = np.array(names)
OUT = sf.outage_mask(taxi)
print(f"panel {taxi.shape}, X {X.shape}, nnz {X.nnz:,}, outage rows {OUT.sum():,}  ({time.time() - t0:.0f}s)")
""")

md(r"""
## 2. Helpers: standardised (glmnet-style) Gram statistics, KKT check, metrics

For version (b) we rescale the Gram statistics instead of X. With $D=\mathrm{diag}(\text{sd}_j)$, Lasso on $XD^{-1}$
gives $\tilde b$ and the coefficient on the original columns is $b=D^{-1}\tilde b$. This is exact, and it costs nothing extra.
""")
code(r"""
ALPHAS = np.logspace(-8, -1, 29)            # 4 per decade, large -> small with warm starts
VARIANTS = {"a_sklearn": "Lasso (a): dummies unscaled", "b_glmnet": "Lasso (b): all columns standardised"}

def scaled_stats(st):
    sd = np.sqrt(np.maximum(np.diag(st["Gc"]) / st["n"], 0)); D = np.where(sd > 1e-12, sd, 1.0)
    return dict(Gc=st["Gc"] / np.outer(D, D), Xyc=st["Xyc"] / D, xbar=st["xbar"] / D, ybar=st["ybar"], n=st["n"]), D

def lasso_path(st, variant, alphas=ALPHAS, **kw):
    # returns list of (alpha, intercept, coef on the ORIGINAL columns, n_nonzero)
    if variant == "a_sklearn":
        return sf.fit_lasso_path(st, alphas, **kw)
    st2, D = scaled_stats(st)
    return [(a, b0, c / D, nz) for a, b0, c, nz in sf.fit_lasso_path(st2, alphas, **kw)]

def kkt_violation(st, alpha, coef, variant):
    # max violation of the Lasso optimality conditions (0 = exact optimum)
    s, D = (st, np.ones(len(coef))) if variant == "a_sklearn" else scaled_stats(st)
    c = coef * D; g = (s["Xyc"] - s["Gc"] @ c) / s["n"]; live = np.diag(s["Gc"]) > 1e-12
    nz, z = (c != 0) & live, (c == 0) & live
    v1 = np.abs(g[nz] - alpha * np.sign(c[nz])).max() if nz.any() else 0.0
    v2 = max(0.0, (np.abs(g[z]) - alpha).max()) if z.any() else 0.0
    return max(v1, v2)

def mae(p, t): return float(np.abs(p - t).mean())
""")

md(r"""
## 3. Cross-validation over α (5 expanding folds, outage excluded from training)

For each fold and each version we compute the Gram matrix once, then run the whole α path with warm starts. OLS (α = 0,
`sf.fit_ols`) is included as the reference point. It is LR v6, and its clean CV MAE should reproduce Member 2's 0.2030.
""")
code(r"""
cv_rows, cv_pred, cv_y, kkt_log = [], {}, {}, []
t_cv = time.time()
for k, (tr, va) in enumerate(sf.cv_masks(taxi), 1):
    tr = tr & ~OUT
    va_clean, va_out = va & ~OUT, va & OUT
    Xv, yv = X[va], y[va]; clean_in_va = ~OUT[va]
    scale = sf.mase_scale(taxi, "2023-01-01", sf.FOLDS[k - 1][1])
    cv_y[k] = yv[clean_in_va]
    st = sf.gram_stats(X, y, tr)
    fits = {("OLS", 0.0): sf.fit_ols(X, y, tr) + (int(len(names)),)}
    for v in VARIANTS:
        t1 = time.time(); path = lasso_path(st, v)
        for a, b0, c, nz in path:
            fits[(v, a)] = (b0, c, nz)
        kkt_log.append({"fold": k, "variant": v, "max KKT violation over path": max(kkt_violation(st, a, c, v) for a, _, c, _ in path),
                        "path seconds": time.time() - t1})
    for (v, a), (b0, c, nz) in fits.items():
        p = sf.predict_linear(Xv, b0, c)
        pc = p[clean_in_va]; cv_pred[(v, a, k)] = pc.astype("float32")
        m_all = sf.evaluate(yv, p, scale=scale); m_cl = sf.evaluate(yv[clean_in_va], pc, scale=scale)
        cv_rows.append({"fold": k, "variant": v, "alpha": a, "n_nonzero": nz,
                        "MAE_clean": m_cl["MAE"], "RMSE_clean": m_cl["RMSE"], "MASE_clean": m_cl["MASE"],
                        "MAE_with_outage": m_all["MAE"], "RMSE_with_outage": m_all["RMSE"]})
    print(f"fold {k}: train {tr.sum():,} rows, valid {va_clean.sum():,} clean (+{va_out.sum()} outage)  [{time.time() - t_cv:.0f}s]")
cv = pd.DataFrame(cv_rows)
kkt_tab = pd.DataFrame(kkt_log)
display(kkt_tab.round(10))
""")

md(r"""
The KKT violations are about 1e-7 or smaller, so every point of every path is the exact Lasso solution, not an
early-stopped approximation.
""")

code(r"""
summ = (cv.groupby(["variant", "alpha"])
          .agg(n_nonzero=("n_nonzero", "mean"), MAE_clean=("MAE_clean", "mean"), RMSE_clean=("RMSE_clean", "mean"),
               MASE_clean=("MASE_clean", "mean"), MAE_with_outage=("MAE_with_outage", "mean"),
               RMSE_with_outage=("RMSE_with_outage", "mean"))
          .reset_index())
ols_cv = summ[summ.variant == "OLS"].iloc[0]
print(f"OLS (= LR v6) clean CV MAE {ols_cv.MAE_clean:.4f} (Member 2: 0.2030), with outage scored {ols_cv.MAE_with_outage:.4f} (Member 2: 0.2079)")
print(summ[summ.variant != "OLS"].sort_values(["variant", "alpha"], ascending=[True, False]).round(4).to_string(index=False))
""")

md(r"""
### 3.1 Choosing α

* **α_min**: the α with the smallest mean clean-CV MAE.
* **α_1SE (sparse model)**: the largest α whose CV MAE is within one standard error of α_min. The SE is computed on the
  **paired per-fold differences** to α_min. The SE of the fold MAEs themselves would be dominated by month-to-month
  differences, which have nothing to do with α. The 1-SE rule is the usual way to pick a sparser model that is
  statistically as good.
""")
code(r"""
def choose_alpha(v):
    s = summ[summ.variant == v].set_index("alpha")
    a_min = s.MAE_clean.idxmin()
    piv = cv[cv.variant == v].pivot(index="fold", columns="alpha", values="MAE_clean")
    diff = piv.sub(piv[a_min], axis=0)
    se = diff.std(ddof=1) / np.sqrt(len(diff))
    ok = (diff.mean() <= se) | (diff.columns == a_min)
    a_1se = max(a for a in ok.index[ok.values])
    return a_min, a_1se

CHOICE = {v: choose_alpha(v) for v in VARIANTS}
sel_rows = []
for v, (a_min, a_1se) in CHOICE.items():
    for tag, a in [("alpha_min", a_min), ("alpha_1SE", a_1se)]:
        r = summ[(summ.variant == v) & (summ.alpha == a)].iloc[0]
        sel_rows.append({"variant": VARIANTS[v], "rule": tag, "alpha": a, "mean n_nonzero": r.n_nonzero,
                         "CV MAE clean": r.MAE_clean, "CV RMSE clean": r.RMSE_clean, "CV MASE clean": r.MASE_clean,
                         "CV MAE with outage": r.MAE_with_outage})
sel_rows.append({"variant": "OLS (= LR v6)", "rule": "-", "alpha": 0.0, "mean n_nonzero": ols_cv.n_nonzero,
                 "CV MAE clean": ols_cv.MAE_clean, "CV RMSE clean": ols_cv.RMSE_clean, "CV MASE clean": ols_cv.MASE_clean,
                 "CV MAE with outage": ols_cv.MAE_with_outage})
selection = pd.DataFrame(sel_rows)
display(selection.round(5))
BEST_V = min(VARIANTS, key=lambda v: summ[(summ.variant == v) & (summ.alpha == CHOICE[v][0])].MAE_clean.iloc[0])
print("best version on CV:", BEST_V, "alpha_min =", CHOICE[BEST_V][0], " alpha_1SE =", CHOICE[BEST_V][1])
""")

code(r"""
fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
for v, lab in VARIANTS.items():
    s = summ[summ.variant == v]
    axes[0].semilogx(s.alpha, s.MAE_clean, marker="o", ms=3, label=lab)
    axes[1].semilogx(s.alpha, s.n_nonzero, marker="o", ms=3, label=lab)
    for a in CHOICE[v]:
        axes[0].axvline(a, ls=":", c="grey", lw=.8)
axes[0].axhline(ols_cv.MAE_clean, c="k", ls="--", lw=1, label="OLS / LR v6 (α = 0)")
axes[0].set(xlabel="α", ylabel="clean CV MAE (mean of 5 folds)", title="CV error along the Lasso path")
axes[1].set(xlabel="α", ylabel="non-zero coefficients (of 387)", title="Sparsity along the path", yscale="log")
for ax in axes: ax.grid(alpha=.3); ax.legend(fontsize=8)
plt.tight_layout(); plt.savefig(OUT_DIR + "cv_path.png", dpi=130); plt.show()
""")

md(r"""
### 3.2 Accuracy versus sparsity

How much accuracy do we give up for a much smaller model? For each budget of non-zero coefficients, we take the
best α on the path of the better version.
""")
code(r"""
s = summ[summ.variant == BEST_V].sort_values("alpha", ascending=False)
budget_rows = []
for B in [5, 10, 20, 30, 50, 100, 200, 300, 387]:
    sub = s[s.n_nonzero <= B]
    if len(sub):
        r = sub.loc[sub.MAE_clean.idxmin()]
        budget_rows.append({"max non-zero": B, "alpha": r.alpha, "mean non-zero": r.n_nonzero, "CV MAE clean": r.MAE_clean,
                            "vs OLS (%)": 100 * (r.MAE_clean / ols_cv.MAE_clean - 1)})
budget = pd.DataFrame(budget_rows); display(budget.round(4))
""")

md(r"""
## 4. Which features does the Lasso keep? (path fitted on all of 2023)

We fit the path on the final training set (2023, outage excluded) and record **the largest α at which each feature
first becomes non-zero**. Features that enter early carry the most signal per unit of L1 budget.
""")
code(r"""
tr_full, te = sf.final_test_masks(taxi); tr_full = tr_full & ~OUT
t1 = time.time(); st_full = sf.gram_stats(X, y, tr_full); t_gram_full = time.time() - t1
full_paths, t_path_full = {}, {}
for v in VARIANTS:
    t1 = time.time(); full_paths[v] = lasso_path(st_full, v); t_path_full[v] = time.time() - t1
    print(v, f"path {t_path_full[v]:.0f}s, max KKT {max(kkt_violation(st_full, a, c, v) for a, _, c, _ in full_paths[v]):.1e}")

def group_of(n):
    if n.startswith("LocationID_"): return "zone dummy"
    if n.startswith("hour_") and "_x_weekend" in n: return "hour x weekend"
    if n.startswith("hour_"): return "hour dummy"
    if n.startswith("dow_"): return "day-of-week dummy"
    if n.startswith("weather_"): return "weather dummy"
    if "_x_hour" in n: return "hour-specific slope"
    return "numeric / holiday"

path = full_paths[BEST_V]
coefs = np.array([c for _, _, c, _ in path])                 # (n_alpha, p), alphas descending
first = np.full(len(names), np.nan)
for i, (a, _, c, _) in enumerate(path):
    newly = (c != 0) & np.isnan(first); first[newly] = a
entry = pd.DataFrame({"feature": names, "group": [group_of(n) for n in names], "enters_at_alpha": first,
                      "coef_at_alpha_min": coefs[list(ALPHAS[::-1]).index(CHOICE[BEST_V][0])]})
entry = entry.sort_values("enters_at_alpha", ascending=False, na_position="last").reset_index(drop=True)
print("First 25 features to enter the model:")
display(entry.head(25).round(5))
""")

code(r"""
# non-zero coefficients by feature group at a few α values
grp_rows = []
seen = set()
for a in [1e-2, 10 ** -2.5, 1e-3, 10 ** -3.5, CHOICE[BEST_V][0]]:
    i = int(np.argmin(np.abs(np.log(ALPHAS[::-1]) - np.log(a))))
    if i in seen: continue
    seen.add(i)
    c = coefs[i]; a_ = path[i][0]
    g = pd.Series(c != 0).groupby([group_of(n) for n in names]).sum()
    g["alpha"] = a_; grp_rows.append(g)
group_tab = pd.DataFrame(grp_rows).set_index("alpha").fillna(0).astype(int)
group_tab["total"] = group_tab.sum(1)
total_by_group = pd.Series([group_of(n) for n in names]).value_counts()
group_tab.loc["(columns in design)"] = total_by_group.reindex(group_tab.columns[:-1]).tolist() + [len(names)]
display(group_tab)
""")

code(r"""
# coefficient paths of the numeric features (standardised scale), the interpretable part of the model
num = [n for n, _, _ in sf.LINEAR_NUMERIC] + ["is_holiday"]
idx = [list(names).index(n) for n in num]
a_desc = np.array([a for a, *_ in path])
fig, ax = plt.subplots(figsize=(11, 5))
order = np.argsort(-np.abs(coefs[-1, idx]))
for j in order[:10]:
    ax.semilogx(a_desc, coefs[:, idx[j]], label=num[j])
for j in order[10:]:
    ax.semilogx(a_desc, coefs[:, idx[j]], c="lightgrey", lw=.8)
for a in CHOICE[BEST_V]: ax.axvline(a, ls=":", c="grey")
ax.invert_xaxis(); ax.grid(alpha=.3); ax.legend(fontsize=8, ncol=2)
ax.set(xlabel="α (decreasing →)", ylabel="coefficient (per SD of the feature)",
       title=f"Lasso coefficient paths, numeric features ({VARIANTS[BEST_V]}, trained on 2023)")
plt.tight_layout(); plt.savefig(OUT_DIR + "coef_paths_numeric.png", dpi=130); plt.show()
""")

md("## 5. Final test: train on 2023, test on 2024 (reported once)")
code(r"""
scale23 = sf.mase_scale(taxi, "2023-01-01", "2024-01-01")
Xte, yte = X[te], y[te]
FINAL = {}                                                # name -> (intercept, coef, nnz, alpha, variant)
for v in VARIANTS:
    for tag, a in zip(["min", "1se"], CHOICE[v]):
        a_, b0, c, nz = next(t for t in full_paths[v] if t[0] == a)
        FINAL[f"lasso_{v[0]}_{tag}"] = (b0, c, nz, a, v)
b0_ols, c_ols = sf.fit_ols(X, y, tr_full)
FINAL["ols_v6"] = (b0_ols, c_ols, len(names), 0.0, "OLS")

test_rows, test_pred = [], {}
for nm, (b0, c, nz, a, v) in FINAL.items():
    t1 = time.time(); p = sf.predict_linear(Xte, b0, c); tp = time.time() - t1
    test_pred[nm] = p
    test_rows.append({"model": nm, "variant": v, "alpha": a, "n_nonzero": nz, **sf.evaluate(yte, p, scale=scale23),
                      "bias": float((p - yte).mean()), "predict seconds (2024)": tp})
test_tab = pd.DataFrame(test_rows).set_index("model")
ref = pd.read_parquet(DATA_DIR + "predictions_2024_all_models.parquet")
key = taxi.loc[te, ["hour", "LocationID"]].reset_index(drop=True)
chk = key.merge(ref[["hour", "LocationID", "pred_lr_v6"]], on=["hour", "LocationID"], how="left")
print("max |our OLS - Member 2's pred_lr_v6| =", float(np.abs(chk.pred_lr_v6.to_numpy() - test_pred["ols_v6"]).max()))
display(test_tab.round(4))
""")

md(r"""
## 6. MAE calibration (same procedure as Member 2, Section 16.1)

A squared-error fit predicts a conditional *mean*. The MAE-optimal forecast is the conditional *median*, which is 0 for
the many zone-hours that are usually empty. Rule: forecasts below a threshold c become 0. c is chosen on the **clean CV
predictions** of the chosen Lasso (grid 0–1, step 0.05, mean of the 5 fold MAEs). It is never chosen on 2024.
""")
code(r"""
GRID_C = np.round(np.arange(0, 1.01, 0.05), 2)
def cv_mae_cal(v, a, c):
    return float(np.mean([mae(np.where(cv_pred[(v, a, k)] < c, 0, cv_pred[(v, a, k)]), cv_y[k]) for k in range(1, 6)]))
cal_rows, CAL_C = [], {}
for nm, (b0, cf, nz, a, v) in FINAL.items():
    curve = [cv_mae_cal(v, a, c) for c in GRID_C]
    c_best = float(GRID_C[int(np.argmin(curve))]); CAL_C[nm] = c_best
    p = test_pred[nm]; pc = np.where(p < c_best, 0, p)
    cal_rows.append({"model": nm, "c (chosen on CV)": c_best, "CV MAE raw": curve[0], "CV MAE calibrated": min(curve),
                     "test MAE raw": mae(p, yte), "test MAE calibrated": mae(pc, yte),
                     "test RMSE calibrated": float(np.sqrt(((pc - yte) ** 2).mean()))})
    if nm == f"lasso_{BEST_V[0]}_min": best_curve = curve
cal_tab = pd.DataFrame(cal_rows).set_index("model"); display(cal_tab.round(4))
fig, ax = plt.subplots(figsize=(7, 3.4)); ax.plot(GRID_C, best_curve, marker="o")
ax.set(xlabel="threshold c", ylabel="clean CV MAE", title="MAE calibration of the chosen Lasso"); ax.grid(alpha=.3)
plt.tight_layout(); plt.savefig(OUT_DIR + "mae_calibration.png", dpi=130); plt.show()
""")

md(r"""
## 7. Cost: time, memory, data size

**Cost of one fit.** The cost is the Gram matrix, one pass over the training rows that is O(n·nnz per row), plus coordinate
descent on a p×p matrix, which does not depend on n. We measure peak memory with `tracemalloc`.

**Learning curve.** We train on the last k months of 2023 (k = 1, 2, 3, 6, 9, 12; outage excluded) and test on 2024, at
the chosen α_min. This is the same design as Member 2.
""")
code(r"""
NM = f"lasso_{BEST_V[0]}_min"; A_BEST = CHOICE[BEST_V][0]
alphas_to_best = ALPHAS[ALPHAS >= A_BEST]                 # warm-start path down to the chosen alpha
cost_rows, lc_rows = [], []
for k_months in [1, 2, 3, 6, 9, 12]:
    start = pd.Timestamp("2024-01-01") - pd.DateOffset(months=k_months)
    trk = tr_full & (taxi["hour"] >= start).to_numpy()
    tracemalloc.start(); t1 = time.time()
    stk = sf.gram_stats(X, y, trk); t_g = time.time() - t1
    t2 = time.time(); a_, b0, c, nz = lasso_path(stk, BEST_V, alphas_to_best)[-1]; t_p = time.time() - t2
    peak = tracemalloc.get_traced_memory()[1] / 2**20; tracemalloc.stop()
    p = sf.predict_linear(Xte, b0, c)
    b0o, co = sf.fit_ols(X, y, trk); po = sf.predict_linear(Xte, b0o, co)
    lc_rows.append({"train months": k_months, "train rows": int(trk.sum()), "Lasso test MAE": mae(p, yte),
                    "Lasso test RMSE": float(np.sqrt(((p - yte) ** 2).mean())), "n_nonzero": nz, "OLS test MAE": mae(po, yte)})
    cost_rows.append({"train months": k_months, "train rows": int(trk.sum()), "Gram seconds": t_g,
                      f"path seconds ({len(alphas_to_best)} alphas)": t_p, "peak memory MB (fit)": peak})
learning = pd.DataFrame(lc_rows); cost = pd.DataFrame(cost_rows)
cost["predict seconds (2024, 2.31 M rows)"] = test_tab.loc[NM, "predict seconds (2024)"]
display(learning.round(4)); display(cost.round(2))
fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
ax[0].plot(learning["train rows"] / 1e6, learning["Lasso test MAE"], marker="o", label="Lasso α_min")
ax[0].plot(learning["train rows"] / 1e6, learning["OLS test MAE"], marker="s", label="OLS (LR v6)")
ax[0].set(xlabel="training rows (millions)", ylabel="2024 MAE", title="Learning curve (last k months of 2023)"); ax[0].legend()
ax[1].plot(cost["train rows"] / 1e6, cost["Gram seconds"] + cost.iloc[:, 3], marker="o")
ax[1].set(xlabel="training rows (millions)", ylabel="seconds", title="Fit time vs data size")
for a in ax: a.grid(alpha=.3)
plt.tight_layout(); plt.savefig(OUT_DIR + "learning_curve_cost.png", dpi=130); plt.show()
""")

md("## 8. Save predictions and run the team's shared Q4 evaluation (`evaluate_all_models.py`)")
code(r"""
out_pred = key.copy()
out_pred["pred_lasso"] = test_pred[NM]
out_pred["pred_lasso_mae"] = np.where(test_pred[NM] < CAL_C[NM], 0, test_pred[NM])
NM_SP = "lasso_a_1se"   # sparse model: 1-SE rule of version (a) (for version (b) the 1-SE rule returns alpha_min itself)
out_pred["pred_lasso_sparse"] = test_pred[NM_SP]
out_pred.to_parquet(PRED_DIR + "predictions_2024_lasso.parquet", index=False)

import evaluate_all_models as ev
ev.PRETTY.update({"pred_lasso": "Lasso (α_min)", "pred_lasso_mae": "Lasso + MAE cal.", "pred_lasso_sparse": "Lasso sparse (1-SE)"})
# LR v6 = our own OLS fit (identical to Member 2's, checked in Section 5) with the same CV-chosen MAE calibration
pred_all = out_pred.copy()
pred_all["pred_lr_v6"] = test_pred["ols_v6"]
pred_all["pred_lr_v6_mae"] = np.where(test_pred["ols_v6"] < CAL_C["ols_v6"], 0, test_pred["ols_v6"])
panel = taxi[["hour", "LocationID", "Borough", "pickups", "log_pickups", "lag_168", "prof_dowhour_all", "zone_tier"]]
keep = ["hour", "LocationID", "pred_lr_v6", "pred_lr_v6_mae", "pred_lasso", "pred_lasso_mae", "pred_lasso_sparse"]
q4 = ev.run(pred_all[keep], panel, out_dir=OUT_DIR + "q4_evaluation", ref="pred_lr_v6")
display(q4["overall"].round(4)); display(q4["significance"].round(4))
""")
code(r"""
display(q4["by_borough"].round(4)); display(q4["by_demand_level"].round(4)); display(q4["busy_mae"].round(4))
""")

code(r"""
# save all tables
tables = {"cv_by_fold_alpha.csv": cv, "cv_summary.csv": summ, "kkt_check.csv": kkt_tab, "alpha_selection.csv": selection,
          "accuracy_vs_sparsity.csv": budget, "feature_entry_order.csv": entry, "nonzero_by_group.csv": group_tab,
          "test_2024.csv": test_tab, "mae_calibration.csv": cal_tab, "learning_curve.csv": learning, "cost_time_memory.csv": cost}
for f, t in tables.items():
    t.to_csv(OUT_DIR + f)
json.dump({"features": "sf.make_linear_features(taxi, hour_slopes=True)  (387 columns = LR v6 design)",
           "best_variant": BEST_V, "alpha_min": CHOICE[BEST_V][0], "alpha_1se": CHOICE[BEST_V][1],
           "choices_all_variants": {v: list(c) for v, c in CHOICE.items()}, "mae_threshold_c": CAL_C[NM],
           "alpha_grid": ALPHAS.tolist(), "objective": "(1/2n)||y-b0-Xb||^2 + alpha*||b||_1 (sklearn Lasso scale)"},
          open(OUT_DIR + "lasso_selection.json", "w"), indent=2)
print("saved to", OUT_DIR); print(sorted(os.listdir(OUT_DIR)))
""")

md(r"""
## 9. Findings

1. **Reproduction check.** At α = 0 the solver gives OLS on the same design. That is exactly LR v6: clean CV MAE 0.2030, and
   0.2079 with the outage hours scored. Its 2024 forecasts match Member 2's `pred_lr_v6` to within 5e-6. So the Lasso is
   compared with LR v6 on identical features, folds and rows.
2. **CV choice of α: the penalty barely matters.** Each fold has 1.1–1.9 M training rows and only 387 columns. Version (a)
   chooses α → 0 (= OLS). Version (b), where all columns are standardised, chooses **α = 1e-4**. It keeps 357 of 387
   coefficients and has clean CV MAE **0.20299**, versus 0.20304 for OLS (−0.03 %), which is a tie. The result is the same
   as for Ridge in Member 2's notebook, where the chosen λ was ≈ 0.
3. **Accuracy versus sparsity: this is where the Lasso is useful.** With only **9 features** the CV MAE is +3.0 % above
   OLS. With **30 features** it is +1.3 %, and with about 80 features +0.7 %. Almost all of the predictive information
   is in a handful of history features.
4. **Order in which features enter.** The first to enter are the three seasonal profiles, `log_lag_1` and `log_lag_24`.
   Next come `log_lag_2`, the 24-hour rolling mean, nearby-zone demand and recent drop-offs. After those come early-morning
   effects (hour 5–8 dummies, weekend × hour 5–7, hour-specific slopes on lag_1 and the profile) and the holiday flag.
   **Zone dummies enter last**, because the profiles already carry each zone's level. Weather dummies enter late and only
   a few of them.
5. **2024 test.** The Lasso (b, α = 1e-4) has MAE **0.2489**, versus 0.2502 for LR v6. The difference is −0.5 % and is
   statistically significant: 7-day block bootstrap CI [0.0008, 0.0018]. But its RMSE is worse (0.3703 vs 0.3657) and
   its bias is more negative (−0.031 vs −0.009).
   * The shrinkage pulls forecasts down. That helps on the many empty zone-hours (MAE 0.146 vs 0.163 at 0 pickups). It
     hurts wherever demand is real: the 5–19, 20–99 and 100+ bins, and all three busy-period definitions.
   * **After the same CV-chosen MAE calibration (c = 0.45), OLS is better: 0.2188 vs 0.2227.** So the raw-MAE gain is a
     side effect of the downward bias, not of better information.
6. **Learning curve.** The Lasso gains more over OLS when training data is scarce. Trained on 1 month, its 2024 MAE is
   0.2583 versus 0.2623 for OLS (−1.5 %). Trained on 12 months, the gap is −0.5 %. Regularisation matters when n is small.
7. **Cost.** The Gram matrix grows linearly with n (0.2 s for 0.2 M rows, 3.5 s for 2.2 M rows), and so does peak memory
   (0.13 → 1.5 GB). The coordinate-descent path does not depend on n (about 2 min for 13 α values, O(p²) per sweep).
   Predicting all of 2024 (2.31 M rows) takes 0.05 s.

**Recommendation for the team table.** Report the Lasso (version b, α = 1e-4) raw and with MAE calibration. Its accuracy is
statistically indistinguishable from OLS on CV and slightly worse once both are calibrated. The Lasso's contribution
to the report is the **feature ranking and the accuracy-versus-sparsity curve**, not a lower error.
""")

nb = nbf.v4.new_notebook(); nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, "Member3_Lasso.ipynb")
print("written", len(cells), "cells")
