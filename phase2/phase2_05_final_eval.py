#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
PHASE 2 - STEP 2.5: Final test evaluation + statistics.

Trains each model's BEST configuration on ALL train_cv, evaluates ONCE on the
held-out 13 test patients (2483 windows). Then runs robustness (10 seeds for the
XGBoost models) and pairwise/multi-model statistics.

Models evaluated on test:
  - baselines: naive, slot_naive, ridge, arima  (deterministic; 1 run)
  - xgb_default                                 (1 run, seed=42)
  - bPSO_PSO, bGWO_PSO, Hyb_PSO  (best chrom from 2.4, retrained on full train_cv)
  - Hyb_PSO_cls                  (classification best chrom)
  - prevalence (hypo floor)

Robustness: 10 seeds (42..51) retraining the best XGBoost config -> mean +/- std.
Statistics:
  - Wilcoxon signed-rank: each model vs naive, paired at PATIENT level (13 RMSEs).
  - Friedman + Nemenyi across the regression models (patient-level RMSE ranks).

Outputs:
  results/phase2/final_test_results.csv
  results/phase2/per_patient_results.csv
  results/phase2/robustness_10seed.csv
  results/phase2/statistical_tests.txt
  results/phase2/final_eval_summary.json
"""
import os
import sys
import time
import json

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.metrics import roc_auc_score
from scipy import stats

from phase2_meta_core import (MetaContext, HP_BOUNDS, GROUP_A, GROUP_B, GAP_FEATURES)
from phase2_common import (BASE, OUT, SEED, BANDS,
                           load_windows, build_feature_matrix,
                           make_linear_preproc, get_folds, get_train_test_split,
                           rmse, mae, regression_report, classification_report,
                           write_json)

T0 = time.time()
LINES = []


def log(s=""):
    LINES.append(s)
    print(s, flush=True)


log("PHASE 2 - STEP 2.5: FINAL TEST EVALUATION + STATISTICS")
log("=" * 70)

# --------------------------------------------------------------- load
w = load_windows()
X, feature_names, numeric_features, slot_features, dt_feature = build_feature_matrix(w)
y_reg = w["y_next"].astype(float).values
y_cls = w["y_hypo_next"].astype(int).values
bands = w["band"].values
g_now = w["g_now"].astype(float).values
pid = w["patient_id"].values
slot = w["slot"].astype(str).values
origin_ts = w["origin_ts"].values
train_idx, test_idx = get_train_test_split(w)
folds = get_folds(w)
log(f"train_cv={len(train_idx)} test={len(test_idx)} ({len(set(pid[test_idx]))} test patients)")

X_np = X.values.astype(float)
test_patients = sorted(set(pid[test_idx]))

# --------------------------------------------------------------- helper: build Xsub from cols
ctx_reg = MetaContext(task="reg")
ctx_cls = MetaContext(task="cls")


def xsub_from_cols(cols, ctx):
    numeric_cols = [c for c in cols if isinstance(c, int)]
    extra = [c for c in cols if isinstance(c, str)]
    Xsub = ctx.X_np[:, numeric_cols]
    if extra:
        extras = []
        for e in extra:
            if e == "long_gap_flag":
                extras.append(ctx.long_gap_flag.reshape(-1, 1))
        if extras:
            Xsub = np.hstack([Xsub] + extras)
    return Xsub


def fit_predict_xgb_reg(cols, params, gap_strategy, ctx, seed=SEED):
    Xsub = xsub_from_cols(cols, ctx)
    if gap_strategy == 2:
        sw = ctx.sample_weights_g2
    else:
        sw = None
    model = xgb.XGBRegressor(
        n_estimators=params["n_estimators"], max_depth=params["max_depth"],
        learning_rate=params["learning_rate"], subsample=params["subsample"],
        colsample_bytree=params["colsample_bytree"],
        min_child_weight=params["min_child_weight"],
        reg_lambda=params["reg_lambda"], objective="reg:squarederror",
        tree_method="hist", random_state=seed, n_jobs=2)
    if sw is not None:
        model.fit(Xsub[ctx.train_idx], ctx.y_reg[ctx.train_idx],
                  sample_weight=sw[ctx.train_idx])
    else:
        model.fit(Xsub[ctx.train_idx], ctx.y_reg[ctx.train_idx])
    pred_test = model.predict(Xsub[ctx.test_idx])
    return pred_test


def fit_predict_xgb_cls(cols, params, gap_strategy, ctx, seed=SEED):
    Xsub = xsub_from_cols(cols, ctx)
    if gap_strategy == 2:
        sw = ctx.sample_weights_g2
    else:
        sw = None
    tr = ctx.train_idx
    n_pos = int(ctx.y_cls[tr].sum())
    n_neg = int((ctx.y_cls[tr] == 0).sum())
    spw = n_neg / max(n_pos, 1)
    model = xgb.XGBClassifier(
        n_estimators=params["n_estimators"], max_depth=params["max_depth"],
        learning_rate=params["learning_rate"], subsample=params["subsample"],
        colsample_bytree=params["colsample_bytree"],
        min_child_weight=params["min_child_weight"],
        reg_lambda=params["reg_lambda"], objective="binary:logistic",
        tree_method="hist", random_state=seed, n_jobs=2, scale_pos_weight=spw)
    if sw is not None:
        model.fit(Xsub[tr], ctx.y_cls[tr], sample_weight=sw[tr])
    else:
        model.fit(Xsub[tr], ctx.y_cls[tr])
    score_test = model.predict_proba(Xsub[ctx.test_idx])[:, 1]
    label_test = model.predict(Xsub[ctx.test_idx])
    return score_test, label_test


# --------------------------------------------------------------- load best chromosomes
META_ALGOS = ["bPSO_PSO", "bGWO_PSO", "Hyb_PSO"]
meta_best = {}
for a in META_ALGOS:
    arr = np.load(OUT / f"best_chrom_{a}.npy", allow_pickle=True)
    disc = np.array(arr[0])
    cont = np.array(arr[1])
    cols, gap_strategy, params, ratio = ctx_reg.decode(disc, cont)
    meta_best[a] = {"disc": disc, "cont": cont, "cols": cols,
                    "gap_strategy": gap_strategy, "params": params, "ratio": ratio}
    log(f"loaded {a}: nf={len(cols)} gap=G{gap_strategy} params={params}")

arr_cls = np.load(OUT / "best_chrom_Hyb_PSO_cls.npy", allow_pickle=True)
disc_c = np.array(arr_cls[0]); cont_c = np.array(arr_cls[1])
cols_c, gap_c, params_c, ratio_c = ctx_cls.decode(disc_c, cont_c)
meta_best["Hyb_PSO_cls"] = {"cols": cols_c, "gap_strategy": gap_c,
                            "params": params_c, "ratio": ratio_c}
log(f"loaded Hyb_PSO_cls: nf={len(cols_c)} gap=G{gap_c}")

# --------------------------------------------------------------- baselines on test (deterministic)
log("")
log("--- baselines on test ---")

# naive
naive_pred = g_now[test_idx]
# slot-naive (recompute on test using same logic)
ev = pd.read_csv(BASE / "data" / "processed" / "events_clean.csv")
ev["ts"] = pd.to_datetime(ev["datetime"])
glu = ev[(ev["category"] == "glucose") & ev["value_num"].notna()].copy()
glu["censor"] = glu["censor"].fillna("")
glu = glu[glu["censor"] == ""].copy()
glu["slot_pref"] = glu["code"].map(lambda c: 0 if c in (48, 57) else 1)
glu = (glu.sort_values(["patient_id", "ts", "slot_pref"], kind="mergesort")
       .groupby(["patient_id", "ts"], as_index=False)
       .agg(value_num=("value_num", "mean"), code=("code", "first"))
       .sort_values(["patient_id", "ts"], kind="mergesort").reset_index(drop=True))
SLOT_MAP = {58: "pre_breakfast", 59: "post_breakfast", 60: "pre_lunch",
            61: "post_lunch", 62: "pre_supper", 63: "post_supper",
            64: "pre_snack", 48: "unspecified", 57: "unspecified"}
glu["slot"] = glu["code"].map(SLOT_MAP)
patient_series = {}
for p, gg in glu.groupby("patient_id"):
    patient_series[p] = {"ts": gg["ts"].values, "val": gg["value_num"].values.astype(float),
                         "slot": gg["slot"].values}
SLOT_TAU = 4320.0
slot_pred = np.full(len(w), np.nan)
for i in range(len(w)):
    p = pid[i]
    if p not in patient_series:
        slot_pred[i] = g_now[i]; continue
    s = patient_series[p]; ot = origin_ts[i]
    mask = s["ts"] < ot
    if not mask.any():
        slot_pred[i] = g_now[i]; continue
    ts_p = s["ts"][mask]; val_p = s["val"][mask]; slot_p = s["slot"][mask]
    same = slot_p == slot[i]
    if same.sum() == 0:
        slot_pred[i] = g_now[i]; continue
    age = (ot - ts_p[same]) / np.timedelta64(1, "m")
    ww = np.exp(-age / SLOT_TAU)
    slot_pred[i] = float(np.sum(ww * val_p[same]) / np.sum(ww))
slot_pred_test = slot_pred[test_idx]

# Ridge: refit on full train_cv, predict test
pre = make_linear_preproc()
Xtr = pre.fit_transform(X.iloc[train_idx], y_reg[train_idx])
Xte = pre.transform(X.iloc[test_idx])
ridge = Ridge(alpha=1.0, random_state=SEED).fit(Xtr, y_reg[train_idx])
ridge_pred = ridge.predict(Xte)
# logistic for hypo
pre2 = make_linear_preproc()
Xtr2 = pre2.fit_transform(X.iloc[train_idx], y_cls[train_idx])
Xte2 = pre2.transform(X.iloc[test_idx])
logi = LogisticRegression(C=1.0, max_iter=1000, random_state=SEED).fit(Xtr2, y_cls[train_idx])
logi_score = logi.predict_proba(Xte2)[:, 1]
logi_label = logi.predict(Xte2)

# ARIMA on test (per-origin, same orders as train)
from statsmodels.tsa.arima.model import ARIMA
arima_orders = json.loads((OUT / "baseline_summary.json").read_text())["arima"]["per_patient_orders"]
arima_orders = {int(k): tuple(v) for k, v in arima_orders.items()}
arima_pred = np.full(len(w), np.nan)
ARIMA_MINHIST, ARIMA_MAXHIST = 10, 48
t_arima = time.time()
n_real = 0; n_fb = 0
for i in test_idx:
    p = pid[i]
    if p not in patient_series:
        arima_pred[i] = g_now[i]; n_fb += 1; continue
    s = patient_series[p]; ot = origin_ts[i]
    mask = s["ts"] <= ot
    hist = s["val"][mask]
    if len(hist) < ARIMA_MINHIST:
        arima_pred[i] = g_now[i]; n_fb += 1; continue
    hist = hist[-ARIMA_MAXHIST:]
    try:
        res = ARIMA(hist, order=arima_orders.get(p, (1, 0, 1))).fit()
        arima_pred[i] = float(np.asarray(res.forecast(steps=1))[0]); n_real += 1
    except Exception:
        arima_pred[i] = g_now[i]; n_fb += 1
log(f"ARIMA on test: {n_real} real + {n_fb} fallback in {time.time()-t_arima:.1f}s")

# --------------------------------------------------------------- XGBoost models on test
log("")
log("--- XGBoost models on test (seed=42) ---")
# xgb_default
xd_pred = fit_predict_xgb_reg(list(range(40)), {"n_estimators": 100, "max_depth": 6,
    "learning_rate": 0.3, "subsample": 1.0, "colsample_bytree": 1.0,
    "min_child_weight": 1, "reg_lambda": 1.0}, 1, ctx_reg, seed=SEED)
xd_score, xd_label = fit_predict_xgb_cls(list(range(40)), {"n_estimators": 100,
    "max_depth": 6, "learning_rate": 0.3, "subsample": 1.0, "colsample_bytree": 1.0,
    "min_child_weight": 1, "reg_lambda": 1.0}, 1, ctx_cls, seed=SEED)

# meta algos
meta_pred = {}
for a in META_ALGOS:
    b = meta_best[a]
    meta_pred[a] = fit_predict_xgb_reg(b["cols"], b["params"], b["gap_strategy"], ctx_reg, seed=SEED)
    log(f"  {a} test predicted")
cls_score, cls_label = fit_predict_xgb_cls(meta_best["Hyb_PSO_cls"]["cols"],
    meta_best["Hyb_PSO_cls"]["params"], meta_best["Hyb_PSO_cls"]["gap_strategy"],
    ctx_cls, seed=SEED)

# --------------------------------------------------------------- assemble test metrics
yt_reg = y_reg[test_idx]
yt_cls = y_cls[test_idx]
bd_test = bands[test_idx]
pid_test = pid[test_idx]


def hypo_from_yhat(yhat):
    return -np.asarray(yhat, dtype=float), (np.asarray(yhat, dtype=float) < 70).astype(int)


models_test = [
    ("naive", naive_pred, True),
    ("slot_naive", slot_pred_test, True),
    ("ridge", ridge_pred, True),
    ("arima", arima_pred[test_idx], True),
    ("xgb_default", xd_pred, True),
    ("bPSO_PSO", meta_pred["bPSO_PSO"], True),
    ("bGWO_PSO", meta_pred["bGWO_PSO"], True),
    ("Hyb_PSO", meta_pred["Hyb_PSO"], True),
]
rows = []
per_patient_rows = []
for name, pred, is_reg in models_test:
    rep = regression_report(yt_reg, pred, bd_test)
    sc, lb = hypo_from_yhat(pred)
    cls = classification_report(yt_cls, sc, lb, pos_prev=float(yt_cls.mean()))
    rows.append({"model": name, "rmse": rep["overall"]["rmse"], "mae": rep["overall"]["mae"],
                 "rmse_short": rep["per_band"]["short"]["rmse"],
                 "rmse_standard": rep["per_band"]["standard"]["rmse"],
                 "rmse_long": rep["per_band"]["long"]["rmse"],
                 "auc": cls["auc"], "f1": cls["f1"],
                 "sensitivity": cls["sensitivity"], "specificity": cls["specificity"],
                 "n": int(len(test_idx))})
    # per-patient RMSE for Wilcoxon/Friedman
    for p in test_patients:
        m = pid_test == p
        if m.sum() > 0:
            per_patient_rows.append({"model": name, "patient_id": int(p),
                "rmse": rmse(yt_reg[m], pred[m]), "n": int(m.sum())})

# classification-only rows (logistic, Hyb_PSO_cls, xgb_default-cls, prevalence)
cls_all = classification_report(yt_cls, xd_score, xd_label, pos_prev=float(yt_cls.mean()))
rows.append({"model": "xgb_default_cls", "rmse": np.nan, "mae": np.nan,
             "rmse_short": np.nan, "rmse_standard": np.nan, "rmse_long": np.nan,
             "auc": cls_all["auc"], "f1": cls_all["f1"],
             "sensitivity": cls_all["sensitivity"], "specificity": cls_all["specificity"],
             "n": int(len(test_idx))})
cls_logi = classification_report(yt_cls, logi_score, logi_label, pos_prev=float(yt_cls.mean()))
rows.append({"model": "logistic_hypo", "rmse": np.nan, "mae": np.nan,
             "rmse_short": np.nan, "rmse_standard": np.nan, "rmse_long": np.nan,
             "auc": cls_logi["auc"], "f1": cls_logi["f1"],
             "sensitivity": cls_logi["sensitivity"], "specificity": cls_logi["specificity"],
             "n": int(len(test_idx))})
cls_meta = classification_report(yt_cls, cls_score, cls_label, pos_prev=float(yt_cls.mean()))
rows.append({"model": "Hyb_PSO_cls", "rmse": np.nan, "mae": np.nan,
             "rmse_short": np.nan, "rmse_standard": np.nan, "rmse_long": np.nan,
             "auc": cls_meta["auc"], "f1": cls_meta["f1"],
             "sensitivity": cls_meta["sensitivity"], "specificity": cls_meta["specificity"],
             "n": int(len(test_idx))})
rows.append({"model": "prevalence", "rmse": np.nan, "mae": np.nan,
             "rmse_short": np.nan, "rmse_standard": np.nan, "rmse_long": np.nan,
             "auc": 0.5, "f1": 0.0, "sensitivity": 0.0, "specificity": 1.0,
             "n": int(len(test_idx))})

final_df = pd.DataFrame(rows)
final_df.to_csv(OUT / "final_test_results.csv", index=False)
pp_df = pd.DataFrame(per_patient_rows)
pp_df.to_csv(OUT / "per_patient_results.csv", index=False)
log("")
log("--- final_test_results.csv ---")
log(final_df.to_string(index=False))

# --------------------------------------------------------------- robustness: 10 seeds
log("")
log("--- robustness: 10 seeds (42..51) for XGBoost models on test ---")
robust_rows = []
SEEDS = list(range(42, 52))
for a in ["xgb_default"] + META_ALGOS:
    if a == "xgb_default":
        cols = list(range(40)); params = {"n_estimators": 100, "max_depth": 6,
            "learning_rate": 0.3, "subsample": 1.0, "colsample_bytree": 1.0,
            "min_child_weight": 1, "reg_lambda": 1.0}; gap = 1
    else:
        b = meta_best[a]; cols = b["cols"]; params = b["params"]; gap = b["gap_strategy"]
    rmses = []; aucs = []
    for sd in SEEDS:
        pred = fit_predict_xgb_reg(cols, params, gap, ctx_reg, seed=sd)
        rmses.append(rmse(yt_reg, pred))
        sc, lb = hypo_from_yhat(pred)
        try:
            aucs.append(float(roc_auc_score(yt_cls, sc)))
        except ValueError:
            aucs.append(0.5)
    robust_rows.append({"model": a, "rmse_mean": float(np.mean(rmses)),
                        "rmse_std": float(np.std(rmses, ddof=1)),
                        "rmse_min": float(np.min(rmses)), "rmse_max": float(np.max(rmses)),
                        "auc_mean": float(np.mean(aucs)),
                        "auc_std": float(np.std(aucs, ddof=1)),
                        "n_seeds": len(SEEDS),
                        "rmse_per_seed": ";".join(f"{r:.2f}" for r in rmses)})
    log(f"  {a}: RMSE={np.mean(rmses):.2f}±{np.std(rmses,ddof=1):.2f}  "
        f"AUC={np.mean(aucs):.3f}±{np.std(aucs,ddof=1):.3f}")
robust_df = pd.DataFrame(robust_rows)
robust_df.to_csv(OUT / "robustness_10seed.csv", index=False)

# --------------------------------------------------------------- statistics
log("")
log("--- statistical tests ---")
stat_lines = []
stat_lines.append("PHASE 2 - STATISTICAL TESTS (test set, 13 patients)")
stat_lines.append("=" * 60)

# pivot per-patient RMSE: rows=patient, cols=model
ppv = pp_df.pivot(index="patient_id", columns="model", values="rmse")
reg_models = ["naive", "slot_naive", "ridge", "arima", "xgb_default",
              "bPSO_PSO", "bGWO_PSO", "Hyb_PSO"]
ppv = ppv[reg_models]
stat_lines.append("\nPer-patient RMSE (13 test patients):")
stat_lines.append(ppv.round(2).to_string())

# Wilcoxon each model vs naive (paired by patient)
stat_lines.append("\n--- Wilcoxon signed-rank (each model vs naive, paired by patient) ---")
wil_rows = []
for m in reg_models:
    if m == "naive":
        continue
    diff = ppv["naive"].values - ppv[m].values  # positive = model better (lower RMSE)
    try:
        stat, p = stats.wilcoxon(ppv["naive"].values, ppv[m].values)
    except Exception as e:
        stat, p = np.nan, np.nan
    n_better = int((diff > 0).sum())
    wil_rows.append({"model": m, "wilcoxon_stat": float(stat), "p_value": float(p),
                     "n_patients_better_than_naive": n_better,
                     "mean_rmse_improvement": float(diff.mean())})
    sig = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "ns"
    stat_lines.append(f"  {m:14s}: W={stat:.1f}  p={p:.4f}  {sig}  "
                      f"(better in {n_better}/13 patients, mean improvement={diff.mean():.2f} mg/dL)")

# Friedman + Nemenyi across regression models
stat_lines.append("\n--- Friedman test (regression models, patient-level RMSE ranks) ---")
try:
    chi2, p_fr = stats.friedmanchisquare(*[ppv[m].values for m in reg_models])
    stat_lines.append(f"  Friedman chi2={chi2:.3f}  p={p_fr:.4e}  (df={len(reg_models)-1})")
    # Nemenyi post-hoc: critical distance = q_alpha * sqrt(k(k+1)/(6N))
    # approximate pairwise via wilcoxon with Bonferroni for ranking summary
    k = len(reg_models)
    N = ppv.shape[0]
    # average ranks (lower RMSE -> rank 1)
    ranks = ppv.rank(axis=1, method="average").mean()
    stat_lines.append("  Average ranks (1=best):")
    for m in reg_models:
        stat_lines.append(f"    {m:14s}: {ranks[m]:.2f}")
    nemenyi_cd = 2.343 * np.sqrt(k * (k + 1) / (6 * N))  # q_alpha=0.05 for k=8 approx
    stat_lines.append(f"  Nemenyi CD (alpha=0.05, approx): {nemenyi_cd:.2f}")
except Exception as e:
    stat_lines.append(f"  Friedman failed: {e}")

# pairwise t-test summary for the XGBoost family (xgb_default vs each meta)
stat_lines.append("\n--- paired t-test: meta vs xgb_default (patient-level RMSE) ---")
for m in META_ALGOS:
    diff = ppv["xgb_default"].values - ppv[m].values
    t, p = stats.ttest_rel(ppv["xgb_default"].values, ppv[m].values)
    stat_lines.append(f"  {m} vs xgb_default: t={t:.3f} p={p:.4f} "
                      f"(mean improvement={diff.mean():.2f} mg/dL)")

stat_txt = "\n".join(stat_lines)
(OUT / "statistical_tests.txt").write_text(stat_txt)
log("")
log(stat_txt)

wil_df = pd.DataFrame(wil_rows)
wil_df.to_csv(OUT / "wilcoxon_vs_naive.csv", index=False)

summary = {
    "n_test_windows": int(len(test_idx)),
    "n_test_patients": int(len(test_patients)),
    "test_patients": test_patients,
    "final_test_results": rows,
    "robustness": robust_rows,
    "wilcoxon_vs_naive": wil_rows,
    "seeds_used": SEEDS,
    "elapsed_total_s": float(time.time() - T0),
}
write_json(summary, OUT / "final_eval_summary.json")
log("")
log(f"TOTAL elapsed: {time.time()-T0:.1f}s")
log("written: final_test_results.csv, per_patient_results.csv, robustness_10seed.csv, "
    "statistical_tests.txt, wilcoxon_vs_naive.csv, final_eval_summary.json")
