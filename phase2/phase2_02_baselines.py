#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
PHASE 2 - STEP 2.2: Mandatory baselines.

Four baselines, evaluated on the locked 5-fold GroupKFold CV (train_cv only).
Test (13 patients) is NOT touched here — only at step 2.5.

Baselines:
  1. naive/persistence      : yhat = g_now
  2. slot-conditional naive : yhat = time-weighted mean of the patient's prior
                               same-slot glucose readings (expanding, ts<origin)
  3. Ridge                  : linear model on the 40-col X (per-fold impute+scale)
  4. ARIMA                  : statsmodels ARIMA on the patient's glucose series up
                               to origin (last 48 readings, per-patient AIC order)

For the hypo (<70) task, every regression baseline derives:
  score = -yhat  (lower predicted glucose -> higher hypo risk, for AUC)
  label = (yhat < 70)
Plus a 'prevalence' floor (always majority class, AUC=0.5).

Outputs:
  results/phase2/baseline_results.csv       (per model x fold + overall CV mean/std)
  results/phase2/baseline_predictions.npz   (raw predictions for later Wilcoxon)
  results/phase2/arima_timing_log.txt
  results/phase2/baseline_summary.json
"""
import os
import sys
import time
import warnings

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.metrics import roc_auc_score

from phase2_common import (BASE, DATA, RES1, OUT, SEED, BANDS,
                           load_windows, build_feature_matrix,
                           make_linear_preproc, get_folds, get_train_test_split,
                           rmse, mae, regression_report, classification_report,
                           write_json)

T0 = time.time()
LINES = []


def log(s=""):
    LINES.append(s)
    print(s)


log("PHASE 2 - STEP 2.2: MANDATORY BASELINES")
log("=" * 70)

# --------------------------------------------------------------- load
w = load_windows()
X, feature_names, numeric_features, slot_features, dt_feature = build_feature_matrix(w)
y_reg = w["y_next"].astype(float).values
y_cls = w["y_hypo_next"].astype(int).values
bands = w["band"].values
g_now = w["g_now"].astype(float).values
slot = w["slot"].astype(str).values
origin_ts = w["origin_ts"].values
pid = w["patient_id"].values

train_idx, test_idx = get_train_test_split(w)
folds = get_folds(w)

# --------------------------------------------------------------- glucose series per patient
ev = pd.read_csv(DATA / "events_clean.csv")
ev["ts"] = pd.to_datetime(ev["datetime"])
# non-censored glucose readings, same-timestamp duplicates collapsed (mean) —
# exactly mirrors the phase-1 QA re-derivation (B1-B3).
glu = ev[(ev["category"] == "glucose") & ev["value_num"].notna()].copy()
glu["censor"] = glu["censor"].fillna("")
glu = glu[glu["censor"] == ""].copy()
glu["slot_pref"] = glu["code"].map(lambda c: 0 if c in (48, 57) else 1)
glu = (glu.sort_values(["patient_id", "ts", "slot_pref"], kind="mergesort")
       .groupby(["patient_id", "ts"], as_index=False)
       .agg(value_num=("value_num", "mean"), code=("code", "first"),
            slot_code=("code", "first"))
       .sort_values(["patient_id", "ts"], kind="mergesort").reset_index(drop=True))

# map slot_code -> slot label (same mapping as phase 1)
SLOT_MAP = {58: "pre_breakfast", 59: "post_breakfast", 60: "pre_lunch",
            61: "post_lunch", 62: "pre_supper", 63: "post_supper",
            64: "pre_snack", 48: "unspecified", 57: "unspecified"}
glu["slot"] = glu["slot_code"].map(SLOT_MAP)

# per-patient sorted arrays for fast slicing
patient_series = {}
for p, gg in glu.groupby("patient_id"):
    patient_series[p] = {
        "ts": gg["ts"].values,  # numpy datetime64[ns]
        "val": gg["value_num"].values.astype(float),
        "slot": gg["slot"].values,
    }
log(f"glucose series built for {len(patient_series)} patients "
    f"(total non-censored readings={len(glu)})")

# --------------------------------------------------------------- helpers
ARIMA_ORDERS = [(1, 0, 0), (2, 0, 0), (0, 1, 0), (1, 1, 0),
                (0, 1, 1), (1, 1, 1), (2, 1, 0), (1, 0, 1)]
ARIMA_DEFAULT = (1, 0, 1)
ARIMA_BURNIN = 40
ARIMA_MAXHIST = 48
ARIMA_MINHIST = 10
SLOT_TAU_MIN = 4320.0  # 3 days; time-decay for slot-conditional weighting


def select_arima_order(series):
    """Pick ARIMA order by AIC on the burn-in portion. Returns (order, aic)."""
    from statsmodels.tsa.arima.model import ARIMA
    burn = series[:ARIMA_BURNIN] if len(series) >= ARIMA_BURNIN else series
    if len(burn) < ARIMA_MINHIST:
        return ARIMA_DEFAULT, np.nan
    best_order, best_aic = ARIMA_DEFAULT, np.inf
    for order in ARIMA_ORDERS:
        try:
            res = ARIMA(burn, order=order).fit()
            aic = res.aic
            if np.isfinite(aic) and aic < best_aic:
                best_aic, best_order = aic, order
        except Exception:
            continue
    return best_order, best_aic


log("")
log("--- per-patient ARIMA order selection ---")
arima_orders = {}
for p in sorted(patient_series):
    order, aic = select_arima_order(patient_series[p]["val"])
    arima_orders[p] = order
    log(f"  patient {p}: order={order}  (burnin AIC={aic:.1f})")
log(f"order selection took {time.time()-T0:.1f}s")

# --------------------------------------------------------------- baseline 1: naive
log("")
log("--- baseline 1: naive/persistence (yhat = g_now) ---")
yhat_naive = g_now.copy()

# --------------------------------------------------------------- baseline 2: slot-conditional naive
log("")
log("--- baseline 2: slot-conditional naive (time-weighted, expanding) ---")
t0 = time.time()
yhat_slot = np.full(len(w), np.nan)
slot_fallback = 0
for i in range(len(w)):
    p = pid[i]
    if p not in patient_series:
        yhat_slot[i] = g_now[i]
        slot_fallback += 1
        continue
    s = patient_series[p]
    ot = origin_ts[i]
    # strictly before origin (expanding, no leakage)
    mask = s["ts"] < ot
    if not mask.any():
        yhat_slot[i] = g_now[i]
        slot_fallback += 1
        continue
    ts_prior = s["ts"][mask]
    val_prior = s["val"][mask]
    slot_prior = s["slot"][mask]
    same = slot_prior == slot[i]
    if same.sum() == 0:
        yhat_slot[i] = g_now[i]
        slot_fallback += 1
        continue
    age_min = (ot - ts_prior[same]) / np.timedelta64(1, "m")
    weights = np.exp(-age_min / SLOT_TAU_MIN)
    yhat_slot[i] = float(np.sum(weights * val_prior[same]) / np.sum(weights))
log(f"slot-naive done in {time.time()-t0:.1f}s; fallback to g_now for {slot_fallback} windows")

# --------------------------------------------------------------- baseline 3: Ridge (per-fold CV)
log("")
log("--- baseline 3: Ridge regression (per-fold impute+scale) ---")
t0 = time.time()
yhat_ridge = np.full(len(w), np.nan)
ridge_alpha = 1.0
for k, tr, va in folds:
    pre = make_linear_preproc()
    Xtr = pre.fit_transform(X.iloc[tr], y_reg[tr])
    Xva = pre.transform(X.iloc[va])
    model = Ridge(alpha=ridge_alpha, random_state=SEED)
    model.fit(Xtr, y_reg[tr])
    yhat_ridge[va] = model.predict(Xva)
log(f"Ridge CV done in {time.time()-t0:.1f}s (alpha={ridge_alpha})")

# Ridge-derived hypo via logistic on same matrix (proper linear classifier)
log("  Ridge-hypo: LogisticRegression on same X (per-fold)")
yhat_logi_score = np.full(len(w), np.nan)
yhat_logi_label = np.zeros(len(w), dtype=int)
for k, tr, va in folds:
    pre = make_linear_preproc()
    Xtr = pre.fit_transform(X.iloc[tr], y_cls[tr])
    Xva = pre.transform(X.iloc[va])
    clf = LogisticRegression(C=1.0, max_iter=1000, random_state=SEED)
    clf.fit(Xtr, y_cls[tr])
    yhat_logi_score[va] = clf.predict_proba(Xva)[:, 1]
    yhat_logi_label[va] = clf.predict(Xva)

# --------------------------------------------------------------- baseline 4: ARIMA
log("")
log("--- baseline 4: ARIMA (per-origin, last-48 history, per-patient order) ---")
from statsmodels.tsa.arima.model import ARIMA

t0 = time.time()
yhat_arima = np.full(len(w), np.nan)
arima_method = np.full(len(w), "naive_fallback", dtype=object)
arima_fit_ms = np.zeros(len(w))
arima_n_processed = 0
ARIMA_TIME_BUDGET_S = 600.0
budget_hit = False
arima_skip_rate = 1  # 1 = every window; if budget hit, becomes 3 (1-in-3)

# we compute ARIMA for train_cv windows (step 2.2). test windows done at step 2.5.
for i in train_idx:
    if budget_hit and (arima_n_processed % arima_skip_rate != 0):
        arima_n_processed += 1
        continue
    p = pid[i]
    if p not in patient_series:
        yhat_arima[i] = g_now[i]
        arima_n_processed += 1
        continue
    s = patient_series[p]
    ot = origin_ts[i]
    mask = s["ts"] <= ot  # history INCLUDES the origin reading (last observed)
    hist = s["val"][mask]
    if len(hist) < ARIMA_MINHIST:
        yhat_arima[i] = g_now[i]
        arima_n_processed += 1
        continue
    hist = hist[-ARIMA_MAXHIST:]
    order = arima_orders[p]
    ts_fit = time.time()
    try:
        res = ARIMA(hist, order=order).fit()
        fc = res.forecast(steps=1)
        yhat_arima[i] = float(np.asarray(fc)[0])
        arima_method[i] = f"ARIMA{order}"
    except Exception:
        yhat_arima[i] = g_now[i]
        arima_method[i] = "fit_error->naive"
    arima_fit_ms[i] = (time.time() - ts_fit) * 1000
    arima_n_processed += 1
    if (arima_n_processed % 1000 == 0):
        elapsed = time.time() - t0
        log(f"  ...{arima_n_processed}/{len(train_idx)} windows, elapsed {elapsed:.1f}s")
        if elapsed > ARIMA_TIME_BUDGET_S and not budget_hit:
            budget_hit = True
            arima_skip_rate = 3
            log(f"  !! ARIMA time budget ({ARIMA_TIME_BUDGET_S}s) hit -> "
                f"switching to 1-in-3 sampling for remaining windows")
arima_elapsed = time.time() - t0
n_arima_real = int((arima_method != "naive_fallback").sum())
n_arima_fallback = int(((arima_method == "naive_fallback") | (arima_method == "fit_error->naive")).sum())
log(f"ARIMA done in {arima_elapsed:.1f}s on {len(train_idx)} train_cv windows: "
    f"{n_arima_real} real ARIMA forecasts, {n_arima_fallback} naive fallbacks, "
    f"budget_hit={budget_hit}")

# timing log
with open(OUT / "arima_timing_log.txt", "w") as f:
    f.write("PHASE 2 - ARIMA TIMING LOG\n" + "=" * 50 + "\n")
    f.write(f"total elapsed: {arima_elapsed:.1f}s\n")
    f.write(f"windows processed: {arima_n_processed}/{len(train_idx)}\n")
    f.write(f"real ARIMA forecasts: {n_arima_real}\n")
    f.write(f"naive fallbacks (history<10 or fit error): {n_arima_fallback}\n")
    f.write(f"per-patient orders: {arima_orders}\n")
    f.write(f"budget hit (1-in-3 sampling): {budget_hit}\n")
    f.write(f"median fit time: {np.median(arima_fit_ms[arima_fit_ms>0]):.1f}ms\n")
    f.write(f"max fit time: {arima_fit_ms.max():.1f}ms\n")
    f.write(f"\nmethod distribution:\n")
    vc = pd.Series(arima_method[train_idx]).value_counts()
    for m, c in vc.items():
        f.write(f"  {m}: {c}\n")

# --------------------------------------------------------------- assemble + evaluate
# hypo derivation from regression predictions
def hypo_from_yhat(yhat):
    score = -np.asarray(yhat, dtype=float)  # lower glucose -> higher risk
    label = (np.asarray(yhat, dtype=float) < 70).astype(int)
    return score, label


models = {
    "naive":        {"yhat": yhat_naive,  "hyp_cls": True},
    "slot_naive":   {"yhat": yhat_slot,   "hyp_cls": True},
    "ridge":        {"yhat": yhat_ridge,  "hyp_cls": True},
    "arima":        {"yhat": yhat_arima,  "hyp_cls": True},
}
# prevalence floor (always majority = 0)
prev_score = np.full(len(w), y_cls[train_idx].mean())  # constant prior
prev_label = np.zeros(len(w), dtype=int)

rows = []
per_fold_store = {}  # for Wilcoxon later
for name, m in models.items():
    yhat = m["yhat"]
    valid = ~np.isnan(yhat)
    per_fold_store[name] = {}
    for k, tr, va in folds:
        msk = valid[va]
        yt = y_reg[va][msk]
        yp = yhat[va][msk]
        bd = bands[va][msk]
        rep = regression_report(yt, yp, bd)
        # hypo
        sc, lb = hypo_from_yhat(yp)
        yc = y_cls[va][msk]
        pos_prev = float(yc.mean())
        cls = classification_report(yc, sc, lb, pos_prev=pos_prev)
        per_fold_store[name][k] = {
            "rmse": rep["overall"]["rmse"], "mae": rep["overall"]["mae"],
            "n": int(msk.sum()),
            "auc": cls["auc"], "f1": cls["f1"],
            "sens": cls["sensitivity"], "spec": cls["specificity"],
            "per_band_rmse": {b: rep["per_band"][b]["rmse"] for b in BANDS},
            "per_band_mae": {b: rep["per_band"][b]["mae"] for b in BANDS},
        }
    # overall CV (pooled across all val folds = all train_cv)
    msk = valid & np.isin(np.arange(len(w)), train_idx)
    yt = y_reg[msk]; yp = yhat[msk]; bd = bands[msk]
    rep_all = regression_report(yt, yp, bd)
    sc, lb = hypo_from_yhat(yp)
    cls_all = classification_report(y_cls[msk], sc, lb, pos_prev=float(y_cls[msk].mean()))
    fold_rmses = [per_fold_store[name][k]["rmse"] for k in range(1, 6)]
    fold_aucs = [per_fold_store[name][k]["auc"] for k in range(1, 6)]
    rows.append({
        "model": name,
        "rmse_mean": rep_all["overall"]["rmse"],
        "rmse_std": float(np.std(fold_rmses, ddof=1)),
        "mae_mean": rep_all["overall"]["mae"],
        "rmse_short": rep_all["per_band"]["short"]["rmse"],
        "rmse_standard": rep_all["per_band"]["standard"]["rmse"],
        "rmse_long": rep_all["per_band"]["long"]["rmse"],
        "mae_short": rep_all["per_band"]["short"]["mae"],
        "mae_standard": rep_all["per_band"]["standard"]["mae"],
        "mae_long": rep_all["per_band"]["long"]["mae"],
        "auc_mean": cls_all["auc"],
        "auc_std": float(np.std([a for a in fold_aucs if not np.isnan(a)], ddof=1)) if any(np.isfinite(fold_aucs)) else float("nan"),
        "f1": cls_all["f1"],
        "sensitivity": cls_all["sensitivity"],
        "specificity": cls_all["specificity"],
        "n_valid": int(msk.sum()),
        "n_fold_rmses": ";".join(f"{r:.2f}" for r in fold_rmses),
    })

# prevalence floor (regression N/A; only hypo)
prev_rows = []
for k, tr, va in folds:
    yc = y_cls[va]
    per_fold_store.setdefault("prevalence", {})[k] = {
        "rmse": float("nan"), "mae": float("nan"), "n": int(len(va)),
        "auc": 0.5, "f1": 0.0, "sens": 0.0, "spec": 1.0,
    }
rows.append({
    "model": "prevalence", "rmse_mean": float("nan"), "rmse_std": float("nan"),
    "mae_mean": float("nan"), "rmse_short": float("nan"),
    "rmse_standard": float("nan"), "rmse_long": float("nan"),
    "mae_short": float("nan"), "mae_standard": float("nan"), "mae_long": float("nan"),
    "auc_mean": 0.5, "auc_std": 0.0, "f1": 0.0, "sensitivity": 0.0,
    "specificity": 1.0, "n_valid": int(len(train_idx)), "n_fold_rmses": "",
})

# logistic-hypo row (classification-only baseline, derived from Ridge matrix)
logi_per_fold = {}
for k, tr, va in folds:
    yc = y_cls[va]
    cls = classification_report(yc, yhat_logi_score[va], yhat_logi_label[va],
                                pos_prev=float(yc.mean()))
    logi_per_fold[k] = cls
cls_all_logi = classification_report(y_cls[train_idx], yhat_logi_score[train_idx],
                                     yhat_logi_label[train_idx],
                                     pos_prev=float(y_cls[train_idx].mean()))
rows.append({
    "model": "logistic_hypo", "rmse_mean": float("nan"), "rmse_std": float("nan"),
    "mae_mean": float("nan"), "rmse_short": float("nan"),
    "rmse_standard": float("nan"), "rmse_long": float("nan"),
    "mae_short": float("nan"), "mae_standard": float("nan"), "mae_long": float("nan"),
    "auc_mean": cls_all_logi["auc"],
    "auc_std": float(np.std([logi_per_fold[k]["auc"] for k in range(1,6)], ddof=1)),
    "f1": cls_all_logi["f1"], "sensitivity": cls_all_logi["sensitivity"],
    "specificity": cls_all_logi["specificity"], "n_valid": int(len(train_idx)),
    "n_fold_rmses": "",
})

baseline_df = pd.DataFrame(rows)
baseline_df.to_csv(OUT / "baseline_results.csv", index=False)
log("")
log("--- baseline_results.csv ---")
log(baseline_df.to_string(index=False))

# save raw predictions for Wilcoxon at step 2.5 (train_cv only)
np.savez(OUT / "baseline_predictions.npz",
         train_idx=train_idx,
         y_reg_train=y_reg[train_idx],
         y_cls_train=y_cls[train_idx],
         bands_train=bands[train_idx],
         pid_train=pid[train_idx],
         naive=yhat_naive[train_idx],
         slot_naive=yhat_slot[train_idx],
         ridge=yhat_ridge[train_idx],
         arima=yhat_arima[train_idx],
         logistic_score=yhat_logi_score[train_idx],
         logistic_label=yhat_logi_label[train_idx],
         prevalence_score=prev_score[train_idx])

summary = {
    "seed": SEED,
    "n_train_cv_windows": int(len(train_idx)),
    "baselines": rows,
    "arima": {
        "elapsed_s": float(arima_elapsed),
        "n_real_forecasts": n_arima_real,
        "n_naive_fallback": n_arima_fallback,
        "budget_hit_1in3": bool(budget_hit),
        "per_patient_orders": {str(p): list(o) for p, o in arima_orders.items()},
        "median_fit_ms": float(np.median(arima_fit_ms[arima_fit_ms > 0])),
    },
    "slot_naive_fallback_count": int(slot_fallback),
    "slot_tau_min": SLOT_TAU_MIN,
    "ridge_alpha": ridge_alpha,
    "per_fold": {name: {str(k): v for k, v in d.items()}
                 for name, d in per_fold_store.items()},
    "elapsed_total_s": float(time.time() - T0),
}
write_json(summary, OUT / "baseline_summary.json")
log("")
log(f"TOTAL elapsed: {time.time()-T0:.1f}s")
log("written: baseline_results.csv, baseline_predictions.npz, "
    "arima_timing_log.txt, baseline_summary.json")
