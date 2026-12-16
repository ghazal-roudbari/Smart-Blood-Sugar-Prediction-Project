#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
PHASE 2 - STEP 2.3: XGBoost-default reference model.

Trains XGBoost with documented library-default hyperparameters on the locked
5-fold GroupKFold CV (train_cv only). This is the reference point that the
metaheuristics in step 2.4 must beat.

  * Regression: XGBRegressor (reg:squarederror) on y_next.
  * Classification: XGBClassifier (binary:logistic) on y_hypo_next with
    per-fold scale_pos_weight = n_neg/n_pos (class-imbalance handling).
  * XGBoost handles NaN natively -> no imputer/scaler (slot dummies have no NaN).
  * seed = 42 (XGBoost random_state = SEED).
  * Hypo threshold = 0.5 (standard); AUC is the primary threshold-free metric.

Hyperparameters used (documented XGBoost defaults, sklearn API):
  n_estimators=100, max_depth=6, learning_rate=0.3, subsample=1.0,
  colsample_bytree=1.0, min_child_weight=1, reg_lambda=1.0, reg_alpha=0.0,
  tree_method='hist' (CPU).

Outputs:
  results/phase2/xgb_default_results.csv       (per-fold + overall CV)
  results/phase2/xgb_default_predictions.npz   (for Wilcoxon at step 2.5)
  results/phase2/xgb_default_summary.json
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
import xgboost as xgb

from phase2_common import (BASE, OUT, SEED, BANDS,
                           load_windows, build_feature_matrix,
                           get_folds, get_train_test_split,
                           regression_report, classification_report,
                           write_json)

T0 = time.time()
LINES = []


def log(s=""):
    LINES.append(s)
    print(s)


log("PHASE 2 - STEP 2.3: XGBOOST-DEFAULT REFERENCE")
log("=" * 70)

w = load_windows()
X, feature_names, numeric_features, slot_features, dt_feature = build_feature_matrix(w)
y_reg = w["y_next"].astype(float).values
y_cls = w["y_hypo_next"].astype(int).values
bands = w["band"].values
train_idx, test_idx = get_train_test_split(w)
folds = get_folds(w)

# documented XGBoost defaults
XGB_PARAMS_REG = dict(
    n_estimators=100, max_depth=6, learning_rate=0.3,
    subsample=1.0, colsample_bytree=1.0, min_child_weight=1,
    reg_lambda=1.0, reg_alpha=0.0, objective="reg:squarederror",
    tree_method="hist", random_state=SEED, n_jobs=1,
)
XGB_PARAMS_CLS = dict(
    n_estimators=100, max_depth=6, learning_rate=0.3,
    subsample=1.0, colsample_bytree=1.0, min_child_weight=1,
    reg_lambda=1.0, reg_alpha=0.0, objective="binary:logistic",
    tree_method="hist", random_state=SEED, n_jobs=1,
)
log("XGBoost regression params: " + ", ".join(f"{k}={v}" for k, v in XGB_PARAMS_REG.items()))
log("")

# --------------------------------------------------------------- regression CV
log("--- regression (y_next) 5-fold CV ---")
t0 = time.time()
yhat_reg = np.full(len(w), np.nan)
per_fold_reg = []
for k, tr, va in folds:
    model = xgb.XGBRegressor(**XGB_PARAMS_REG)
    model.fit(X.iloc[tr], y_reg[tr])
    pred = model.predict(X.iloc[va])
    yhat_reg[va] = pred
    rep = regression_report(y_reg[va], pred, bands[va])
    per_fold_reg.append({"fold": k, "rmse": rep["overall"]["rmse"],
                         "mae": rep["overall"]["mae"], "n": int(len(va)),
                         "per_band_rmse": {b: rep["per_band"][b]["rmse"] for b in BANDS},
                         "per_band_mae": {b: rep["per_band"][b]["mae"] for b in BANDS}})
    log(f"  fold {k}: RMSE={rep['overall']['rmse']:.2f}  MAE={rep['overall']['mae']:.2f}  "
        f"(short={rep['per_band']['short']['rmse']:.1f}/"
        f"std={rep['per_band']['standard']['rmse']:.1f}/"
        f"long={rep['per_band']['long']['rmse']:.1f})")
log(f"regression CV done in {time.time()-t0:.1f}s")

# overall pooled (all train_cv val predictions)
msk = np.isin(np.arange(len(w)), train_idx)
rep_all = regression_report(y_reg[msk], yhat_reg[msk], bands[msk])
fold_rmses = [d["rmse"] for d in per_fold_reg]
log(f"  POOLED: RMSE={rep_all['overall']['rmse']:.2f} ± {np.std(fold_rmses, ddof=1):.2f}  "
    f"MAE={rep_all['overall']['mae']:.2f}")
log(f"  bands: short={rep_all['per_band']['short']['rmse']:.1f}  "
    f"standard={rep_all['per_band']['standard']['rmse']:.1f}  "
    f"long={rep_all['per_band']['long']['rmse']:.1f}")

# --------------------------------------------------------------- classification CV
log("")
log("--- classification (y_hypo_next<70) 5-fold CV with per-fold scale_pos_weight ---")
t0 = time.time()
yhat_cls_score = np.full(len(w), np.nan)
yhat_cls_label = np.zeros(len(w), dtype=int)
per_fold_cls = []
spw_log = []
for k, tr, va in folds:
    n_pos = int(y_cls[tr].sum())
    n_neg = int((y_cls[tr] == 0).sum())
    spw = n_neg / max(n_pos, 1)
    spw_log.append({"fold": k, "n_pos": n_pos, "n_neg": n_neg, "scale_pos_weight": round(spw, 2)})
    clf = xgb.XGBClassifier(**XGB_PARAMS_CLS, scale_pos_weight=spw)
    clf.fit(X.iloc[tr], y_cls[tr])
    score = clf.predict_proba(X.iloc[va])[:, 1]
    label = clf.predict(X.iloc[va])
    yhat_cls_score[va] = score
    yhat_cls_label[va] = label
    cls = classification_report(y_cls[va], score, label, pos_prev=float(y_cls[va].mean()))
    per_fold_cls.append({"fold": k, **cls, "n": int(len(va))})
    log(f"  fold {k}: spw={spw:.2f}  AUC={cls['auc']:.3f}  F1={cls['f1']:.3f}  "
        f"Sens={cls['sensitivity']:.3f}  Spec={cls['specificity']:.3f}")
log(f"classification CV done in {time.time()-t0:.1f}s")

cls_all = classification_report(y_cls[msk], yhat_cls_score[msk], yhat_cls_label[msk],
                                pos_prev=float(y_cls[msk].mean()))
fold_aucs = [d["auc"] for d in per_fold_cls]
log(f"  POOLED: AUC={cls_all['auc']:.3f} ± {np.std(fold_aucs, ddof=1):.3f}  "
    f"F1={cls_all['f1']:.3f}  Sens={cls_all['sensitivity']:.3f}  "
    f"Spec={cls_all['specificity']:.3f}")

# --------------------------------------------------------------- feature importance (gain)
log("")
log("--- feature importance (gain, regression model trained on all train_cv) ---")
t0 = time.time()
full_reg = xgb.XGBRegressor(**XGB_PARAMS_REG)
full_reg.fit(X.iloc[train_idx], y_reg[train_idx])
score_dict = full_reg.get_booster().get_score(importance_type="gain")
imp = pd.DataFrame([
    {"feature": f, "gain": float(score_dict.get(f, 0.0))}
    for f in feature_names
])
imp = imp.sort_values("gain", ascending=False).reset_index(drop=True)
imp["gain_share_pct"] = 100 * imp["gain"] / imp["gain"].sum()
for _, r in imp.head(12).iterrows():
    log(f"  {r['feature']:20s} gain={r['gain']:.1f}  ({r['gain_share_pct']:.1f}%)")
log(f"importance computed in {time.time()-t0:.1f}s")
imp.to_csv(OUT / "xgb_default_feature_importance.csv", index=False)

# --------------------------------------------------------------- assemble
results_row = {
    "model": "xgb_default",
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
    "auc_std": float(np.std(fold_aucs, ddof=1)),
    "f1": cls_all["f1"],
    "sensitivity": cls_all["sensitivity"],
    "specificity": cls_all["specificity"],
    "n_valid": int(msk.sum()),
    "n_fold_rmses": ";".join(f"{r:.2f}" for r in fold_rmses),
    "n_fold_aucs": ";".join(f"{a:.3f}" for a in fold_aucs),
}
pd.DataFrame([results_row]).to_csv(OUT / "xgb_default_results.csv", index=False)

np.savez(OUT / "xgb_default_predictions.npz",
         train_idx=train_idx,
         y_reg_train=y_reg[train_idx],
         y_cls_train=y_cls[train_idx],
         bands_train=bands[train_idx],
         pid_train=w["patient_id"].values[train_idx],
         yhat_reg=yhat_reg[train_idx],
         yhat_cls_score=yhat_cls_score[train_idx],
         yhat_cls_label=yhat_cls_label[train_idx])

summary = {
    "seed": SEED,
    "model": "xgb_default",
    "xgb_params_regression": XGB_PARAMS_REG,
    "xgb_params_classification": XGB_PARAMS_CLS,
    "scale_pos_weight_per_fold": spw_log,
    "regression": {"pooled": rep_all, "per_fold": per_fold_reg,
                   "rmse_mean": results_row["rmse_mean"],
                   "rmse_std": results_row["rmse_std"]},
    "classification": {"pooled": cls_all, "per_fold": per_fold_cls,
                       "auc_mean": results_row["auc_mean"],
                       "auc_std": results_row["auc_std"]},
    "top_features_gain": imp.head(15).to_dict(orient="records"),
    "results_row": results_row,
    "elapsed_total_s": float(time.time() - T0),
}
write_json(summary, OUT / "xgb_default_summary.json")
log("")
log("--- xgb_default_results.csv ---")
log(pd.DataFrame([results_row]).to_string(index=False))
log("")
log(f"TOTAL elapsed: {time.time()-T0:.1f}s")
log("written: xgb_default_results.csv, xgb_default_predictions.npz, "
    "xgb_default_feature_importance.csv, xgb_default_summary.json")
