#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
phase3_common.py — shared, locked definitions for Phase 3 (spec v1.1).

Built on top of phase2_common (feature matrix is NOT redefined here).
Implements the patient-centric protocol with the fold-out fix (D11),
the hypo-head decision (D14) and the imputation policy (D15).

Everything here is pre-registered in HANDOVER_DOCS/07_PHASE3_SPEC.md (v1.1).
"""
import os
import sys
import json
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd

from phase2_common import (BASE, SEED, load_windows, build_feature_matrix,
                           get_folds, get_train_test_split, rmse, mae)

OUT = BASE / "results" / "phase3"
OUT.mkdir(parents=True, exist_ok=True)

# ------------------------------------------------------------------ locked protocol constants
P_CAL_MAX = 50          # D16: m = floor(min(50, 0.30*n))
P_CAL_FRAC = 0.30
P_EVAL_MIN = 10         # minimum |P_eval| to enter patient-level metrics
E3_MAX_WINDOWS = 100    # E3 = fewer than 100 windows
SEEDS_10 = list(range(42, 52))   # robustness seeds (42..51)

# A1 fine-tune params (pre-registered in spec v1.0, unchanged)
A1_PARAMS_OVERRIDE = {
    "learning_rate": 0.05,
    "n_estimators": 50,          # ADDITIONAL trees via xgb_model continuation
    "min_child_weight": 10,
    "reg_lambda": 10.0,
    "subsample": 0.8,
}

# A3-cls threshold calibration guards (D14)
A3CLS_MIN_CAL = 10
A3CLS_MIN_POS = 2
A3CLS_DEFAULT_TAU = 0.5

# A3 affine guard
A3_MIN_CAL = 5

E3_PATIENTS_SPEC = {6: 61, 9: 93, 11: 55, 12: 64, 13: 85, 14: 32, 15: 68,
                    16: 64, 17: 93, 22: 98, 23: 83, 25: 82, 32: 50, 40: 27,
                    44: 99, 45: 97, 46: 90, 47: 97, 57: 90, 66: 83}

APPROACHES = ["A0_base", "A1_finetune", "A2_cluster", "A3_calibration"]


# ------------------------------------------------------------------ locked chromosomes
def load_locked_chromosomes():
    """Load both locked Phase-2 chromosomes and decode them.

    Returns dict with reg and cls configs:
      cols (list of int indices + optional 'long_gap_flag'),
      gap_strategy (0..3), params (dict), ratio.
    """
    from phase2_meta_core import MetaContext
    ctx_reg = MetaContext(task="reg")
    ctx_cls = MetaContext(task="cls")
    out = {}
    for task, ctx, fname in (("reg", ctx_reg, "best_chrom_bPSO_PSO.npy"),
                             ("cls", ctx_cls, "best_chrom_Hyb_PSO_cls.npy")):
        arr = np.load(BASE / "results" / "phase2" / fname, allow_pickle=True)
        disc = np.array(arr[0]); cont = np.array(arr[1])
        cols, gap_strategy, params, ratio = ctx.decode(disc, cont)
        out[task] = {"disc": disc, "cont": cont, "cols": cols,
                     "gap_strategy": gap_strategy, "params": params,
                     "ratio": ratio, "ctx": ctx}
    return out


def xsub_from_cols(cols, ctx):
    """Replicates phase2_05_final_eval.xsub_from_cols exactly."""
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


# ------------------------------------------------------------------ patient-centric protocol
def personal_split(rows_p):
    """Temporal P_cal / P_eval split for ONE patient's window rows.

    rows_p : DataFrame slice (windows of one patient), any order —
             it is sorted here by origin_ts.
    Returns (cal_idx, ev_idx) — POSITIONAL indices within rows_p
             (use rows_p.iloc[...] or the positional numpy indices).
    """
    r = rows_p.sort_values("origin_ts", kind="mergesort")
    n = len(r)
    m = int(np.floor(min(P_CAL_MAX, P_CAL_FRAC * n)))
    m = max(m, 1)
    return np.arange(0, m), np.arange(m, n)


def build_personal_splits(w):
    """Full split table for all 66 patients.

    Returns
      splits : dict patient_id(str) -> dict(cal_pos, ev_pos, n_cal, n_eval,
                                            cohort, fold, split_role)
               (positions are relative to the patient's rows sorted by origin_ts)
      table  : DataFrame (one row per patient)
    """
    folds_df = pd.read_csv(BASE / "results" / "phase1" / "patient_splits.csv")
    fold_map = {str(int(r.patient_id)): int(r.cv_fold) for r in folds_df.itertuples()}
    role_map = {str(int(r.patient_id)): r.split_role for r in folds_df.itertuples()}
    nwin_map = {str(int(r.patient_id)): int(r.n_windows) for r in folds_df.itertuples()}

    splits, rows = {}, []
    for p, g in w.groupby("patient_id", sort=True):
        p = str(int(p))
        cal_pos, ev_pos = personal_split(g.sort_values("origin_ts", kind="mergesort"))
        n_cal, n_eval = int(len(cal_pos)), int(len(ev_pos))
        cohort = "E3" if nwin_map[p] < E3_MAX_WINDOWS else "non-E3"
        splits[p] = {"cal_pos": cal_pos, "ev_pos": ev_pos,
                     "n_cal": n_cal, "n_eval": n_eval,
                     "cohort": cohort, "fold": fold_map[p],
                     "split_role": role_map[p]}
        rows.append({"patient_id": int(p), "n_windows": nwin_map[p],
                     "n_cal": n_cal, "n_eval": n_eval,
                     "cohort": cohort, "fold": fold_map[p],
                     "split_role": role_map[p],
                     "eligible": n_eval >= P_EVAL_MIN})
    return splits, pd.DataFrame(rows)


# ------------------------------------------------------------------ patient P_cal profiles (D13/D15)
def glucose_events():
    """Cleaned glucose series (same filter as phase2_05 slot_naive)."""
    ev = pd.read_csv(BASE / "data" / "processed" / "events_clean.csv")
    ev["ts"] = pd.to_datetime(ev["datetime"])
    glu = ev[(ev["category"] == "glucose") & ev["value_num"].notna()].copy()
    glu["censor"] = glu["censor"].fillna("")
    glu = glu[glu["censor"] == ""].copy()
    return glu


def patient_profiles(w, splits, glu=None):
    """Behavioral profile per patient computed ONLY from P_cal (D13).

    Features (6 dims, all defined for every patient -> D15):
      hypo_rate   : mean(y_hypo_next) over P_cal windows
      g_mean      : mean(g_now)
      g_std       : std(g_now)
      read_freq   : mean(read_per_day_7d)
      insulin_tot : mean(ins_u_0_2h+ins_u_2_6h+ins_u_6_12h+ins_u_12_24h)
      paper_rate  : share of fictitious_slot glucose events <= last P_cal origin
    Returns DataFrame (patient_id, 6 features, n_cal).
    """
    if glu is None:
        glu = glucose_events()
    glu = glu.sort_values(["patient_id", "ts"], kind="mergesort")
    rows = []
    ins_cols = ["ins_u_0_2h", "ins_u_2_6h", "ins_u_6_12h", "ins_u_12_24h"]
    for p, g in w.groupby("patient_id", sort=True):
        p = str(int(p))
        g = g.sort_values("origin_ts", kind="mergesort").reset_index(drop=True)
        cal = g.iloc[splits[p]["cal_pos"]]
        last_cal_origin = cal["origin_ts"].iloc[-1]
        ge = glu[(glu["patient_id"].astype(str) == p) & (glu["ts"] <= last_cal_origin)]
        paper_rate = float(ge["fictitious_slot"].astype(bool).mean()) if len(ge) else 0.0
        ins_tot = cal[ins_cols].sum(axis=1)
        rows.append({
            "patient_id": int(p),
            "hypo_rate": float(pd.to_numeric(cal["y_hypo_next"], errors="coerce").fillna(0).mean()),
            "g_mean": float(pd.to_numeric(cal["g_now"], errors="coerce").mean()),
            "g_std": float(pd.to_numeric(cal["g_now"], errors="coerce").std(ddof=0)),
            "read_freq": float(pd.to_numeric(cal["read_per_day_7d"], errors="coerce").mean()),
            "insulin_tot": float(pd.to_numeric(ins_tot, errors="coerce").fillna(0).mean()),
            "paper_rate": paper_rate,
            "n_cal": int(len(cal)),
        })
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ fold-out row sets (D11)
def foldout_rowsets(w, splits):
    """Compute training row sets for every scenario.

    Returns dict:
      'reg_bases'  : {k: global row indices}  k=1..5  (train_cv minus fold k)
      'cls_bases'  : same (identical rows; kept separate for clarity)
      'G_full'     : all train_cv rows (base for TEST patients)
      'cluster'    : {(cluster_label, scenario): row indices}
                     scenario = fold k of target patient (1..5) or 0 (test)
    """
    train_all = (w["split_role"] == "train_cv").values
    cv = w["cv_fold"].values
    pid = w["patient_id"].astype(int).values
    bases = {}
    for k in range(1, 6):
        bases[k] = np.where(train_all & (cv != k) & (cv != 0))[0]
    G_full = np.where(train_all)[0]
    return {"bases": bases, "G_full": G_full}


def cluster_rowsets(w, cluster_labels, splits):
    """Row sets per (cluster, scenario). scenario = target patient's fold (1..5) or 0 (test).

    For scenario k: members = train_cv patients in cluster with fold != k.
    For scenario 0: all train_cv members (test patients are in no fold).
    """
    pid_arr = w["patient_id"].astype(int).values
    cv_arr = w["cv_fold"].values
    pid2cl = {int(p): int(c) for p, c in cluster_labels.items()}
    train_patients = sorted(set(pid_arr[w["split_role"].values == "train_cv"]))
    out = {}
    for c in sorted(set(cluster_labels.values())):
        members_c = [p for p in train_patients if pid2cl.get(p) == c]
        for k in list(range(1, 6)) + [0]:
            if k == 0:
                mem = members_c
            else:
                mem = [p for p in members_c
                       if int(cv_arr[pid_arr == p][0]) != k]
            rows = np.where(np.isin(pid_arr, mem))[0] if mem else np.array([], dtype=int)
            out[(c, k)] = rows
    return out


# ------------------------------------------------------------------ model fitting (Phase-2 conventions)
def fit_reg_model(ctx, Xsub, rows, y_reg, seed=SEED, params=None,
                  gap_strategy=None, xgb_model=None):
    """XGBRegressor with the exact Phase-2 conventions."""
    import xgboost as xgb
    p = dict(params) if params else {}
    m = xgb.XGBRegressor(
        n_estimators=p.get("n_estimators", 300), max_depth=p.get("max_depth", 8),
        learning_rate=p.get("learning_rate", 0.02436),
        subsample=p.get("subsample", 0.6),
        colsample_bytree=p.get("colsample_bytree", 0.98368),
        min_child_weight=p.get("min_child_weight", 1),
        reg_lambda=p.get("reg_lambda", 7.6887),
        objective="reg:squarederror", tree_method="hist",
        random_state=seed, n_jobs=2)
    sw = None
    if gap_strategy == 2:
        sw = ctx.sample_weights_g2[rows]
    fit_kwargs = {}
    if sw is not None:
        fit_kwargs["sample_weight"] = sw
    if xgb_model is not None:
        fit_kwargs["xgb_model"] = xgb_model
    m.fit(Xsub[rows], y_reg[rows], **fit_kwargs)
    return m


def fit_cls_model(ctx, Xsub, rows, y_cls, seed=SEED, params=None,
                  gap_strategy=None, xgb_model=None):
    """XGBClassifier with the exact Phase-2 conventions (scale_pos_weight on own train set)."""
    import xgboost as xgb
    p = dict(params) if params else {}
    n_pos = int(y_cls[rows].sum())
    n_neg = int((y_cls[rows] == 0).sum())
    spw = n_neg / max(n_pos, 1)
    m = xgb.XGBClassifier(
        n_estimators=p.get("n_estimators", 148), max_depth=p.get("max_depth", 6),
        learning_rate=p.get("learning_rate", 0.03522),
        subsample=p.get("subsample", 0.6175),
        colsample_bytree=p.get("colsample_bytree", 0.86788),
        min_child_weight=p.get("min_child_weight", 10),
        reg_lambda=p.get("reg_lambda", 1.01304),
        objective="binary:logistic", tree_method="hist",
        random_state=seed, n_jobs=2, scale_pos_weight=spw)
    sw = None
    if gap_strategy == 2:
        sw = ctx.sample_weights_g2[rows]
    fit_kwargs = {}
    if sw is not None:
        fit_kwargs["sample_weight"] = sw
    if xgb_model is not None:
        fit_kwargs["xgb_model"] = xgb_model
    m.fit(Xsub[rows], y_cls[rows], **fit_kwargs)
    return m


# ------------------------------------------------------------------ A3 helpers
def fit_affine(y_cal, pred_cal):
    """A3: patient-specific affine calibration. Returns (a, b, guarded)."""
    y = np.asarray(y_cal, float); x = np.asarray(pred_cal, float)
    ok = ~(np.isnan(y) | np.isnan(x))
    y, x = y[ok], x[ok]
    if len(y) < A3_MIN_CAL or np.std(x) < 1e-9:
        return 1.0, 0.0, True
    A = np.vstack([x, np.ones_like(x)]).T
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    a, b = float(coef[0]), float(coef[1])
    if not np.isfinite(a) or not np.isfinite(b):
        return 1.0, 0.0, True
    return a, b, False


def fit_threshold_youden(y_cal, score_cal):
    """A3-cls: per-patient threshold via Youden's J on P_cal (D14 guards).
    Returns (tau, guarded, j_best)."""
    y = np.asarray(y_cal, int); s = np.asarray(score_cal, float)
    if len(y) < A3CLS_MIN_CAL or int(y.sum()) < A3CLS_MIN_POS:
        return A3CLS_DEFAULT_TAU, True, 0.0
    order = np.argsort(s)
    ys, ss = y[order], s[order]
    cand = np.unique(ss)
    taus = np.concatenate([[cand[0] - 1e-6], (cand[:-1] + cand[1:]) / 2.0, [cand[-1] + 1e-6]])
    best_j, best_t = -np.inf, A3CLS_DEFAULT_TAU
    npos = int(ys.sum()); nneg = int(len(ys) - npos)
    for t in taus:
        pred = ss >= t
        tp = int(((ys == 1) & pred).sum()); fp = int(((ys == 0) & pred).sum())
        tpr = tp / max(npos, 1); fpr = fp / max(nneg, 1)
        j = tpr - fpr
        if j > best_j:
            best_j, best_t = j, float(t)
    if best_j <= 0:
        return A3CLS_DEFAULT_TAU, True, float(best_j)
    return best_t, False, float(best_j)


# ------------------------------------------------------------------ misc
def patient_id_array(w):
    return w["patient_id"].astype(int).values


def write_json(obj, path):
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=str))
