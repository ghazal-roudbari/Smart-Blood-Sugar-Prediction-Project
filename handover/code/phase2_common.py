#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
phase2_common.py — shared, locked definitions for Phase 2.

Every phase2 step imports from this module so that the feature matrix,
the CV folds, the train/test split and the metric functions have ONE
authoritative definition. This prevents drift between baselines, XGBoost,
the metaheuristics and the final evaluation.

Conventions enforced here (from roadmap doc 04 + standards doc 03):
  * Model features = 32 numeric + slot (one-hot, drop_first, 7 dummies) + dt_next = 40 cols.
  * Key/label/protocol columns NEVER enter X.
  * Folds are READ from the cv_fold column of windows.csv (never re-derived).
  * test patients (cv_fold==0) never participate in CV.
  * Imputation/scaling for LINEAR models is fit per-fold inside an sklearn Pipeline
    (no fold leakage). XGBoost handles NaN natively, so it uses raw features.
  * seed = 42 globally.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import (roc_auc_score, f1_score, recall_score,
                             precision_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# ------------------------------------------------------------------ paths
# BASE points to the extracted handover package root. Updated for the new
# sandbox on 2026-12-15 (was: /home/z/my-project/handover_pkg). All phase2/3
# scripts read from this single constant.
BASE = Path("/home/z/my-project/work/handover")
DATA = BASE / "data" / "processed"
RES1 = BASE / "results" / "phase1"
OUT = BASE / "results" / "phase2"
OUT.mkdir(parents=True, exist_ok=True)

SEED = 42

# columns that must NEVER enter the model matrix
EXCLUDE_COLS = {
    "patient_id", "origin_ts", "origin_code",
    "y_next", "y_hypo_next", "y_severe_next",
    "band", "split_role", "cv_fold",
}

# slot categories (fixed alphabetical order; drop_first drops 'post_breakfast')
SLOT_CATS = ["post_breakfast", "post_lunch", "post_supper",
             "pre_breakfast", "pre_lunch", "pre_snack",
             "pre_supper", "unspecified"]

BANDS = ["short", "standard", "long"]


# ------------------------------------------------------------------ data
def load_windows():
    """Load windows.csv with origin_ts parsed to datetime."""
    w = pd.read_csv(DATA / "windows.csv", low_memory=False)
    w["origin_ts"] = pd.to_datetime(w["origin_ts"])
    return w


def build_feature_matrix(w):
    """Build the model feature matrix X.

    Returns
    -------
    X : pd.DataFrame  (n_windows x 40)
    feature_names : list[str]
    numeric_features : list[str]   (32 numeric model features, original order)
    slot_dummy_features : list[str] (7 one-hot slot columns)
    dt_feature : str               ('dt_next')

    Numeric features keep their NaN (XGBoost-native). Linear models impute
    in-fold via make_linear_preproc().
    """
    numeric_features = [c for c in w.columns
                        if c not in EXCLUDE_COLS
                        and c not in ("slot", "dt_next")
                        and pd.api.types.is_numeric_dtype(w[c])]
    assert len(numeric_features) == 32, \
        f"expected 32 numeric features, got {len(numeric_features)}"

    X = w[numeric_features].copy()

    slot = pd.Categorical(w["slot"], categories=SLOT_CATS)
    dummies = pd.get_dummies(slot, prefix="slot", drop_first=True).astype(float)
    slot_dummy_features = list(dummies.columns)
    assert len(slot_dummy_features) == 7

    X = pd.concat([X, dummies, w[["dt_next"]].copy()], axis=1)
    feature_names = list(X.columns)
    assert len(feature_names) == 40, f"expected 40 features, got {len(feature_names)}"
    return X, feature_names, numeric_features, slot_dummy_features, "dt_next"


# ------------------------------------------------------------------ protocol
def make_linear_preproc():
    """Per-fold preprocessing for linear models: median impute + standard scale.
    Fit only on the training fold (inside an sklearn Pipeline)."""
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])


def get_folds(w):
    """Return list of (fold_id, train_idx, val_idx).

    Group = patient_id. For fold k in 1..5: validation = cv_fold==k,
    training = the other train_cv folds. Test patients (cv_fold==0) never appear.
    """
    folds = []
    train_all = (w["split_role"] == "train_cv").values
    cv = w["cv_fold"].values
    for k in range(1, 6):
        val_mask = train_all & (cv == k)
        train_mask = train_all & (cv != k) & (cv != 0)
        tr_idx = np.where(train_mask)[0]
        va_idx = np.where(val_mask)[0]
        folds.append((k, tr_idx, va_idx))
    return folds


def get_train_test_split(w):
    """Return (train_idx, test_idx) by split_role. test is touched once at step 2.5."""
    train_mask = (w["split_role"] == "train_cv").values
    test_mask = (w["split_role"] == "test").values
    return np.where(train_mask)[0], np.where(test_mask)[0]


def fold_patient_disjointness(w, folds):
    """Verify no patient appears in both train and val of any fold (leakage guard)."""
    problems = []
    for k, tr, va in folds:
        tr_pat = set(w.iloc[tr]["patient_id"])
        va_pat = set(w.iloc[va]["patient_id"])
        if tr_pat & va_pat:
            problems.append((k, sorted(tr_pat & va_pat)))
    return problems


# ------------------------------------------------------------------ metrics
def rmse(y_true, y_pred):
    return float(np.sqrt(np.mean((np.asarray(y_true) - np.asarray(y_pred)) ** 2)))


def mae(y_true, y_pred):
    return float(np.mean(np.abs(np.asarray(y_true) - np.asarray(y_pred))))


def regression_report(y_true, y_pred, bands):
    """Overall + per-band RMSE/MAE. bands aligned with y_true/y_pred."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    bands = np.asarray(bands)
    rep = {
        "overall": {"rmse": rmse(y_true, y_pred), "mae": mae(y_true, y_pred), "n": int(len(y_true))},
        "per_band": {},
    }
    for b in BANDS:
        m = bands == b
        if m.sum() > 0:
            rep["per_band"][b] = {
                "rmse": rmse(y_true[m], y_pred[m]),
                "mae": mae(y_true[m], y_pred[m]),
                "n": int(m.sum()),
            }
        else:
            rep["per_band"][b] = {"rmse": float("nan"), "mae": float("nan"), "n": 0}
    return rep


def classification_report(y_true, y_score, y_pred, pos_prev=None):
    """AUC, F1, Sensitivity, Specificity for the hypo (<70) task.
    y_score = probability of positive; y_pred = hard label."""
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    y_pred = np.asarray(y_pred)
    out = {}
    try:
        out["auc"] = float(roc_auc_score(y_true, y_score))
    except ValueError:
        out["auc"] = float("nan")  # single class in fold
    out["f1"] = float(f1_score(y_true, y_pred, zero_division=0))
    out["sensitivity"] = float(recall_score(y_true, y_pred, pos_label=1, zero_division=0))
    out["specificity"] = float(recall_score(y_true, y_pred, pos_label=0, zero_division=0))
    out["precision"] = float(precision_score(y_true, y_pred, zero_division=0))
    if pos_prev is not None:
        out["pos_prevalence"] = float(pos_prev)
    return out


def write_json(obj, path):
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=str))
