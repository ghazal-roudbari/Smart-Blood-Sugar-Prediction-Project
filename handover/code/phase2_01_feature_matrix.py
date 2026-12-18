#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
PHASE 2 - STEP 2.1: Feature matrix + evaluation protocol.

Builds the locked feature matrix X (40 cols) via phase2_common, verifies the
in-fold CV protocol (patient-disjoint folds, test isolation), and writes a
machine-readable summary. No model training happens here.

Output:
  results/phase2/feature_matrix_summary.json
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd

from phase2_common import (BASE, load_windows, build_feature_matrix,
                           get_folds, get_train_test_split,
                           fold_patient_disjointness, SEED, BANDS, SLOT_CATS,
                           write_json)

lines = []


def log(s=""):
    lines.append(s)
    print(s)


log("PHASE 2 - STEP 2.1: FEATURE MATRIX + EVALUATION PROTOCOL")
log("=" * 70)

w = load_windows()
X, feature_names, numeric_features, slot_features, dt_feature = build_feature_matrix(w)
y_reg = w["y_next"].astype(float).values
y_cls = w["y_hypo_next"].astype(int).values
bands = w["band"].values

train_idx, test_idx = get_train_test_split(w)
folds = get_folds(w)

log(f"windows: {len(w)}  patients: {w['patient_id'].nunique()}")
log(f"X shape: {X.shape}  (expected 11975 x 40)")
log(f"  numeric features ({len(numeric_features)}): {numeric_features}")
log(f"  slot dummies ({len(slot_features)}): {slot_features}")
log(f"  dt feature: {dt_feature}")
log(f"y_reg (y_next) range: [{y_reg.min()}, {y_reg.max()}]")
log(f"y_cls (y_hypo_next) prevalence: {y_cls.mean()*100:.2f}%")
log("")

# ---- protocol checks
checks = []


def chk(name, cond, detail=""):
    checks.append((bool(cond), name, detail))
    tag = "OK" if cond else "XX"
    log(f"  [{tag}] {name}" + (f" :: {detail}" if detail else ""))


chk("X has 40 columns", X.shape[1] == 40, f"{X.shape[1]}")
chk("feature_names matches X.columns", feature_names == list(X.columns))
chk("numeric features count = 32", len(numeric_features) == 32)
chk("slot dummies count = 7", len(slot_features) == 7)
chk("slot categories fixed (8)", SLOT_CATS == sorted(w["slot"].astype(str).unique()))
chk("drop_first removed 'post_breakfast'", "slot_post_breakfast" not in slot_features)
chk("dt_next is last feature", feature_names[-1] == "dt_next")

# train/test
chk("train_idx size = 9492", len(train_idx) == 9492, f"{len(train_idx)}")
chk("test_idx size = 2483", len(test_idx) == 2483, f"{len(test_idx)}")
chk("train/test disjoint", len(set(train_idx) & set(test_idx)) == 0)
tr_pat = set(w.iloc[train_idx]["patient_id"])
te_pat = set(w.iloc[test_idx]["patient_id"])
chk("train/test patient-disjoint", len(tr_pat & te_pat) == 0,
    f"overlap={len(tr_pat & te_pat)}")
chk("test patients = 13", len(te_pat) == 13)
chk("train patients = 53", len(tr_pat) == 53)

# folds
chk("5 folds", len(folds) == 5)
total_val = sum(len(va) for _, _, va in folds)
chk("fold val windows sum = train_cv (9492)", total_val == 9492, f"sum={total_val}")
problems = fold_patient_disjointness(w, folds)
chk("folds patient-disjoint (no leakage)", len(problems) == 0,
    str(problems) if problems else "")
# test patients never in any fold train/val
all_fold_pat = set()
for _, tr, va in folds:
    all_fold_pat |= set(w.iloc[tr]["patient_id"])
    all_fold_pat |= set(w.iloc[va]["patient_id"])
chk("test patients never in CV folds", len(all_fold_pat & te_pat) == 0,
    f"overlap={len(all_fold_pat & te_pat)}")
chk("CV folds cover exactly the 53 train patients", all_fold_pat == tr_pat)

log("")
log("--- fold sizes (windows / patients) ---")
fold_info = []
for k, tr, va in folds:
    tr_p = w.iloc[tr]["patient_id"].nunique()
    va_p = w.iloc[va]["patient_id"].nunique()
    log(f"  fold {k}: train={len(tr)} win/{tr_p} pat | val={len(va)} win/{va_p} pat")
    fold_info.append({"fold": k, "train_windows": int(len(tr)),
                      "train_patients": int(tr_p), "val_windows": int(len(va)),
                      "val_patients": int(va_p)})

# NaN profile (numeric features keep NaN for XGBoost-native handling)
nan_rates = X[numeric_features].isna().mean().sort_values(ascending=False)
log("")
log("--- numeric NaN profile (top 8) ---")
for c, r in nan_rates.head(8).items():
    log(f"  {c}: {r*100:.2f}%")
n_with_nan = int((nan_rates > 0).sum())
log(f"  numeric features with any NaN: {n_with_nan}/32")

# slot dummy completeness (no NaN — one-hot is complete)
slot_nan = X[slot_features].isna().sum().sum()
log(f"  slot dummy NaN count: {slot_nan} (must be 0)")
chk("slot dummies have zero NaN", slot_nan == 0)

# band distribution within train and test
log("")
log("--- band distribution ---")
band_dist = {}
for role, idx in [("train_cv", train_idx), ("test", test_idx)]:
    vc = w.iloc[idx]["band"].value_counts().to_dict()
    band_dist[role] = {b: int(vc.get(b, 0)) for b in BANDS}
    log(f"  {role}: {band_dist[role]}")

# hypo prevalence per fold (class-balance sanity)
log("")
log("--- hypo prevalence per fold (val) ---")
hypo_per_fold = []
for k, tr, va in folds:
    hp_tr = w.iloc[tr]["y_hypo_next"].mean()
    hp_va = w.iloc[va]["y_hypo_next"].mean()
    log(f"  fold {k}: train hypo={hp_tr*100:.2f}% | val hypo={hp_va*100:.2f}%")
    hypo_per_fold.append({"fold": k, "train_hypo_pct": float(hp_tr*100),
                          "val_hypo_pct": float(hp_va*100)})

n_pass = sum(1 for c, _, _ in checks if c)
n_fail = sum(1 for c, _, _ in checks if not c)
log("")
log(f"TOTAL: {n_pass} passed, {n_fail} failed")

summary = {
    "seed": SEED,
    "n_windows": int(len(w)),
    "n_patients": int(w["patient_id"].nunique()),
    "X_shape": list(X.shape),
    "n_model_features": int(X.shape[1]),
    "numeric_features": numeric_features,
    "slot_dummy_features": slot_features,
    "slot_categories_all": SLOT_CATS,
    "slot_dropped_by_drop_first": "post_breakfast",
    "dt_feature": dt_feature,
    "feature_names": feature_names,
    "train": {"n_windows": int(len(train_idx)), "n_patients": int(len(tr_pat)),
              "patients_sorted": sorted(int(p) for p in tr_pat)},
    "test": {"n_windows": int(len(test_idx)), "n_patients": int(len(te_pat)),
             "patients_sorted": sorted(int(p) for p in te_pat)},
    "folds": fold_info,
    "hypo_prevalence_per_fold": hypo_per_fold,
    "band_distribution": band_dist,
    "numeric_nan_rates_pct": {c: float(r*100) for c, r in nan_rates.items()},
    "n_numeric_features_with_nan": n_with_nan,
    "checks": [{"name": n, "passed": c, "detail": d} for c, n, d in checks],
    "n_passed": n_pass,
    "n_failed": n_fail,
    "verdict": "feature matrix + protocol locked -> ready for step 2.2"
               if n_fail == 0 else "MISMATCH -> stop",
}
write_json(summary, BASE / "results" / "phase2" / "feature_matrix_summary.json")
log("")
log(f"written: results/phase2/feature_matrix_summary.json")
