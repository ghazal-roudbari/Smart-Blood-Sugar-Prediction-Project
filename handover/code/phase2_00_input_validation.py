#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
PHASE 2 - STEP 2.0: Input validation.

Goal: confirm that every Phase 1 artifact fed into Phase 2 is intact and
consistent with the locked Phase 1 numbers BEFORE any modelling begins.
If anything mismatches, we STOP and report (per roadmap doc 04, step 2.0).

Inputs (read-only):
  data/processed/windows.csv
  data/processed/feature_dictionary.csv
  results/phase1/patient_splits.csv
  results/phase1/windows_summary.json

Output:
  results/phase2/input_validation.txt
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path("/home/z/my-project/work/handover")
DATA = BASE / "data" / "processed"
RES1 = BASE / "results" / "phase1"
OUT = BASE / "results" / "phase2"
OUT.mkdir(parents=True, exist_ok=True)

# ---- expected locked numbers from Phase 1 (source of truth: windows_summary.json) ----
EXP = {
    "n_windows": 11975,
    "n_patients": 66,
    "n_cols_windows": 43,
    "band_counts": {"standard": 7010, "long": 4853, "short": 112},
    "test_patients": 13,
    "train_patients": 53,
    "test_windows": 2483,
    "train_windows": 9492,
    "fold_counts": {1: 11, 2: 11, 3: 11, 4: 10, 5: 10},  # patient counts per fold
    "hypo_prevalence_pct": 10.86,
    "severe_prevalence_pct": 5.24,
    "dt_next_median_min": 360.0,
    "n_model_features": 34,
    "h30_pairs": 13,
    "h60_pairs": 65,
}

GLUCOSE_CODES = {48, 57, 58, 59, 60, 61, 62, 63, 64}

checks = []  # (status, name, detail)


def check(name, cond, detail=""):
    checks.append(("OK" if cond else "FAIL", name, detail))


# --------------------------------------------------------------- load
w = pd.read_csv(DATA / "windows.csv", low_memory=False)
splits = pd.read_csv(RES1 / "patient_splits.csv")
summ = json.loads((RES1 / "windows_summary.json").read_text())
fdict = pd.read_csv(DATA / "feature_dictionary.csv")

lines = []
lines.append("PHASE 2 - STEP 2.0: INPUT VALIDATION")
lines.append("=" * 70)
lines.append(f"windows.csv shape = {w.shape}")
lines.append(f"patient_splits.csv shape = {splits.shape}")
lines.append("")

# --------------------------------------------------------------- A. structural
check("A1 n_windows matches Phase 1", len(w) == EXP["n_windows"],
      f"{len(w)} vs expected {EXP['n_windows']}")
check("A2 n_patients matches Phase 1", w["patient_id"].nunique() == EXP["n_patients"],
      f"{w['patient_id'].nunique()} vs expected {EXP['n_patients']}")
check("A3 windows.csv has 43 columns", w.shape[1] == EXP["n_cols_windows"],
      f"{w.shape[1]} cols")

band_counts = w["band"].value_counts().to_dict()
check("A4 band counts match", band_counts == EXP["band_counts"],
      f"got {band_counts}")

# --------------------------------------------------------------- B. split protocol
test_pat = set(splits.loc[splits["split_role"] == "test", "patient_id"])
train_pat = set(splits.loc[splits["split_role"] == "train_cv", "patient_id"])
check("B1 test patients = 13", len(test_pat) == EXP["test_patients"],
      f"{len(test_pat)}")
check("B2 train_cv patients = 53", len(train_pat) == EXP["train_patients"],
      f"{len(train_pat)}")
check("B3 no patient in both train and test", len(test_pat & train_pat) == 0,
      f"overlap={len(test_pat & train_pat)}")
check("B4 test+train cover all 66 usable patients",
      len(test_pat | train_pat) == EXP["n_patients"],
      f"union={len(test_pat | train_pat)}")

fold_counts = (splits.loc[splits["split_role"] == "train_cv", "cv_fold"]
               .value_counts().sort_index().to_dict())
check("B5 fold patient counts balanced {1:11,2:11,3:11,4:10,5:10}",
      fold_counts == EXP["fold_counts"], f"got {fold_counts}")

# windows per split (from windows.csv itself)
w_test = w[w["split_role"] == "test"]
w_train = w[w["split_role"] == "train_cv"]
check("B6 test windows = 2483", len(w_test) == EXP["test_windows"],
      f"{len(w_test)}")
check("B7 train_cv windows = 9492", len(w_train) == EXP["train_windows"],
      f"{len(w_train)}")
check("B8 windows split_role consistent with splits table",
      set(w["patient_id"]) == set(splits["patient_id"]), "")

# distribution drift guardrails (from QA C7/C8)
gm_train, gm_test = w_train["y_next"].mean(), w_test["y_next"].mean()
hp_train, hp_test = w_train["y_hypo_next"].mean(), w_test["y_hypo_next"].mean()
check("B9 glucose mean train vs test within 15 mg/dL",
      abs(gm_train - gm_test) <= 15,
      f"train={gm_train:.1f}, test={gm_test:.1f}")
check("B10 hypo prevalence train vs test within 5pp",
      abs(hp_train - hp_test) <= 0.05,
      f"train={hp_train*100:.2f}%, test={hp_test*100:.2f}%")

# --------------------------------------------------------------- C. labels & codes
check("C1 y_next in plausible glucose range [10,600]",
      bool(w["y_next"].between(10, 600).all()),
      f"min={w['y_next'].min()}, max={w['y_next'].max()}")
check("C2 y_hypo_next == (y_next<70)",
      bool((w["y_hypo_next"] == (w["y_next"] < 70).astype(int)).all()), "")
check("C3 y_severe_next == (y_next<54)",
      bool((w["y_severe_next"] == (w["y_next"] < 54).astype(int)).all()), "")
check("C4 origin_code is a glucose code",
      bool(w["origin_code"].isin(GLUCOSE_CODES).all()), "")
check("C5 dt_next in [20,1440]",
      bool(w["dt_next"].between(20, 1440).all()),
      f"min={w['dt_next'].min()}, max={w['dt_next'].max()}")

dt_med = float(w["dt_next"].median())
check("C6 dt_next median = 360 min", abs(dt_med - EXP["dt_next_median_min"]) < 1e-6,
      f"median={dt_med}")

hp_all = w["y_hypo_next"].mean() * 100
sv_all = w["y_severe_next"].mean() * 100
check("C7 hypo prevalence ~10.86%", abs(hp_all - EXP["hypo_prevalence_pct"]) < 0.1,
      f"got {hp_all:.2f}%")
check("C8 severe prevalence ~5.24%", abs(sv_all - EXP["severe_prevalence_pct"]) < 0.1,
      f"got {sv_all:.2f}%")

# --------------------------------------------------------------- D. feature matrix preview
# model features = 32 numeric + slot + dt_next = 34
key_cols = {"patient_id", "origin_ts", "origin_code", "y_next", "y_hypo_next",
            "y_severe_next", "band", "split_role", "cv_fold"}
all_cols = set(w.columns)
# numeric model features = everything not a key/protocol/label/slot
numeric_model = sorted([c for c in w.columns
                        if c not in key_cols and c not in ("slot", "dt_next")
                        and pd.api.types.is_numeric_dtype(w[c])])
check("D1 numeric model features = 32", len(numeric_model) == 32,
      f"got {len(numeric_model)}")
has_slot = "slot" in w.columns
has_dt = "dt_next" in w.columns
check("D2 slot categorical feature present", has_slot, "")
check("D3 dt_next feature present", has_dt, "")
n_model = len(numeric_model) + (1 if has_slot else 0) + (1 if has_dt else 0)
check("D4 total model features = 34 (32 numeric + slot + dt_next)",
      n_model == EXP["n_model_features"], f"got {n_model}")

# NaN audit on numeric model features (pt_* expected to have some for low-history patients)
nan_rates = w[numeric_model].isna().mean().sort_values(ascending=False)
high_nan = nan_rates[nan_rates > 0.30]
check("D5 no numeric feature with >30% NaN", len(high_nan) == 0,
      str(high_nan.to_dict()) if len(high_nan) else "")
pt_nan = {c: float(nan_rates.get(c, 0.0)) for c in
          ["pt_med_hist", "pt_std_hist", "pt_hypo_rate_hist", "pt_n_hist"]}

# slot cardinality (for one-hot sizing)
slot_vals = sorted(w["slot"].astype(str).unique())
check("D6 slot has expected glucose-slot categories",
      set(slot_vals) <= {"pre_breakfast", "post_breakfast", "pre_lunch",
                         "post_lunch", "pre_supper", "post_supper",
                         "pre_snack", "unspecified"},
      f"got {slot_vals}")

# --------------------------------------------------------------- E. summary file cross-check
check("E1 summary n_windows matches file", summ["n_windows"] == len(w),
      f"{summ['n_windows']} vs {len(w)}")
check("E2 summary band_counts match file",
      summ["band_counts"] == band_counts, "")
check("E3 summary split test windows matches",
      summ["split_summary"]["test"]["windows"] == len(w_test), "")
check("E4 summary split train windows matches",
      summ["split_summary"]["train_cv"]["windows"] == len(w_train), "")
check("E5 summary h30/h60 pairs match", summ["h30_matched_pairs"] == EXP["h30_pairs"]
      and summ["h60_matched_pairs"] == EXP["h60_pairs"],
      f"h30={summ['h30_matched_pairs']}, h60={summ['h60_matched_pairs']}")
check("E6 feature_dictionary non-empty (>=20 rows)", len(fdict) >= 20,
      f"{len(fdict)} rows")

# --------------------------------------------------------------- report
n_ok = sum(1 for s, _, _ in checks if s == "OK")
n_fail = sum(1 for s, _, _ in checks if s == "FAIL")

lines.append("--- RESULTS ---")
for s, name, detail in checks:
    tag = "[OK]" if s == "OK" else "[XX]"
    lines.append(f"  {tag} {name}" + (f" :: {detail}" if detail else ""))
lines.append("")
lines.append("--- KEY NUMBERS (for Phase 2 reference) ---")
lines.append(f"  windows={len(w)}  patients={w['patient_id'].nunique()}  "
             f"model_features={n_model} (32 numeric + slot[{len(slot_vals)}] + dt_next)")
lines.append(f"  bands: {band_counts}")
lines.append(f"  test: {len(test_pat)} patients / {len(w_test)} windows "
             f"(glucose_mean={gm_test:.1f}, hypo={hp_test*100:.2f}%)")
lines.append(f"  train_cv: {len(train_pat)} patients / {len(w_train)} windows "
             f"(glucose_mean={gm_train:.1f}, hypo={hp_train*100:.2f}%)")
lines.append(f"  folds (patient counts): {fold_counts}")
lines.append(f"  hypo prevalence overall: {hp_all:.2f}%  severe: {sv_all:.2f}%")
lines.append(f"  dt_next: median={dt_med:.0f} min, p25={w['dt_next'].quantile(0.25):.0f}, "
             f"p75={w['dt_next'].quantile(0.75):.0f}")
lines.append(f"  pt_* NaN rates: " + ", ".join(f"{k}={v*100:.1f}%" for k, v in pt_nan.items()))
lines.append(f"  top NaN numeric features: " +
             ", ".join(f"{c}={r*100:.1f}%" for c, r in nan_rates.head(5).items()))
lines.append(f"  slot one-hot will yield {len(slot_vals)-1} dummy columns (drop_first) -> "
             f"X total = {len(numeric_model) + len(slot_vals) - 1 + 1} columns")
lines.append("")
lines.append(f"TOTAL: {n_ok} passed, {n_fail} failed")
if n_fail == 0:
    lines.append("VERDICT: inputs validated -> safe to proceed to step 2.1")
else:
    lines.append("VERDICT: MISMATCH DETECTED -> STOP and report to user before continuing")

(OUT / "input_validation.txt").write_text("\n".join(lines))
print("\n".join(lines))
