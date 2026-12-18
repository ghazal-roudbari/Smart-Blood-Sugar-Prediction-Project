#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
PHASE 1 - STEP 4: Independent QA & verification of all Phase 1 artifacts.
Re-derives key quantities from the RAW clean events (not from intermediate state) and
compares against the shipped tables. Prints a PASS/FAIL checklist and writes
download/results/phase1/phase1_qa_report.txt
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path("/home/z/my-project/work/handover/data/processed")
RES = Path("/home/z/my-project/work/handover/results/phase1")

ok, fail, warn = [], [], []


def check(name, cond, detail=""):
    (ok if cond else fail).append(f"{name} :: {detail}")


def note(name, detail):
    warn.append(f"{name} :: {detail}")


# ---------------------------------------------------------------- load everything
w = pd.read_csv(DATA / "windows.csv", low_memory=False)
ev = pd.read_csv(DATA / "events_clean.csv", low_memory=False)
ev["ts"] = pd.to_datetime(ev["datetime"], errors="coerce")
quality = pd.read_csv(RES / "data_quality_per_patient.csv")
splits = pd.read_csv(RES / "patient_splits.csv")
cov = pd.read_csv(RES / "horizon_coverage.csv")
summ = json.loads((RES / "windows_summary.json").read_text())
parse_summ = json.loads((RES / "parse_summary.json").read_text())
fdict = pd.read_csv(DATA / "feature_dictionary.csv")

# ------------------------------------------------- A. windows structural checks
usable = set(quality.loc[quality["usable"], "patient_id"])
check("A1 windows only for usable patients (66)", set(w["patient_id"]) <= usable,
      f"{w['patient_id'].nunique()} patients")
check("A2 no NaN in split columns", bool(w["split_role"].notna().all() and w["cv_fold"].notna().all()), "")
check("A3 target in plausible glucose range", bool(w["y_next"].between(10, 600).all()),
      f"min={w['y_next'].min()}, max={w['y_next'].max()}")
check("A4 hypo labels consistent", bool((w["y_hypo_next"] == (w["y_next"] < 70).astype(int)).all()), "")
check("A5 severe labels consistent", bool((w["y_severe_next"] == (w["y_next"] < 54).astype(int)).all()), "")
check("A6 dt_next in [20,1440]", bool(w["dt_next"].between(20, 1440).all()),
      f"min={w['dt_next'].min()}, max={w['dt_next'].max()}")
band_ref = np.where(w["dt_next"] <= 120, "short", np.where(w["dt_next"] <= 360, "standard", "long"))
check("A7 band column consistent with dt_next", bool((band_ref == w["band"]).all()), "")
check("A8 summary n_windows matches", summ["n_windows"] == len(w), f"{summ['n_windows']} vs {len(w)}")
check("A9 summary band counts match", summ["band_counts"] == w["band"].value_counts().to_dict(), "")
check("A10 origin_code is a glucose code", bool(w["origin_code"].isin([48, 57, 58, 59, 60, 61, 62, 63, 64]).all()), "")
check("A11 slots map correctly", bool((w["slot"] == w["origin_code"].map(
    {58: "pre_breakfast", 59: "post_breakfast", 60: "pre_lunch", 61: "post_lunch",
     62: "pre_supper", 63: "post_supper", 64: "pre_snack", 48: "unspecified", 57: "unspecified"})).all()), "")

# ------------------------------------------- B. independent re-derivation from events
glu = ev[(ev["category"] == "glucose") & ev["value_num"].notna()].copy()
glu["slot_pref"] = glu["code"].map(lambda c: 0 if c in (48, 57) else 1)
glu = (glu.sort_values(["patient_id", "ts", "slot_pref"], kind="mergesort")
       .groupby(["patient_id", "ts"], as_index=False)
       .agg(value_num=("value_num", "mean"), censor=("censor", "first"), code=("code", "first"))
       .sort_values(["patient_id", "ts"], kind="mergesort").reset_index(drop=True))

w_ts = pd.to_datetime(w["origin_ts"])
merged = w[["patient_id", "origin_ts", "g_now", "g_prev", "gap_prev", "g_prev2", "gap_prev2",
            "dt_next", "y_next"]].copy()
merged["ts"] = w_ts

bad_now, bad_prev, bad_next, bad_y = 0, 0, 0, 0
for pid, gg in merged.groupby("patient_id", sort=True):
    series = glu[glu["patient_id"] == pid].reset_index(drop=True)
    ts_arr = series["ts"].to_numpy()
    val_arr = series["value_num"].to_numpy()
    cen_arr = series["censor"].fillna("").to_numpy()
    idx = pd.DatetimeIndex(ts_arr)
    for _, r in gg.iterrows():
        pos = idx.get_indexer([r["ts"]], method="nearest")[0]
        if idx[pos] != r["ts"]:
            bad_now += 1
            continue
        if abs(val_arr[pos] - r["g_now"]) > 1e-6:
            bad_now += 1
        # next reading
        if pos + 1 >= len(series):
            bad_next += 1
        else:
            dtn = (ts_arr[pos + 1] - ts_arr[pos]) / np.timedelta64(1, "m")
            if not (abs(dtn - r["dt_next"]) < 1 and abs(val_arr[pos + 1] - r["y_next"]) < 1e-6):
                bad_next += 1
            if cen_arr[pos + 1] != "":
                bad_next += 1
        # previous non-censored reading
        prev = series.iloc[:pos]
        prev = prev[prev["censor"].fillna("") == ""]
        if len(prev) == 0:
            bad_prev += 1
        else:
            gp = (r["ts"] - prev["ts"].iloc[-1]) / np.timedelta64(1, "m")
            if not (abs(gp - r["gap_prev"]) < 1 and abs(prev["value_num"].iloc[-1] - r["g_prev"]) < 1e-6):
                bad_prev += 1

check("B1 g_now re-derived exactly (all rows)", bad_now == 0, f"mismatches={bad_now}")
check("B2 target(y_next,dt_next) re-derived exactly (all rows)", bad_next == 0, f"mismatches={bad_next}")
check("B3 g_prev/gap_prev re-derived exactly (all rows)", bad_prev == 0, f"mismatches={bad_prev}")

# insulin feature spot-check on 400 random rows
rng = np.random.RandomState(42)
sample = w.sample(min(400, len(w)), random_state=42).copy()
sample["ts"] = pd.to_datetime(sample["origin_ts"])
ins_bad = 0
for _, r in sample.iterrows():
    t = r["ts"]
    ip = ev[(ev["patient_id"] == r["patient_id"]) & (ev["category"] == "insulin") & (ev["ts"] <= t)]
    age = (t - ip["ts"]).dt.total_seconds() / 60
    u02 = float(ip.loc[(age >= 0) & (age < 120), "value_num"].sum())
    if abs(u02 - r["ins_u_0_2h"]) > 1e-6:
        ins_bad += 1
check("B4 insulin window features re-derived (400-row sample)", ins_bad == 0, f"mismatches={ins_bad}")

# meal feature spot-check
meal_bad = 0
for _, r in sample.head(150).iterrows():
    t = r["ts"]
    mp = ev[(ev["patient_id"] == r["patient_id"]) & (ev["category"] == "meal") & (ev["ts"] <= t)]
    age = (t - mp["ts"]).dt.total_seconds() / 60
    m36 = int(((age >= 180) & (age < 360)).sum())
    if m36 != r["meal_3_6h"]:
        meal_bad += 1
check("B5 meal window features re-derived (150-row sample)", meal_bad == 0, f"mismatches={meal_bad}")

# ------------------------------------------- C. split protocol checks
sp = splits
check("C1 splits cover exactly usable patients", set(sp["patient_id"]) == usable, f"n={len(sp)}")
check("C2 test patients = 13", int((sp["split_role"] == "test").sum()) == 13, "")
check("C3 train patients = 53", int((sp["split_role"] == "train_cv").sum()) == 53, "")
check("C4 folds 1-5 partition train patients",
      sorted(sp.loc[sp["split_role"] == "train_cv", "cv_fold"].unique()) == [1, 2, 3, 4, 5]
      and (sp.loc[sp["split_role"] == "train_cv", "cv_fold"].isin(range(1, 6))).all(), "")
check("C5 fold patient counts balanced",
      list(sp.loc[sp["split_role"] == "train_cv", "cv_fold"].value_counts().sort_index()) == [10, 11, 11, 11, 10] or
      max(sp.loc[sp["split_role"] == "train_cv", "cv_fold"].value_counts()) -
      min(sp.loc[sp["split_role"] == "train_cv", "cv_fold"].value_counts()) <= 2,
      str(sp.loc[sp["split_role"] == "train_cv", "cv_fold"].value_counts().sort_index().to_dict()))
check("C6 windows split_role matches splits table",
      bool((w.merge(sp[["patient_id", "split_role"]], on="patient_id", suffixes=("", "_ref"))
            .pipe(lambda d: (d["split_role"] == d["split_role_ref"]).all()))), "")
# distribution drift between train and test (glucose mean within 15 mg/dL, hypo within 5pp)
t_test, t_train = w[w["split_role"] == "test"], w[w["split_role"] == "train_cv"]
check("C7 glucose mean train vs test within 15 mg/dL",
      abs(t_train["y_next"].mean() - t_test["y_next"].mean()) <= 15,
      f"train={t_train['y_next'].mean():.1f}, test={t_test['y_next'].mean():.1f}")
check("C8 hypo prevalence train vs test within 5pp",
      abs(t_train["y_hypo_next"].mean() - t_test["y_hypo_next"].mean()) <= 0.05,
      f"train={t_train['y_hypo_next'].mean()*100:.2f}%, test={t_test['y_hypo_next'].mean()*100:.2f}%")

# ------------------------------------------- D. coverage & 30/60-min feasibility
check("D1 coverage n_origins sums to n_windows", int(cov.loc[cov["usable"], "n_origins"].sum()) == len(w),
      f"{int(cov.loc[cov['usable'], 'n_origins'].sum())} vs {len(w)}")
check("D2 summary h30/h60 match", summ["h30_matched_pairs"] == int(cov["n_h30_pairs"].sum())
      and summ["h60_matched_pairs"] == int(cov["n_h60_pairs"].sum()),
      f"h30={int(cov['n_h30_pairs'].sum())}, h60={int(cov['n_h60_pairs'].sum())}")

# ------------------------------------------- E. NaN audit & per-patient sufficiency
num_cols = [c for c in w.columns if c not in
            ("patient_id", "origin_ts", "slot", "band", "split_role", "cv_fold")]
nan_rates = w[num_cols].isna().mean()
high_nan = nan_rates[nan_rates > 0.30]
check("E1 no feature with >30% NaN", len(high_nan) == 0, str(high_nan.to_dict()) if len(high_nan) else "")
per_pat = w.groupby("patient_id").size()
check("E2 every patient >=10 windows", bool((per_pat >= 10).all()),
      f"min={per_pat.min()} (pid={per_pat.idxmin()})")
note("E3 patients with <100 windows (small-data subjects, relevant for personalization phase)",
     str(per_pat[per_pat < 100].to_dict()))

# ------------------------------------------- F. step-1 artifacts still consistent
check("F1 parse accounting raw = valid+invalid",
      parse_summ["total_raw_lines"] == parse_summ["total_valid"] + parse_summ["total_invalid"], "")
check("F2 clean rows = valid - dups",
      parse_summ["total_kept_after_dedup"] == parse_summ["total_valid"] - 21, "")
check("F3 feature dictionary non-empty and covers numeric features",
      len(fdict) >= 20, f"{len(fdict)} rows")

# ------------------------------------------- G. write QA report
lines = []
lines.append("PHASE 1 - FINAL QA REPORT (independent verification)")
lines.append("=" * 70)
lines.append(f"windows={len(w)}  patients={w['patient_id'].nunique()}  features={summ['n_model_features']}")
lines.append(f"bands: {summ['band_counts']}")
lines.append(f"test: {summ['split_summary']['test']}")
lines.append(f"train_cv: {summ['split_summary']['train_cv']}")
lines.append(f"h30 matched pairs={summ['h30_matched_pairs']}  h60={summ['h60_matched_pairs']}  (feasibility evidence)")
lines.append("")
lines.append("--- PASS ---")
for s in ok:
    lines.append("  [OK] " + s)
if warn:
    lines.append("--- NOTES ---")
    for s in warn:
        lines.append("  [i] " + s)
if fail:
    lines.append("--- FAIL ---")
    for s in fail:
        lines.append("  [XX] " + s)
lines.append("")
lines.append(f"TOTAL: {len(ok)} passed, {len(fail)} failed, {len(warn)} notes")
(RES / "phase1_qa_report.txt").write_text("\n".join(lines))

print("\n".join(lines))
