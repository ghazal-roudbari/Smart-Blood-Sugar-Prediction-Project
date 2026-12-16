# -*- coding: utf-8 -*-
"""Deep inspection of UCI dataset 34 (AIM'94 Diabetes) - no model code, pure analysis."""
import os, io
import numpy as np
import pandas as pd
from datetime import datetime

ROOT = "/home/z/my-project/download/data/uci34_diabetes/Diabetes-Data"
OUT  = "/home/z/my-project/download/results"
os.makedirs(OUT, exist_ok=True)

CODE_NAMES = {
    33: "Regular insulin dose", 34: "NPH insulin dose", 35: "Ultralente insulin dose",
    48: "Unspecified glucose", 57: "Unspecified glucose", 58: "Pre-breakfast glucose",
    59: "Post-breakfast glucose", 60: "Pre-lunch glucose", 61: "Post-lunch glucose",
    62: "Pre-supper glucose", 63: "Post-supper glucose", 64: "Pre-snack glucose",
    65: "Hypoglycemic symptoms", 66: "Typical meal", 67: "More-than-usual meal",
    68: "Less-than-usual meal", 69: "Typical exercise", 70: "More-than-usual exercise",
    71: "Less-than-usual exercise", 72: "Special event",
}
GLU_CODES = [48, 57, 58, 59, 60, 61, 62, 63, 64]
INS_CODES = [33, 34, 35]
MEAL_CODES = [66, 67, 68]
EXE_CODES = [69, 70, 71]

rows, code_counter, bad_lines_total, bad_examples = [], {}, 0, []
all_glucose = []
all_intervals = []
dates_min, dates_max = [], []

for fn in sorted(os.listdir(ROOT)):
    if not fn.startswith("data-"):
        continue
    pid = int(fn.split("-")[1])
    n_ev = n_bad = 0
    g_vals, g_times = [], []
    c_ins = c_meal = c_exe = c_hypo_sym = 0
    first_date = last_date = None
    with open(os.path.join(ROOT, fn), encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line.strip():
                continue
            parts = line.split("\t")
            if len(parts) != 4:
                n_bad += 1
                if len(bad_examples) < 15: bad_examples.append((fn, line))
                continue
            d, t, c, v = parts
            n_ev += 1
            # date
            try:
                date = datetime.strptime(d, "%m-%d-%Y")
                if first_date is None: first_date = date
                last_date = date
            except Exception:
                n_bad += 1
                if len(bad_examples) < 15: bad_examples.append((fn, line))
                date = None
            # code
            try:
                code = int(c)
            except Exception:
                n_bad += 1
                if len(bad_examples) < 15: bad_examples.append((fn, line))
                continue
            code_counter[code] = code_counter.get(code, 0) + 1
            # value
            try:
                val = float(v)
            except Exception:
                val = np.nan
                if len(bad_examples) < 15 and "???" in v or "0" == v.strip('"')[:1] and '?' in v:
                    bad_examples.append((fn, line))
            if code in GLU_CODES and val == val and 0 < val <= 500:
                g_vals.append(val)
                all_glucose.append(val)
                if date is not None:
                    try:
                        hh, mm = t.split(":")
                        ts = date.replace(hour=int(hh), minute=int(mm))
                        g_times.append(ts)
                    except Exception:
                        pass
            if code in INS_CODES and val == val: c_ins += 1
            if code in MEAL_CODES: c_meal += 1
            if code in EXE_CODES: c_exe += 1
            if code == 65: c_hypo_sym += 1
    span = (last_date - first_date).days + 1 if (first_date and last_date) else np.nan
    g_times = sorted(g_times)
    if len(g_times) > 1:
        iv = np.array([(g_times[i+1] - g_times[i]).total_seconds()/3600
                       for i in range(len(g_times)-1)])
        iv_pos = iv[iv > 0.02]          # ignore simultaneous duplicates
        all_intervals.extend(iv_pos.tolist())
        med_iv = np.median(iv_pos); gaps = int((iv_pos > 8).sum())
        dup_pct = 100 * (iv <= 0.02).mean()
    else:
        med_iv = np.nan; gaps = 0; dup_pct = 0
    if first_date: dates_min.append(first_date); dates_max.append(last_date)
    gv = np.array(g_vals)
    rows.append(dict(patient=pid, events=n_ev, bad_lines=n_bad,
                     span_days=span, events_per_day=round(n_ev/span, 1) if span == span else np.nan,
                     glucose_n=len(gv), glucose_med_interval_h=round(med_iv, 2) if med_iv == med_iv else np.nan,
                     gaps_gt_8h=gaps, same_time_dup_pct=round(dup_pct, 1),
                     insulin_records=c_ins, meal_records=c_meal, exercise_records=c_exe,
                     hypo_symptoms=c_hypo_sym,
                     glucose_median=round(np.median(gv), 0) if len(gv) else np.nan,
                     hypo_pct=round(100*(gv < 70).mean(), 1) if len(gv) else np.nan,
                     hyper_pct=round(100*(gv > 180).mean(), 1) if len(gv) else np.nan))

dfp = pd.DataFrame(rows)
dfp.to_csv(f"{OUT}/uci34_per_patient_stats.csv", index=False)
G = np.array(all_glucose)
IV = np.array(all_intervals)
all_min, all_max = min(dates_min), max(dates_max)

rep = []
rep.append("UCI DATASET 34 - AIM'94 DIABETES | COMPLETE QUANTITATIVE INSPECTION")
rep.append("="*72)
rep.append(f"Patients (files)                 : {len(dfp)}")
rep.append(f"Total event records              : {int(dfp.events.sum())}")
rep.append(f"Total malformed/unparsable lines : {int(dfp.bad_lines.sum())}")
rep.append(f"Global date range                : {all_min:%Y-%m-%d} to {all_max:%Y-%m-%d}")
rep.append(f"Per-patient span (days): median {dfp.span_days.median():.0f} "
           f"[min {dfp.span_days.min():.0f}, max {dfp.span_days.max():.0f}]")
rep.append(f"Events per patient: median {dfp.events.median():.0f} "
           f"[min {dfp.events.min()}, max {dfp.events.max()}]")
rep.append(f"Events per day: median {dfp.events_per_day.median():.1f}")
rep.append("")
rep.append("CODE DISTRIBUTION")
rep.append("-"*72)
tot = sum(code_counter.values())
for c, n in sorted(code_counter.items(), key=lambda x: -x[1]):
    rep.append(f"  code {c:2d} | {CODE_NAMES.get(c,'?'):26s} | {n:6d} ({100*n/tot:5.1f}%)")
rep.append("")
rep.append("GLUCOSE READINGS (codes 48,57-64)")
rep.append("-"*72)
rep.append(f"Total valid readings             : {len(G)}")
rep.append(f"Mean/Median/Std (mg/dL)          : {G.mean():.1f} / {np.median(G):.1f} / {G.std():.1f}")
rep.append(f"Min / Max                        : {G.min():.0f} / {G.max():.0f}")
rep.append(f"Severe hypoglycemia <54 mg/dL    : {100*(G<54).mean():.2f}%")
rep.append(f"Hypoglycemia <70 mg/dL           : {100*(G<70).mean():.2f}%")
rep.append(f"In target 70-180 mg/dL           : {100*((G>=70)&(G<=180)).mean():.2f}%")
rep.append(f"Hyperglycemia >180 mg/dL         : {100*(G>180).mean():.2f}%")
rep.append(f"Severe hyperglycemia >250 mg/dL  : {100*(G>250).mean():.2f}%")
rep.append("")
rep.append("SAMPLING REGULARITY (between consecutive glucose readings)")
rep.append("-"*72)
rep.append(f"Median inter-measurement interval: {np.median(IV):.2f} h")
rep.append(f"Intervals <= 3 h                 : {100*(IV<=3).mean():.1f}%")
rep.append(f"Intervals 3-8 h                  : {100*((IV>3)&(IV<=8)).mean():.1f}%")
rep.append(f"Intervals > 8 h (big gaps)       : {100*(IV>8).mean():.1f}%")
rep.append("")
rep.append("MODEL-USABILITY FILTER")
rep.append("-"*72)
ok = dfp[(dfp.glucose_n >= 30) & (dfp.insulin_records > 0)]
rep.append(f"Patients with >=30 glucose readings AND insulin records : {len(ok)} / {len(dfp)}")
rep.append(f"Patients with >=60 glucose readings                     : {(dfp.glucose_n>=60).sum()} / {len(dfp)}")
rep.append("")
rep.append("PER-PATIENT HEAD (10 rows of uci34_per_patient_stats.csv)")
rep.append(dfp.head(10).to_string(index=False))
rep.append("")
rep.append("MALFORMED LINE EXAMPLES (dataset's known annotation errors)")
rep.append("-"*72)
for fn, ln in bad_examples:
    rep.append(f"  {fn}: {repr(ln)[:90]}")

with open(f"{OUT}/uci34_dataset_analysis.txt", "w") as f:
    f.write("\n".join(rep) + "\n")
print("\n".join(rep))
