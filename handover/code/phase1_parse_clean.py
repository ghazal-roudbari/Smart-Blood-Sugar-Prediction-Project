#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
PHASE 1 - STEP 1: Strict parsing, validation and cleaning of the AIM'94 diabetes dataset (UCI-34).

Design principles (professional standard):
  * Every raw line is accounted for EXACTLY ONCE: status=valid or invalid with explicit reason(s).
  * No silent fixes: every cleaning action is logged row-by-row in cleaning_log.csv.
  * The official Data-Codes table is the single source of truth for code semantics.
  * Domain-Description facts are encoded as data-quality probes
    (paper records use fictitious times 08:00 / 12:00 / 18:00 / 22:00).

Outputs
  download/data/processed/events_all.csv       : every parseable event + flags (one row per raw record)
  download/data/processed/events_clean.csv     : analysis-ready events (valid parse, de-duplicated, flags kept)
  download/data/processed/cleaning_log.csv     : one row per issue/action
  download/results/phase1/data_quality_per_patient.csv
  download/results/phase1/parse_summary.json
"""
import json
import re
from datetime import datetime, date as _date
from pathlib import Path

import numpy as np
import pandas as pd

RAW = Path("/home/z/my-project/download/data/uci34_diabetes/Diabetes-Data")
OUT_DATA = Path("/home/z/my-project/download/data/processed"); OUT_DATA.mkdir(parents=True, exist_ok=True)
OUT_RES = Path("/home/z/my-project/download/results/phase1"); OUT_RES.mkdir(parents=True, exist_ok=True)
SEED = 42  # reserved; parsing itself is deterministic

# ----------------------------------------------------------------------------
# Official code table (verbatim semantics from the dataset's Data-Codes file)
# ----------------------------------------------------------------------------
CODE_META = {
    33: ("insulin",     "Regular insulin dose"),
    34: ("insulin",     "NPH insulin dose"),
    35: ("insulin",     "UltraLente insulin dose"),
    48: ("glucose",     "Unspecified blood glucose measurement"),
    57: ("glucose",     "Unspecified blood glucose measurement"),
    58: ("glucose",     "Pre-breakfast blood glucose measurement"),
    59: ("glucose",     "Post-breakfast blood glucose measurement"),
    60: ("glucose",     "Pre-lunch blood glucose measurement"),
    61: ("glucose",     "Post-lunch blood glucose measurement"),
    62: ("glucose",     "Pre-supper blood glucose measurement"),
    63: ("glucose",     "Post-supper blood glucose measurement"),
    64: ("glucose",     "Pre-snack blood glucose measurement"),
    65: ("symptom",     "Hypoglycemic symptoms"),
    66: ("meal",        "Typical meal ingestion"),
    67: ("meal",        "More-than-usual meal ingestion"),
    68: ("meal",        "Less-than-usual meal ingestion"),
    69: ("exercise",    "Typical exercise activity"),
    70: ("exercise",    "More-than-usual exercise activity"),
    71: ("exercise",    "Less-than-usual exercise activity"),
    72: ("special",     "Unspecified special event"),
}
GLUCOSE_CODES = {48, 57, 58, 59, 60, 61, 62, 63, 64}
INSULIN_CODES = {33, 34, 35}
FLAG_CODES = {65, 66, 67, 68, 69, 70, 71, 72}   # recorded with value 0 (presence is the information)
FICTITIOUS_TIMES = {(8, 0), (12, 0), (18, 0), (22, 0)}  # paper-record fixed slots (Domain-Description)

G_LO, G_HI = 10, 600      # plausible SMBG meter range (mg/dL) - values outside flagged implausible (e.g. 0 = missing marker)
INS_LO, INS_HI = 0, 100   # plausible insulin dose range (units) - values outside flagged implausible (kept but excluded from IOB)

DATE_RE = re.compile(r"^\s*(\d{1,2})-(\d{1,2})-(\d{4})\s*$")
TIME_RE = re.compile(r"^\s*(\d{1,2}):(\d{2})\s*$")
CENSOR_RE = re.compile(r"^\s*0?\s*(HI|LO)\s*$", re.IGNORECASE)


def parse_line(raw: str):
    """Parse one raw line. Returns dict + list of issue codes."""
    issues = []
    parts = [p for p in raw.rstrip("\n").split("\t")]
    while parts and parts[-1].strip() == "":
        parts.pop()
    if len(parts) != 4:
        return dict(status="invalid", issues=["BAD_STRUCTURE:" + str(len(parts)) + "fields"],
                    date_raw=parts[0] if parts else "", time_raw=parts[1] if len(parts) > 1 else "",
                    code_raw=parts[2] if len(parts) > 2 else "", value_raw=parts[3] if len(parts) > 3 else "",
                    date=None, time_of_day=None, code=None, value_num=np.nan, censor="")
    d_raw, t_raw, c_raw, v_raw = (p.strip() for p in parts)

    # ---- date ----
    date = None
    m = DATE_RE.match(d_raw)
    if not m:
        issues.append("BAD_DATE_FORMAT")
    else:
        mo, dy, yr = int(m.group(1)), int(m.group(2)), int(m.group(3))
        try:
            date = _date(yr, mo, dy)
        except ValueError:
            issues.append("BAD_DATE_NOT_REAL")   # e.g. 06-31-1991

    # ---- time ----
    tod = None
    m = TIME_RE.match(t_raw)
    if not m:
        issues.append("BAD_TIME_FORMAT")         # e.g. '138' without colon
    else:
        hh, mi = int(m.group(1)), int(m.group(2))
        if 0 <= hh <= 23 and 0 <= mi <= 59:
            tod = hh * 60 + mi
        else:
            issues.append("BAD_TIME_RANGE")

    # ---- code ----
    code = None
    try:
        code = int(c_raw)
    except ValueError:
        issues.append("BAD_CODE_FORMAT")
    else:
        if code not in CODE_META:
            issues.append("UNKNOWN_CODE")        # e.g. 56, 0, 4, 36

    # ---- value ----
    value_num, censor = np.nan, ""
    cat = CODE_META.get(code, ("unknown", "unknown"))[0]
    v = v_raw.strip()
    if cat == "glucose":
        cm = CENSOR_RE.match(v)
        if cm:
            censor = cm.group(1).upper()         # meter out-of-range marker (Hi/Lo)
        else:
            try:
                value_num = float(v)
            except ValueError:
                issues.append("BAD_VALUE_GLUCOSE")
            else:
                if not (G_LO <= value_num <= G_HI):
                    issues.append("GLUCOSE_OUT_OF_RANGE")
    elif cat == "insulin":
        try:
            value_num = float(v)
        except ValueError:
            issues.append("BAD_VALUE_INSULIN")   # e.g. hex-like '3A'
        else:
            if not (INS_LO <= value_num <= INS_HI):
                issues.append("DOSE_OUT_OF_RANGE")
    elif cat in ("symptom", "meal", "exercise", "special"):
        try:
            value_num = float(v) if v != "" else 0.0
        except ValueError:
            issues.append("BAD_VALUE_FLAG")
        else:
            if value_num != 0:
                issues.append("FLAG_NONZERO_VALUE")
            value_num = 0.0

    status = "invalid" if issues else "valid"
    return dict(status=status, issues=issues, date_raw=d_raw, time_raw=t_raw, code_raw=c_raw, value_raw=v_raw,
                date=date, time_of_day=tod, code=code, value_num=value_num, censor=censor)


def main():
    records, log_rows, n_lines_by_file = [], [], {}
    for fn in sorted(RAW.glob("data-*")):
        pid = int(fn.name.split("-")[1])
        n_lines_by_file[fn.name] = 0
        with open(fn, encoding="utf-8", errors="replace") as f:
            for i, raw in enumerate(f, 1):
                if not raw.strip():
                    continue
                n_lines_by_file[fn.name] += 1
                r = parse_line(raw)
                rec = dict(patient_id=pid, line_no=i, file=fn.name,
                           date_raw=r["date_raw"], time_raw=r["time_raw"], code_raw=r["code_raw"],
                           value_raw=r["value_raw"], status=r["status"],
                           issues="|".join(r["issues"]) if r["issues"] else "",
                           date=r["date"].isoformat() if r["date"] else "",
                           time_of_day_min=r["time_of_day"],
                           code=r["code"],
                           category=CODE_META.get(r["code"], ("unknown", "unknown"))[0] if r["code"] is not None else "unknown",
                           code_desc=CODE_META.get(r["code"], ("unknown", "unrecognized code"))[1],
                           value_num=r["value_num"], censor=r["censor"])
                rec["datetime"] = (datetime.combine(r["date"], datetime.min.time())
                                   .replace(hour=(r["time_of_day"] // 60), minute=(r["time_of_day"] % 60))).isoformat(sep=" ") \
                    if (r["date"] is not None and r["time_of_day"] is not None) else ""
                rec["time_valid"] = bool(r["date"] is not None and r["time_of_day"] is not None)
                rec["fictitious_slot"] = bool(r["time_of_day"] is not None and (r["time_of_day"] // 60, r["time_of_day"] % 60) in FICTITIOUS_TIMES)
                records.append(rec)
                for iss in r["issues"]:
                    log_rows.append(dict(patient_id=pid, file=fn.name, line_no=i,
                                         raw=raw.rstrip("\n"), issue=iss,
                                         action="excluded_from_analysis" if iss.startswith(("BAD", "UNKNOWN_CODE", "GLUCOSE_OUT_OF", "DOSE_OUT_OF")) else "flagged_only"))

    df = pd.DataFrame(records)
    log = pd.DataFrame(log_rows)

    # ---------------- de-duplication among fully-valid rows ----------------
    # Same patient + date + time + code appearing twice:
    #   * identical value            -> EXACT_DUP, later occurrences dropped
    #   * different values (conflict) -> CONFLICT_DUP, first occurrence kept, all logged
    df["dup_action"] = ""
    df["dup_type"] = ""
    valid_mask = df["status"] == "valid"
    key_cols = ["patient_id", "date_raw", "time_of_day_min", "code"]
    df_sorted = df.loc[valid_mask].sort_values(key_cols, kind="mergesort")
    for k, g in df_sorted.groupby(key_cols, sort=False):
        if len(g) < 2:
            continue
        exact = g["value_num"].fillna(-1).nunique() == 1 and g["censor"].fillna("").nunique() == 1
        for idx in g.index[1:]:
            df.loc[idx, "dup_action"] = "dropped"
            df.loc[idx, "dup_type"] = "EXACT_DUP" if exact else "CONFLICT_DUP"
            log_rows.append(dict(patient_id=int(k[0]), file=df.loc[idx, "file"], line_no=int(df.loc[idx, "line_no"]),
                                 raw=f"{df.loc[idx,'date_raw']} {df.loc[idx,'time_raw']} {df.loc[idx,'code_raw']} {df.loc[idx,'value_raw']}",
                                 issue="DUPLICATE_EXACT" if exact else "DUPLICATE_CONFLICT",
                                 action="dropped_later_occurrence" if exact else "kept_first_occurrence"))
    log = pd.DataFrame(log_rows)

    df["time_valid"] = df["time_valid"].astype(bool)
    df["keep"] = (df["status"] == "valid") & (df["dup_action"] != "dropped")
    clean = df[df["keep"]].copy()
    clean["fictitious_slot"] = clean["fictitious_slot"].astype(bool)

    # ---------------- per-patient quality report ----------------
    q_rows = []
    for pid, g in clean.groupby("patient_id"):
        glu = g[(g["category"] == "glucose") & (g["value_num"].notna()) & g["time_valid"]]
        glu_vals = glu["value_num"].to_numpy()
        ins = g[(g["category"] == "insulin") & g["time_valid"] & g["value_num"].notna()]
        all_ts = g[g["time_valid"]]
        span = None
        if len(all_ts):
            dates = all_ts["date"].unique()
            d0 = min(_date.fromisoformat(x) for x in dates)
            d1 = max(_date.fromisoformat(x) for x in dates)
            span = (d1 - d0).days + 1
        iv = np.array([])
        if len(glu) > 1:
            ts_sorted = glu.sort_values(["datetime"], kind="mergesort")["datetime"]
            tt = pd.to_datetime(ts_sorted)
            iv = np.diff(tt.values).astype("timedelta64[s]").astype(np.int64) / 60.0
            iv = iv[iv > 0]
        fic = g["fictitious_slot"].mean() * 100 if len(g) else np.nan
        q_rows.append(dict(
            patient_id=pid,
            n_lines=int(n_lines_by_file[f"data-{pid:02d}"]),
            n_valid=int((g["status"] == "valid").sum()),
            n_invalid=int((g["status"] == "invalid").sum()),
            n_unknown_code=int((g["category"] == "unknown").sum()),
            n_bad_time=int((~g["time_valid"]).sum()),
            n_glucose_usable=len(glu),
            n_censored_glucose=int(((g["category"] == "glucose") & (g["censor"].fillna("") != "")).sum()),
            n_insulin_doses=len(ins),
            n_meal=int(g["category"].eq("meal").sum()),
            n_exercise=int(g["category"].eq("exercise").sum()),
            n_symptom=int(g["category"].eq("symptom").sum()),
            n_special=int(g["category"].eq("special").sum()),
            span_days=span,
            readings_per_day=round(len(glu) / span, 2) if span else np.nan,
            median_interval_h=round(float(np.median(iv)) / 60, 2) if len(iv) else np.nan,
            pct_intervals_gt8h=round(float((iv > 480).mean()) * 100, 1) if len(iv) else np.nan,
            fictitious_time_pct=round(fic, 1) if fic == fic else np.nan,
            glucose_median=round(float(np.median(glu_vals)), 0) if len(glu_vals) else np.nan,
            hypo_pct_lt70=round(float((glu_vals < 70).mean()) * 100, 1) if len(glu_vals) else np.nan,
            severe_pct_lt54=round(float((glu_vals < 54).mean()) * 100, 1) if len(glu_vals) else np.nan,
            tir_pct_70_180=round(float(((glu_vals >= 70) & (glu_vals <= 180)).mean()) * 100, 1) if len(glu_vals) else np.nan,
            hyper_pct_gt180=round(float((glu_vals > 180).mean()) * 100, 1) if len(glu_vals) else np.nan,
        ))
    q = pd.DataFrame(q_rows)
    q["usable"] = (q["n_glucose_usable"] >= 30) & (q["n_insulin_doses"] >= 1)
    q["record_style"] = np.select(
        [q["fictitious_time_pct"] >= 60, q["fictitious_time_pct"] <= 20],
        ["paper_dominant", "electronic_dominant"], default="mixed")

    # ---------------- outputs ----------------
    df.to_csv(OUT_DATA / "events_all.csv", index=False)
    clean.to_csv(OUT_DATA / "events_clean.csv", index=False)
    log.to_csv(OUT_DATA / "cleaning_log.csv", index=False)
    q.to_csv(OUT_RES / "data_quality_per_patient.csv", index=False)

    issue_counts = {}
    for s in log["issue"]:
        issue_counts[s] = issue_counts.get(s, 0) + 1
    code_counts = df["code"].value_counts(dropna=False).to_dict()
    summary = dict(
        total_raw_lines=int(len(df)),
        total_valid=int((df["status"] == "valid").sum()),
        total_invalid=int((df["status"] == "invalid").sum()),
        total_kept_after_dedup=int(len(clean)),
        exact_dups_dropped=int((df["dup_type"] == "EXACT_DUP").sum()) if "dup_type" in df else 0,
        conflict_dups=int((df["dup_type"] == "CONFLICT_DUP").sum()) if "dup_type" in df else 0,
        issue_counts=issue_counts,
        code_counts={str(int(k)) if k == k else "nan": int(v) for k, v in code_counts.items()},
        n_censored_glucose=int((df["censor"] != "").sum()),
        patients_total=int(q.shape[0]),
        patients_usable=int(q["usable"].sum()),
        patients_excluded=q.loc[~q["usable"], "patient_id"].tolist(),
        record_style_counts=q["record_style"].value_counts().to_dict(),
        fictitious_overall_pct=round(float(clean["fictitious_slot"].mean()) * 100, 1),
        glucose_values_min=float(clean.loc[clean["category"] == "glucose", "value_num"].min()),
        glucose_values_max=float(clean.loc[clean["category"] == "glucose", "value_num"].max()),
        n_glucose_parse_valid=int(((df["category"] == "glucose") & (df["value_num"].notna())).sum()),
        patients_exactly300_events=int((q["n_valid"] == 300).sum()),
        seed=SEED,
    )
    with open(OUT_RES / "parse_summary.json", "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("=== PARSE SUMMARY ===")
    for k, v in summary.items():
        if k not in ("issue_counts", "code_counts"):
            print(f"  {k}: {v}")
    print("  issue_counts:", json.dumps(issue_counts))
    print("  code_counts:", json.dumps({str(k): v for k, v in sorted(code_counts.items(), key=lambda x: -x[1]) if k == k})[:600])
    print("  record_style:", summary["record_style_counts"])
    print("\n=== QUALITY HEAD ===")
    print(q.head(12).to_string(index=False))
    print("\nExcluded patients:", summary["patients_excluded"])
    print(f"\nSaved: events_all({len(df)}), events_clean({len(clean)}), log({len(log)}), quality({len(q)})")


if __name__ == "__main__":
    main()
