#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Final verification of Phase 1 - Step 1 (parse & clean) outputs.
Checks row accounting, idempotence of the audit trail, and consistency with Phase 0 numbers."""
import json
import pandas as pd
import numpy as np
from pathlib import Path

DATA = Path("/home/z/my-project/download/data/processed")
RES = Path("/home/z/my-project/download/results/phase1")
RAW = Path("/home/z/my-project/download/data/uci34_diabetes/Diabetes-Data")

ok, fail = [], []

def check(name, cond, detail=""):
    (ok if cond else fail).append(f"{name} :: {detail}")

# ---- 1. raw line accounting -------------------------------------------------
raw_files = sorted(RAW.glob("data-*"))
raw_lines = 0
for fn in raw_files:
    with open(fn, encoding="utf-8", errors="replace") as f:
        raw_lines += sum(1 for line in f if line.strip())

ev_all = pd.read_csv(DATA / "events_all.csv", low_memory=False)
ev_cln = pd.read_csv(DATA / "events_clean.csv", low_memory=False)
log = pd.read_csv(DATA / "cleaning_log.csv")
summ = json.loads((RES / "parse_summary.json").read_text())

check("raw non-empty lines == events_all rows", raw_lines == len(ev_all),
      f"raw={raw_lines}, events_all={len(ev_all)}")
check("parse_summary.total_raw_lines matches", summ["total_raw_lines"] == raw_lines,
      f"{summ['total_raw_lines']} vs {raw_lines}")

n_valid = int((ev_all["status"] == "valid").sum())
n_invalid = int((ev_all["status"] == "invalid").sum())
check("valid + invalid == total", n_valid + n_invalid == len(ev_all),
      f"{n_valid}+{n_invalid}={n_valid+n_invalid} vs {len(ev_all)}")
check("summary total_valid/total_invalid", summ["total_valid"] == n_valid and summ["total_invalid"] == n_invalid, "")

# ---- 2. dedup accounting ----------------------------------------------------
kept = ev_all["keep"].astype(bool) if "keep" in ev_all else None
check("events_clean == kept rows", len(ev_cln) == int(kept.sum()), f"{len(ev_cln)} vs {int(kept.sum())}")
check("kept == total_valid - dups_dropped", int(kept.sum()) == n_valid - summ["exact_dups_dropped"] - summ["conflict_dups"],
      f"kept={int(kept.sum())}, valid={n_valid}, dups={summ['exact_dups_dropped']+summ['conflict_dups']}")
# a row dropped due to dedup must carry an explicit dup tag; invalid rows are dropped by parse status
dropped_all = ev_all[~kept]
dropped = dropped_all[dropped_all["status"] == "valid"]          # dropped ONLY because of dedup
check("dropped(valid) + invalid == all dropped", len(dropped) + n_invalid == len(dropped_all),
      f"{len(dropped)}+{n_invalid}={len(dropped)+n_invalid} vs {len(dropped_all)}")
check("every valid-dropped row has dup tag", dropped["dup_type"].isin(["EXACT_DUP", "CONFLICT_DUP"]).all(),
      f"n_dropped_valid={len(dropped)}")

# ---- 3. audit trail completeness --------------------------------------------
log_issue_counts = log["issue"].value_counts().to_dict()
# every invalid line must appear in the log
invalid_keys = set(map(tuple, ev_all.loc[ev_all["status"] == "invalid", ["patient_id", "line_no"]].values))
log_invalid_keys = set(map(tuple, log.loc[log["action"] == "excluded_from_analysis", ["patient_id", "line_no"]].values))
check("every invalid line is in audit log", invalid_keys == log_invalid_keys,
      f"invalid={len(invalid_keys)}, logged={len(log_invalid_keys)}")
# every dropped dup must appear in the log
dup_keys = set(map(tuple, dropped.loc[:, ["patient_id", "line_no"]].values))
log_dup_keys = set(map(tuple, log.loc[log["issue"].isin(["DUPLICATE_EXACT", "DUPLICATE_CONFLICT"]), ["patient_id", "line_no"]].values))
check("every dropped dup is in audit log", dup_keys <= log_dup_keys, f"dups={len(dup_keys)}")
cln = ev_cln
glu = cln[(cln["category"] == "glucose") & cln["time_valid"] & cln["value_num"].notna()]
check("glucose values within [10,600]", bool(glu["value_num"].between(10, 600).all()),
      f"min={glu['value_num'].min()}, max={glu['value_num'].max()}")
ins = cln[(cln["category"] == "insulin") & cln["value_num"].notna()]
check("insulin doses within [0,100]", bool(ins["value_num"].between(0, 100).all()),
      f"min={ins['value_num'].min()}, max={ins['value_num'].max()}")
check("flag events (meal/exercise/...) all zero-valued",
      bool((cln.loc[cln["category"].isin(["symptom", "meal", "exercise", "special"]), "value_num"].fillna(0) == 0).all()), "")
check("no unknown code survived in clean", bool((cln["category"] != "unknown").all()),
      f"unknown={int((cln['category']=='unknown').sum())}")
# patients
check("70 patients present", cln["patient_id"].nunique() == 70, f"{cln['patient_id'].nunique()}")

# ---- 5. consistency with Phase 0 (uci34_dataset_analysis.txt) ---------------
check("Phase0 total events (29330) matches", raw_lines == 29330, f"{raw_lines}")
check("Phase0 usable patients (66) matches", summ["patients_usable"] == 66, f"{summ['patients_usable']}")
check("Phase0 glucose parse-valid (13518/13523) close",
      abs(summ["n_glucose_parse_valid"] - 13518) <= 5, f"step1={summ['n_glucose_parse_valid']}")

# ---- 6. determinism / no NaN in key columns ---------------------------------
check("no NaN patient_id", bool(cln["patient_id"].notna().all()), "")
check("glucose datetime parse rate 100%",
      bool(pd.to_datetime(glu["datetime"], errors="coerce").notna().all()), "")

print("=== PASS ===")
for line in ok:
    print("  [OK]", line)
if fail:
    print("=== FAIL ===")
    for line in fail:
        print("  [XX]", line)
else:
    print("ALL CHECKS PASSED")
print(f"\nTotals: raw={raw_lines}  valid={n_valid}  invalid={n_invalid}  clean={len(ev_cln)}  log_rows={len(log)}")
