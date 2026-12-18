#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
phase5_01_ingest_external.py — گام ۵.۱ (spec doc 12 §5)

Ingest both external datasets with the locked D22 mapping:
  - HUPA-UCM  (official Mendeley v1 zip, preprocessed 5-min grid)
  - T1D-UOM   (official GitHub v1.0.1 mirror of Zenodo record)
Outputs:
  results/phase5/external_ingest_summary.json
  results/phase5/external_cleaning_log.csv   (row-per-issue — no silent drops)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import phase5_common as P5  # noqa: E402

LOG = P5.run_log_path("phase5_01_ingest.log")
open(LOG, "w").close()


def log(m):
    P5.log(m, LOG)


def main():
    summary = {"datasets": {}}
    log_rows = []

    # ---------------- HUPA-UCM ----------------
    hupa, hlog = P5.ingest_hupa()
    for r in hlog:
        log_rows.append(("hupa", *r))
    n_glu = sum(p["n_valid_glu"] for p in hupa.values())
    n_rows = sum(p["n_rows"] for p in hupa.values())
    n_bolus = sum(float((p["ins_reg_val"] > 0).sum()) for p in hupa.values())
    n_basal = sum(float((p["ins_long_val"] > 0).sum()) for p in hupa.values())
    n_meal_raw = sum(len(p["meal_ts_raw"]) for p in hupa.values())
    n_meal_grp = sum(len(P5.group_meal_events(p["meal_ts_raw"])) for p in hupa.values())
    days = []
    for p in hupa.values():
        ts = pd.DatetimeIndex(p["glu_ts"])
        days.append(float((ts.max() - ts.min()).total_seconds() / 86400))
    summary["datasets"]["hupa"] = {
        "n_patients": len(hupa), "n_rows": int(n_rows), "n_valid_glu": int(n_glu),
        "n_bolus_events": int(n_bolus), "n_basal_windows": int(n_basal),
        "n_carb_windows_raw": int(n_meal_raw), "n_meal_events_grouped": int(n_meal_grp),
        "mean_days_per_patient": float(np.mean(days)),
        "source": "Mendeley Data v1 (DOI 10.17632/3hbcscwz44.1), official 'Download All' zip",
        "license": "CC BY 4.0",
    }
    log(f"[HUPA] بیماران={len(hupa)} | ردیف={n_rows} | گلوکز معتبر={n_glu} | "
        f"bolus>0={n_bolus:.0f} | پنجره‌های basal={n_basal:.0f} | "
        f"پنجره‌های کربوهیدرات={n_meal_raw} → رویداد وعده={n_meal_grp} | "
        f"میانگین روز/بیمار={np.mean(days):.1f}")

    # ---------------- T1D-UOM ----------------
    uom, ulog = P5.ingest_t1duom()
    for r in ulog:
        log_rows.append(("t1duom", *r))
    n_glu2 = sum(p["n_valid_glu"] for p in uom.values())
    n_rows2 = sum(p["n_rows"] for p in uom.values())
    n_bolus2 = sum(float((p["ins_reg_val"] > 0).sum()) for p in uom.values())
    n_basal2 = sum(float((p["ins_long_val"] > 0).sum()) for p in uom.values())
    n_meal2 = sum(len(p["meal_ts_raw"]) for p in uom.values())
    n_ex2 = sum(len(p["ex_ts"]) for p in uom.values())
    days2 = []
    for p in uom.values():
        ts = pd.DatetimeIndex(p["glu_ts"])
        days2.append(float((ts.max() - ts.min()).total_seconds() / 86400))
    summary["datasets"]["t1duom"] = {
        "n_patients": len(uom), "n_rows": int(n_rows2), "n_valid_glu": int(n_glu2),
        "n_bolus_events": int(n_bolus2), "n_basal_windows": int(n_basal2),
        "n_meal_events": int(n_meal2), "n_exercise_events": int(n_ex2),
        "mean_days_per_patient": float(np.mean(days2)),
        "source": "GitHub official mirror sharpic/ManchesterCSCoordinatedDiabetesStudy "
                  "(= Zenodo v1.0.1), Glucose/Basal/Bolus/Nutrition/Activity subsets",
        "license": "CC BY 4.0",
    }
    log(f"[T1D-UOM] بیماران={len(uom)} | ردیف={n_rows2} | گلوکز معتبر={n_glu2} | "
        f"bolus={n_bolus2:.0f} | basal ردیف={n_basal2:.0f} | وعده={n_meal2} | "
        f"ورزش(MET≥3,≥10min)={n_ex2} | میانگین روز/بیمار={np.mean(days2):.1f}")

    # basal rate-interpretation sanity (logged from ingest)
    basal_daily = []
    for _, issue, detail, action in ulog:
        if issue == "BASAL_SEMANTICS":
            for field in (action, detail):
                if "-> " in field:
                    try:
                        basal_daily.append(float(field.split("-> ")[1].split(" U/day")[0]))
                        break
                    except (ValueError, IndexError):
                        pass
    if basal_daily:
        summary["datasets"]["t1duom"]["basal_U_per_day_mean"] = float(np.mean(basal_daily))
        summary["datasets"]["t1duom"]["basal_U_per_day_min"] = float(np.min(basal_daily))
        summary["datasets"]["t1duom"]["basal_U_per_day_max"] = float(np.max(basal_daily))
        log(f"[T1D-UOM] basal (نگاشت D22 با تشخیص خودکار): میانگین کل روزانه = "
            f"{np.mean(basal_daily):.1f} U/day (بازه {np.min(basal_daily):.1f}–"
            f"{np.max(basal_daily):.1f}) — تفسیر per-patient در لاگ")

    # ---------------- save ----------------
    P5.write_json(summary, P5.OUT5 / "external_ingest_summary.json")
    pd.DataFrame(log_rows, columns=["dataset", "patient_id", "issue", "detail", "action"]) \
        .to_csv(P5.OUT5 / "external_cleaning_log.csv", index=False)
    log(f"[ذخیره] external_ingest_summary.json + external_cleaning_log.csv "
        f"({len(log_rows)} ردیف لاگ)")

    # per-patient coverage table
    rows = []
    for nm, ps in (("hupa", hupa), ("t1duom", uom)):
        for pid, p in ps.items():
            ts = pd.DatetimeIndex(p["glu_ts"])
            rows.append({
                "dataset": nm, "patient_id": pid,
                "n_readings": int(p["n_valid_glu"]),
                "days": float((ts.max() - ts.min()).total_seconds() / 86400),
                "median_gap_min": float(np.median(np.diff(
                    np.asarray(ts.view("int64") // 10**9 // 60)))),
                "hypo_rate_pct": float((np.asarray(p["glu_val"]) < 70).mean() * 100),
            })
    pd.DataFrame(rows).to_csv(P5.OUT5 / "external_patient_coverage.csv", index=False)
    log(f"[ذخیره] external_patient_coverage.csv ({len(rows)} بیمار)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
