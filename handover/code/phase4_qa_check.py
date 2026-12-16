#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
phase4_qa_check.py — گام ۴.۵ فاز ۴: QA مستقل.

چک‌ها (سند ۰۹ §۷-گام ۴.۵):
  (الف) خودتستی نواحی EG پاس (۲۰/۲۰)
  (ب) بازمحاسبه‌ی %A از پیش‌بینی‌های خام برای چند سلول نمونه‌ای
  (پ) آستانه‌ی انتخابی روی test تولید نشده — کد فقط train_cv خوانده
  (ت) اعداد گزارش با فایل‌های نتایج انطباق دارد
  (ث) هیچ بازآموزی غیرِ ablation انجام نشده (لاگ اجرا)
  (ج) سازگاری لایه‌ها با فایل‌های فاز ۲/۳ (شماره‌ی پنجره‌ها)
"""
import sys, json
from pathlib import Path

HCODE = Path("/home/z/my-project/work/handover/code")
sys.path.insert(0, str(HCODE))

import numpy as np
import pandas as pd

from phase4_common import (BASE, OUT4, run_selftest, clarke_zone,
                           error_grid_report, mard)

OUT = OUT4
ok, fail, warn = [], [], []

def check(name, cond, detail=""):
    (ok if cond else fail).append(f"{name} :: {detail}")

def note(name, detail):
    warn.append(f"{name} :: {detail}")


# =====================================================================
# (الف) خودتستی نواحی EG
# =====================================================================
def check_selftest():
    res = run_selftest()
    check("EG-selftest 20/20 passed",
          res["all_pass"], f"pass={res['n_pass']}/{res['n_cases']}")


# =====================================================================
# (ب) بازمحاسبه‌ی %A از پیش‌بینی‌های خام برای چند سلول نمونه‌ای
# =====================================================================
def check_recompute_pctA():
    # لایه‌ی سراسری test: G (bPSO_PSO) overall
    d = np.load(BASE / "results" / "phase4" / "test_predictions_global.npz",
                allow_pickle=True)
    y = d["y_true_reg"]
    pred = d["pred_bPSO_PSO"]
    rep = error_grid_report(y, pred, "G_recompute")
    # مقایسه با error_grid_results.csv
    df = pd.read_csv(OUT4 / "error_grid_results.csv")
    cell = df[(df.layer == "global_test") & (df.model == "bPSO_PSO") & (df.subgroup == "overall")].iloc[0]
    check("recompute Clarke A% (G global_test overall)",
          abs(rep["clarke"]["A_pct"] - cell["clarke_A_pct"]) < 0.1,
          f"recomputed={rep['clarke']['A_pct']:.3f} csv={cell['clarke_A_pct']:.3f}")
    check("recompute Parkes A% (G global_test overall)",
          abs(rep["parkes"]["A_pct"] - cell["parkes_A_pct"]) < 0.1,
          f"recomputed={rep['parkes']['A_pct']:.3f} csv={cell['parkes_A_pct']:.3f}")
    check("recompute MARD (G global_test overall)",
          abs(rep["mard"] - cell["mard_pct"]) < 0.05,
          f"recomputed={rep['mard']:.3f} csv={cell['mard_pct']:.3f}")

    # سلول نمونه‌ای دوم: naive overall
    pred_n = d["pred_naive"]
    rep_n = error_grid_report(y, pred_n, "naive_recompute")
    cell_n = df[(df.layer == "global_test") & (df.model == "naive") & (df.subgroup == "overall")].iloc[0]
    check("recompute Clarke A+B% (naive global_test overall)",
          abs((rep_n["clarke"]["AB_pct"]) - cell_n["clarke_AB_pct"]) < 0.1,
          f"recomputed={rep_n['clarke']['AB_pct']:.3f} csv={cell_n['clarke_AB_pct']:.3f}")


# =====================================================================
# (پ) آستانه‌ی انتخابی روی test تولید نشده — ردیابی کد
# =====================================================================
def check_alarm_threshold_traincv_only():
    """بررسی: آستانه‌ی D18 (Youden) فقط روی train_cv محاسبه شده.

    ردیابی: بارگذاری alarm_summary.json و بررسی اینکه tau_youden_traincv از
    train_cv آمده. همچنین بررسی کد phase4_03 (static): تابع youden_threshold
    فقط روی y_tr/score_tr فراخوانی شده (نه تعریف تابع، فقط فراخوانی واقعی).
    """
    s = json.loads((OUT4 / "alarm_summary.json").read_text())
    check("alarm tau_youden_traincv موجود",
          "tau_youden_traincv" in s, f"tau={s.get('tau_youden_traincv')}")
    # بررسی متنی کد: فراخوانی youden_threshold (نه تعریف تابع)
    code = (HCODE / "phase4_03_alarm_events.py").read_text()
    import re
    # فراخوانی‌های واقعی = خطوطی که youden_threshold( دارند ولی با def نباشند
    calls = []
    for line in code.splitlines():
        stripped = line.strip()
        if "youden_threshold(" in stripped and not stripped.startswith("def "):
            calls.append(stripped)
    check("youden_threshold فقط یک‌بار فراخوانی شده (نه تعریف)",
          len(calls) == 1, f"calls={calls}")
    if len(calls) == 1:
        check("youden_threshold فقط با train_cv فراخوانی شده",
              "y_tr" in calls[0] and "y_te" not in calls[0],
              f"call={calls[0]}")
        check("youden_threshold با test فراخوانی نشده",
              "y_te" not in calls[0], f"call={calls[0]}")


# =====================================================================
# (ت) اعداد گزارش با فایل‌های نتایج انطباق دارد
# =====================================================================
def check_numbers_match_files():
    # input_validation.json: عدد مرجع G
    iv = json.loads((OUT4 / "input_validation.json").read_text())
    check("input_validation G RMSE = 65.64±0.5",
          abs(iv["reference_rmse_G"] - 65.64) <= 0.5,
          f"got={iv['reference_rmse_G']}")
    check("input_validation checks_failed = 0",
          iv["checks_failed"] == 0, f"failed={iv['checks_failed']}")

    # alarm_operating_points.csv: τ=0.40 باید Youden باشد
    op = pd.read_csv(OUT4 / "alarm_operating_points.csv")
    youden_rows = op[op["selection_basis"] == "Youden_traincv"]
    check("alarm operating points has Youden row",
          len(youden_rows) == 1, f"n={len(youden_rows)}")
    if len(youden_rows) == 1:
        tau_y = youden_rows.iloc[0]["tau"]
        check("Youden tau in [0.30, 0.50]",
              0.30 <= tau_y <= 0.50, f"tau={tau_y:.4f}")

    # ablation_results.csv: G_full_22 باید test=65.64±0.5
    abl = pd.read_csv(OUT4 / "ablation_results.csv")
    g_full = abl[abl["label"] == "G_full_22"].iloc[0]
    check("ablation G_full_22 test RMSE = 65.64±0.5",
          abs(g_full["rmse_test"] - 65.64) <= 0.5,
          f"got={g_full['rmse_test']:.4f}")

    # hypo_events_analysis.csv: Sens رویدادی در [0,1]
    ev = pd.read_csv(OUT4 / "hypo_events_analysis.csv")
    for _, r in ev.iterrows():
        check(f"event sensitivity in [0,1] ({r['layer']})",
              0 <= r["event_sensitivity"] <= 1,
              f"sens={r['event_sensitivity']:.3f}")


# =====================================================================
# (ث) هیچ بازآموزی غیرِ ablation انجام نشده — ردیابی کد
# =====================================================================
def check_no_retraining_outside_ablation():
    """بررسی: تنها بازآموزی‌ها در phase4_04 (ablation) و phase4_00 (تولید test).

    phase4_02 و phase4_03 فقط روی پیش‌بینی‌های ذخیره‌شده کار می‌کنند.
    """
    # phase4_02 نباید XGBRegressor/XGBClassifier آموزش دهد
    for fname in ["phase4_02_error_grid_layers.py", "phase4_03_alarm_events.py"]:
        code = (HCODE / fname).read_text()
        has_fit = ".fit(" in code and ("XGBRegressor" in code or "XGBClassifier" in code)
        check(f"{fname}: no XGB fit (فقط پیش‌بینی ذخیره‌شده)",
              not has_fit, f"has_xgb_fit={has_fit}")
    # phase4_04 (ablation) مجاز به fit است
    code_04 = (HCODE / "phase4_04_shap_ablation.py").read_text()
    check("phase4_04: XGB fit موجود (ablation مجاز)",
          "XGBRegressor" in code_04 and ".fit(" in code_04, "ok")


# =====================================================================
# (ج) سازگاری لایه‌ها با فایل‌های فاز ۲/۳ (شماره‌ی پنجره‌ها)
# =====================================================================
def check_layer_consistency():
    # لایه‌ی سراسری test: test_idx باید با فاز ۳ g_test_predictions.npz هم‌خوان باشد
    d4 = np.load(BASE / "results" / "phase4" / "test_predictions_global.npz",
                 allow_pickle=True)
    d3 = np.load(BASE / "results" / "phase3" / "g_test_predictions.npz",
                 allow_pickle=True)
    check("test_idx (phase4) == row_idx (phase3 g_test_predictions)",
          np.array_equal(d4["test_idx"], d3["row_idx"]),
          f"n4={len(d4['test_idx'])} n3={len(d3['row_idx'])}")
    check("y_true_reg (phase4) == y_true (phase3)",
          np.allclose(d4["y_true_reg"], d3["y_true"], atol=1e-6),
          "")
    check("pred_bPSO_PSO (phase4) == pred (phase3)",
          np.allclose(d4["pred_bPSO_PSO"], d3["pred"], atol=1e-3),
          "")

    # لایه‌ی بیمار-محور: predictions_long.csv باید ۹,۶۳۳ ردیف داشته باشد
    pl = pd.read_csv(BASE / "results" / "phase3" / "predictions_long.csv")
    check("predictions_long.csv rows = 9633",
          len(pl) == 9633, f"n={len(pl)}")
    check("predictions_long test = 2020",
          (pl["split_role"] == "test").sum() == 2020,
          f"n={(pl['split_role']=='test').sum()}")
    check("predictions_long train_cv = 7613",
          (pl["split_role"] == "train_cv").sum() == 7613,
          f"n={(pl['split_role']=='train_cv').sum()}")

    # error_grid_results.csv باید ۹۶ ردیف داشته باشد (۳ لایه × ۸ مدل/A × ۴ زیرگروه)
    df = pd.read_csv(OUT4 / "error_grid_results.csv")
    check("error_grid_results.csv rows = 96",
          len(df) == 96, f"n={len(df)}")
    # ۳ لایه × (۸ یا ۴ مدل) × ۴ زیرگروه = (8×4) + (4×4) + (4×4) = 32+16+16 = 64... بگذارید بشماریم
    # لایه‌ی global_test: ۸ مدل × ۴ زیرگروه (overall+3 band+E3+nonE3=6) = 48
    # لایه‌ی patient_test: ۴ مدل × ۶ = 24
    # لایه‌ی patient_traincv: ۴ مدل × ۶ = 24
    # کل = 96 ✓
    n_global = len(df[df.layer == "global_test"])
    n_ptest = len(df[df.layer == "patient_test"])
    n_ptrain = len(df[df.layer == "patient_traincv"])
    check("global_test rows = 48 (8 models × 6 subgroups)",
          n_global == 48, f"n={n_global}")
    check("patient_test rows = 24 (4 models × 6 subgroups)",
          n_ptest == 24, f"n={n_ptest}")
    check("patient_traincv rows = 24",
          n_ptrain == 24, f"n={n_ptrain}")


# =====================================================================
# (اضافی) بررسی فیگورها
# =====================================================================
def check_figures():
    figs = ["fig_eg_global_comparison.png", "fig_clarke_scatter_G.png",
            "fig_parkes_scatter_G.png", "fig_eg_patient_layer.png",
            "fig_eg_e3_layering.png", "fig_alarm_operating_points.png",
            "fig_ablation.png"]
    for f in figs:
        p = OUT4 / "figs" / f
        check(f"figure exists: {f}", p.exists() and p.stat().st_size > 1000,
              f"size={p.stat().st_size if p.exists() else 0}")
    # SHAP فیگورها
    for f in ["fig_shap_G_bar.png", "fig_shap_cls_bar.png"]:
        for d in ["shap_G", "shap_cls"]:
            p = OUT4 / d / f
            if p.exists():
                check(f"shap figure exists: {d}/{f}",
                      p.stat().st_size > 1000, f"size={p.stat().st_size}")


def main():
    print("=" * 72)
    print("PHASE 4 - STEP 4.5: INDEPENDENT QA")
    print("=" * 72)
    print("\n--- (الف) خودتستی EG ---")
    check_selftest()
    print("\n--- (ب) بازمحاسبه %A ---")
    check_recompute_pctA()
    print("\n--- (پ) آستانه فقط روی train_cv ---")
    check_alarm_threshold_traincv_only()
    print("\n--- (ت) اعداد == فایل‌ها ---")
    check_numbers_match_files()
    print("\n--- (ث) بدون بازآموزی غیر ablation ---")
    check_no_retraining_outside_ablation()
    print("\n--- (ج) سازگاری لایه‌ها ---")
    check_layer_consistency()
    print("\n--- فیگورها ---")
    check_figures()

    # گزارش
    lines = ["=" * 72, "PHASE 4 QA REPORT (independent)", "=" * 72, ""]
    lines.append(f"--- PASS ({len(ok)}) ---")
    for c in ok:
        lines.append(f"  [OK] {c}")
    if fail:
        lines.append(f"\n--- FAIL ({len(fail)}) ---")
        for c in fail:
            lines.append(f"  [FAIL] {c}")
    if warn:
        lines.append(f"\n--- NOTES ({len(warn)}) ---")
        for c in warn:
            lines.append(f"  [i] {c}")
    lines.append("")
    lines.append(f"TOTAL: {len(ok)} passed, {len(fail)} failed, {len(warn)} notes")
    lines.append("VERDICT: " + ("Phase 4 QA passed -> ready for final check"
                                if not fail else "FAILURES DETECTED"))

    report = "\n".join(lines)
    print()
    print(report)
    (OUT4 / "phase4_qa_report.txt").write_text(report)
    print(f"\n[ذخیره] {OUT4 / 'phase4_qa_report.txt'}")
    return 0 if not fail else 1


if __name__ == "__main__":
    sys.exit(main())
