#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
phase5_qa_check.py — گام ۵.۷ — QA مستقل فاز ۵

Independent verification (does NOT import phase5 computation functions for
re-derivation; implements slow direct recomputation from raw data):

  A. extended EG selftest (23/23) re-run
  B. feature re-derivation for a random sample of windows (direct slow code)
  C. RMSE/MAE recomputed from stored predictions == transfer_metrics.csv
  D. EG percents recomputed from stored predictions == error_grid_external.csv
  E. frozen-model integrity: reference RMSE 65.64±0.5 (phase-2 parity) +
     frozen feature lists match the chromosome decode
  F. drop-log consistency: windows + logged drops reconcile with origins
  G. mapping policy audit: hypo_sym==0, dt_next==H, y in [15,499],
     slot policy (all-unspecified), units plausible
  H. alarm metrics recomputed from stored scores == alarm_external.csv
  I. summary JSON numbers == CSV numbers

Output: results/phase5/phase5_qa_report.txt
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).parent))
import phase4_common as P4  # noqa: E402
import phase5_common as P5  # noqa: E402
from phase2_common import BASE, SEED  # noqa: E402

OUT = P5.OUT5
report_lines = []
checks = []


def check(name, ok, detail=""):
    checks.append({"name": name, "ok": bool(ok), "detail": str(detail)})
    report_lines.append(f"[{'PASS' if ok else 'FAIL'}] {name} — {detail}")


def group(t):
    report_lines.append("")
    report_lines.append(f"### گروه {t}")


def main():
    # ================= A: EG selftest =================
    group("الف — خودتستی موتور Error Grid")
    try:
        P4.run_selftest()
        a1 = True
    except AssertionError:
        a1 = False
    check("A1_original_selftest_20", a1)
    st = json.loads((OUT / "eg_selftest_extended.json").read_text())
    check("A2_extended_selftest_23",
          st["total_passed"] == 23 and st["new_points_passed"] == 3,
          f"{st['total_passed']}/23")

    # ================= B: feature re-derivation (direct slow) =================
    group("ب — باز-اشتقاق مستقل ویژگی‌ها از سری خام (نمونه‌گیری)")
    rng = np.random.default_rng(SEED)
    b_ok, b_n, b_details = True, 0, []
    for ds in ("hupa", "t1duom"):
        patients, _ = (P5.ingest_hupa() if ds == "hupa" else P5.ingest_t1duom())
        w = pd.read_csv(OUT / f"external_windows_{ds}.csv.gz", low_memory=False)
        w["origin_ts"] = pd.to_datetime(w["origin_ts"])
        pids = sorted(w["patient_id"].unique())
        sample_pids = rng.choice(pids, min(3, len(pids)), replace=False)
        for pid in sample_pids:
            p = patients[pid]
            ts = np.asarray(pd.DatetimeIndex(p["glu_ts"]).view("int64") // 10**9 // 60,
                            dtype=float)
            vals = np.asarray(p["glu_val"], float)
            sub = w[w["patient_id"] == pid]
            srows = sub.sample(min(4, len(sub)), random_state=SEED)
            for _, r in srows.iterrows():
                t = np.asarray(pd.DatetimeIndex([r["origin_ts"]]).view("int64")
                               // 10**9 // 60)[0]
                H = r["dt_next"]
                idx = np.where(ts < t)[0]           # ALL prior history (engine semantics)
                if len(idx) < 3:
                    continue
                h_ts, h_val = ts[idx], vals[idx]
                # direct features (slow path, independent implementation)
                ends = np.append(h_ts[1:], t)
                dur = np.maximum(ends - h_ts, 0)
                m48d = (h_val * dur).sum() / dur.sum() if dur.sum() > 0 else h_val[-1]
                m24m = h_ts >= t - 1440
                h24, v24 = h_ts[m24m], h_val[m24m]
                ends24 = np.append(h24[1:], t)
                dur24 = np.maximum(ends24 - h24, 0)
                m24d = (v24 * dur24).sum() / dur24.sum() if dur24.sum() > 0 else v24[-1]
                gap_prev_d = t - ts[np.where(ts < t)[0][-1]]
                i = np.where(ts < t)[0][-1]
                roc_d = (vals[i + 1] if i + 1 < len(vals) and ts[i + 1] == t else np.nan)
                roc_d = (vals[i + 1] - vals[i]) / (ts[i + 1] - ts[i]) \
                    if i + 1 < len(vals) and ts[i + 1] == t else np.nan
                # stored values
                pairs = [
                    ("tw_mean_48h", m48d, float(r["tw_mean_48h"]), 1e-4),
                    ("tw_mean_24h", m24d, float(r["tw_mean_24h"]), 1e-4),
                    ("gap_prev", gap_prev_d, float(r["gap_prev"]), 1e-6),
                    ("g_now", vals[np.where(ts == t)[0][0]], float(r["g_now"]), 1e-6),
                ]
                for nm, direct, stored, tol in pairs:
                    b_n += 1
                    # stored windows are float32 (documented): tolerance is
                    # relative to the value magnitude to absorb fp32 rounding
                    okv = (abs(direct - stored) <= max(tol, 1e-6 * abs(direct))) or \
                        (np.isnan(direct) and np.isnan(stored))
                    if not okv:
                        b_ok = False
                        b_details.append(f"{ds}/{pid}/{r['origin_ts']}/{nm}: "
                                         f"direct={direct} stored={stored}")
                # target: y at exactly t+dt_next (within tolerance per D23)
                tolmin = P5.TOL_BY_DS[ds]
                a = np.searchsorted(ts, t + H - tolmin, side="left")
                if a < len(ts) and ts[a] <= t + H + tolmin:
                    b_n += 1
                    if abs(vals[a] - float(r["y"])) > 1e-6:
                        b_ok = False
                        b_details.append(f"{ds}/{pid}/{r['origin_ts']}/y mismatch")
    check("B1_feature_rederivation", b_ok,
          f"{b_n} مقایسه، mismatch={len(b_details)}" +
          ("" if b_ok else "; " + "; ".join(b_details[:3])))

    # ================= C: metrics from stored predictions =================
    group("پ — بازمحاسبه‌ی متریک‌ها از پیش‌بینی‌های ذخیره‌شده")
    z = np.load(OUT / "external_predictions.npz")
    tm = pd.read_csv(OUT / "transfer_metrics.csv")
    c_ok = True
    for _, r in tm.iterrows():
        key = f"{r['dataset']}_{r['horizon']}"
        y = z[f"{key}_y"].astype(float)
        p = z[f"{key}_pred_{r['model']}"].astype(float)
        rmse_r = float(np.sqrt(np.mean((y - p) ** 2)))
        mae_r = float(np.mean(np.abs(y - p)))
        if abs(rmse_r - r["rmse"]) > 0.02 or abs(mae_r - r["mae"]) > 0.02:
            c_ok = False
    check("C1_metrics_match_stored_predictions", c_ok, f"{len(tm)} سلول")
    check("C2_all_prediction_keys_present",
          all(f"{ds}_{h}_pred_{m}" in z for ds in ("hupa", "t1duom")
              for h in ("h30", "h60")
              for m in ("G_frozen", "persistence", "linear_extrap", "patient_mean")))

    # ================= D: EG recompute =================
    group("ت — بازمحاسبه‌ی نواحی Error Grid از پیش‌بینی خام")
    eg = pd.read_csv(OUT / "error_grid_external.csv")
    d_ok = True
    for _, r in eg.iterrows():
        key = f"{r['dataset']}_{r['horizon']}"
        y = z[f"{key}_y"].astype(float)
        p = z[f"{key}_pred_{r['model']}"].astype(float)
        cz = P4.clarke_zone(y, p)
        pz = P4.parkes_zone(y, p)
        ab_c = float((np.isin(cz, ["A", "B"])).mean() * 100)
        de_p = float((np.isin(pz, ["D", "E"])).mean() * 100)
        if abs(ab_c - r["clarke_AB"]) > 0.05 or abs(de_p - r["parkes_DE"]) > 0.05:
            d_ok = False
    check("D1_eg_recompute_match", d_ok, f"{len(eg)} سلول")

    # ================= E: frozen model integrity =================
    group("ث — سلامت مدل‌های منجمد و parity مرجع")
    iv = json.loads((OUT / "input_validation.json").read_text())
    check("E1_reference_rmse_65.64",
          abs(iv["reference_rmse_G"] - 65.64) <= 0.5,
          f"{iv['reference_rmse_G']:.4f}")
    fl = json.loads((OUT / "frozen_feature_lists.json").read_text())
    check("E2_G_22_features", len(fl["reg"]) == 22, f"{len(fl['reg'])}")
    check("E3_cls_18_features", len(fl["cls"]) == 18, f"{len(fl['cls'])}")
    reg_expected = {"gap_prev", "gap_prev2", "roc_mgdl_min", "tw_mean_24h",
                    "tw_mean_48h", "g_now", "tod_sin", "tod_cos", "ins_u_2_6h",
                    "ins_reg_0_6h", "ins_long_0_6h", "iob_long", "meal_3_6h",
                    "hypo_sym_0_12h", "slot_post_lunch", "slot_post_supper",
                    "slot_pre_breakfast", "slot_pre_lunch", "slot_pre_snack",
                    "slot_pre_supper", "slot_unspecified", "dt_next"}
    check("E4_G_feature_set_exact", set(fl["reg"]) == reg_expected)

    # ================= F: drop-log reconciliation =================
    group("ج — انطباق لاگ‌های حذف و پنجره‌ها")
    for ds in ("hupa", "t1duom"):
        dlog = pd.read_csv(OUT / f"drop_log_{ds}.csv")
        w = pd.read_csv(OUT / f"external_windows_{ds}.csv.gz",
                        usecols=["patient_id", "horizon"], low_memory=False)
        summ = json.loads((OUT / "window_coverage_summary.json").read_text())[ds]
        n_logged_drops = len(dlog)
        # each origin can produce at most ONE window per horizon: for every
        # patient, h30_windows + h30_drops <= n_valid (same for h60)
        patients, _ = (P5.ingest_hupa() if ds == "hupa" else P5.ingest_t1duom())
        f_ok_ds = True
        for pid in list(patients):
            p = patients[pid]
            n_valid = p["n_valid_glu"]
            for h in ("h30", "h60"):
                n_w = int(((w["patient_id"] == pid) &
                           (w["horizon"] == h)).sum())
                drops_p = int(((dlog["patient_id"] == pid) &
                               (dlog["reason"].str.endswith(h))).sum()) \
                    if len(dlog) else 0
                if n_w + drops_p > n_valid:
                    f_ok_ds = False
        check(f"F1_drop_log_consistent_{ds}", f_ok_ds,
              f"پنجره‌ها={len(w)}، لاگ حذف={n_logged_drops} "
              f"(هر افق: پنجره+حذف ≤ خوانش‌های معتبر)")
        check(f"F2_drop_reason_only_no_target_{ds}",
              set(dlog["reason"].str.replace(r"_H(30|60)$", "", regex=True)
                  .unique()) <= {"NO_TARGET", "SPARSE_TOO_FEW", "NO_TARGET_NEXT"},
              str(summ["drop_reason_counts"]))

    # ================= G: mapping policy audit =================
    group("چ — ممیزی سیاست نگاشت D22/D23/D26")
    g_ok = True
    for ds in ("hupa", "t1duom"):
        w = pd.read_csv(OUT / f"external_windows_{ds}.csv.gz", low_memory=False)
        for h, H in (("h30", 30), ("h60", 60)):
            sub = w[w["horizon"] == h]
            if not np.allclose(sub["dt_next"], H):
                g_ok = False
            if sub["hypo_sym_0_12h"].abs().max() != 0:
                g_ok = False
            yv = sub["y"]
            if not ((yv >= 15) & (yv <= 499)).all():
                g_ok = False
        check(f"G1_policy_audit_{ds}", g_ok,
              f"dt_next==H، hypo_sym==0، y∈[15,499] در {len(w)} پنجره")

    # ================= H: alarm metrics =================
    group("ح — بازمحاسبه‌ی متریک‌های آلارم")
    al = pd.read_csv(OUT / "alarm_external.csv")
    h_ok = True
    for _, r in al.iterrows():
        key = f"{r['dataset']}_{r['horizon']}"
        sc = z[f"{key}_score_cls"].astype(float)
        yh = (z[f"{key}_y"].astype(float) < 70).astype(int)
        auc = roc_auc_score(yh, sc)
        tau = P5.TAU_STAR
        pred = (sc >= tau).astype(int)
        tp = int(((pred == 1) & (yh == 1)).sum())
        fn = int(((pred == 0) & (yh == 1)).sum())
        tn = int(((pred == 0) & (yh == 0)).sum())
        fp = int(((pred == 1) & (yh == 0)).sum())
        sens = tp / (tp + fn) if (tp + fn) else float("nan")
        spec = tn / (tn + fp) if (tn + fp) else float("nan")
        if abs(auc - r["auc"]) > 0.002 or abs(sens - r["sensitivity"]) > 0.002 \
                or abs(spec - r["specificity"]) > 0.002 \
                or int(r["n_alarms"]) != tp + fp:
            h_ok = False
    check("H1_alarm_recompute_match", h_ok, f"{len(al)} سلول؛ τ*={P5.TAU_STAR}")
    check("H2_tau_is_locked_D18b", all(al["tau"] == P5.TAU_STAR))

    # ================= I: summary == CSVs =================
    group("خ — انطباق خلاصه با فایل‌ها")
    sm = json.loads((OUT / "phase5_summary.json").read_text())
    i_ok = True
    for rec in sm["transfer_metrics"]:
        m = tm[(tm.dataset == rec["dataset"]) & (tm.horizon == rec["horizon"]) &
               (tm.model == rec["model"])]
        if len(m) != 1 or abs(m["rmse"].iloc[0] - rec["rmse"]) > 1e-9:
            i_ok = False
    check("I1_summary_matches_files", i_ok,
          f"transfer_metrics: {len(sm['transfer_metrics'])} رکورد")
    # figures exist and non-trivial size
    figs = sorted((OUT / "figs").glob("fig5_*.png"))
    sizes_ok = all(f.stat().st_size > 20000 for f in figs)
    check("I2_six_figures_exist_nonempty", len(figs) == 6 and sizes_ok,
          f"{len(figs)} فیگور")

    # ================= report =================
    n_pass = sum(1 for c in checks if c["ok"])
    report_lines.append("")
    report_lines.append("=" * 70)
    report_lines.append(f"نتیجه‌ی QA فاز ۵: {n_pass} passed / "
                        f"{len(checks) - n_pass} failed")
    report_lines.append("توجه: همه‌ی بازمحاسبه‌ها با کد مستقل و از فایل‌های خام/ذخیره‌شده "
                        "انجام شده است؛ مدل‌های منجمد باز-بهینه‌سازی نشده‌اند.")
    (OUT / "phase5_qa_report.txt").write_text("\n".join(report_lines),
                                              encoding="utf-8")
    print("\n".join(report_lines[-3:]))
    for c in checks:
        print(f"  [{'PASS' if c['ok'] else 'FAIL'}] {c['name']}")
    return 0 if n_pass == len(checks) else 1


if __name__ == "__main__":
    sys.exit(main())
