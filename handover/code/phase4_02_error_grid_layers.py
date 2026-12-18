#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
phase4_02_error_grid_layers.py — گام ۴.۲ فاز ۴.

سه لایه‌ی ارزیابی Error Grid (سند ۰۹ §۲):
  ۱) سراسری test: ۸ مدل روی هر ۲,۴۸۳ پنجره‌ی test
  ۲) بیمار-محور test: A0–A3 روی ۲,۰۲۰ پنجره‌ی P_eval (۱۳ بیمار test)
  ۳) بیمار-محور train_cv: A0–A3 روی ۷,۶۱۳ پنجره‌ی P_eval (۵۳ بیمار، fold-out)

هر سلول: درصد نواحی Clarke/Parkes A–E، A٪، A+B٪، D+E٪، MARD، ISO — کلی + به
تفکیک ۳ باند افق + E3/non-E3.

آماره (D17):
  - اصلی = سطح بیمار: Wilcoxon signed-rank (جفت‌ها) روی سهم ناحیه‌ی A per patient
    + Friedman/Nemenyi برای >۲ مدل.
  - فرعی = سطح پنجره: McNemar روی عضویت جفت‌شده در ناحیه‌ی A.

خروجی‌ها:
  results/phase4/error_grid_results.csv  — جدول کامل (هر سلول)
  results/phase4/error_grid_summary.json — خلاصه‌ی ساخت‌یافته
  results/phase4/statistical_tests.txt   — آماره‌ها
  results/phase4/figs/                    — فیگورها
"""
import sys, json, math
from pathlib import Path

HCODE = Path("/home/z/my-project/work/handover/code")
sys.path.insert(0, str(HCODE))

import numpy as np
import pandas as pd
from scipy import stats

from phase4_common import (BASE, OUT4, SEED, BANDS, ZONE_LABELS,
                           clarke_zone, parkes_zone, error_grid_report,
                           mard, iso_15197_compliance, per_patient_zone_fraction,
                           write_json)

# لایه‌بندی E3 (سند ۰۷ §۱): ۲۰ بیمار <۱۰۰ پنجره؛ ۳ نفر در test (14, 25, 40)
E3_PIDS = {6, 9, 11, 12, 13, 14, 15, 16, 17, 22, 23, 25, 32, 40, 44, 45, 46, 47, 57, 66}

MODELS_GLOBAL = ["naive", "slot_naive", "ridge", "arima",
                 "xgb_default", "bPSO_PSO", "bGWO_PSO", "Hyb_PSO"]
APPROACHES_PC = ["A0", "A1", "A2", "A3"]


# =====================================================================
# ابزار: ساخت ردیف‌های گزارش برای یک (ref, pred, band, pid, e3)
# =====================================================================
def zone_counts(zones):
    return {z: int((np.asarray(zones) == z).sum()) for z in ZONE_LABELS}


def zone_pcts(zones):
    n = len(zones)
    return {z: (np.asarray(zones) == z).sum() / n * 100.0 for z in ZONE_LABELS}


def make_rows(layer, model, ref, pred, band, pid, group_label, group_value):
    """ساخت ردیف‌های CSV برای یک زیرگروه."""
    ref = np.asarray(ref, dtype=float); pred = np.asarray(pred, dtype=float)
    n = len(ref)
    if n == 0:
        return []
    cz = clarke_zone(ref, pred)
    pz = parkes_zone(ref, pred)
    cp = zone_pcts(cz); pp = zone_pcts(pz)
    iso_n, _, iso_f = iso_15197_compliance(ref, pred)
    rows = [{
        "layer": layer, "model": model, "subgroup": group_label, "subgroup_value": group_value,
        "n": n,
        "clarke_A_pct": cp["A"], "clarke_B_pct": cp["B"], "clarke_C_pct": cp["C"],
        "clarke_D_pct": cp["D"], "clarke_E_pct": cp["E"],
        "clarke_AB_pct": cp["A"] + cp["B"], "clarke_DE_pct": cp["D"] + cp["E"],
        "parkes_A_pct": pp["A"], "parkes_B_pct": pp["B"], "parkes_C_pct": pp["C"],
        "parkes_D_pct": pp["D"], "parkes_E_pct": pp["E"],
        "parkes_AB_pct": pp["A"] + pp["B"], "parkes_DE_pct": pp["D"] + pp["E"],
        "mard_pct": mard(ref, pred), "iso_frac": iso_f,
    }]
    return rows


def eval_layer_overall_and_subgroups(layer, models_preds, df_meta):
    """ارزیابی یک لایه: کلی + ۳ باند + E3/non-E3.

    models_preds: dict {model_name: pred_array aligned with df_meta}
    df_meta: DataFrame با ستون‌های [band, patient_id] هم‌طول با pred
    """
    all_rows = []
    band_arr = df_meta["band"].values
    pid_arr = df_meta["patient_id"].values
    e3_arr = np.array([int(p) in E3_PIDS for p in pid_arr])
    ref = df_meta["y_true"].values.astype(float)

    for m, pred in models_preds.items():
        pred = np.asarray(pred, dtype=float)
        # کلی
        all_rows += make_rows(layer, m, ref, pred, band_arr, pid_arr, "overall", "all")
        # به تفکیک باند
        for b in BANDS:
            mask = band_arr == b
            all_rows += make_rows(layer, m, ref[mask], pred[mask],
                                  band_arr[mask], pid_arr[mask], "band", b)
        # E3 / non-E3
        all_rows += make_rows(layer, m, ref[e3_arr], pred[e3_arr],
                              band_arr[e3_arr], pid_arr[e3_arr], "e3", "E3")
        all_rows += make_rows(layer, m, ref[~e3_arr], pred[~e3_arr],
                              band_arr[~e3_arr], pid_arr[~e3_arr], "e3", "nonE3")
    return all_rows


# =====================================================================
# آماره‌ها
# =====================================================================
def mcnemar_test(b1, b2):
    """McNemar روی دو باینری (عضویت در ناحیه‌ی A). b1, b2: bool arrays.

    خروجی: (statistic, p_value, n01, n10) با اصلاح continuity.
    """
    b1 = np.asarray(b1, bool); b2 = np.asarray(b2, bool)
    n01 = int((~b1 & b2).sum())
    n10 = int((b1 & ~b2).sum())
    n = n01 + n10
    if n == 0:
        return 0.0, 1.0, n01, n10
    # continuity correction
    stat = (abs(n01 - n10) - 1) ** 2 / n if n > 0 else 0.0
    # exact for small n
    if n < 25:
        p = 2 * stats.binom.cdf(min(n01, n10), n, 0.5)
        p = min(p, 1.0)
    else:
        p = 1 - stats.chi2.cdf(stat, 1)
    return float(stat), float(p), n01, n10


def nemenyi_cd(k, n, alpha=0.05):
    """حد بحرانی Nemenyi برای k مدل روی n بیمار."""
    # جدول q_alpha برای alpha=0.05
    q_table = {3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.948, 8: 3.031}
    q = q_table.get(k, None)
    if q is None:
        return None
    return q * math.sqrt(k * (k + 1) / (6.0 * n))


def patient_zoneA_matrix(ref, pid, models_preds):
    """ماتریس [n_patients x n_models] از سهم ناحیه‌ی A per patient (Clarke).

    برای Friedman + Wilcoxon.
    """
    pids = sorted(set(pid.tolist()))
    mat = []
    for p in pids:
        m = pid == p
        row = []
        for mn in models_preds:
            z = clarke_zone(ref[m], models_preds[mn][m])
            row.append(float((z == "A").sum() / m.sum()))
        mat.append(row)
    return np.array(mat), pids


def run_stats_layer(layer, models_preds, ref, pid, label):
    """آماره‌ی کامل یک لایه."""
    out = {"layer": layer, "label": label, "n_windows": int(len(ref)),
           "n_patients": int(len(set(pid)))}

    # --- ماتریس سطح بیمار (سهم Clarke A per patient) ---
    mat, pids = patient_zoneA_matrix(ref, pid, models_preds)
    model_names = list(models_preds.keys())
    out["patient_zoneA_matrix_shape"] = list(mat.shape)

    # --- Wilcoxon جفت‌شده: هر مدل در برابر اول (کف لایه) ---
    wilcoxon = []
    base = model_names[0]
    for m in model_names[1:]:
        try:
            w, p = stats.wilcoxon(mat[:, 0], mat[:, list(model_names).index(m)])
            wilcoxon.append({"vs": base, "model": m,
                             "statistic": float(w), "p_value": float(p),
                             "mean_diff": float(np.mean(mat[:, list(model_names).index(m)] - mat[:, 0]))})
        except Exception as e:
            wilcoxon.append({"vs": base, "model": m, "error": str(e)})

    # --- Friedman (اگر >۲ مدل) ---
    friedman = None
    if len(model_names) > 2:
        try:
            chi2, p = stats.friedmanchisquare(*[mat[:, i] for i in range(mat.shape[1])])
            # رتبه‌های میانگین
            ranks = np.zeros_like(mat)
            for i in range(mat.shape[0]):
                ranks[i] = stats.rankdata(-mat[i])  # رتبه‌ی نزولی (بیشترین A = رتبه ۱)
            mean_ranks = ranks.mean(axis=0)
            cd = nemenyi_cd(len(model_names), mat.shape[0])
            friedman = {"chi2": float(chi2), "p_value": float(p), "df": len(model_names) - 1,
                        "mean_ranks": {model_names[i]: float(mean_ranks[i]) for i in range(len(model_names))},
                        "nemenyi_cd_0.05": float(cd) if cd else None,
                        "n_patients": int(mat.shape[0])}
        except Exception as e:
            friedman = {"error": str(e)}
    out["wilcoxon_vs_base"] = wilcoxon
    out["friedman"] = friedman

    # --- McNemar سطح پنجره (عضویت در Clarke A): هر مدل در برابر base ---
    mcnemar = []
    baseA = (clarke_zone(ref, models_preds[base]) == "A")
    for m in model_names[1:]:
        mA = (clarke_zone(ref, models_preds[m]) == "A")
        stat, p, n01, n10 = mcnemar_test(baseA, mA)
        mcnemar.append({"vs": base, "model": m, "statistic": stat, "p_value": p,
                        "n01": n01, "n10": n10})
    out["mcnemar_vs_base"] = mcnemar

    return out


# =====================================================================
# main
# =====================================================================
def main():
    print("=" * 76)
    print("گام ۴.۲ — سه لایه‌ی ارزیابی Error Grid + آماره")
    print("=" * 76)

    all_rows = []
    stats_all = {}

    # -----------------------------------------------------------------
    # لایه ۱: سراسری test
    # -----------------------------------------------------------------
    print("\n[لایه ۱] سراسری test (۲,۴۸۳ پنجره)...")
    d = np.load(BASE / "results" / "phase4" / "test_predictions_global.npz",
                allow_pickle=True)
    test_idx = d["test_idx"]
    pid_test = d["pid_test"]
    y_test = d["y_true_reg"]
    bands_test = d["bands_test"]
    df_meta_g = pd.DataFrame({"patient_id": pid_test, "band": bands_test,
                              "y_true": y_test})
    models_preds_g = {m: d["pred_" + m] for m in MODELS_GLOBAL}
    rows_g = eval_layer_overall_and_subgroups("global_test", models_preds_g, df_meta_g)
    all_rows += rows_g
    stats_all["global_test"] = run_stats_layer("global_test", models_preds_g,
                                               y_test, pid_test, "سراسری test (۸ مدل)")

    # -----------------------------------------------------------------
    # لایه ۲ و ۳: بیمار-محور (از predictions_long.csv فاز ۳)
    # -----------------------------------------------------------------
    print("\n[لایه ۲ و ۳] بیمار-محور (از predictions_long.csv فاز ۳)...")
    pl = pd.read_csv(BASE / "results" / "phase3" / "predictions_long.csv")
    for layer_name, sr_val, n_exp in [("patient_test", "test", 2020),
                                      ("patient_traincv", "train_cv", 7613)]:
        sub = pl[pl["split_role"] == sr_val].copy().reset_index(drop=True)
        assert len(sub) == n_exp, f"{layer_name}: got {len(sub)}, expected {n_exp}"
        df_meta_p = pd.DataFrame({"patient_id": sub["patient_id"].values,
                                  "band": sub["band"].values,
                                  "y_true": sub["y_true"].values.astype(float)})
        models_preds_p = {a: sub["pred_" + a].values.astype(float) for a in APPROACHES_PC}
        rows_p = eval_layer_overall_and_subgroups(layer_name, models_preds_p, df_meta_p)
        all_rows += rows_p
        stats_all[layer_name] = run_stats_layer(layer_name, models_preds_p,
                                                df_meta_p["y_true"].values,
                                                df_meta_p["patient_id"].values,
                                                f"بیمار-محور {sr_val} (A0–A3)")

    # -----------------------------------------------------------------
    # ذخیره‌ی CSV
    # -----------------------------------------------------------------
    df = pd.DataFrame(all_rows)
    out_csv = OUT4 / "error_grid_results.csv"
    df.to_csv(out_csv, index=False)
    print(f"\n[ذخیره] {out_csv} — {len(df)} ردیف")

    # -----------------------------------------------------------------
    # ذخیره‌ی آماره در فایل متنی + JSON
    # -----------------------------------------------------------------
    lines = []
    lines.append("=" * 76)
    lines.append("آماره‌ی فاز ۴ — ارزیابی Error Grid (D17)")
    lines.append("آزمون اصلی = سطح بیمار (Wilcoxon/Friedman روی سهم Clarke A per patient)")
    lines.append("آزمون فرعی = سطح پنجره (McNemar روی عضویت در Clarke A)")
    lines.append("=" * 76)
    for layer, st in stats_all.items():
        lines.append("")
        lines.append(f"### لایه: {st['label']}  (n_windows={st['n_windows']}, n_patients={st['n_patients']})")
        lines.append(f"  مدل‌ها: {list(stats_all[layer].get('friedman', {}).get('mean_ranks', {}).keys()) if stats_all[layer].get('friedman') else '?'}")
        fr = st.get("friedman")
        if fr and "chi2" in fr:
            lines.append(f"  Friedman: χ²={fr['chi2']:.3f}, df={fr['df']}, p={fr['p_value']:.4g}")
            lines.append(f"  رتبه‌های میانگین (کمتر=بهتر):")
            for m, r in sorted(fr["mean_ranks"].items(), key=lambda x: x[1]):
                lines.append(f"    {m}: {r:.3f}")
            if fr.get("nemenyi_cd_0.05"):
                lines.append(f"  حد بحرانی Nemenyi (α=0.05): {fr['nemenyi_cd_0.05']:.3f}")
        lines.append("  Wilcoxon جفت‌شده در برابر مدل اول (سطح بیمار):")
        for w in st["wilcoxon_vs_base"]:
            if "error" in w:
                lines.append(f"    {w['model']}: ERROR {w['error']}")
            else:
                sig = "***" if w["p_value"] < 0.001 else "**" if w["p_value"] < 0.01 else "*" if w["p_value"] < 0.05 else "ns"
                lines.append(f"    {w['model']:>14} vs {w['vs']}: W={w['statistic']:.1f}, p={w['p_value']:.4g} {sig}, mean_diff={w['mean_diff']:+.4f}")
        lines.append("  McNemar سطح پنجره (عضویت در Clarke A) در برابر مدل اول:")
        for mc in st["mcnemar_vs_base"]:
            sig = "***" if mc["p_value"] < 0.001 else "**" if mc["p_value"] < 0.01 else "*" if mc["p_value"] < 0.05 else "ns"
            lines.append(f"    {mc['model']:>14} vs {mc['vs']}: χ²={mc['statistic']:.2f}, p={mc['p_value']:.4g} {sig}, n01={mc['n01']}, n10={mc['n10']}")

    out_txt = OUT4 / "statistical_tests.txt"
    out_txt.write_text("\n".join(lines))
    print(f"[ذخیره] {out_txt}")
    write_json(stats_all, OUT4 / "error_grid_stats.json")
    print(f"[ذخیره] error_grid_stats.json")

    # -----------------------------------------------------------------
    # خلاصه‌ی JSON
    # -----------------------------------------------------------------
    summary = {
        "phase": "4.2",
        "n_rows": len(df),
        "layers": list(stats_all.keys()),
        "key_global_test": {
            m: {
                "clarke_AB": float(df[(df.layer == "global_test") & (df.model == m) & (df.subgroup == "overall")]["clarke_AB_pct"].iloc[0]),
                "parkes_AB": float(df[(df.layer == "global_test") & (df.model == m) & (df.subgroup == "overall")]["parkes_AB_pct"].iloc[0]),
                "parkes_DE": float(df[(df.layer == "global_test") & (df.model == m) & (df.subgroup == "overall")]["parkes_DE_pct"].iloc[0]),
                "mard": float(df[(df.layer == "global_test") & (df.model == m) & (df.subgroup == "overall")]["mard_pct"].iloc[0]),
            } for m in MODELS_GLOBAL
        },
    }
    write_json(summary, OUT4 / "error_grid_summary.json")
    print(f"[ذخیره] error_grid_summary.json")

    # -----------------------------------------------------------------
    # چاپ خلاصه
    # -----------------------------------------------------------------
    print("\n" + "=" * 76)
    print("خلاصه‌ی لایه‌ی سراسری test (overall):")
    print(f'{"مدل":<14} | {"Clarke A+B":>10} {"D+E":>6} | {"Parkes A+B":>10} {"D+E":>6} | {"MARD":>6} {"ISO":>5}')
    print("-" * 76)
    for m in MODELS_GLOBAL:
        r = df[(df.layer == "global_test") & (df.model == m) & (df.subgroup == "overall")].iloc[0]
        print(f'{m:<14} | {r["clarke_AB_pct"]:>9.1f}% {r["clarke_DE_pct"]:>5.1f}% | {r["parkes_AB_pct"]:>9.1f}% {r["parkes_DE_pct"]:>5.1f}% | {r["mard_pct"]:>5.1f}% {r["iso_frac"]*100:>4.1f}%')

    print("\nخلاصه‌ی لایه‌ی بیمار-محور test (overall, A0–A3):")
    for a in APPROACHES_PC:
        r = df[(df.layer == "patient_test") & (df.model == a) & (df.subgroup == "overall")].iloc[0]
        print(f'  {a}: Parkes A+B={r["parkes_AB_pct"]:.1f}%  D+E={r["parkes_DE_pct"]:.1f}%  MARD={r["mard_pct"]:.1f}%')

    print("\nخلاصه‌ی لایه‌ی بیمار-محور train_cv (overall, A0–A3):")
    for a in APPROACHES_PC:
        r = df[(df.layer == "patient_traincv") & (df.model == a) & (df.subgroup == "overall")].iloc[0]
        print(f'  {a}: Parkes A+B={r["parkes_AB_pct"]:.1f}%  D+E={r["parkes_DE_pct"]:.1f}%  MARD={r["mard_pct"]:.1f}%')

    print("\n[گام ۴.۲ کامل شد]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
