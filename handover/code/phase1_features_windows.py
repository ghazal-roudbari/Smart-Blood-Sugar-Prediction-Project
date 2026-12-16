#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
PHASE 1 - STEP 2: Leakage-safe window, feature and label construction for sparse-SMBG
forecasting on AIM'94 (UCI-34).

Task formulation (pre-registered, data-driven):
  * Forecast origin  t : a valid, non-censored glucose reading with sufficient history.
  * Primary target     : the NEXT glucose reading of the same patient (variable horizon,
                         median ~6 h)  ->  y_next (mg/dL) + y_hypo_next (<70 mg/dL).
  * Horizon bands      : short (dt<=120min) / standard (120<dt<=360) / long (>360).
  * 30/60-min horizons : coverage measured exactly and documented (expected infeasible
                         on AIM'94 -> deferred to external CGM validation in Phase 5).

Leakage safety by construction:
  * Every feature uses ONLY events with timestamp <= origin t (same-minute events are
    assumed co-observed, a clinically standard assumption for SMBG + injection).
  * Expanding patient statistics use non-censored readings strictly BEFORE t.
  * Patient-level splits guarantee no subject spans train/test (STEP 3).
  * Censored (HI/LO) readings are excluded from the numeric series and from targets.

Outputs
  download/data/processed/windows.csv          : one row per forecast origin
  download/data/processed/feature_dictionary.csv
  download/results/phase1/horizon_coverage.csv
  download/results/phase1/patient_splits.csv
  download/results/phase1/windows_summary.json
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path("/home/z/my-project/download/data/processed")
RES = Path("/home/z/my-project/download/results/phase1")
RES.mkdir(parents=True, exist_ok=True)
SEED = 42

# ------------------------------------------------------------------ parameters
MIN_HIST_READINGS = 3        # at least 3 prior glucose readings (for rolling stats)
MAX_PREV_GAP_MIN = 24 * 60   # previous reading must be within 24 h
MAX_NEXT_GAP_MIN = 24 * 60   # target must be within 24 h
MIN_NEXT_GAP_MIN = 20        # target must be >= 20 min later (excludes co-timestamp)
TAU_REG, TAU_LONG = 100.0, 900.0   # IOB proxy decay time constants (minutes)
H30_BAND, H60_BAND = (15, 45), (45, 105)   # matched 30/60-min target windows (min)

GLUCODES = {58: "pre_breakfast", 59: "post_breakfast", 60: "pre_lunch", 61: "post_lunch",
            62: "pre_supper", 63: "post_supper", 64: "pre_snack", 48: "unspecified", 57: "unspecified"}

np.random.seed(SEED)


def tw_mean(vals, ts, t_min):
    """Time-in-region (last-value-carry-forward) weighted mean of past readings up to t."""
    if len(vals) == 0:
        return np.nan
    ends = np.append(ts[1:], t_min)
    dur = np.maximum(ends - ts, 0.0)
    if dur.sum() == 0:
        return float(vals[-1])
    return float((vals * dur).sum() / dur.sum())


def build_windows():
    ev = pd.read_csv(DATA / "events_clean.csv", low_memory=False)
    ev["ts"] = pd.to_datetime(ev["datetime"], errors="coerce")
    ev = ev[ev["ts"].notna()].copy()
    ev["ts_min"] = ev["ts"].astype("int64") // 10**9 // 60

    # ---------------- glucose series (collapse same-timestamp duplicates) --------
    glu = ev[(ev["category"] == "glucose") & ev["value_num"].notna()].copy()
    glu["slot_pref"] = glu["code"].map(lambda c: 0 if c in (48, 57) else 1)  # prefer specific slot code
    glu = (glu.sort_values(["patient_id", "ts", "slot_pref"], kind="mergesort")
           .groupby(["patient_id", "ts"], as_index=False)
           .agg(value_num=("value_num", "mean"), censor=("censor", "first"), code=("code", "first"))
           .sort_values(["patient_id", "ts"], kind="mergesort").reset_index(drop=True))

    ins = ev[ev["category"] == "insulin"].sort_values(["patient_id", "ts"], kind="mergesort")
    meal = ev[ev["category"] == "meal"].sort_values(["patient_id", "ts"], kind="mergesort")
    ex = ev[ev["category"] == "exercise"].sort_values(["patient_id", "ts"], kind="mergesort")
    sym = ev[ev["category"] == "symptom"].sort_values(["patient_id", "ts"], kind="mergesort")

    rows, coverage_rows = [], []
    for pid, g in glu.groupby("patient_id", sort=True):
        g = g.reset_index(drop=True)
        ts_min = (g["ts"].astype("int64") // 10**9 // 60).to_numpy(dtype=float)
        vals = g["value_num"].to_numpy(dtype=float)
        censor = g["censor"].fillna("").to_numpy()
        codes = g["code"].to_numpy()

        ins_p = ins[ins["patient_id"] == pid]
        ins_ts = (ins_p["ts"].astype("int64") // 10**9 // 60).to_numpy(dtype=float) if len(ins_p) else np.array([])
        ins_v = ins_p["value_num"].to_numpy(dtype=float) if len(ins_p) else np.array([])
        ins_reg = (ins_p["code"].to_numpy() == 33) if len(ins_p) else np.array([], dtype=bool)

        meal_ts = (meal.loc[meal["patient_id"] == pid, "ts"].astype("int64") // 10**9 // 60).to_numpy(dtype=float)
        ex_ts = (ex.loc[ex["patient_id"] == pid, "ts"].astype("int64") // 10**9 // 60).to_numpy(dtype=float)
        sym_ts = (sym.loc[sym["patient_id"] == pid, "ts"].astype("int64") // 10**9 // 60).to_numpy(dtype=float)

        n_h30, n_h60 = 0, 0
        for i in range(len(g)):
            t_min = ts_min[i]
            # ---- numeric history: non-censored readings strictly BEFORE t ----
            hist_idx = np.where((ts_min < t_min) & (censor == ""))[0]
            if len(hist_idx) < MIN_HIST_READINGS:
                continue
            gap_prev = t_min - ts_min[hist_idx[-1]]
            if gap_prev <= 0 or gap_prev > MAX_PREV_GAP_MIN:
                continue
            # ---- target: next reading ----
            if i == len(g) - 1:
                continue
            dt_next = ts_min[i + 1] - t_min
            if not (MIN_NEXT_GAP_MIN <= dt_next <= MAX_NEXT_GAP_MIN):
                continue
            if censor[i] != "" or censor[i + 1] != "":
                continue
            # ---- 30/60-min matched-pair coverage probe (any later reading) ----
            later = ts_min[(ts_min > t_min) & (ts_min <= t_min + MAX_NEXT_GAP_MIN)]
            n_h30 += int(((later - t_min >= H30_BAND[0]) & (later - t_min <= H30_BAND[1])).sum())
            n_h60 += int(((later - t_min >= H60_BAND[0]) & (later - t_min <= H60_BAND[1])).sum())

            # ---- lags: current reading + two prior ----
            g_now = vals[i]
            g_prev, g_prev2 = vals[hist_idx[-1]], vals[hist_idx[-2]]
            gap_prev2 = t_min - ts_min[hist_idx[-2]]
            roc = (g_now - g_prev) / gap_prev if gap_prev > 0 else np.nan
            # ---- time-weighted rolling means ----
            h_ts, h_val = ts_min[hist_idx], vals[hist_idx]
            m24 = tw_mean(h_val[h_ts >= t_min - 1440], h_ts[h_ts >= t_min - 1440], t_min)
            m48 = tw_mean(h_val, h_ts, t_min)
            n24 = int((h_ts >= t_min - 1440).sum())
            gap48 = float(np.max(np.diff(np.append(h_ts, t_min)))) if len(h_ts) >= 2 else np.nan
            rpd7 = int((h_ts >= t_min - 7 * 1440).sum()) / 7.0
            # ---- time of day ----
            t_od = t_min % 1440
            tod_sin, tod_cos = np.sin(2 * np.pi * t_od / 1440), np.cos(2 * np.pi * t_od / 1440)
            slot = GLUCODES.get(int(codes[i]), "unspecified")
            # ---- insulin (events with ts <= t: same-minute co-observed) ----
            if len(ins_ts):
                sel = ins_ts <= t_min
                it, iv_, ireg = ins_ts[sel], ins_v[sel], ins_reg[sel]
                age = t_min - it
                u02 = float(iv_[(age >= 0) & (age < 120)].sum())
                u26 = float(iv_[(age >= 120) & (age < 360)].sum())
                u612 = float(iv_[(age >= 360) & (age < 720)].sum())
                u1224 = float(iv_[(age >= 720) & (age <= 1440)].sum())
                reg06 = float(iv_[(ireg) & (age >= 0) & (age < 360)].sum())
                long06 = float(iv_[(~ireg) & (age >= 0) & (age < 360)].sum())
                iob_r = float((iv_[ireg] * np.exp(-(t_min - it[ireg]) / TAU_REG)).sum())
                iob_l = float((iv_[~ireg] * np.exp(-(t_min - it[~ireg]) / TAU_LONG)).sum())
            else:
                u02 = u26 = u612 = u1224 = reg06 = long06 = iob_r = iob_l = 0.0
            # ---- contextual event counts ----
            def cnt(arr, lo, hi):
                if len(arr) == 0:
                    return 0
                a = t_min - arr
                return int(((a >= lo) & (a < hi)).sum())
            meal01, meal13, meal36 = cnt(meal_ts, 0, 60), cnt(meal_ts, 60, 180), cnt(meal_ts, 180, 360)
            ex02, ex212 = cnt(ex_ts, 0, 120), cnt(ex_ts, 120, 720)
            sym012 = cnt(sym_ts, 0, 720)
            # ---- expanding patient stats (strictly before t, min 5 readings) ----
            pt_med = float(np.median(h_val)) if len(h_val) >= 5 else np.nan
            pt_std = float(np.std(h_val, ddof=1)) if len(h_val) >= 5 else np.nan
            pt_hypo = float((h_val < 70).mean()) if len(h_val) >= 5 else np.nan

            y = vals[i + 1]
            rows.append(dict(
                patient_id=int(pid), origin_ts=str(g["ts"].iloc[i])[:19], origin_code=int(codes[i]), slot=slot,
                g_now=g_now, g_prev=g_prev, gap_prev=float(gap_prev),
                g_prev2=g_prev2, gap_prev2=float(gap_prev2), roc_mgdl_min=roc,
                tw_mean_24h=m24, tw_mean_48h=m48, n_read_24h=n24, n_read_48h=int(len(h_val)),
                max_gap_48h=gap48, read_per_day_7d=rpd7,
                tod_sin=tod_sin, tod_cos=tod_cos,
                ins_u_0_2h=u02, ins_u_2_6h=u26, ins_u_6_12h=u612, ins_u_12_24h=u1224,
                ins_reg_0_6h=reg06, ins_long_0_6h=long06, iob_reg=iob_r, iob_long=iob_l,
                meal_0_1h=meal01, meal_1_3h=meal13, meal_3_6h=meal36,
                ex_0_2h=ex02, ex_2_12h=ex212, hypo_sym_0_12h=sym012,
                pt_med_hist=pt_med, pt_std_hist=pt_std, pt_hypo_rate_hist=pt_hypo, pt_n_hist=int(len(h_val)),
                dt_next=float(dt_next), y_next=float(y),
                y_hypo_next=int(y < 70), y_severe_next=int(y < 54),
                band=("short" if dt_next <= 120 else "standard" if dt_next <= 360 else "long"),
            ))
        coverage_rows.append(dict(patient_id=int(pid), n_glucose_series=len(g),
                                  n_origins=0, n_h30_pairs=n_h30, n_h60_pairs=n_h60))
    return pd.DataFrame(rows), pd.DataFrame(coverage_rows)


def assign_splits(w, quality):
    """Deterministic patient-level split: sort usable patients by hypo prevalence (then
    volume, then id); every 5th patient -> held-out test; remainder round-robin to 5 CV folds."""
    q = quality[quality["usable"]][["patient_id", "n_glucose_usable", "hypo_pct_lt70"]].copy()
    n_g = w.groupby("patient_id").size().rename("n_windows").reset_index()
    q = q.merge(n_g, on="patient_id", how="inner")
    q = q.sort_values(["hypo_pct_lt70", "n_glucose_usable", "patient_id"]).reset_index(drop=True)
    q["split_role"] = np.where(np.arange(len(q)) % 5 == 4, "test", "train_cv")
    folds, fi = [], 0
    for _, r in q.iterrows():
        if r["split_role"] == "train_cv":
            folds.append(fi % 5 + 1)
            fi += 1
        else:
            folds.append(0)
    q["cv_fold"] = folds
    return q[["patient_id", "n_glucose_usable", "n_windows", "hypo_pct_lt70", "split_role", "cv_fold"]]


def feature_dictionary():
    F = [
        ("patient_id / origin_ts / origin_code / slot", "key-cat", "کلیدها و کد بالینی خوانش فعلی", "slot در فاز ۲ one-hot می‌شود؛ همه در لحظه مبدأ معلوم‌اند"),
        ("g_now", "numeric", "مقدار گلوکز خوانش فعلی (مبدأ پیش‌بینی) mg/dL", "قوی‌ترین پیش‌بین؛ معلوم در لحظه مبدأ"),
        ("g_prev, g_prev2", "numeric", "دو خوانش قبلی گلوکز (mg/dL)", "از تاریخچه غیرسانسورشده قبل از مبدأ"),
        ("gap_prev, gap_prev2", "numeric", "فاصله زمانی تا خوانش قبلی/پیش‌قبلی (دقیقه)", "ویژگی آگاه از پراکندگی (sparse-aware)"),
        ("roc_mgdl_min", "numeric", "نرخ تغییر گلوکز دو خوانش آخر (mg/dL/min)", "دینامیک سریع تغییر"),
        ("tw_mean_24h, tw_mean_48h", "numeric", "میانگین وزن‌دار زمانی ۲۴/۴۸ ساعت گذشته", "وزن = مدت ماندن هر خوانش به‌عنوان آخرین مقدار"),
        ("n_read_24h, n_read_48h", "numeric", "تعداد خوانش در ۲۴/۴۸ ساعت گذشته", "تراکم نمونه‌برداری"),
        ("max_gap_48h", "numeric", "بزرگ‌ترین شکاف ۴۸ ساعت گذشته (دقیقه)", "نشانگر کیفیت داده"),
        ("read_per_day_7d", "numeric", "میانگین خوانش روزانه ۷ روز گذشته", "رفتار پایش بیمار"),
        ("tod_sin, tod_cos", "numeric", "کدگذاری سینوسی زمان روز (دوره ۲۴h)", "ریتم شبانه‌روزی بدون گسست نیمه‌شب"),
        ("ins_u_0_2h, ins_u_2_6h, ins_u_6_12h, ins_u_12_24h", "numeric", "جمع دوز انسولین در پنجره‌های گذشته (واحد)", "رخدادهای ts<=مبدأ؛ فرض هم‌مشاهده‌گی دقيقه یکسان"),
        ("ins_reg_0_6h, ins_long_0_6h", "numeric", "دوز سریع‌اثر (کد ۳۳) / طول‌اثر (۳۴-۳۵) در ۶ ساعت گذشته", "جداسازی دینامیک اثر"),
        ("iob_reg, iob_long", "numeric", "انسولین فعال تخمینی (IOB proxy) با واپاشی نمایی", "tau=100min سریع‌اثر، tau=900min طول‌اثر"),
        ("meal_0_1h, meal_1_3h, meal_3_6h", "numeric", "تعداد رخداد وعده غذایی (کد ۶۶-۶۸) در بازه‌های گذشته", "کم‌رخداد؛ وزن کم ولی مفید"),
        ("ex_0_2h, ex_2_12h", "numeric", "تعداد رخداد ورزش (کد ۶۹-۷۱) در بازه‌های گذشته", ""),
        ("hypo_sym_0_12h", "numeric", "تعداد علائم هیپوگلی‌می (کد ۶۵) در ۱۲ ساعت گذشته", "نشانه بالینی خطر"),
        ("pt_med_hist, pt_std_hist", "numeric", "میانه/انحراف معیار تاریخچه گلوکز بیمار تا قبل از مبدأ", "آمار انبساطی؛ حداقل ۵ خوانش، وگرنه NaN"),
        ("pt_hypo_rate_hist", "numeric", "نسبت هیپوگلی‌می در تاریخچه بیمار تا قبل از مبدأ", "شخصی‌سازی بدون نشت"),
        ("pt_n_hist", "numeric", "تعداد خوانش‌های تاریخچه بیمار تا قبل از مبدأ", "ابعاد داده شخصی"),
        ("dt_next", "numeric(meta)", "افق واقعی تا خوانش بعدی (دقیقه)", "هم ورودی مدل است هم لایه ارزیابی"),
        ("y_next", "label-reg", "برچسب رگرسیون: گلوکز خوانش بعدی (mg/dL)", "هدف اصلی فاز ۲"),
        ("y_hypo_next", "label-cls", "برچسب طبقه‌بندی: خوانش بعدی < ۷۰ mg/dL", "هدف بالینی فاز ۲"),
        ("y_severe_next", "label-cls", "برچسب: خوانش بعدی < ۵۴ mg/dL", "کم‌شیوع؛ فقط گزارشی"),
        ("band", "stratum", "باند افق: short(<=120) / standard(120-360) / long(>360)", "ارزیابی لایه‌بندی‌شده"),
        ("split_role, cv_fold", "protocol", "نقش بیمار (test/train_cv) و شماره فولد CV", "تقسیم سطح بیمار، گام ۳"),
    ]
    return pd.DataFrame(F, columns=["feature", "type", "description_fa", "note"])


def main():
    w, cov = build_windows()
    quality = pd.read_csv(RES / "data_quality_per_patient.csv")
    usable_pids = quality.loc[quality["usable"], "patient_id"].tolist()   # Phase-0 usability filter (66)
    w = w[w["patient_id"].isin(usable_pids)].reset_index(drop=True)
    cov["usable"] = cov["patient_id"].isin(usable_pids)
    splits = assign_splits(w, quality)
    w = w.merge(splits[["patient_id", "split_role", "cv_fold"]], on="patient_id", how="left")

    w.to_csv(DATA / "windows.csv", index=False)
    splits.to_csv(RES / "patient_splits.csv", index=False)
    cov["n_origins"] = cov["patient_id"].map(w.groupby("patient_id").size()).fillna(0).astype(int)
    cov.to_csv(RES / "horizon_coverage.csv", index=False)
    feature_dictionary().to_csv(DATA / "feature_dictionary.csv", index=False)

    band_counts = w["band"].value_counts().to_dict()
    split_summary = {}
    for role, gg in w.groupby("split_role"):
        split_summary[role] = dict(
            patients=int(gg["patient_id"].nunique()), windows=int(len(gg)),
            hypo_rate_pct=round(float(gg["y_hypo_next"].mean()) * 100, 2),
            glucose_mean=round(float(gg["y_next"].mean()), 1))
    summary = dict(
        seed=SEED,
        formulation="next-reading forecasting (variable horizon) + horizon-stratified evaluation",
        n_windows=int(len(w)),
        n_patients=int(w["patient_id"].nunique()),
        band_counts=band_counts,
        band_dt_ranges_min=dict(short="<=120", standard="120-360", long=">360"),
        split_summary=split_summary,
        hypo_prevalence_pct=round(float(w["y_hypo_next"].mean()) * 100, 2),
        severe_prevalence_pct=round(float(w["y_severe_next"].mean()) * 100, 2),
        dt_next_median_min=float(w["dt_next"].median()),
        dt_next_p25_min=float(w["dt_next"].quantile(.25)),
        dt_next_p75_min=float(w["dt_next"].quantile(.75)),
        h30_matched_pairs=int(cov["n_h30_pairs"].sum()),
        h60_matched_pairs=int(cov["n_h60_pairs"].sum()),
        n_model_features=int(len(w.columns) - 9),   # all except keys/labels/protocol
        leakage_rules=[
            "features use events with ts <= origin (same-minute co-observed)",
            "expanding patient stats strictly BEFORE origin (>=5 readings else NaN)",
            "target = next reading, dt_next in [20,1440] min",
            "censored (HI/LO) readings excluded from numeric series and targets",
            "same-timestamp duplicate glucose readings collapsed (mean, specific code kept)",
            "patient-level split: no subject spans train/test",
        ],
        parameters=dict(min_hist=MIN_HIST_READINGS, max_prev_gap_min=MAX_PREV_GAP_MIN,
                        max_next_gap_min=MAX_NEXT_GAP_MIN, min_next_gap_min=MIN_NEXT_GAP_MIN,
                        tau_reg=TAU_REG, tau_long=TAU_LONG,
                        h30_band=list(H30_BAND), h60_band=list(H60_BAND)),
    )
    (RES / "windows_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print("\n--- splits head ---")
    print(splits.head(15).to_string(index=False))
    print("\n--- windows head ---")
    print(w.head(4).to_string(index=False))


if __name__ == "__main__":
    main()
