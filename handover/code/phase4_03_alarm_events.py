#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
phase4_03_alarm_events.py — گام ۴.۳ فاز ۴ (D18 + D19).

بخش ۱ — نقطه‌ی کاری آلارم هیپوگلی‌می (D18):
  - ورودی: امتیازهای سر هیپوی قفل‌شده (Hyb_PSO_cls).
  - **انتخاب آستانه فقط روی train_cv** (fold-out از predictions_long.csv، بی‌طرف).
    test فقط ارزیابی تأییدی است (قانون طلایی ضد-نشت فاز ۴).
  - جدول کاندیدها: τ ∈ {0.30,0.40,0.50,0.60,0.70} + Youden سراسری train_cv
    + «Sens≥0.70 با بیشترین Spec» + «Spec≥0.80 با بیشترین Sens».
  - متریک هر τ: Sens/Spec/F1/PPV/NPV + بار آلارم (آلارم به‌ازای بیمار-هفته).
  - پیشنهاد پایه = Youden سراسری train_cv.

بخش ۲ — تحلیل رویدادمحور (D19، گزارشی/اکتشافی):
  - «اپیزود هیپو» = بیشینه‌ی دنباله‌ای از پنجره‌های یک بیمار با y_hypo_next=1 که
    فاصله‌ی مبدأهای متوالی ≤ ۴۸ ساعت باشد.
  - «تشخیص» = وجود ≥۱ پیش‌بینی مثبت (آستانه‌ی D18) در پنجره‌های همان اپیزود.
  - متریک: Sensitivity رویدادی + FP/۳۰روز بیمار (FP که به هیچ اپیزودی نزدیک نیست).
  - یادداشت محدودیت: SMBG پراکنده است؛ اپیزود یک تقریب مستند است.

خروجی‌ها:
  results/phase4/alarm_operating_points.csv
  results/phase4/hypo_events_analysis.csv
  results/phase4/alarm_summary.json
  results/phase4/figs/fig_alarm_operating_points.png
"""
import sys, json
from pathlib import Path
from datetime import timedelta

HCODE = Path("/home/z/my-project/work/handover/code")
sys.path.insert(0, str(HCODE))

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import (roc_auc_score, f1_score, recall_score,
                             precision_score, confusion_matrix, roc_curve)

from phase4_common import BASE, OUT4, SEED, write_json

FIGS = OUT4 / "figs"; FIGS.mkdir(parents=True, exist_ok=True)

# =====================================================================
# ابزارهای متریک
# =====================================================================
def cls_metrics(y_true, y_pred):
    """Sens/Spec/F1/PPV/NPV از y_pred (hard label)."""
    y_true = np.asarray(y_true); y_pred = np.asarray(y_pred)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    sens = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    f1 = f1_score(y_true, y_pred, zero_division=0)
    ppv = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    npv = tn / (tn + fn) if (tn + fn) > 0 else 0.0
    return {"sens": float(sens), "spec": float(spec), "f1": float(f1),
            "ppv": float(ppv), "npv": float(npv),
            "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn)}


def alarm_burden(pid, origin_ts, y_pred, observation_days_per_patient):
    """بار آلارم = تعداد آلارم به‌ازای هر بیمار-هفته.

    y_pred: hard label (1=آلارم). observation_days_per_patient: dict {pid: days}.
    خروجی: float (alarms/patient-week).
    """
    pid = np.asarray(pid); y_pred = np.asarray(y_pred)
    total_alarms = 0
    total_weeks = 0.0
    for p in np.unique(pid):
        m = pid == p
        n_alarm = int(y_pred[m].sum())
        days = observation_days_per_patient.get(int(p), 0)
        weeks = days / 7.0 if days > 0 else 0
        total_alarms += n_alarm
        total_weeks += weeks
    return float(total_alarms / total_weeks) if total_weeks > 0 else float("nan")


def observation_days(pid, origin_ts):
    """روزهای مشاهده‌ی هر بیمار = (max_ts - min_ts) به روز."""
    out = {}
    pid = np.asarray(pid)
    origin_ts = pd.to_datetime(origin_ts)
    for p in np.unique(pid):
        m = pid == p
        ts = origin_ts[m]
        days = (ts.max() - ts.min()).total_seconds() / 86400.0
        out[int(p)] = max(days, 1.0)  # حداقل ۱ روز
    return out


def youden_threshold(y_true, y_score):
    """آستانه‌ی Youden سراسری (max(Sens+Spec-1))."""
    fpr, tpr, thr = roc_curve(y_true, y_score)
    j = tpr - fpr
    idx = int(np.argmax(j))
    return float(thr[idx]), float(j[idx])


# =====================================================================
# بخش ۱: نقطه‌ی کاری آلارم (D18)
# =====================================================================
def load_predictions_long_with_ts():
    """بارگذاری predictions_long.csv با origin_ts (merge از windows.csv با row_idx)."""
    pl = pd.read_csv(BASE / "results" / "phase3" / "predictions_long.csv")
    w_ts = pd.read_csv(BASE / "data" / "processed" / "windows.csv",
                       usecols=["origin_ts"])
    w_ts["row_idx"] = w_ts.index
    pl = pl.merge(w_ts, on="row_idx", how="left")
    assert pl["origin_ts"].notna().all(), "برخی ردیف‌ها origin_ts ندارند"
    pl["origin_ts"] = pd.to_datetime(pl["origin_ts"])
    return pl


def run_alarm_analysis():
    print("=" * 76)
    print("گام ۴.۳ — بخش ۱: نقطه‌ی کاری آلارم هیپو (D18)")
    print("  قانون: انتخاب آستانه فقط روی train_cv (fold-out، بی‌طرف)")
    print("=" * 76)

    pl = load_predictions_long_with_ts()

    # --- لایه‌ی train_cv: برای انتخاب آستانه ---
    tr = pl[pl["split_role"] == "train_cv"].copy().reset_index(drop=True)
    y_tr = tr["y_cls"].values.astype(int)
    score_tr = tr["score_cls"].values.astype(float)
    pid_tr = tr["patient_id"].values
    ts_tr = tr["origin_ts"].values
    obs_tr = observation_days(pid_tr, ts_tr)
    print(f"\n[train_cv] n={len(tr)}, n_pos={int(y_tr.sum())} ({y_tr.mean()*100:.1f}%)")
    print(f"  AUC train_cv = {roc_auc_score(y_tr, score_tr):.4f}")

    # --- لایه‌ی test: فقط ارزیابی تأییدی ---
    te = pl[pl["split_role"] == "test"].copy().reset_index(drop=True)
    # برای test امتیاز کامل سر هیپو از npz فاز ۳ (۲,۴۸۳ پنجره) — ولی predictions_long فقط ۲,۰۲۰ P_eval دارد.
    # برای D18 از همان ۲,۰۲۰ P_eval استفاده می‌کنیم (لایه‌ی بیمار-محور).
    y_te = te["y_cls"].values.astype(int)
    score_te = te["score_cls"].values.astype(float)
    pid_te = te["patient_id"].values
    ts_te = te["origin_ts"].values
    obs_te = observation_days(pid_te, ts_te)
    print(f"[test] n={len(te)}, n_pos={int(y_te.sum())} ({y_te.mean()*100:.1f}%)")
    print(f"  AUC test = {roc_auc_score(y_te, score_te):.4f}")

    # --- آستانه‌ی Youden سراسری train_cv ---
    tau_youden, j_youden = youden_threshold(y_tr, score_tr)
    print(f"\n[Youden سراسری train_cv] τ* = {tau_youden:.4f}, J = {j_youden:.4f}")

    # --- جدول کاندیداها ---
    candidates = [0.30, 0.40, 0.50, 0.60, 0.70, tau_youden]

    # دو گزینه‌ی بالینی: روی train_cv جستجو در یک شبکه‌ی ریز
    fine = np.arange(0.05, 0.95, 0.01)
    # «Sens≥0.70 با بیشترین Spec»
    best_sens70 = None
    for t in fine:
        m = cls_metrics(y_tr, (score_tr >= t).astype(int))
        if m["sens"] >= 0.70:
            if best_sens70 is None or m["spec"] > best_sens70["spec"]:
                best_sens70 = {"tau": float(t), **m}
    # «Spec≥0.80 با بیشترین Sens»
    best_spec80 = None
    for t in fine:
        m = cls_metrics(y_tr, (score_tr >= t).astype(int))
        if m["spec"] >= 0.80:
            if best_spec80 is None or m["sens"] > best_spec80["sens"]:
                best_spec80 = {"tau": float(t), **m}
    if best_sens70:
        candidates.append(best_sens70["tau"])
    if best_spec80:
        candidates.append(best_spec80["tau"])
    candidates = sorted(set(round(c, 4) for c in candidates))

    rows = []
    for tau in candidates:
        # --- train_cv (انتخاب) ---
        pred_tr = (score_tr >= tau).astype(int)
        m_tr = cls_metrics(y_tr, pred_tr)
        burden_tr = alarm_burden(pid_tr, ts_tr, pred_tr, obs_tr)
        # --- test (تأیید) ---
        pred_te = (score_te >= tau).astype(int)
        m_te = cls_metrics(y_te, pred_te)
        burden_te = alarm_burden(pid_te, ts_te, pred_te, obs_te)

        rows.append({
            "tau": tau,
            "selection_basis": ("Youden_traincv" if abs(tau - tau_youden) < 1e-4
                                else "Sens>=0.70" if best_sens70 and abs(tau - best_sens70["tau"]) < 1e-4
                                else "Spec>=0.80" if best_spec80 and abs(tau - best_spec80["tau"]) < 1e-4
                                else "fixed_candidate"),
            "traincv_sens": m_tr["sens"], "traincv_spec": m_tr["spec"],
            "traincv_f1": m_tr["f1"], "traincv_ppv": m_tr["ppv"], "traincv_npv": m_tr["npv"],
            "traincv_alarms_per_patient_week": burden_tr,
            "test_sens": m_te["sens"], "test_spec": m_te["spec"],
            "test_f1": m_te["f1"], "test_ppv": m_te["ppv"], "test_npv": m_te["npv"],
            "test_alarms_per_patient_week": burden_te,
        })

    df_op = pd.DataFrame(rows)
    out_csv = OUT4 / "alarm_operating_points.csv"
    df_op.to_csv(out_csv, index=False)
    print(f"\n[ذخیره] {out_csv}")
    print()
    print("جدول نقاط کاری (τ روی train_cv انتخاب، test فقط تأیید):")
    print(f'{"τ":>6} {"basis":<16} | {"tr_Sens":>7} {"tr_Spec":>7} {"tr_F1":>6} {"tr_alm/wk":>9} | {"te_Sens":>7} {"te_Spec":>7} {"te_F1":>6} {"te_alm/wk":>9}')
    print("-" * 100)
    for _, r in df_op.iterrows():
        print(f'{r["tau"]:>6.2f} {r["selection_basis"]:<16} | {r["traincv_sens"]:>6.3f} {r["traincv_spec"]:>7.3f} {r["traincv_f1"]:>6.3f} {r["traincv_alarms_per_patient_week"]:>9.2f} | {r["test_sens"]:>6.3f} {r["test_spec"]:>7.3f} {r["test_f1"]:>6.3f} {r["test_alarms_per_patient_week"]:>9.2f}')

    # پیشنهاد پایه = Youden
    proposed = tau_youden
    print(f"\n>>> پیشنهاد پایه (D18): τ = {proposed:.4f} (Youden سراسری train_cv)")
    print(">>> قفل نهایی نقطه‌ی کاری با تأیید کاربر (D18-b) انجام می‌شود.")

    return {
        "tau_youden_traincv": tau_youden,
        "j_youden": j_youden,
        "auc_traincv": float(roc_auc_score(y_tr, score_tr)),
        "auc_test": float(roc_auc_score(y_te, score_te)),
        "candidates": candidates,
        "best_sens70": best_sens70,
        "best_spec80": best_spec80,
        "proposed_tau": proposed,
        "operating_points": df_op.to_dict(orient="records"),
        "n_traincv": int(len(tr)), "n_test": int(len(te)),
    }


# =====================================================================
# بخش ۲: تحلیل رویدادمحور (D19)
# =====================================================================
def run_event_analysis(tau):
    print("\n" + "=" * 76)
    print("گام ۴.۳ — بخش ۲: تحلیل رویدادمحور هیپو (D19)")
    print(f"  آستانه‌ی D18 = {tau:.4f}")
    print("=" * 76)

    pl = load_predictions_long_with_ts()

    # --- تعریف اپیزود: دنباله‌ای از پنجره‌های یک بیمار با y_cls=1، فاصله ≤۴۸ ساعت ---
    EPISODE_GAP = pd.Timedelta(hours=48)

    event_rows = []
    for layer_name, sr_val in [("train_cv", "train_cv"), ("test", "test")]:
        sub = pl[pl["split_role"] == sr_val].sort_values(
            ["patient_id", "origin_ts"]).reset_index(drop=True)
        score = sub["score_cls"].values.astype(float)
        y = sub["y_cls"].values.astype(int)
        pid = sub["patient_id"].values
        ts = sub["origin_ts"].values
        pred = (score >= tau).astype(int)

        # --- یافتن اپیزودها per patient ---
        n_episodes = 0
        n_episodes_detected = 0
        episode_lengths = []
        n_fp_far = 0  # FP که به هیچ اپیزودی نزدیک نیست (≤48h)
        n_patients_with_episode = 0

        # محاسبه‌ی روزهای مشاهده برای نرمال‌سازی
        obs = observation_days(pid, ts)

        for p in np.unique(pid):
            m = pid == p
            idx = np.where(m)[0]
            if len(idx) == 0:
                continue
            ts_p = ts[idx]
            y_p = y[idx]
            pred_p = pred[idx]

            # یافتن شروع اپیزودها: دنباله‌های متوالی از y=1 با gap ≤48h
            pos_idx = np.where(y_p == 1)[0]
            if len(pos_idx) > 0:
                # گروه‌بندی pos_idx بر اساس gap
                groups = [[pos_idx[0]]]
                for k in range(1, len(pos_idx)):
                    gap = (ts_p[pos_idx[k]] - ts_p[groups[-1][-1]]).astype('timedelta64[s]').astype(float) / 86400.0
                    if gap <= 2.0:  # 48h = 2 days
                        groups[-1].append(pos_idx[k])
                    else:
                        groups.append([pos_idx[k]])
                p_has_episode = False
                for g in groups:
                    n_episodes += 1
                    episode_lengths.append(len(g))
                    # تشخیص: حداقل یک pred=1 در همین پنجره‌ها
                    if pred_p[g].sum() >= 1:
                        n_episodes_detected += 1
                        p_has_episode = True
                if p_has_episode:
                    n_patients_with_episode += 1

            # FP دور: پنجره‌هایی با pred=1 که y=0 و در ۴۸ ساعت هیچ اپیزودی (y=1) ندارند
            for k in range(len(idx)):
                if pred_p[k] == 1 and y_p[k] == 0:
                    # آیا در ۴۸ ساعت قبل/بعد اپیزودی هست؟
                    t_k = ts_p[k]
                    near_episode = False
                    for j in range(len(idx)):
                        if y_p[j] == 1:
                            gap = abs((ts_p[j] - t_k).astype('timedelta64[s]').astype(float) / 86400.0)
                            if gap <= 2.0:
                                near_episode = True
                                break
                    if not near_episode:
                        n_fp_far += 1

        total_days = sum(obs.values())
        fp_per_30days = n_fp_far / (total_days / 30.0) if total_days > 0 else float("nan")
        sens_event = n_episodes_detected / n_episodes if n_episodes > 0 else float("nan")

        event_rows.append({
            "layer": layer_name,
            "n_episodes": n_episodes,
            "n_episodes_detected": n_episodes_detected,
            "event_sensitivity": sens_event,
            "n_patients_with_episode": n_patients_with_episode,
            "mean_episode_length": float(np.mean(episode_lengths)) if episode_lengths else 0.0,
            "n_false_alarms_far": n_fp_far,
            "false_alarms_per_30days": fp_per_30days,
            "total_observation_days": total_days,
        })

    df_ev = pd.DataFrame(event_rows)
    out_csv = OUT4 / "hypo_events_analysis.csv"
    df_ev.to_csv(out_csv, index=False)
    print(f"\n[ذخیره] {out_csv}")
    print()
    print("تحلیل رویدادمحور (D19):")
    print(f'{"لایه":<10} | {"اپیزود":>7} {"تشخیص":>7} {"Sens رویدادی":>12} | {"FP دور":>6} {"FP/۳۰روز":>9} | {"روز مشاهده":>10}')
    print("-" * 85)
    for _, r in df_ev.iterrows():
        print(f'{r["layer"]:<10} | {r["n_episodes"]:>7} {r["n_episodes_detected"]:>7} {r["event_sensitivity"]:>12.3f} | {r["n_false_alarms_far"]:>6} {r["false_alarms_per_30days"]:>9.2f} | {r["total_observation_days"]:>10.0f}')

    print("\nیادداشت محدودیت (D19): SMBG پراکنده است (میانه‌ی فاصله ۶ ساعت)؛")
    print("تعریف اپیزود روی پنجره‌ها یک تقریب مستند است، نه پایش پیوسته.")
    print("این محدودیت در Limitations مقاله می‌آید.")

    return {"events": df_ev.to_dict(orient="records"), "tau_used": tau,
            "episode_gap_hours": 48}


# =====================================================================
# فیگور: ROC + نقاط کاری
# =====================================================================
def make_alarm_figure(alarm_summary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.font_manager as fm
    import matplotlib.pyplot as plt
    fm.fontManager.addfont('/home/z/.fonts/Vazirmatn-Regular.ttf')
    fm.fontManager.addfont('/home/z/.fonts/Vazirmatn-Bold.ttf')
    fm.fontManager.addfont('/usr/share/fonts/truetype/chinese/NotoSansSC-Regular.ttf')
    fm.fontManager.addfont('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf')
    plt.rcParams['font.sans-serif'] = ['Vazirmatn', 'Noto Sans SC', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False

    pl = load_predictions_long_with_ts()
    tau_y = alarm_summary["tau_youden_traincv"]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), constrained_layout=True)
    for ax, (sr, title) in [(axes[0], ("train_cv", "لایه‌ی train_cv (fold-out) — انتخاب آستانه")),
                             (axes[1], ("test", "لایه‌ی test — ارزیابی تأییدی"))]:
        sub = pl[pl["split_role"] == sr]
        y = sub["y_cls"].values.astype(int)
        sc = sub["score_cls"].values.astype(float)
        fpr, tpr, thr = roc_curve(y, sc)
        auc = roc_auc_score(y, sc)
        ax.plot(fpr, tpr, lw=2, label=f"سر هیپو (AUC={auc:.3f})")
        ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.5)
        # نقطه‌ی Youden
        j = tpr - fpr; idx = int(np.argmax(j))
        ax.scatter([fpr[idx]], [tpr[idx]], c="red", s=80, zorder=5,
                   label=f"Youden (τ={thr[idx]:.3f})")
        ax.set_xlabel("1 - Specificity (نرخ آلارم کاذب)")
        ax.set_ylabel("Sensitivity (نرخ تشخیص)")
        ax.set_title(title)
        ax.legend(loc="lower right", fontsize=9)
        ax.set_xlim(-0.02, 1.02); ax.set_ylim(-0.02, 1.02)
        ax.grid(alpha=0.3)
    fig.savefig(FIGS / "fig_alarm_operating_points.png", dpi=130)
    plt.close(fig)
    print(f"\n[ذخیره] fig_alarm_operating_points.png")


def main():
    alarm_summary = run_alarm_analysis()
    event_summary = run_event_analysis(alarm_summary["proposed_tau"])
    make_alarm_figure(alarm_summary)
    full = {**alarm_summary, "events": event_summary}
    write_json(full, OUT4 / "alarm_summary.json")
    print(f"\n[ذخیره] alarm_summary.json")
    print("\n[گام ۴.۳ کامل شد]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
