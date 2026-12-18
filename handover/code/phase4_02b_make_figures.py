#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
phase4_02b_make_figures.py — فیگورهای گام ۴.۲.

تولید فیگورهای فارسی (RTL، فونت Vazirmatn) برای ارزیابی Error Grid:
  ۱) fig_eg_global_comparison.png — مقایسه‌ی %A+B و D+E در لایه‌ی سراسری test
  ۲) fig_clarke_scatter_G.png — نمودار پراکندگی Clarke برای G (نمونه‌ای)
  ۳) fig_eg_patient_layer.png — مقایسه‌ی A0–A3 در لایه‌ی بیمار-محور
  ۴) fig_eg_e3_layering.png — لایه‌بندی E3/non-E3
"""
import sys
from pathlib import Path

HCODE = Path("/home/z/my-project/work/handover/code")
sys.path.insert(0, str(HCODE))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as MplPolygon
from matplotlib.collections import PatchCollection

# فونت Vazirmatn (دانلودشده در /home/z/.fonts/ — همان سبک فاز ۳)
fm.fontManager.addfont('/home/z/.fonts/Vazirmatn-Regular.ttf')
fm.fontManager.addfont('/home/z/.fonts/Vazirmatn-Bold.ttf')
# fallback: Noto Sans SC (نصب‌شده) برای کاراکترهای غیرفارسی
fm.fontManager.addfont('/usr/share/fonts/truetype/chinese/NotoSansSC-Regular.ttf')
fm.fontManager.addfont('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf')
plt.rcParams['font.sans-serif'] = ['Vazirmatn', 'Noto Sans SC', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

from phase4_common import (BASE, OUT4, BANDS, ZONE_LABELS,
                           clarke_zone, parkes_zone, _build_parkes_type1_polygons)

FIGS = OUT4 / "figs"
FIGS.mkdir(parents=True, exist_ok=True)

E3_PIDS = {6, 9, 11, 12, 13, 14, 15, 16, 17, 22, 23, 25, 32, 40, 44, 45, 46, 47, 57, 66}
MODELS_GLOBAL = ["naive", "slot_naive", "ridge", "arima",
                 "xgb_default", "bPSO_PSO", "bGWO_PSO", "Hyb_PSO"]
APPROACHES_PC = ["A0", "A1", "A2", "A3"]

# رنگ نواحی EG
ZONE_COLORS = {"A": "#2ecc71", "B": "#3498db", "C": "#f1c40f",
               "D": "#e67e22", "E": "#e74c3c"}


def fig_eg_global_comparison(df):
    """مقایسه‌ی %A+B و D+E در لایه‌ی سراسری test."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), constrained_layout=True)
    sub = df[(df.layer == "global_test") & (df.subgroup == "overall")].copy()

    # Clarke
    ax = axes[0]
    x = np.arange(len(MODELS_GLOBAL))
    ax.bar(x - 0.2, sub["clarke_AB_pct"], 0.4, label="A+B (بالینی امن)", color="#2ecc71")
    ax.bar(x + 0.2, sub["clarke_DE_pct"], 0.4, label="D+E (خطرناک)", color="#e74c3c")
    ax.set_xticks(x)
    ax.set_xticklabels(MODELS_GLOBAL, rotation=35, ha="right", fontsize=9)
    ax.set_ylabel("درصد پنجره‌ها")
    ax.set_title("شبکه‌ی خطای Clarke — لایه‌ی سراسری test (۲,۴۸۳ پنجره)")
    ax.legend(loc="upper left", fontsize=9)
    ax.set_ylim(0, 100)
    ax.grid(axis="y", alpha=0.3)

    # Parkes
    ax = axes[1]
    ax.bar(x - 0.2, sub["parkes_AB_pct"], 0.4, label="A+B (بالینی امن)", color="#2ecc71")
    ax.bar(x + 0.2, sub["parkes_DE_pct"], 0.4, label="D+E (خطرناک)", color="#e74c3c")
    ax.set_xticks(x)
    ax.set_xticklabels(MODELS_GLOBAL, rotation=35, ha="right", fontsize=9)
    ax.set_ylabel("درصد پنجره‌ها")
    ax.set_title("شبکه‌ی خطای Parkes — لایه‌ی سراسری test (۲,۴۸۳ پنجره)")
    ax.legend(loc="upper left", fontsize=9)
    ax.set_ylim(0, 100)
    ax.grid(axis="y", alpha=0.3)

    fig.savefig(FIGS / "fig_eg_global_comparison.png", dpi=130)
    plt.close(fig)
    print(f"[ذخیره] fig_eg_global_comparison.png")


def fig_clarke_scatter_G():
    """نمودار پراکندگی Clarke برای G با نواحی رنگ‌شده."""
    d = np.load(BASE / "results" / "phase4" / "test_predictions_global.npz",
                allow_pickle=True)
    ref = d["y_true_reg"]
    pred = d["pred_bPSO_PSO"]
    zones = clarke_zone(ref, pred)

    fig, ax = plt.subplots(figsize=(8.5, 8.5), constrained_layout=True)
    # رسم نقاط رنگ‌شده بر اساس ناحیه
    for z in ZONE_LABELS:
        m = zones == z
        if m.sum() > 0:
            ax.scatter(ref[m], pred[m], s=10, alpha=0.5, c=ZONE_COLORS[z],
                       label=f"ناحیه {z} ({m.sum()} = {m.sum()/len(ref)*100:.1f}%)",
                       edgecolors="none")
    # خط هم‌ترازی
    ax.plot([0, 400], [0, 400], "k:", lw=1, alpha=0.5, label="خط هم‌ترازی (ی=ه)")
    ax.set_xlim(0, 400); ax.set_ylim(0, 400)
    ax.set_xlabel("گلوکز مرجع (mg/dL)")
    ax.set_ylabel("گلوکز پیش‌بینی‌شده (mg/dL)")
    ax.set_title("شبکه‌ی خطای Clarke — مدل G (bPSO_PSO) روی test\n۲,۴۸۳ پنجره — رنگ‌شده بر اساس ناحیه‌ی بالینی")
    ax.legend(loc="upper left", fontsize=9, framealpha=0.9)
    ax.set_aspect("equal")
    ax.grid(alpha=0.2)
    fig.savefig(FIGS / "fig_clarke_scatter_G.png", dpi=130)
    plt.close(fig)
    print(f"[ذخیره] fig_clarke_scatter_G.png")


def fig_parkes_scatter_G():
    """نمودار پراکندگی Parkes برای G."""
    d = np.load(BASE / "results" / "phase4" / "test_predictions_global.npz",
                allow_pickle=True)
    ref = d["y_true_reg"]
    pred = d["pred_bPSO_PSO"]
    zones = parkes_zone(ref, pred)

    fig, ax = plt.subplots(figsize=(8.5, 8.5), constrained_layout=True)
    for z in ZONE_LABELS:
        m = zones == z
        if m.sum() > 0:
            ax.scatter(ref[m], pred[m], s=10, alpha=0.5, c=ZONE_COLORS[z],
                       label=f"ناحیه {z} ({m.sum()} = {m.sum()/len(ref)*100:.1f}%)",
                       edgecolors="none")
    ax.plot([0, 400], [0, 400], "k:", lw=1, alpha=0.5)
    ax.set_xlim(0, 400); ax.set_ylim(0, 400)
    ax.set_xlabel("گلوکز مرجع (mg/dL)")
    ax.set_ylabel("گلوکز پیش‌بینی‌شده (mg/dL)")
    ax.set_title("شبکه‌ی خطای Parkes — مدل G (bPSO_PSO) روی test\n۲,۴۸۳ پنجره")
    ax.legend(loc="upper left", fontsize=9, framealpha=0.9)
    ax.set_aspect("equal")
    ax.grid(alpha=0.2)
    fig.savefig(FIGS / "fig_parkes_scatter_G.png", dpi=130)
    plt.close(fig)
    print(f"[ذخیره] fig_parkes_scatter_G.png")


def fig_eg_patient_layer(df):
    """مقایسه‌ی A0–A3 در لایه‌ی بیمار-محور (test + train_cv)."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), constrained_layout=True)
    for ax, layer, title in [(axes[0], "patient_test", "لایه‌ی بیمار-محور test (۲,۰۲۰ پنجره)"),
                              (axes[1], "patient_traincv", "لایه‌ی بیمار-محور train_cv (۷,۶۱۳ پنجره، fold-out)")]:
        sub = df[(df.layer == layer) & (df.subgroup == "overall")].copy()
        x = np.arange(len(APPROACHES_PC))
        ax.bar(x - 0.2, sub["parkes_AB_pct"], 0.4, label="Parkes A+B", color="#2ecc71")
        ax.bar(x + 0.2, sub["parkes_DE_pct"], 0.4, label="Parkes D+E", color="#e74c3c")
        ax.set_xticks(x)
        ax.set_xticklabels(APPROACHES_PC)
        ax.set_ylabel("درصد پنجره‌ها")
        ax.set_title(title)
        ax.legend(loc="upper right", fontsize=9)
        ax.set_ylim(0, 100)
        ax.grid(axis="y", alpha=0.3)
    fig.savefig(FIGS / "fig_eg_patient_layer.png", dpi=130)
    plt.close(fig)
    print(f"[ذخیره] fig_eg_patient_layer.png")


def fig_eg_e3_layering(df):
    """لایه‌بندی E3/non-E3 در لایه‌ی بیمار-محور."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), constrained_layout=True)
    for ax, layer, title in [(axes[0], "patient_test", "لایه‌ی test (۱۳ بیمار)"),
                              (axes[1], "patient_traincv", "لایه‌ی train_cv (۵۳ بیمار)")]:
        sub_e3 = df[(df.layer == layer) & (df.subgroup == "e3") & (df.subgroup_value == "E3")]
        sub_ne = df[(df.layer == layer) & (df.subgroup == "e3") & (df.subgroup_value == "nonE3")]
        x = np.arange(len(APPROACHES_PC))
        w = 0.35
        ax.bar(x - w/2, sub_e3["parkes_DE_pct"].values, w, label="E3 (کم‌داده)", color="#e74c3c")
        ax.bar(x + w/2, sub_ne["parkes_DE_pct"].values, w, label="non-E3", color="#3498db")
        ax.set_xticks(x)
        ax.set_xticklabels(APPROACHES_PC)
        ax.set_ylabel("Parkes D+E (٪) — خطرناک")
        ax.set_title(title)
        ax.legend(loc="upper right", fontsize=9)
        ax.grid(axis="y", alpha=0.3)
    fig.savefig(FIGS / "fig_eg_e3_layering.png", dpi=130)
    plt.close(fig)
    print(f"[ذخیره] fig_eg_e3_layering.png")


def main():
    print("=" * 72)
    print("گام ۴.۲b — تولید فیگورهای Error Grid")
    print("=" * 72)
    df = pd.read_csv(OUT4 / "error_grid_results.csv")
    fig_eg_global_comparison(df)
    fig_clarke_scatter_G()
    fig_parkes_scatter_G()
    fig_eg_patient_layer(df)
    fig_eg_e3_layering(df)
    print("\n[گام ۴.۲b کامل شد] — ۵ فیگور در results/phase4/figs/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
