#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Phase 2 figures for the Persian report.
All figures use REAL data from results/phase2/*. Outputs PNGs to results/phase2/figs/.
"""
import os
import sys
import json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as fm
fm.fontManager.addfont('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf')
fm.fontManager.addfont('/home/z/.fonts/Vazirmatn-Regular.ttf')
fm.fontManager.addfont('/home/z/.fonts/Vazirmatn-Bold.ttf')
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['Vazirmatn', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

from phase2_common import OUT

FIGS = OUT / "figs"
FIGS.mkdir(parents=True, exist_ok=True)

# palette (medical: Cool+Medium+Active)
C_PRIMARY = "#0E2030"; C_ACCENT = "#3888A8"; C_SURFACE = "#F0F6FA"
C_SECONDARY = "#4A6580"; C_GOOD = "#2E8B57"; C_BAD = "#B22222"

# --------------------------------------------------------------- fig 1: model comparison (test RMSE)
final = pd.read_csv(OUT / "final_test_results.csv")
reg = final[final["rmse"].notna()].sort_values("rmse")
fig, ax = plt.subplots(figsize=(8, 4.2), constrained_layout=True)
colors = [C_BAD if m == "naive" else C_SECONDARY if m in ("slot_naive", "arima")
          else C_ACCENT if m == "ridge" else C_PRIMARY if "PSO" in m or "Hyb" in m
          else "#7A8A9A" for m in reg["model"]]
bars = ax.barh(reg["model"], reg["rmse"], color=colors, edgecolor="white")
for b, v in zip(bars, reg["rmse"]):
    ax.text(v + 0.5, b.get_y() + b.get_height()/2, f"{v:.1f}", va="center",
            fontsize=9, color=C_PRIMARY)
ax.set_xlabel("RMSE روی مجموعه‌ی test (mg/dL)", fontsize=10)
ax.set_title("مقایسه‌ی RMSE مدل‌ها روی ۱۳ بیمار test", fontsize=12, fontweight="bold",
             color=C_PRIMARY)
ax.invert_yaxis()
ax.set_facecolor("white")
fig.savefig(FIGS / "fig_model_comparison.png", dpi=130)
plt.close(fig)

# --------------------------------------------------------------- fig 2: convergence (3 reg tracks)
fig, ax = plt.subplots(figsize=(8, 4.2), constrained_layout=True)
for algo, color in [("bPSO_PSO", C_ACCENT), ("bGWO_PSO", C_PRIMARY), ("Hyb_PSO", C_GOOD)]:
    df = pd.read_csv(OUT / f"convergence_{algo}.csv")
    rmse = df["gbest_rmse"]
    gens = range(len(rmse))
    ax.plot(gens, rmse, marker="o", ms=3, label=algo, color=color, lw=1.6)
ax.set_xlabel("نسل (generation)", fontsize=10)
ax.set_ylabel("بهترین RMSE فیتنس (CV)", fontsize=10)
ax.set_title("همگرایی الگوریتم‌های متاهیوریستیک (ترک رگرسیون)", fontsize=12,
             fontweight="bold", color=C_PRIMARY)
ax.legend(loc="upper right", fontsize=9, framealpha=0.9)
ax.grid(True, alpha=0.3)
ax.set_facecolor("white")
fig.savefig(FIGS / "fig_convergence.png", dpi=130)
plt.close(fig)

# --------------------------------------------------------------- fig 3: feature selection frequency
freq = pd.read_csv(OUT / "feature_selection_frequency.csv")
freq = freq[freq["selected_count"] > 0].sort_values("selection_freq_pct")
fig, ax = plt.subplots(figsize=(8, 5.2), constrained_layout=True)
colors = [C_ACCENT if p >= 75 else C_PRIMARY if p >= 50 else C_SECONDARY
          for p in freq["selection_freq_pct"]]
ax.barh(freq["feature"], freq["selection_freq_pct"], color=colors, edgecolor="white")
for i, (f, p) in enumerate(zip(freq["feature"], freq["selection_freq_pct"])):
    ax.text(p + 1, i, f"{int(p)}%", va="center", fontsize=8, color=C_PRIMARY)
ax.set_xlabel("فراوانی انتخاب (%)", fontsize=10)
ax.set_title("فراوانی انتخاب ویژگی‌ها در بهترین راه‌حل‌های متاهیوریستیک", fontsize=12,
             fontweight="bold", color=C_PRIMARY)
ax.set_facecolor("white")
fig.savefig(FIGS / "fig_feature_selection.png", dpi=130)
plt.close(fig)

# --------------------------------------------------------------- fig 4: hypo AUC on test
cls_models = final[final["auc"].notna()].sort_values("auc")
fig, ax = plt.subplots(figsize=(8, 4.2), constrained_layout=True)
colors = [C_BAD if m == "prevalence" else C_SECONDARY if "naive" in m or "arima" in m
          else C_ACCENT if "ridge" in m or "logistic" in m
          else C_PRIMARY for m in cls_models["model"]]
bars = ax.barh(cls_models["model"], cls_models["auc"], color=colors, edgecolor="white")
for b, v in zip(bars, cls_models["auc"]):
    ax.text(v + 0.003, b.get_y() + b.get_height()/2, f"{v:.3f}", va="center",
            fontsize=9, color=C_PRIMARY)
ax.set_xlabel("AUC روی مجموعه‌ی test (هیپوگلی‌می <70)", fontsize=10)
ax.set_title("مقایسه‌ی AUC طبقه‌بندی هیپوگلی‌می روی test", fontsize=12,
             fontweight="bold", color=C_PRIMARY)
ax.set_xlim(0.45, 0.78)
ax.invert_yaxis()
ax.set_facecolor("white")
fig.savefig(FIGS / "fig_auc_comparison.png", dpi=130)
plt.close(fig)

# --------------------------------------------------------------- fig 5: robustness (10 seeds)
rob = pd.read_csv(OUT / "robustness_10seed.csv")
fig, ax = plt.subplots(figsize=(8, 3.8), constrained_layout=True)
ax.bar(rob["model"], rob["rmse_mean"], color=[C_SECONDARY if m == "xgb_default"
       else C_PRIMARY for m in rob["model"]], edgecolor="white")
ax.errorbar(rob["model"], rob["rmse_mean"], yerr=rob["rmse_std"], fmt="none",
            ecolor=C_BAD, capsize=5, lw=1.5)
for i, (m, mean, sd) in enumerate(zip(rob["model"], rob["rmse_mean"], rob["rmse_std"])):
    ax.text(i, mean + 0.4, f"{mean:.2f}±{sd:.2f}", ha="center", fontsize=8.5,
            color=C_PRIMARY)
ax.set_ylabel("RMSE روی test (میانگین±انحراف)", fontsize=10)
ax.set_title("پایداری نتایج روی ۱۰ seed (42..51)", fontsize=12, fontweight="bold",
             color=C_PRIMARY)
ax.set_ylim(60, 72)
ax.set_facecolor("white")
fig.savefig(FIGS / "fig_robustness.png", dpi=130)
plt.close(fig)

# verify all figs
from PIL import Image
for f in sorted(FIGS.glob("*.png")):
    im = Image.open(f).convert("L")
    h = im.histogram()
    ratio = 1 - h[255] / sum(h)
    print(f"{f.name}: size={im.size}, non-white ratio={ratio:.3f}")
print("all figures written to", FIGS)
