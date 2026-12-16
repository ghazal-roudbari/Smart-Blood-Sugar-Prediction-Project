#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Phase 3 figures for the Persian report (RTL shaping via arabic_reshaper+bidi).
All figures use REAL data from results/phase3/*. Outputs PNGs to results/phase3/figs/.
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

import arabic_reshaper
from bidi.algorithm import get_display


def fa(text):
    """Shape+reorder Persian text for matplotlib."""
    return get_display(arabic_reshaper.reshape(text))


import phase3_common as P3

FIGS = P3.OUT / "figs"
FIGS.mkdir(parents=True, exist_ok=True)

C_PRIMARY = "#0E2030"; C_ACCENT = "#3888A8"; C_SURFACE = "#F0F6FA"
C_SECONDARY = "#4A6580"; C_GOOD = "#2E8B57"; C_BAD = "#B22222"

ana = json.loads((P3.OUT / "analysis_summary.json").read_text())
res = pd.read_csv(P3.OUT / "personalization_results.csv")
summ = json.loads((P3.OUT / "personalization_summary.json").read_text())
APPS = ["A0_base", "A1_finetune", "A2_cluster", "A3_calibration"]
APP_FA = {"A0_base": "A0: مدل پایه (fold-out)", "A1_finetune": "A1: fine-tune بیمار-خاص",
          "A2_cluster": "A2: خوشه‌ای", "A3_calibration": "A3: کالیبراسیون affine"}
SHORT_FA = {"A0_base": "A0 پایه", "A1_finetune": "A1 fine-tune",
            "A2_cluster": "A2 خوشه‌ای", "A3_calibration": "A3 کالیبراسیون"}

# ------------------------------------------------------- fig 1: approach comparison
eff = ana["effect_tables"]
fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.0), constrained_layout=True)
for ax, layer, ttl in zip(axes, ("train_cv", "test"),
                          ("لایه‌ی train_cv — ۵۳ بیمار (پایه‌ی fold-out، بی‌طرف)",
                           "لایه‌ی test — ۱۳ بیمار (پایه‌ی G)")):
    means = [eff[layer][a]["mean_rmse"] for a in APPS]
    stds = [eff[layer][a]["std_rmse"] for a in APPS]
    colors = [C_PRIMARY, C_BAD, C_SECONDARY, C_ACCENT]
    bars = ax.bar([fa(SHORT_FA[a]) for a in APPS], means, color=colors,
                  edgecolor="white", yerr=stds, capsize=4,
                  error_kw={"ecolor": "#888", "lw": 1.2})
    for b, v in zip(bars, means):
        ax.text(b.get_x() + b.get_width()/2, v + 2.5, f"{v:.1f}", ha="center",
                fontsize=9, color=C_PRIMARY)
    ax.set_title(fa(ttl), fontsize=10.5, fontweight="bold", color=C_PRIMARY)
    ax.set_ylabel(fa("میانگین RMSE بیمار-محور (mg/dL)"), fontsize=9.5)
    ax.tick_params(axis="x", labelsize=8.5)
    ax.grid(True, axis="y", alpha=0.3)
fig.savefig(FIGS / "fig_approach_comparison.png", dpi=130)
plt.close(fig)

# ------------------------------------------------------- fig 2: in-sample bias diagnostic
b = ana["rq_answers"]["in_sample_bias_diagnostic"]
fig, ax = plt.subplots(figsize=(6.8, 3.9), constrained_layout=True)
vals = [b["rmse_insample_G"], b["rmse_foldout_A0"]]
bars = ax.bar([fa("G درون‌نمونه‌ای\n(همان پنجره‌ها را دیده)"),
               fa("A0 با fold-out\n(بیمار را ندیده)")], vals,
              color=[C_BAD, C_GOOD], edgecolor="white", width=0.5)
for bb, v in zip(bars, vals):
    ax.text(bb.get_x() + bb.get_width()/2, v + 1.2, f"{v:.2f}", ha="center",
            fontsize=11, fontweight="bold", color=C_PRIMARY)
ax.annotate("", xy=(1, vals[1]), xytext=(0, vals[0]),
            arrowprops=dict(arrowstyle="->", color=C_PRIMARY, lw=1.4))
ax.text(0.5, (vals[0]+vals[1])/2 + 2, fa(f"سوگیری = {b['bias_gap']:.1f} mg/dL"),
        ha="center", fontsize=10.5, fontweight="bold", color=C_PRIMARY)
ax.set_ylabel(fa("RMSE pooled روی ۷٬۶۱۳ پنجره‌ی P_eval بیماران train_cv"), fontsize=9.5)
ax.set_title(fa("چرا fold-out الزامی بود؟ (اصلاح ضروری داوری ۵-۱)"),
             fontsize=11, fontweight="bold", color=C_PRIMARY)
ax.grid(True, axis="y", alpha=0.3)
ax.set_ylim(0, 85)
fig.savefig(FIGS / "fig_bias_diagnostic.png", dpi=130)
plt.close(fig)

# ------------------------------------------------------- fig 3: E3 layering (delta)
dl = ana["delta_tables"]
fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.0), constrained_layout=True,
                         sharey=True)
for ax, layer, ttl in zip(axes, ("train_cv", "test"),
                          ("لایه‌ی train_cv", "لایه‌ی test")):
    x = np.arange(3)
    wdt = 0.36
    e3 = [dl[layer][a]["by_cohort"]["E3"]["mean_delta"] for a in APPS[1:]]
    ne3 = [dl[layer][a]["by_cohort"]["non-E3"]["mean_delta"] for a in APPS[1:]]
    ax.bar(x - wdt/2, e3, wdt, label=fa("کم‌داده (E3)"), color=C_BAD, edgecolor="white")
    ax.bar(x + wdt/2, ne3, wdt, label=fa("پرداده (non-E3)"), color=C_ACCENT, edgecolor="white")
    ax.axhline(0, color=C_PRIMARY, lw=1)
    for xi, v in zip(x - wdt/2, e3):
        ax.text(xi, v + (0.15 if v >= 0 else -0.35), f"{v:+.2f}", ha="center", fontsize=8)
    for xi, v in zip(x + wdt/2, ne3):
        ax.text(xi, v + (0.15 if v >= 0 else -0.35), f"{v:+.2f}", ha="center", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels([fa(SHORT_FA[a]) for a in APPS[1:]], fontsize=8.5)
    ax.set_title(fa(ttl), fontsize=10.5, fontweight="bold", color=C_PRIMARY)
    ax.grid(True, axis="y", alpha=0.3)
axes[0].set_ylabel(fa("Δ نسبت به A0 (mg/dL)\nمثبت = بهتر"), fontsize=9.5)
axes[0].legend(fontsize=8.5, loc="lower right")
fig.suptitle(fa("اثر شخصی‌سازی به‌تفکیک بیماران کم‌داده و پرداده"),
             fontsize=11.5, fontweight="bold", color=C_PRIMARY)
fig.savefig(FIGS / "fig_e3_layering.png", dpi=130)
plt.close(fig)

# ------------------------------------------------------- fig 4: per-patient deltas (train_cv)
sub = res[res.split_role == "train_cv"]
fig, ax = plt.subplots(figsize=(8.6, 4.2), constrained_layout=True)
rng = np.random.RandomState(0)
for i, ap in enumerate(APPS[1:]):
    d = (sub["rmse_A0_base"] - sub[f"rmse_{ap}"]).values
    d_sorted = np.sort(d)
    xs = i + rng.uniform(-0.18, 0.18, len(d_sorted))
    colors_pt = [C_GOOD if v > 0 else C_BAD for v in d_sorted]
    ax.scatter(xs, d_sorted, s=18, c=colors_pt, alpha=0.75, edgecolors="none")
    ax.hlines(np.mean(d), i - 0.28, i + 0.28, color=C_PRIMARY, lw=2.2)
    ax.text(i + 0.30, np.mean(d), f"میانگین {np.mean(d):+.2f}", fontsize=8.5,
            va="center", color=C_PRIMARY)
ax.axhline(0, color="#666", lw=1, ls="--")
ax.set_xticks(range(3))
ax.set_xticklabels([fa(SHORT_FA[a]) for a in APPS[1:]], fontsize=9.5)
ax.set_ylabel(fa("Δ RMSE بیمار-محور نسبت به A0 (mg/dL)\nبالای صفر = شخصی‌سازی بهتر"),
              fontsize=9)
ax.set_title(fa("پراکندگی اثر شخصی‌سازی در سطح بیمار (لایه‌ی train_cv، seed=42)"),
             fontsize=11, fontweight="bold", color=C_PRIMARY)
ax.grid(True, axis="y", alpha=0.3)
fig.savefig(FIGS / "fig_per_patient.png", dpi=130)
plt.close(fig)

# ------------------------------------------------------- fig 5: clusters (PCA)
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
prof = pd.read_csv(P3.OUT / "cluster_profiles.csv").sort_values("patient_id")
FEATS = ["hypo_rate", "g_mean", "g_std", "read_freq", "insulin_tot", "paper_rate"]
Z = StandardScaler().fit_transform(prof[FEATS].values)
pca = PCA(n_components=2, random_state=P3.SEED).fit(Z)
P2d = pca.transform(Z)
fig, ax = plt.subplots(figsize=(7.6, 4.6), constrained_layout=True)
ccol = {0: C_ACCENT, 1: C_PRIMARY, 2: C_GOOD}
is_test = prof["split_role"].values == "test"
for c in sorted(prof["cluster"].unique()):
    m = (prof["cluster"].values == c) & (~is_test)
    ax.scatter(P2d[m, 0], P2d[m, 1], s=42, color=ccol[int(c)], alpha=0.8,
               edgecolors="white", label=fa(f"خوشه {c} (train_cv)"))
    m2 = (prof["cluster"].values == c) & (is_test)
    ax.scatter(P2d[m2, 0], P2d[m2, 1], s=70, color=ccol[int(c)], marker="x",
               lw=1.8, label=fa(f"خوشه {c} (test)") if m2.sum() else None)
ax.set_xlabel(fa(f"مؤلفه‌ی اصلی ۱ ({pca.explained_variance_ratio_[0]*100:.0f}% واریانس)"),
              fontsize=9.5)
ax.set_ylabel(fa(f"مؤلفه‌ی اصلی ۲ ({pca.explained_variance_ratio_[1]*100:.0f}% واریانس)"),
              fontsize=9.5)
ax.set_title(fa("خوشه‌بندی بیماران بر اساس پروفایل P_cal-only (KMeans k=3)"),
             fontsize=11, fontweight="bold", color=C_PRIMARY)
ax.legend(fontsize=8, loc="best", ncol=2)
ax.grid(True, alpha=0.25)
fig.savefig(FIGS / "fig_clusters.png", dpi=130)
plt.close(fig)

# ------------------------------------------------------- fig 6: hypo head operating point
clsA = summ["pooled"]
fig, ax = plt.subplots(figsize=(8.2, 4.0), constrained_layout=True)
layers = ["train_cv", "test"]
x = np.arange(2)
wdt = 0.2
metrics = [("sensitivity", "حساسیت (Sensitivity)", C_BAD),
           ("specificity", "ویژگی (Specificity)", C_ACCENT)]
for j, (mkey, mfa, col) in enumerate(metrics):
    v0 = [clsA[l]["cls_A0cls"][mkey] for l in layers]
    v3 = [clsA[l]["cls_A3cls"][mkey] for l in layers]
    ax.bar(x + (j - 0.5) * wdt - wdt/2 - 0.02, v0, wdt, color=col, edgecolor="white",
           label=fa(mfa + " — τ سراسری ۰٫۵") if j == 0 else None,
           hatch="")
# simpler: two groups of two bars per layer
ax.clear()
labels = []
pos = 0
xt, xl = [], []
for l in layers:
    for tag, key in (("A0-cls", "cls_A0cls"), ("A3-cls", "cls_A3cls")):
        e = clsA[l][key]
        ax.bar(pos, e["sensitivity"], 0.38, color=C_BAD, edgecolor="white")
        ax.bar(pos + 0.4, e["specificity"], 0.38, color=C_ACCENT, edgecolor="white")
        ax.text(pos + 0.19, max(e["sensitivity"], e["specificity"]) + 0.03,
                f"S={e['sensitivity']:.2f}\nSp={e['specificity']:.2f}",
                ha="center", fontsize=8)
        xt.append(pos + 0.2)
        xl.append(fa(f"{tag}\n{'train_cv' if l=='train_cv' else 'test'}"))
        pos += 1.15
ax.set_xticks(xt)
ax.set_xticklabels(xl, fontsize=8.5)
ax.set_ylim(0, 1.05)
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color=C_BAD, label=fa("حساسیت — آشکارسازی افت‌های واقعی")),
                   Patch(color=C_ACCENT, label=fa("ویژگی — پرهیز از هشدار اشتباه"))],
          fontsize=8.5, loc="upper right")
ax.set_title(fa("سر هیپوگلی‌می: جابه‌جایی نقطه‌ی کار با کالیبراسیون آستانه‌ی بیمار-خاص (A3-cls)"),
             fontsize=10.5, fontweight="bold", color=C_PRIMARY)
ax.set_ylabel(fa("نسبت"), fontsize=9.5)
ax.grid(True, axis="y", alpha=0.3)
fig.savefig(FIGS / "fig_cls_threshold.png", dpi=130)
plt.close(fig)

# ------------------------------------------------------- verify
from PIL import Image
for f in sorted(FIGS.glob("*.png")):
    im = Image.open(f).convert("L")
    h = im.histogram()
    ratio = 1 - h[255] / sum(h)
    print(f"{f.name}: size={im.size}, non-white ratio={ratio:.3f}")
print("all figures written to", FIGS)
