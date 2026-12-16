#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
phase5_07_stats_figures.py — گام ۵.۶ (spec doc 12 §5)

Persian RTL figures (Vazirmatn) for the phase-5 report + the consolidated
numbers file. All figures are built from real result files (no decoy).

Outputs: results/phase5/figs/fig5_*.png + phase5_summary.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import phase5_common as P5  # noqa: E402

FIGS = P5.OUT5 / "figs"
FIGS.mkdir(parents=True, exist_ok=True)
LOG = P5.run_log_path("phase5_07_figures.log")
open(LOG, "w").close()


def log(m):
    P5.log(m, LOG)


def setup_fonts():
    import matplotlib
    matplotlib.use("Agg")
    fonts = P5.setup_persian_fonts()
    import matplotlib.pyplot as plt
    return plt


def fa_digits(s):
    return str(s).translate(str.maketrans("0123456789.", "۰۱۲۳۴۵۶۷۸۹٫"))


DS_FA = {"hupa": "HUPA-UCM", "t1duom": "T1D-UOM"}
H_FA = {"h30": "۳۰ دقیقه", "h60": "۶۰ دقیقه"}
MODEL_FA = {"G_frozen": "G (منجمد)", "persistence": "پایداری",
            "linear_extrap": "برون‌یابی خطی", "patient_mean": "میانگین بیمار"}


def main():
    plt = setup_fonts()

    tm = pd.read_csv(P5.OUT5 / "transfer_metrics.csv")
    eg = pd.read_csv(P5.OUT5 / "error_grid_external.csv")
    st = pd.read_csv(P5.OUT5 / "transfer_stats.csv")
    al = pd.read_csv(P5.OUT5 / "alarm_external.csv")
    ep = pd.read_csv(P5.OUT5 / "episodes_external.csv")
    sp_reg = pd.read_csv(P5.OUT5 / "sparse_regime_eval.csv")
    shift = pd.read_csv(P5.OUT5 / "distribution_shift_report.csv")
    aff = pd.read_csv(P5.OUT5 / "affine_calibration_eval.csv")

    # ---------------- fig 1: RMSE bars (capped axis with break markers) ----
    YCAP = 120.0
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), constrained_layout=True)
    models = ["persistence", "linear_extrap", "patient_mean", "G_frozen"]
    colors = {"G_frozen": "#c0392b", "persistence": "#27864e",
              "linear_extrap": "#7f8c8d", "patient_mean": "#3888a8"}
    for ax, h in zip(axes, ["h30", "h60"]):
        w = 0.2
        xs = np.arange(2)
        for i, m in enumerate(models):
            vals = [tm[(tm.dataset == ds) & (tm.horizon == h) & (tm.model == m)]["rmse"].iloc[0]
                    for ds in ("hupa", "t1duom")]
            for xi, v in zip(xs, vals):
                shown = min(v, YCAP)
                ax.bar(xi + (i - 1.5) * w, shown, w, label=MODEL_FA[m],
                       color=colors[m], edgecolor="white",
                       hatch="//" if v > YCAP else None, alpha=1.0 if v <= YCAP else 0.85)
                lbl = fa_digits(f"{v:.0f}") + ("▲" if v > YCAP else "")
                ax.text(xi + (i - 1.5) * w, shown + 2, lbl,
                        ha="center", fontsize=8)
        ax.set_xticks(xs)
        ax.set_xticklabels([DS_FA[d] for d in ("hupa", "t1duom")])
        ax.set_ylabel("RMSE (mg/dL)")
        ax.set_ylim(0, YCAP + 18)
        ax.set_title(f"افق ثابت {H_FA[h]} — RMSE مدل‌ها (محور تا ۱۲۰ قطع شده؛ ▲ = خارج از محور)")
        ax.grid(axis="y", alpha=0.3)
    handles, labels_ = axes[0].get_legend_handles_labels()
    uniq = dict(zip(labels_, handles))
    axes[0].legend(uniq.values(), uniq.keys(), fontsize=8, ncol=2)
    fig.savefig(FIGS / "fig5_transfer_rmse.png", dpi=130)
    plt.close(fig)
    log("[فیگور ۱] fig5_transfer_rmse.png (با محور بریده‌شده)")

    # ---------------- fig 2: EG comparison + AIM'94 reference ----------------
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), constrained_layout=True)
    for ax, h in zip(axes, ["h30", "h60"]):
        sub = eg[eg.horizon == h]
        w = 0.2
        xs = np.arange(2)
        for i, m in enumerate(models):
            vals = [sub[(sub.dataset == ds) & (sub.model == m)]["parkes_AB"].iloc[0]
                    for ds in ("hupa", "t1duom")]
            bars = ax.bar(xs + (i - 1.5) * w, vals, w, label=MODEL_FA[m],
                          color=colors[m], edgecolor="white")
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.5, fa_digits(f"{v:.1f}"),
                        ha="center", fontsize=7)
        ax.axhline(P5.AIM94_REF["parkes_AB"], color="#c0392b", ls="--", lw=1.2)
        ax.text(1.45, P5.AIM94_REF["parkes_AB"] - 2.2,
                f"مرجع AIM'94 test: {fa_digits('81.2')}", color="#c0392b", fontsize=8)
        ax.set_xticks(xs)
        ax.set_xticklabels([DS_FA[d] for d in ("hupa", "t1duom")])
        ax.set_ylabel("٪ پنجره‌ها در نواحی امن Parkes (A+B)")
        ax.set_title(f"افق ثابت {H_FA[h]} — ارزیابی بالینی")
        ax.set_ylim(75, 101)
        ax.grid(axis="y", alpha=0.3)
    axes[0].legend(fontsize=8, ncol=2, loc="lower left")
    fig.savefig(FIGS / "fig5_eg_external.png", dpi=130)
    plt.close(fig)
    log("[فیگور ۲] fig5_eg_external.png")

    # ---------------- fig 3: top distribution shift ----------------
    top = shift.reindex(shift["smd"].abs().sort_values(ascending=False).index)
    top = top.drop_duplicates(subset=["feature"]).head(12)
    fig, ax = plt.subplots(figsize=(9, 5.2), constrained_layout=True)
    order = top.iloc[::-1]
    ax.barh(np.arange(len(order)), order["smd"],
            color=["#c0392b" if v > 0 else "#3888a8" for v in order["smd"]])
    ax.set_yticks(np.arange(len(order)))
    ax.set_yticklabels(order["feature"], fontsize=9)
    ax.axvline(0, color="k", lw=0.8)
    ax.axvline(-1, color="#7f8c8d", ls="--", lw=1)
    ax.axvline(1, color="#7f8c8d", ls="--", lw=1)
    ax.set_xlabel("تفاضل میانگین استانداردشده (SMD) — میانگین دو دیتاست خارجی")
    ax.set_title("بزرگ‌ترین شیفت‌های توزیع ویژگی‌های G (AIM'94 → خارجی)")
    ax.grid(axis="x", alpha=0.3)
    fig.savefig(FIGS / "fig5_shift_top.png", dpi=130)
    plt.close(fig)
    log("[فیگور ۳] fig5_shift_top.png")

    # ---------------- fig 4: alarm score distributions ----------------
    z = np.load(P5.BASE / "results/phase3/g_cls_test_scores.npz", allow_pickle=True)
    aim_scores = z["score"]
    zn = np.load(P5.OUT5 / "external_predictions.npz", allow_pickle=False)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), constrained_layout=True)
    bins = np.linspace(0, 1, 41)
    axes[0].hist(aim_scores, bins=bins, color="#3888a8", alpha=0.75, density=True)
    axes[0].axvline(P5.TAU_STAR, color="#c0392b", ls="--")
    axes[0].set_title("توزیع امتیاز سر هیپو — لایه‌ی test فاز ۳ (AIM'94)")
    axes[0].set_xlabel("امتیاز پیش‌بینی هیپو")
    axes[0].set_ylabel("چگالی")
    for ds, c in (("hupa", "#27864e"), ("t1duom", "#8e44ad")):
        s = zn[f"{ds}_h30_score_cls"]
        axes[1].hist(s, bins=bins, color=c, alpha=0.55, density=True,
                     label=DS_FA[ds], histtype="step", lw=1.8)
        axes[1].hist(s, bins=bins, color=c, alpha=0.12, density=True)
    axes[1].axvline(P5.TAU_STAR, color="#c0392b", ls="--")
    axes[1].text(P5.TAU_STAR + 0.02, 5.4, f"τ*={fa_digits('0.398')}",
                 color="#c0392b", fontsize=9)
    axes[1].legend(fontsize=9)
    axes[1].set_title("توزیع امتیاز سر هیپو — داده‌ی خارجی (h30)")
    axes[1].set_xlabel("امتیاز پیش‌بینی هیپو")
    for ax in axes:
        ax.grid(alpha=0.3)
    fig.savefig(FIGS / "fig5_alarm_scores.png", dpi=130)
    plt.close(fig)
    log("[فیگور ۴] fig5_alarm_scores.png")

    # ---------------- fig 5: sparse regime ----------------
    spm = sp_reg[~sp_reg["model"].str.startswith("STAT")]
    fig, ax = plt.subplots(figsize=(8.5, 4.4), constrained_layout=True)
    w = 0.25
    xs = np.arange(2)
    for i, (m, c) in enumerate([("G", "#c0392b"), ("pers", "#27864e"),
                                ("pmean", "#3888a8")]):
        vals = [spm[(spm.dataset == ds) & (spm.model == m)]["rmse_overall"].iloc[0]
                for ds in ("hupa", "t1duom")]
        bars = ax.bar(xs + (i - 1) * w, vals, w, color=c,
                      label={"G": "G (منجمد)", "pers": "پایداری",
                             "pmean": "میانگین بیمار"}[m], edgecolor="white")
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.6, fa_digits(f"{v:.1f}"),
                    ha="center", fontsize=9)
    ax.axhline(P5.AIM94_REF["rmse_test"], color="#c0392b", ls="--", lw=1.2)
    ax.text(0.02, P5.AIM94_REF["rmse_test"] + 0.8,
            f"مرجع AIM'94 test: {fa_digits('65.6')}", color="#c0392b", fontsize=9)
    ax.set_xticks(xs)
    ax.set_xticklabels([DS_FA[d] for d in ("hupa", "t1duom")])
    ax.set_ylabel("RMSE (mg/dL)")
    ax.set_title("رژیم کم‌تراکم هم‌تراز AIM'94 (فرمول‌بندی خوانش بعدی، زیرنمونه ۱/۷۲)")
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    fig.savefig(FIGS / "fig5_sparse_regime.png", dpi=130)
    plt.close(fig)
    log("[فیگور ۵] fig5_sparse_regime.png")

    # ---------------- fig 6: per-patient scatter G vs persistence (h30) ----------------
    pr = pd.read_csv(P5.OUT5 / "patient_rmse.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), constrained_layout=True)
    for ax, ds in zip(axes, ("hupa", "t1duom")):
        piv = pr[(pr.dataset == ds) & (pr.horizon == "h30")].pivot_table(
            index="patient_id", columns="model", values="rmse").dropna()
        lim = max(piv["G_frozen"].max(), piv["persistence"].max()) * 1.08
        ax.scatter(piv["persistence"], piv["G_frozen"], s=42, color="#c0392b",
                   alpha=0.8, edgecolor="white")
        ax.plot([0, lim], [0, lim], color="#7f8c8d", lw=1, ls="--")
        ax.set_xlim(0, lim)
        ax.set_ylim(0, lim)
        ax.set_xlabel("RMSE پایداری (mg/dL) — سطح بیمار")
        ax.set_ylabel("RMSE مدل G (mg/dL)")
        n_above = int((piv["G_frozen"] > piv["persistence"]).sum())
        n_below = int((piv["G_frozen"] < piv["persistence"]).sum())
        ax.set_title(f"{DS_FA[ds]} — h30 (G بدتر در {fa_digits(n_above)}، "
                     f"بهتر در {fa_digits(n_below)} از {fa_digits(len(piv))} بیمار)")
        ax.grid(alpha=0.3)
    fig.savefig(FIGS / "fig5_patient_scatter.png", dpi=130)
    plt.close(fig)
    log("[فیگور ۶] fig5_patient_scatter.png")

    # ---------------- summary json ----------------
    summary = {
        "transfer_metrics": tm.to_dict(orient="records"),
        "error_grid_external": eg.to_dict(orient="records"),
        "stats": st.to_dict(orient="records"),
        "alarm": al.to_dict(orient="records"),
        "episodes": ep.to_dict(orient="records"),
        "sparse_regime": spm.to_dict(orient="records"),
        "affine": aff.groupby(["dataset", "horizon"])[
            ["rmse_G", "rmse_affine"]].mean().reset_index().to_dict(orient="records"),
        "figures": sorted(p.name for p in FIGS.glob("fig5_*.png")),
    }
    P5.write_json(summary, P5.OUT5 / "phase5_summary.json")
    log("[ذخیره] phase5_summary.json + ۶ فیگور")
    return 0


if __name__ == "__main__":
    sys.exit(main())
