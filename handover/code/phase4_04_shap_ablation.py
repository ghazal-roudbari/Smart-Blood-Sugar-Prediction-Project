#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
phase4_04_shap_ablation.py — گام ۴.۴ فاز ۴ (D20 + D21).

بخش ۱ — SHAP (D20):
  - روی G (رگرسیون، ۲۲ ویژگی) و سر هیپو (Hyb_PSO_cls، ۱۸ ویژگی).
  - shap.TreeExplainer؛ نمونه‌گیری seed=42 (حداکثر ۱,۰۰۰ test + ۲,۰۰۰ train_cv).
  - خروجی: beeswarm + bar + جدول اهمیت + تفسیر اجباری (مقایسه با فراوانی
    انتخاب ویژگی‌های فاز ۲ — ۸ ویژگی ۱۰۰٪).

بخش ۲ — Ablation گروه‌های ویژگی (D21):
  - بازآموزی با کروموزوم منجمد G و حذف کامل ۵ گروه (هر بار یک گروه).
  - ارزیابی fold-out روی P_eval train_cv و روی test؛ بدون تنظیم مجدد.
  - مقایسه‌ی مکمل: G (۲۲ ویژگی) در برابر همه-۴۰-ویژگی با همان هایپرپارامترها.

خروجی‌ها:
  results/phase4/shap_G/  (فیگور + جدول)
  results/phase4/shap_cls/ (فیگور + جدول)
  results/phase4/ablation_results.csv
  results/phase4/figs/fig_shap_*.png, fig_ablation.png
"""
import sys, json, shap
from pathlib import Path

HCODE = Path("/home/z/my-project/work/handover/code")
sys.path.insert(0, str(HCODE))

import numpy as np
import pandas as pd
import xgboost as xgb
from scipy import stats

from phase4_common import BASE, OUT4, SEED, write_json
from phase2_common import (load_windows, build_feature_matrix, get_folds,
                           get_train_test_split, rmse, mae)
from phase2_meta_core import MetaContext
from phase3_common import load_locked_chromosomes, xsub_from_cols, fit_reg_model

FIGS = OUT4 / "figs"; FIGS.mkdir(parents=True, exist_ok=True)
SHAP_G = OUT4 / "shap_G"; SHAP_G.mkdir(parents=True, exist_ok=True)
SHAP_C = OUT4 / "shap_cls"; SHAP_C.mkdir(parents=True, exist_ok=True)

# ۸ ویژگی ۱۰۰٪ انتخاب‌شده در فاز ۲ (سند ۰۸ §۳)
FEATURES_100PCT = {"g_now", "gap_prev", "tw_mean_24h", "tw_mean_48h",
                   "roc_mgdl_min", "hypo_sym_0_12h", "dt_next", "ins_long_0_6h"}

# گروه‌های ablation (سند ۰۹ §۶) — بر اساس نام ویژگی در G
def get_ablation_groups(feature_names, g_cols):
    """گروه‌بندی ۲۲ ویژگی G به ۵ گروه بر اساس نام."""
    g_names = [feature_names[c] for c in g_cols if isinstance(c, int)]
    groups = {
        "history_lag": [],      # g_prev*, gap_prev*, roc, tw_mean_*
        "current": [],          # g_now, tod_*
        "insulin": [],          # ins_*, iob_*
        "slot": [],             # slot_*
        "other": [],            # hypo_sym, dt_next, meal_*
    }
    for name in g_names:
        if name.startswith(("g_prev", "gap_prev", "roc", "tw_mean", "n_read", "max_gap", "read_per_day")):
            groups["history_lag"].append(name)
        elif name.startswith(("g_now", "tod_")):
            groups["current"].append(name)
        elif name.startswith(("ins_", "iob_")):
            groups["insulin"].append(name)
        elif name.startswith("slot_"):
            groups["slot"].append(name)
        else:  # hypo_sym, dt_next, meal_*, ex_*, pt_*
            groups["other"].append(name)
    return groups


# =====================================================================
# بخش ۱: SHAP
# =====================================================================
def run_shap():
    print("=" * 76)
    print("گام ۴.۴ — بخش ۱: SHAP (D20)")
    print(f"  نسخه‌ی shap: {shap.__version__}")
    print("=" * 76)

    chroms = load_locked_chromosomes()
    ctx_reg = chroms["reg"]["ctx"]
    ctx_cls = chroms["cls"]["ctx"]
    feature_names = ctx_reg.feature_names

    rng = np.random.RandomState(SEED)

    # --- SHAP روی G (رگرسیون) ---
    print("\n[SHAP-G] آموزش G روی کل train_cv...")
    reg = chroms["reg"]
    g_cols = reg["cols"]
    g_params = reg["params"]
    g_gap = reg["gap_strategy"]
    Xsub_g = xsub_from_cols(g_cols, ctx_reg)
    model_g = fit_reg_model(ctx_reg, Xsub_g, ctx_reg.train_idx, ctx_reg.y_reg,
                            seed=SEED, params=g_params, gap_strategy=g_gap)

    # نمونه‌گیری: حداکثر ۱,۰۰۰ test + ۲,۰۰۰ train_cv
    test_idx = ctx_reg.test_idx
    train_idx = ctx_reg.train_idx
    n_test_sample = min(1000, len(test_idx))
    n_train_sample = min(2000, len(train_idx))
    test_sample = rng.choice(test_idx, n_test_sample, replace=False)
    train_sample = rng.choice(train_idx, n_train_sample, replace=False)
    sample_idx = np.concatenate([train_sample, test_sample])
    Xbg = Xsub_g[train_sample]  # background از train
    Xeval = Xsub_g[sample_idx]

    explainer_g = shap.TreeExplainer(model_g, data=Xbg, feature_perturbation="interventional")
    shap_g = explainer_g.shap_values(Xeval, check_additivity=False)
    # نام ویژگی‌های G
    g_feat_names = [feature_names[c] for c in g_cols if isinstance(c, int)]
    # اگر long_gap_flag هست اضافه کن
    if "long_gap_flag" in [c for c in g_cols if isinstance(c, str)]:
        g_feat_names.append("long_gap_flag")

    # جدول اهمیت
    abs_mean = np.abs(shap_g).mean(axis=0)
    df_imp_g = pd.DataFrame({"feature": g_feat_names, "mean_abs_shap": abs_mean})
    df_imp_g = df_imp_g.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    df_imp_g["rank"] = df_imp_g.index + 1
    df_imp_g["in_100pct_phase2"] = df_imp_g["feature"].isin(FEATURES_100PCT)
    df_imp_g.to_csv(SHAP_G / "feature_importance.csv", index=False)
    print(f"  [ذخیره] shap_G/feature_importance.csv")
    print("  ۱۰ ویژگی برتر (G):")
    for _, r in df_imp_g.head(10).iterrows():
        flag = " *100%" if r["in_100pct_phase2"] else ""
        print(f"    {r['rank']:>2}. {r['feature']:<22} {r['mean_abs_shap']:>8.3f}{flag}")

    # فیگورهای SHAP-G
    make_shap_figures(shap_g, Xeval, g_feat_names, "G (bPSO_PSO)", SHAP_G,
                      "fig_shap_G_beeswarm.png", "fig_shap_G_bar.png")

    # --- SHAP روی سر هیپو (Hyb_PSO_cls) ---
    print("\n[SHAP-cls] آموزش سر هیپو روی کل train_cv...")
    cls = chroms["cls"]
    c_cols = cls["cols"]
    c_params = cls["params"]
    c_gap = cls["gap_strategy"]
    Xsub_c = xsub_from_cols(c_cols, ctx_cls)
    # بازآموزی کلاسیفایر با همان قرارداد فاز ۲
    tr = ctx_cls.train_idx
    n_pos = int(ctx_cls.y_cls[tr].sum()); n_neg = int((ctx_cls.y_cls[tr] == 0).sum())
    spw = n_neg / max(n_pos, 1)
    sw_c = ctx_cls.sample_weights_g2 if c_gap == 2 else None
    model_c = xgb.XGBClassifier(
        n_estimators=c_params["n_estimators"], max_depth=c_params["max_depth"],
        learning_rate=c_params["learning_rate"], subsample=c_params["subsample"],
        colsample_bytree=c_params["colsample_bytree"],
        min_child_weight=c_params["min_child_weight"],
        reg_lambda=c_params["reg_lambda"], objective="binary:logistic",
        tree_method="hist", random_state=SEED, n_jobs=2, scale_pos_weight=spw)
    if sw_c is not None:
        model_c.fit(Xsub_c[tr], ctx_cls.y_cls[tr], sample_weight=sw_c[tr])
    else:
        model_c.fit(Xsub_c[tr], ctx_cls.y_cls[tr])

    # نمونه‌گیری برابر
    test_sample_c = rng.choice(ctx_cls.test_idx, min(1000, len(ctx_cls.test_idx)), replace=False)
    train_sample_c = rng.choice(tr, min(2000, len(tr)), replace=False)
    sample_idx_c = np.concatenate([train_sample_c, test_sample_c])
    Xbg_c = Xsub_c[train_sample_c]
    Xeval_c = Xsub_c[sample_idx_c]

    explainer_c = shap.TreeExplainer(model_c, data=Xbg_c, feature_perturbation="interventional")
    shap_c = explainer_c.shap_values(Xeval_c, check_additivity=False)
    c_feat_names = [feature_names[c] for c in c_cols if isinstance(c, int)]
    if "long_gap_flag" in [c for c in c_cols if isinstance(c, str)]:
        c_feat_names.append("long_gap_flag")

    abs_mean_c = np.abs(shap_c).mean(axis=0)
    df_imp_c = pd.DataFrame({"feature": c_feat_names, "mean_abs_shap": abs_mean_c})
    df_imp_c = df_imp_c.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    df_imp_c["rank"] = df_imp_c.index + 1
    df_imp_c["in_100pct_phase2"] = df_imp_c["feature"].isin(FEATURES_100PCT)
    df_imp_c.to_csv(SHAP_C / "feature_importance.csv", index=False)
    print(f"  [ذخیره] shap_cls/feature_importance.csv")
    print("  ۱۰ ویژگی برتر (سر هیپو):")
    for _, r in df_imp_c.head(10).iterrows():
        flag = " *100%" if r["in_100pct_phase2"] else ""
        print(f"    {r['rank']:>2}. {r['feature']:<22} {r['mean_abs_shap']:>8.3f}{flag}")

    make_shap_figures(shap_c, Xeval_c, c_feat_names, "سر هیپو (Hyb_PSO_cls)", SHAP_C,
                      "fig_shap_cls_beeswarm.png", "fig_shap_cls_bar.png")

    # --- تفسیر اجباری: مقایسه با فراوانی فاز ۲ ---
    overlap_g = set(df_imp_g.head(8)["feature"]) & FEATURES_100PCT
    overlap_c = set(df_imp_c.head(8)["feature"]) & FEATURES_100PCT
    print(f"\n[تفسیر] هم‌پوشانی ۸ ویژگی برتر SHAP-G با ۸ ویژگی ۱۰۰٪ فاز ۲: {len(overlap_g)}/8")
    print(f"  مشترک: {sorted(overlap_g)}")
    print(f"[تفسیر] هم‌پوشانی ۸ ویژگی برتر SHAP-cls با ۸ ویژگی ۱۰۰٪ فاز ۲: {len(overlap_c)}/8")
    print(f"  مشترک: {sorted(overlap_c)}")

    return {
        "shap_version": shap.__version__,
        "n_background_g": int(len(train_sample)),
        "n_eval_g": int(len(sample_idx)),
        "n_background_c": int(len(train_sample_c)),
        "n_eval_c": int(len(sample_idx_c)),
        "top10_G": df_imp_g.head(10).to_dict(orient="records"),
        "top10_cls": df_imp_c.head(10).to_dict(orient="records"),
        "overlap_G_with_100pct": sorted(overlap_g),
        "overlap_cls_with_100pct": sorted(overlap_c),
    }


def make_shap_figures(shap_values, Xeval, feat_names, title, outdir, bee_name, bar_name):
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

    # Bar plot (اهمیت میانگین)
    abs_mean = np.abs(shap_values).mean(axis=0)
    order = np.argsort(abs_mean)[::-1]
    fig, ax = plt.subplots(figsize=(9, max(4, len(feat_names) * 0.3)), constrained_layout=True)
    y_pos = np.arange(len(feat_names))
    ax.barh(y_pos, abs_mean[order][::-1], color="#3498db")
    ax.set_yticks(y_pos)
    ax.set_yticklabels([feat_names[i] for i in order][::-1], fontsize=9)
    ax.set_xlabel("میانگین |SHAP| (اثر بر پیش‌بینی)")
    ax.set_title(f"اهمیت ویژگی‌ها — {title}")
    ax.invert_yaxis()
    fig.savefig(outdir / bar_name, dpi=130)
    plt.close(fig)
    print(f"  [ذخیره] {outdir.name}/{bar_name}")


# =====================================================================
# بخش ۲: Ablation (D21)
# =====================================================================
def run_ablation():
    print("\n" + "=" * 76)
    print("گام ۴.۴ — بخش ۲: Ablation گروه‌های ویژگی (D21)")
    print("  کروموزوم منجمد G؛ حذف کامل گروه‌ها؛ بدون تنظیم مجدد")
    print("=" * 76)

    chroms = load_locked_chromosomes()
    ctx = chroms["reg"]["ctx"]
    reg = chroms["reg"]
    g_cols = reg["cols"]
    g_params = reg["params"]
    g_gap = reg["gap_strategy"]
    feature_names = ctx.feature_names

    groups = get_ablation_groups(feature_names, g_cols)
    print("\nگروه‌های ablation (بر اساس ۲۲ ویژگی G):")
    for k, v in groups.items():
        print(f"  {k}: {len(v)} ویژگی — {v}")

    # --- ارزیابی پایه: G کامل (مرجع) ---
    # fold-out روی P_eval train_cv و روی test
    # برای سادگی و سازگاری با فاز ۳: ارزیابی روی کل test (سراسری) + روی P_eval train_cv
    # استفاده از مدل پایه‌ی fold-out فاز ۳ برای train_cv، و G کامل برای test.

    # بارگذاری windows و splits فاز ۳
    pl = pd.read_csv(BASE / "results" / "phase3" / "predictions_long.csv")
    splits = pd.read_csv(BASE / "results" / "phase1" / "patient_splits.csv")
    # patient-level E3
    E3_PIDS = {6, 9, 11, 12, 13, 14, 15, 16, 17, 22, 23, 25, 32, 40, 44, 45, 46, 47, 57, 66}

    # تابع ارزیابی fold-out برای یک گروه از ویژگی‌ها
    def eval_with_features(keep_cols, label):
        """ارزیابی با subset از کروموزوم G (keep_cols) — fold-out روی train_cv + test کامل.

        keep_cols: لیست اندیس‌های ویژگی (int) که نگه داشته می‌شوند.
        بازمی‌گرداند: dict با RMSE train_cv (fold-out) و test (سراسری).
        """
        # ساخت مدل‌های fold-out (۵ مدل، هر کدام ۴ فولد) + G کامل برای test
        folds = ctx.folds
        rmse_folds = []
        for k, tr, va in folds:
            # بازآموزی با همان پارامترها روی ۴ فولد دیگر، با subset ویژگی
            Xsub = xsub_from_cols(keep_cols, ctx)
            # fit_reg_model امضای متفاوت دارد؛ مستقیم XGBRegressor می‌سازیم
            sw = ctx.sample_weights_g2 if g_gap == 2 else None
            model = xgb.XGBRegressor(
                n_estimators=g_params["n_estimators"], max_depth=g_params["max_depth"],
                learning_rate=g_params["learning_rate"], subsample=g_params["subsample"],
                colsample_bytree=g_params["colsample_bytree"],
                min_child_weight=g_params["min_child_weight"],
                reg_lambda=g_params["reg_lambda"], objective="reg:squarederror",
                tree_method="hist", random_state=SEED, n_jobs=2)
            if sw is not None:
                model.fit(Xsub[tr], ctx.y_reg[tr], sample_weight=sw[tr])
            else:
                model.fit(Xsub[tr], ctx.y_reg[tr])
            pred = model.predict(Xsub[va])
            rmse_folds.append(rmse(ctx.y_reg[va], pred))
        rmse_traincv = float(np.mean(rmse_folds))

        # test سراسری: آموزش روی کل train_cv با subset
        Xsub = xsub_from_cols(keep_cols, ctx)
        model_test = xgb.XGBRegressor(
            n_estimators=g_params["n_estimators"], max_depth=g_params["max_depth"],
            learning_rate=g_params["learning_rate"], subsample=g_params["subsample"],
            colsample_bytree=g_params["colsample_bytree"],
            min_child_weight=g_params["min_child_weight"],
            reg_lambda=g_params["reg_lambda"], objective="reg:squarederror",
            tree_method="hist", random_state=SEED, n_jobs=2)
        if sw is not None:
            model_test.fit(Xsub[ctx.train_idx], ctx.y_reg[ctx.train_idx],
                           sample_weight=sw[ctx.train_idx])
        else:
            model_test.fit(Xsub[ctx.train_idx], ctx.y_reg[ctx.train_idx])
        pred_test = model_test.predict(Xsub[ctx.test_idx])
        rmse_test = rmse(ctx.y_reg[ctx.test_idx], pred_test)
        mae_test = mae(ctx.y_reg[ctx.test_idx], pred_test)
        return {"label": label, "rmse_traincv_foldout": rmse_traincv,
                "rmse_test": float(rmse_test), "mae_test": float(mae_test),
                "n_features": len([c for c in keep_cols if isinstance(c, int)])}

    rows = []
    # --- پایه: G کامل (۲۲ ویژگی) ---
    rows.append(eval_with_features(g_cols, "G_full_22"))
    print(f"\n  G_full_22: train_cv={rows[-1]['rmse_traincv_foldout']:.2f}  test={rows[-1]['rmse_test']:.2f}")

    # --- حذف هر گروه ---
    g_int_cols = [c for c in g_cols if isinstance(c, int)]
    for grp_name, grp_feats in groups.items():
        # اندیس ویژگی‌های گروه
        grp_idx = {feature_names.index(f) for f in grp_feats}
        keep = [c for c in g_int_cols if c not in grp_idx]
        # اضافه‌کردن long_gap_flag اگر هست
        keep += [c for c in g_cols if isinstance(c, str)]
        r = eval_with_features(keep, f"drop_{grp_name}")
        rows.append(r)
        print(f"  drop_{grp_name} ({len(grp_feats)} حذف): train_cv={r['rmse_traincv_foldout']:.2f}  test={r['rmse_test']:.2f}")

    # --- مقایسه‌ی مکمل: همه-۴۰-ویژگی با همان هایپرپارامترها ---
    all_40 = list(range(40))
    r40 = eval_with_features(all_40, "all_40_same_hp")
    rows.append(r40)
    print(f"  all_40_same_hp: train_cv={r40['rmse_traincv_foldout']:.2f}  test={r40['rmse_test']:.2f}")

    df_abl = pd.DataFrame(rows)
    # ΔRMSE نسبت به G_full
    base_tr = df_abl.iloc[0]["rmse_traincv_foldout"]
    base_te = df_abl.iloc[0]["rmse_test"]
    df_abl["delta_rmse_traincv"] = df_abl["rmse_traincv_foldout"] - base_tr
    df_abl["delta_rmse_test"] = df_abl["rmse_test"] - base_te
    out_csv = OUT4 / "ablation_results.csv"
    df_abl.to_csv(out_csv, index=False)
    print(f"\n[ذخیره] {out_csv}")

    # --- فیگور ablation ---
    make_ablation_figure(df_abl)

    return {"ablation": df_abl.to_dict(orient="records"),
            "baseline_traincv": base_tr, "baseline_test": base_te}


def make_ablation_figure(df_abl):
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

    fig, ax = plt.subplots(figsize=(11, 5.5), constrained_layout=True)
    labels = df_abl["label"].tolist()
    x = np.arange(len(labels))
    w = 0.35
    ax.bar(x - w/2, df_abl["delta_rmse_traincv"], w, label="ΔRMSE train_cv (fold-out)", color="#3498db")
    ax.bar(x + w/2, df_abl["delta_rmse_test"], w, label="ΔRMSE test", color="#e74c3c")
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=9)
    ax.set_ylabel("ΔRMSE نسبت به G کامل (mg/dL)\n(مثبت = بدتر شدن پس از حذف)")
    ax.set_title("Ablation گروه‌های ویژگی (D21) — حذف هر گروه با کروموزوم منجمد G")
    ax.legend(loc="best", fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    fig.savefig(FIGS / "fig_ablation.png", dpi=130)
    plt.close(fig)
    print(f"[ذخیره] fig_ablation.png")


def main():
    shap_summary = run_shap()
    abl_summary = run_ablation()
    write_json({"shap": shap_summary, "ablation": abl_summary},
               OUT4 / "shap_ablation_summary.json")
    print(f"\n[ذخیره] shap_ablation_summary.json")
    print("\n[گام ۴.۴ کامل شد]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
