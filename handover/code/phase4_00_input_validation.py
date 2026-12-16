#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
phase4_00_input_validation.py — گام ۴.۰ فاز ۴.

وظیفه: راستی‌آزمایی ورودی‌های فاز ۴ و تولید/ذخیره‌ی پیش‌بینی‌های خام لایه‌ی
سراسری test برای همه‌ی مدل‌ها (۶ مدل رگرسیون + سر هیپو)، تا گام‌های بعدی فاز ۴
بتوانند Error Grid را روی پیش‌بینی‌های ذخیره‌شده محاسبه کنند (قانون: ارزیابی‌ها
روی پیش‌بینی‌های ذخیره‌شده؛ هیچ باز-بهینه‌سازی).

منطق بازتولید: عیناً از phase2_05_final_eval.py فاز ۲ (قفل‌شده) کپی شده — همان
کد، همان seed=42، همان کروموزوم‌های منجمد. تفاوت فقط: ذخیره‌ی پیش‌بینی‌های خام
test در یک npz برای فاز ۴.

خروجی‌ها:
  results/phase4/input_validation.json   — خلاصه‌ی راستی‌آزمایی
  results/phase4/test_predictions_global.npz — پیش‌بینی‌های خام لایه‌ی سراسری test

نکته: G (bPSO_PSO) از قبل در g_test_predictions.npz فاز ۳ ذخیره شده — ما آن را
بازهم مستقلاً بازتولید و انطباق می‌زنیم (cross-check) تا اطمینان کامل.
"""
import json
import sys
import time
from pathlib import Path

# مسیر کد قفل‌شده‌ی فاز ۲/۳
HCODE = Path("/home/z/my-project/work/handover/code")
sys.path.insert(0, str(HCODE))

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge, LogisticRegression

from phase2_common import (BASE, OUT, SEED, BANDS, load_windows,
                           build_feature_matrix, make_linear_preproc,
                           get_train_test_split, get_folds, rmse, mae)
from phase2_meta_core import MetaContext

OUT4 = BASE / "results" / "phase4"
OUT4.mkdir(parents=True, exist_ok=True)

log_lines = []
def log(s=""):
    print(s)
    log_lines.append(s)


# =====================================================================
# بازتولید پیش‌بینی‌های test — عیناً از phase2_05_final_eval.py (قفل‌شده)
# =====================================================================
def build_test_predictions():
    """تولید پیش‌بینی‌های خام test برای همه‌ی مدل‌ها با همان منطق فاز ۲."""
    import xgboost as xgb
    from statsmodels.tsa.arima.model import ARIMA

    log("=" * 72)
    log("گام ۴.۰ — راستی‌آزمایی ورودی‌ها + تولید پیش‌بینی‌های test")
    log("=" * 72)

    # --- بارگذاری داده و ماتریس ویژگی ---
    w = load_windows()
    X, feature_names, numeric_features, slot_features, dt_feature = build_feature_matrix(w)
    y_reg = w["y_next"].astype(float).values
    y_cls = w["y_hypo_next"].astype(int).values
    bands = w["band"].values
    g_now = w["g_now"].astype(float).values
    pid = w["patient_id"].values
    slot = w["slot"].astype(str).values
    origin_ts = w["origin_ts"].values
    train_idx, test_idx = get_train_test_split(w)
    folds = get_folds(w)

    log(f"\n[داده] windows={len(w)} | train_cv={len(train_idx)} | test={len(test_idx)} "
        f"({len(set(pid[test_idx]))} بیمار test)")
    log(f"[داده] باندها: {dict(zip(*np.unique(bands[test_idx], return_counts=True)))}")

    # --- MetaContext (همان فاز ۲) ---
    ctx_reg = MetaContext(task="reg")
    ctx_cls = MetaContext(task="cls")

    def xsub_from_cols(cols, ctx):
        numeric_cols = [c for c in cols if isinstance(c, int)]
        extra = [c for c in cols if isinstance(c, str)]
        Xsub = ctx.X_np[:, numeric_cols]
        if extra:
            extras = []
            for e in extra:
                if e == "long_gap_flag":
                    extras.append(ctx.long_gap_flag.reshape(-1, 1))
            if extras:
                Xsub = np.hstack([Xsub] + extras)
        return Xsub

    def fit_predict_xgb_reg(cols, params, gap_strategy, ctx, seed=SEED):
        Xsub = xsub_from_cols(cols, ctx)
        sw = ctx.sample_weights_g2 if gap_strategy == 2 else None
        model = xgb.XGBRegressor(
            n_estimators=params["n_estimators"], max_depth=params["max_depth"],
            learning_rate=params["learning_rate"], subsample=params["subsample"],
            colsample_bytree=params["colsample_bytree"],
            min_child_weight=params["min_child_weight"],
            reg_lambda=params["reg_lambda"], objective="reg:squarederror",
            tree_method="hist", random_state=seed, n_jobs=2)
        if sw is not None:
            model.fit(Xsub[ctx.train_idx], ctx.y_reg[ctx.train_idx],
                      sample_weight=sw[ctx.train_idx])
        else:
            model.fit(Xsub[ctx.train_idx], ctx.y_reg[ctx.train_idx])
        return model.predict(Xsub[ctx.test_idx])

    # --- بارگذاری کروموزوم‌های منجمد ---
    META_ALGOS = ["bPSO_PSO", "bGWO_PSO", "Hyb_PSO"]
    meta_best = {}
    for a in META_ALGOS:
        arr = np.load(OUT / f"best_chrom_{a}.npy", allow_pickle=True)
        disc = np.array(arr[0]); cont = np.array(arr[1])
        cols, gap_strategy, params, ratio = ctx_reg.decode(disc, cont)
        meta_best[a] = {"cols": cols, "gap_strategy": gap_strategy, "params": params}
    arr_cls = np.load(OUT / "best_chrom_Hyb_PSO_cls.npy", allow_pickle=True)
    disc_c = np.array(arr_cls[0]); cont_c = np.array(arr_cls[1])
    cols_c, gap_c, params_c, ratio_c = ctx_cls.decode(disc_c, cont_c)
    meta_best["Hyb_PSO_cls"] = {"cols": cols_c, "gap_strategy": gap_c, "params": params_c}

    # --- baseline: naive ---
    log("\n[baseline] naive...")
    naive_pred = g_now[test_idx]

    # --- baseline: slot_naive (همان منطق فاز ۲) ---
    log("[baseline] slot_naive...")
    ev = pd.read_csv(BASE / "data" / "processed" / "events_clean.csv")
    ev["ts"] = pd.to_datetime(ev["datetime"])
    glu = ev[(ev["category"] == "glucose") & ev["value_num"].notna()].copy()
    glu["censor"] = glu["censor"].fillna("")
    glu = glu[glu["censor"] == ""].copy()
    glu["slot_pref"] = glu["code"].map(lambda c: 0 if c in (48, 57) else 1)
    glu = (glu.sort_values(["patient_id", "ts", "slot_pref"], kind="mergesort")
           .groupby(["patient_id", "ts"], as_index=False)
           .agg(value_num=("value_num", "mean"), code=("code", "first"))
           .sort_values(["patient_id", "ts"], kind="mergesort").reset_index(drop=True))
    SLOT_MAP = {58: "pre_breakfast", 59: "post_breakfast", 60: "pre_lunch",
                61: "post_lunch", 62: "pre_supper", 63: "post_supper",
                64: "pre_snack", 48: "unspecified", 57: "unspecified"}
    glu["slot"] = glu["code"].map(SLOT_MAP)
    patient_series = {}
    for p, gg in glu.groupby("patient_id"):
        patient_series[p] = {"ts": gg["ts"].values,
                             "val": gg["value_num"].values.astype(float),
                             "slot": gg["slot"].values}
    SLOT_TAU = 4320.0
    slot_pred = np.full(len(w), np.nan)
    for i in range(len(w)):
        p = pid[i]
        if p not in patient_series:
            slot_pred[i] = g_now[i]; continue
        s = patient_series[p]; ot = origin_ts[i]
        mask = s["ts"] < ot
        if not mask.any():
            slot_pred[i] = g_now[i]; continue
        ts_p = s["ts"][mask]; val_p = s["val"][mask]; slot_p = s["slot"][mask]
        same = slot_p == slot[i]
        if same.sum() == 0:
            slot_pred[i] = g_now[i]; continue
        age = (ot - ts_p[same]) / np.timedelta64(1, "m")
        ww = np.exp(-age / SLOT_TAU)
        slot_pred[i] = float(np.sum(ww * val_p[same]) / np.sum(ww))
    slot_pred_test = slot_pred[test_idx]

    # --- baseline: Ridge ---
    log("[baseline] Ridge...")
    pre = make_linear_preproc()
    Xtr = pre.fit_transform(X.iloc[train_idx], y_reg[train_idx])
    Xte = pre.transform(X.iloc[test_idx])
    ridge = Ridge(alpha=1.0, random_state=SEED).fit(Xtr, y_reg[train_idx])
    ridge_pred = ridge.predict(Xte)

    # --- baseline: ARIMA ---
    log("[baseline] ARIMA (بیماربه‌بیمار، همان orders فاز ۲)...")
    arima_orders = json.loads((OUT / "baseline_summary.json").read_text())["arima"]["per_patient_orders"]
    arima_orders = {int(k): tuple(v) for k, v in arima_orders.items()}
    arima_pred = np.full(len(w), np.nan)
    ARIMA_MINHIST, ARIMA_MAXHIST = 10, 48
    t0 = time.time(); n_real = 0; n_fb = 0
    for i in test_idx:
        p = pid[i]
        if p not in patient_series:
            arima_pred[i] = g_now[i]; n_fb += 1; continue
        s = patient_series[p]; ot = origin_ts[i]
        mask = s["ts"] <= ot
        hist = s["val"][mask]
        if len(hist) < ARIMA_MINHIST:
            arima_pred[i] = g_now[i]; n_fb += 1; continue
        hist = hist[-ARIMA_MAXHIST:]
        try:
            res = ARIMA(hist, order=arima_orders.get(p, (1, 0, 1))).fit()
            arima_pred[i] = float(np.asarray(res.forecast(steps=1))[0]); n_real += 1
        except Exception:
            arima_pred[i] = g_now[i]; n_fb += 1
    log(f"  ARIMA test: {n_real} real + {n_fb} fallback در {time.time()-t0:.1f}s")
    arima_pred_test = arima_pred[test_idx]

    # --- XGB-default ---
    log("[model] XGB-default...")
    xd_pred = fit_predict_xgb_reg(list(range(40)),
        {"n_estimators": 100, "max_depth": 6, "learning_rate": 0.3,
         "subsample": 1.0, "colsample_bytree": 1.0,
         "min_child_weight": 1, "reg_lambda": 1.0}, 1, ctx_reg, seed=SEED)

    # --- G = bPSO_PSO (مدل مشترک قفل‌شده) ---
    log("[model] G = bPSO_PSO (کروموزوم منجمد)...")
    bps_pred = fit_predict_xgb_reg(meta_best["bPSO_PSO"]["cols"],
        meta_best["bPSO_PSO"]["params"], meta_best["bPSO_PSO"]["gap_strategy"],
        ctx_reg, seed=SEED)

    # --- bGWO_PSO (مقایسه‌ی ثانویه) ---
    log("[model] bGWO_PSO (مقایسه‌ی ثانویه)...")
    bgwo_pred = fit_predict_xgb_reg(meta_best["bGWO_PSO"]["cols"],
        meta_best["bGWO_PSO"]["params"], meta_best["bGWO_PSO"]["gap_strategy"],
        ctx_reg, seed=SEED)

    # --- Hyb_PSO ---
    log("[model] Hyb_PSO...")
    hyb_pred = fit_predict_xgb_reg(meta_best["Hyb_PSO"]["cols"],
        meta_best["Hyb_PSO"]["params"], meta_best["Hyb_PSO"]["gap_strategy"],
        ctx_reg, seed=SEED)

    # --- سر هیپو (Hyb_PSO_cls) — امتیاز روی test ---
    log("[model] Hyb_PSO_cls (سر هیپو)...")
    Xsub_c = xsub_from_cols(meta_best["Hyb_PSO_cls"]["cols"], ctx_cls)
    sw_c = ctx_cls.sample_weights_g2 if meta_best["Hyb_PSO_cls"]["gap_strategy"] == 2 else None
    tr = ctx_cls.train_idx
    n_pos = int(ctx_cls.y_cls[tr].sum()); n_neg = int((ctx_cls.y_cls[tr] == 0).sum())
    spw = n_neg / max(n_pos, 1)
    cls_model = xgb.XGBClassifier(
        n_estimators=params_c["n_estimators"], max_depth=params_c["max_depth"],
        learning_rate=params_c["learning_rate"], subsample=params_c["subsample"],
        colsample_bytree=params_c["colsample_bytree"],
        min_child_weight=params_c["min_child_weight"],
        reg_lambda=params_c["reg_lambda"], objective="binary:logistic",
        tree_method="hist", random_state=SEED, n_jobs=2, scale_pos_weight=spw)
    if sw_c is not None:
        cls_model.fit(Xsub_c[tr], ctx_cls.y_cls[tr], sample_weight=sw_c[tr])
    else:
        cls_model.fit(Xsub_c[tr], ctx_cls.y_cls[tr])
    cls_score_test = cls_model.predict_proba(Xsub_c[ctx_cls.test_idx])[:, 1]

    return {
        "test_idx": test_idx,
        "pid_test": pid[test_idx],
        "y_true_reg": y_reg[test_idx],
        "y_true_cls": y_cls[test_idx],
        "bands_test": bands[test_idx],
        "origin_ts_test": origin_ts[test_idx],
        "predictions": {
            "naive": naive_pred,
            "slot_naive": slot_pred_test,
            "ridge": ridge_pred,
            "arima": arima_pred_test,
            "xgb_default": xd_pred,
            "bPSO_PSO": bps_pred,
            "bGWO_PSO": bgwo_pred,
            "Hyb_PSO": hyb_pred,
        },
        "cls_score_test": cls_score_test,
    }


def main():
    t_start = time.time()
    res = build_test_predictions()

    # =====================================================================
    # راستی‌آزمایی‌ها
    # =====================================================================
    log("\n" + "=" * 72)
    log("راستی‌آزمایی‌های گام ۴.۰")
    log("=" * 72)

    checks = {"passed": 0, "failed": 0, "details": []}
    def check(name, cond, detail=""):
        checks["passed" if cond else "failed"] += 1
        status = "OK" if cond else "FAIL"
        checks["details"].append(f"[{status}] {name} :: {detail}")
        log(f"  [{status}] {name} :: {detail}")

    # --- چک ۱: ابعاد ---
    n = len(res["test_idx"])
    check("تعداد پنجره‌های test = 2483", n == 2483, f"n={n}")
    check("تعداد بیماران test = 13",
          len(set(res["pid_test"])) == 13,
          f"n_patients={len(set(res['pid_test']))}")

    # --- چک ۲: هم‌ترازی با predictions_long.csv فاز ۳ (لایه‌ی test) ---
    pl = pd.read_csv(BASE / "results" / "phase3" / "predictions_long.csv")
    pl_test = pl[pl["split_role"] == "test"].copy()
    check("predictions_long.csv لایه‌ی test = 2020 پنجره",
          len(pl_test) == 2020, f"n={len(pl_test)}")
    # هم‌ترازی row_idx
    pl_test_idx = set(pl_test["row_idx"].tolist())
    test_idx_set = set(res["test_idx"].tolist())
    check("row_idxهای predictions_long test ⊂ test_idx سراسری",
          pl_test_idx.issubset(test_idx_set),
          f"overlap={len(pl_test_idx & test_idx_set)}/{len(pl_test_idx)}")

    # --- چک ۳: بازتولید عدد مرجع D12 (۶۵.۶۴±۰.۵) از پیش‌بینی G ---
    r_bps = rmse(res["y_true_reg"], res["predictions"]["bPSO_PSO"])
    check("G (bPSO_PSO) RMSE test = 65.64±0.5 (D12)",
          abs(r_bps - 65.64) <= 0.5, f"RMSE={r_bps:.4f}")

    # --- چک ۴: انطباق با g_test_predictions.npz فاز ۳ (G) ---
    g3 = np.load(BASE / "results" / "phase3" / "g_test_predictions.npz", allow_pickle=True)
    # ترتیب row_idx در npz فاز ۳ باید با test_idx ما هم‌خوان باشد
    check("G test row_idx انطباق با فاز ۳ npz",
          np.array_equal(g3["row_idx"], res["test_idx"]),
          f"max diff in row_idx")
    diff_g = np.max(np.abs(res["predictions"]["bPSO_PSO"] - g3["pred"]))
    check("G test predictions انطباق با فاز ۳ npz (max diff < 1e-3)",
          diff_g < 1e-3, f"max_diff={diff_g:.2e}")

    # --- چک ۵: انطباق متریک‌های بازتولیدشده با final_test_results.csv فاز ۲ ---
    ft = pd.read_csv(BASE / "results" / "phase2" / "final_test_results.csv")
    expected_rmse = {
        "naive": 91.246545, "slot_naive": 79.349835, "ridge": 68.537844,
        "arima": 71.101230, "xgb_default": 68.578508, "bPSO_PSO": 65.636471,
        "bGWO_PSO": 65.420209, "Hyb_PSO": 66.039643,
    }
    for m, exp in expected_rmse.items():
        got = rmse(res["y_true_reg"], res["predictions"][m])
        check(f"RMSE {m} انطباق با فاز ۲ (|Δ|<0.5)",
              abs(got - exp) < 0.5, f"got={got:.4f} expected={exp:.4f} Δ={got-exp:+.4f}")

    # --- چک ۶: سر هیپو امتیازها در بازه‌ی [0,1] ---
    sc = res["cls_score_test"]
    check("سر هیپو امتیازها در [0,1]",
          sc.min() >= 0 and sc.max() <= 1,
          f"min={sc.min():.4f} max={sc.max():.4f}")

    # --- چک ۷: انطباق امتیاز سر هیپو با g_cls_test_scores.npz فاز ۳ ---
    gcls = np.load(BASE / "results" / "phase3" / "g_cls_test_scores.npz", allow_pickle=True)
    diff_cls = np.max(np.abs(sc - gcls["score"]))
    check("سر هیپو امتیاز انطباق با فاز ۳ npz (max diff < 1e-3)",
          diff_cls < 1e-3, f"max_diff={diff_cls:.2e}")

    # --- چک ۸: بارگذاری موفق فایل‌های ورودی فاز ۳ ---
    for fname in ["predictions_long.csv", "g_test_predictions.npz",
                  "g_cls_test_scores.npz"]:
        p = BASE / "results" / "phase3" / fname
        check(f"فایل فاز ۳ موجود: {fname}", p.exists(), f"path={p.name}")

    # =====================================================================
    # ذخیره‌ی پیش‌بینی‌های خام لایه‌ی سراسری test
    # =====================================================================
    out_npz = OUT4 / "test_predictions_global.npz"
    np.savez_compressed(out_npz,
        test_idx=res["test_idx"],
        pid_test=res["pid_test"],
        y_true_reg=res["y_true_reg"],
        y_true_cls=res["y_true_cls"],
        bands_test=res["bands_test"],
        origin_ts_test=res["origin_ts_test"].astype("datetime64[s]"),
        # پیش‌بینی‌های رگرسیون (هر مدل)
        pred_naive=res["predictions"]["naive"],
        pred_slot_naive=res["predictions"]["slot_naive"],
        pred_ridge=res["predictions"]["ridge"],
        pred_arima=res["predictions"]["arima"],
        pred_xgb_default=res["predictions"]["xgb_default"],
        pred_bPSO_PSO=res["predictions"]["bPSO_PSO"],
        pred_bGWO_PSO=res["predictions"]["bGWO_PSO"],
        pred_Hyb_PSO=res["predictions"]["Hyb_PSO"],
        # امتیاز سر هیپو
        cls_score_test=res["cls_score_test"],
    )
    log(f"\n[ذخیره] {out_npz} ({out_npz.stat().st_size/1024:.1f} KB)")

    # =====================================================================
    # ذخیره‌ی گزارش JSON
    # =====================================================================
    summary = {
        "phase": "4.0",
        "timestamp": pd.Timestamp.now().isoformat(),
        "elapsed_s": round(time.time() - t_start, 1),
        "n_test_windows": int(n),
        "n_test_patients": int(len(set(res["pid_test"]))),
        "checks_passed": checks["passed"],
        "checks_failed": checks["failed"],
        "reference_rmse_G": round(r_bps, 4),
        "expected_reference": 65.64,
        "within_tolerance": bool(abs(r_bps - 65.64) <= 0.5),
        "bands_test": {b: int((res["bands_test"] == b).sum()) for b in BANDS},
        "models": list(res["predictions"].keys()) + ["Hyb_PSO_cls_score"],
        "test_rmse_per_model": {m: round(rmse(res["y_true_reg"],
                                              res["predictions"][m]), 4)
                                for m in res["predictions"]},
        "check_details": checks["details"],
    }
    out_json = OUT4 / "input_validation.json"
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    log(f"[ذخیره] {out_json}")

    log("\n" + "=" * 72)
    log(f"نتیجه‌ی گام ۴.۰: {checks['passed']} passed, {checks['failed']} failed")
    log(f"زمان: {summary['elapsed_s']}s")
    log("=" * 72)

    return 0 if checks["failed"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
