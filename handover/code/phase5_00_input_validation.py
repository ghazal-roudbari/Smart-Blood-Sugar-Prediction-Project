#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
phase5_00_input_validation.py — گام ۵.۰ (spec doc 12 §5)

(1) re-run gate: four previous QA reports must exist with 0 failed
    (re-executed by the QA script; here we check their report files)
(2) frozen-chromosome decode + reference RMSE reproduction (D12 parity)
(3) external datasets presence + structure/unit sanity (HUPA-UCM, T1D-UOM)
Outputs: results/phase5/input_validation.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import phase5_common as P5  # noqa: E402
from phase2_common import BASE, SEED  # noqa: E402

LOG = P5.run_log_path("phase5_00_input_validation.log")
open(LOG, "w").close()


def log(m):
    P5.log(m, LOG)


def main():
    res = {"seed": SEED, "checks": []}

    # ---------------- 1) previous QA reports ----------------
    qa_files = {
        "phase1": BASE / "results/phase1/phase1_qa_report.txt",
        "phase2": BASE / "results/phase2/phase2_qa_report.txt",
        "phase3": BASE / "results/phase3/phase3_qa_report.txt",
        "phase4": BASE / "results/phase4/phase4_qa_report.txt",
    }
    for k, f in qa_files.items():
        txt = f.read_text(encoding="utf-8")
        ok = ("0 failed" in txt) or ("0 Failed" in txt)
        res["checks"].append({"name": f"qa_report_{k}_exists_zero_failed",
                              "ok": bool(ok), "detail": f.name})
        log(f"[QA-گزارش] {k}: exists={f.exists()}, zero_failed={ok}")

    # ---------------- 2) frozen decode + reference reproduction ----------------
    import xgboost as xgb
    import phase2_common as P2
    from phase2_meta_core import MetaContext

    cfg = P5.load_frozen_configs()
    res["frozen_reg_names"] = cfg["reg"]["names"]
    res["frozen_cls_names"] = cfg["cls"]["names"]
    res["frozen_reg_params"] = cfg["reg"]["params"]
    res["frozen_cls_params"] = cfg["cls"]["params"]
    log(f"[کروموزوم] G: {len(cfg['reg']['names'])} ویژگی | سر هیپو: "
        f"{len(cfg['cls']['names'])} ویژگی")

    w = P2.load_windows()
    X, feature_names, numeric_features, slot_features, dt_feat = P2.build_feature_matrix(w)
    ctx = MetaContext(task="reg")
    cols = cfg["reg"]["cols_raw"]
    numeric_cols = [c for c in cols if isinstance(c, int)]
    extras = [c for c in cols if isinstance(c, str)]
    Xs = ctx.X_np[:, numeric_cols]
    for e in extras:
        if e == "long_gap_flag":
            Xs = np.hstack([Xs, ctx.long_gap_flag.reshape(-1, 1)])
    params = cfg["reg"]["params"]
    m = xgb.XGBRegressor(
        n_estimators=params["n_estimators"], max_depth=params["max_depth"],
        learning_rate=params["learning_rate"], subsample=params["subsample"],
        colsample_bytree=params["colsample_bytree"],
        min_child_weight=params["min_child_weight"],
        reg_lambda=params["reg_lambda"], objective="reg:squarederror",
        tree_method="hist", random_state=SEED, n_jobs=2)
    m.fit(Xs[ctx.train_idx], ctx.y_reg[ctx.train_idx])
    pred = m.predict(Xs[ctx.test_idx])
    ref_rmse = P5.rmse(ctx.y_reg[ctx.test_idx], pred)
    ok12 = abs(ref_rmse - 65.64) <= 0.5
    res["reference_rmse_G"] = ref_rmse
    res["checks"].append({"name": "reference_rmse_reproduced_65.64±0.5",
                          "ok": bool(ok12), "detail": f"{ref_rmse:.4f}"})
    log(f"[مرجع] RMSE test سراسری G = {ref_rmse:.4f} (انتظار ۶۵.۶۴±0.5) ⇒ {'OK' if ok12 else 'FAIL'}")

    # ---------------- 3) external datasets ----------------
    # HUPA-UCM
    hupa_patients, hupa_logs = P5.ingest_hupa()
    log(f"[HUPA] بیماران: {len(hupa_patients)}")
    okh = len(hupa_patients) == 25
    glu_all = np.concatenate([p["glu_val"] for p in hupa_patients.values()])
    log(f"[HUPA] گلوکز: n={len(glu_all)}, min={glu_all.min():.0f}, "
        f"max={glu_all.max():.0f}, mean={glu_all.mean():.0f} mg/dL")
    res["checks"].append({"name": "hupa_25_patients", "ok": bool(okh),
                          "detail": f"n={len(hupa_patients)}"})
    res["hupa_glucose_stats"] = {"n": int(len(glu_all)), "min": float(glu_all.min()),
                                 "max": float(glu_all.max()), "mean": float(glu_all.mean())}
    res["hupa_ingest_log_rows"] = len(hupa_logs)

    # T1D-UOM
    uom_patients, uom_logs = P5.ingest_t1duom()
    log(f"[T1D-UOM] بیماران: {len(uom_patients)}")
    oku = len(uom_patients) >= 16
    glu2 = np.concatenate([p["glu_val"] for p in uom_patients.values()])
    log(f"[T1D-UOM] گلوکز (mg/dL پس از ×۱۸): n={len(glu2)}, min={glu2.min():.0f}, "
        f"max={glu2.max():.0f}, mean={glu2.mean():.0f}")
    res["checks"].append({"name": "t1duom_min_16_patients", "ok": bool(oku),
                          "detail": f"n={len(uom_patients)}"})
    res["t1duom_glucose_stats"] = {"n": int(len(glu2)), "min": float(glu2.min()),
                                   "max": float(glu2.max()), "mean": float(glu2.mean())}
    res["t1duom_ingest_log_rows"] = len(uom_logs)
    # unit sanity after x18: plausible CGM range
    ok_unit = 30 <= glu2.min() and glu2.max() <= 500
    res["checks"].append({"name": "t1duom_units_plausible_after_x18",
                          "ok": bool(ok_unit), "detail": f"[{glu2.min():.0f},{glu2.max():.0f}]"})

    # 5-min grid regularity check (D23 tolerance design)
    for nm, ps in (("hupa", hupa_patients), ("t1duom", uom_patients)):
        gaps = []
        for p in list(ps.values())[:5]:
            ts = pd.DatetimeIndex(p["glu_ts"])
            d = (ts.view("int64") // 10**9 // 60)
            gaps.append(np.diff(np.asarray(d)))
        g = np.concatenate(gaps)
        med = float(np.median(g))
        res[f"{nm}_median_gap_min"] = med
        log(f"[{nm}] میانه‌ی فاصله‌ی خوانش = {med:.0f} دقیقه")

    # EXTERNAL block: attempt of D1NAMO/OhioT1DM — documented as unavailable (D28)
    res["unavailable_datasets"] = {
        "D1NAMO": "Zenodo blocked (403 network-level in this sandbox); "
                  "Kaggle mirror is 68.7 GB total — impractical; documented per D28",
        "OhioT1DM": "registration-gated download (request form); documented per D28",
    }

    n_fail = sum(1 for c in res["checks"] if not c["ok"])
    res["summary"] = {"n_checks": len(res["checks"]), "n_failed": n_fail}
    P5.write_json(res, P5.OUT5 / "input_validation.json")
    log(f"[پایان] checks={len(res['checks'])}, failed={n_fail}")
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
