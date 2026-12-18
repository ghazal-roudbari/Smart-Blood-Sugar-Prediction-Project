#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
phase5_05_adaptation_exploratory.py — گام ۵.۵ (spec doc 12 §5, D27 — اکتشافی)

E5a (regime match): the AIM'94 task formulation (next-reading, variable
horizon) rebuilt on SPARSE-subsampled external series (1/72, seed=42) ->
does G work better in its native sparse regime on external data?
E5b (light adaptation): per-patient affine calibration (a,b) fitted on the
temporal P_cal split (D16 rule) of the DENSE fixed-horizon windows,
evaluated on P_eval. Exploratory — echoes the phase-3 A3 protocol.

Outputs:
  results/phase5/sparse_regime_eval.csv + sparse_regime_summary.json
  results/phase5/affine_calibration_eval.csv + affine_calibration_summary.json
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sps

sys.path.insert(0, str(Path(__file__).parent))
import phase5_common as P5  # noqa: E402

LOG = P5.run_log_path("phase5_05_adaptation.log")
open(LOG, "w").close()


def log(m):
    P5.log(m, LOG)


def build_X(w, names):
    cols = []
    for nm in names:
        if nm.startswith("slot_"):
            v = 1.0 if nm == "slot_unspecified" else 0.0
            cols.append(np.full(len(w), v, dtype=np.float32))
        else:
            cols.append(w[nm].to_numpy(dtype=np.float32))
    return np.column_stack(cols)


def main():
    models = P5.train_frozen_models()
    cfg = P5.load_frozen_configs()
    reg_names = cfg["reg"]["names"]
    log("[مدل‌های منجمد] بارگذاری/بازتولید parity — فقط ارزیابی")

    # ================= E5a: sparse regime (AIM'94 formulation) =================
    log("=== E5a: رژیم کم‌تراکم (فرمول‌بندی AIM'94 روی داده‌ی خارجی) ===")
    sparse_frames = []
    for ds in ("hupa", "t1duom"):
        patients, _ = (P5.ingest_hupa() if ds == "hupa" else P5.ingest_t1duom())
        for pid, p in patients.items():
            p2 = dict(p)
            p2["meal_ts_grouped"] = (P5.group_meal_events(p["meal_ts_raw"])
                                     if ds == "hupa" else p["meal_ts_raw"])
            rng = np.random.default_rng(P5.SEED + hash(pid) % 1000)
            rows, _dl = P5.compute_windows_patient(pid, p2, sparse_mode=True, rng=rng)
            if rows is None or len(rows["keys"]["patient_id"]) == 0:
                continue
            df = pd.DataFrame(rows["cols"]).astype(np.float32)
            kd = pd.DataFrame(rows["keys"])
            sparse_frames.append(pd.concat([kd, df], axis=1).assign(dataset=ds))
    sp = pd.concat(sparse_frames, ignore_index=True)
    sp.to_csv(P5.OUT5 / "sparse_windows_external.csv.gz", index=False,
              compression="gzip")
    log(f"[E5a] پنجره‌های کم‌تراکم: {len(sp)} ({sp.groupby('dataset').size().to_dict()})")

    pred_G = models["reg"]["model"].predict(build_X(sp, reg_names))
    y = sp["y"].to_numpy(float)
    H_var = sp["dt_next"].to_numpy(float)
    pred_pers = sp["g_now"].to_numpy(float)
    pred_pmean = sp["pt_med_hist"].to_numpy(float)  # patient median history
    rows_a = []
    pr = pd.DataFrame({"ds": sp["dataset"], "pid": sp["patient_id"], "y": y,
                       "G": pred_G, "pers": pred_pers, "pmean": pred_pmean})
    for ds, gdf in pr.groupby("ds"):
        for mid in ("G", "pers", "pmean"):
            gg = gdf.groupby("pid").apply(
                lambda d: P5.rmse(d["y"], d[mid]), include_groups=False)
            rows_a.append({"dataset": ds, "model": mid, "n_windows": len(gdf),
                           "rmse_overall": P5.rmse(gdf["y"], gdf[mid]),
                           "rmse_patient_mean": float(gg.mean()),
                           "n_patients": len(gg)})
        try:
            piv = gdf.groupby("pid").apply(
                lambda d: pd.Series({
                    "G": P5.rmse(d["y"], d["G"]),
                    "pers": P5.rmse(d["y"], d["pers"])}), include_groups=False)
            w_p = float(sps.wilcoxon(piv["G"], piv["pers"]).pvalue)
            nb = int((piv["G"] < piv["pers"]).sum())
        except ValueError:
            w_p, nb = float("nan"), 0
        rows_a.append({"dataset": ds, "model": "STAT_wilcoxon_G_vs_pers",
                       "n_windows": len(gdf), "rmse_overall": float("nan"),
                       "rmse_patient_mean": float("nan"),
                       "n_patients": len(piv),
                       "note": f"p={w_p:.4g}; G better in {nb}/{len(piv)}"})
        log(f"[E5a {ds}] " + " | ".join(
            f"{r['model']} RMSE={r['rmse_overall']:.2f}"
            for r in rows_a if r['dataset'] == ds and r['model'] != 'STAT_wilcoxon_G_vs_pers')
            + f" | Wilcoxon p={w_p:.4g} (G بهتر {nb}/{len(piv)})")
    pd.DataFrame(rows_a).to_csv(P5.OUT5 / "sparse_regime_eval.csv", index=False)
    P5.write_json({"note": "exploratory D27; AIM'94 formulation on 1/72 sparse "
                            "subsample; median dt_next documented",
                   "median_dt_next": float(sp["dt_next"].median()),
                   "band_counts": sp["horizon"].value_counts().to_dict()},
                  P5.OUT5 / "sparse_regime_summary.json")

    # ================= E5b: affine calibration on dense (P_cal/P_eval) =================
    log("=== E5b: کالیبراسیون affine بیمار-محور (اکتشافی — الگوی A3 فاز ۳) ===")
    rows_b = []
    for ds in ("hupa", "t1duom"):
        w = pd.read_csv(P5.OUT5 / f"external_windows_{ds}.csv.gz", low_memory=False)
        w["origin_ts"] = pd.to_datetime(w["origin_ts"])
        for h in ("h30", "h60"):
            sub = w[w["horizon"] == h].sort_values(["patient_id", "origin_ts"])
            # global G predictions FIRST, then temporal per-patient split
            X = build_X(sub, reg_names)
            sub = sub.assign(pred_G=models["reg"]["model"].predict(X))
            recs = []
            for pid, g in sub.groupby("patient_id"):
                n = len(g)
                m = int(np.floor(min(50, 0.30 * n)))
                m = max(m, 1)
                cal, ev = g.iloc[:m], g.iloc[m:]
                if len(ev) < 10:
                    continue
                yc, pc = cal["y"].to_numpy(float), cal["pred_G"].to_numpy(float)
                ye, pe = ev["y"].to_numpy(float), ev["pred_G"].to_numpy(float)
                # affine fit on P_cal (least squares a,b)
                A = np.column_stack([pc, np.ones_like(pc)])
                try:
                    a_, b_ = np.linalg.lstsq(A, yc, rcond=None)[0]
                except np.linalg.LinAlgError:
                    a_, b_ = 1.0, 0.0
                pe_cal = a_ * pe + b_
                recs.append({"patient_id": pid, "a": float(a_), "b": float(b_),
                             "rmse_G": P5.rmse(ye, pe),
                             "rmse_affine": P5.rmse(ye, pe_cal),
                             "delta": P5.rmse(ye, pe_cal) - P5.rmse(ye, pe),
                             "n_cal": len(yc), "n_eval": len(ye)})
            rdf = pd.DataFrame(recs)
            rdf.insert(0, "horizon", h)
            rdf.insert(0, "dataset", ds)
            rows_b.append(rdf)
            try:
                w_p = float(sps.wilcoxon(rdf["rmse_affine"], rdf["rmse_G"]).pvalue)
            except ValueError:
                w_p = float("nan")
            nb = int((rdf["rmse_affine"] < rdf["rmse_G"]).sum())
            log(f"[E5b {ds} {h}] بیماران={len(rdf)} | RMSE میانگین سطح بیمار: "
                f"G={rdf['rmse_G'].mean():.2f} → affine={rdf['rmse_affine'].mean():.2f} "
                f"| بهبود در {nb}/{len(rdf)} | Wilcoxon p={w_p:.4g}")
    pd.concat(rows_b, ignore_index=True).to_csv(
        P5.OUT5 / "affine_calibration_eval.csv", index=False)
    log("[ذخیره] sparse_regime_eval.csv + affine_calibration_eval.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
