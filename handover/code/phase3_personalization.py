#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
PHASE 3 - STEPS 3.2 (+3.5 data): Personalization pipeline (spec v1.1).

One function `run_pipeline(seed)` executes the FULL patient-centric protocol:
  fold-out reg bases (D11) + fold-out cls bases (D14) + cluster models (D13)
  + per-patient A0/A1/A2/A3 (regression) and A0-cls/A3-cls (classification).

Primary run: seed=42, all outputs saved.
Robustness (step 3.4): phase3_analysis_stats.py re-runs run_pipeline for seeds 42..51.

Outputs (primary run):
  results/phase3/personalization_results.csv   (patient x approach metrics)
  results/phase3/predictions_long.csv          (window-level, for QA & figures)
  results/phase3/personalization_summary.json  (pooled metrics per layer/approach/band)
"""
import os
import sys
import time
import json

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import phase3_common as P3
from phase2_common import (load_windows, build_feature_matrix,
                           rmse, mae, write_json)

APPROACHES = P3.APPROACHES


def run_pipeline(seed=P3.SEED, save=True, verbose=True):
    T0 = time.time()
    w = load_windows()
    X, feature_names, numeric_features, slot_features, dt_feature = build_feature_matrix(w)
    y_reg = w["y_next"].astype(float).values
    y_cls = w["y_hypo_next"].astype(int).values
    bands = w["band"].values
    pid_arr = P3.patient_id_array(w)
    origin_vals = w["origin_ts"].values

    lock = P3.load_locked_chromosomes()
    cfg_r, cfg_c = lock["reg"], lock["cls"]
    Xsub_r = P3.xsub_from_cols(cfg_r["cols"], cfg_r["ctx"])
    Xsub_c = P3.xsub_from_cols(cfg_c["cols"], cfg_c["ctx"])

    splits, table = P3.build_personal_splits(w)
    cl_df = pd.read_csv(P3.OUT / "patient_clusters.csv")
    cluster_labels = {int(r.patient_id): int(r.cluster) for r in cl_df.itertuples()}
    cluster_rows = P3.cluster_rowsets(w, cluster_labels, splits)
    foldsets = P3.foldout_rowsets(w, splits)

    if verbose:
        print(f"[seed={seed}] fitting fold-out bases (5 reg + 1 G) ...", flush=True)
    base_reg = {}
    for k in range(1, 6):
        rows = foldsets["bases"][k]
        base_reg[k] = P3.fit_reg_model(cfg_r["ctx"], Xsub_r, rows, y_reg, seed=seed,
                                       params=cfg_r["params"],
                                       gap_strategy=cfg_r["gap_strategy"])
    G_full = P3.fit_reg_model(cfg_r["ctx"], Xsub_r, foldsets["G_full"], y_reg,
                              seed=seed, params=cfg_r["params"],
                              gap_strategy=cfg_r["gap_strategy"])

    if verbose:
        print(f"[seed={seed}] fitting fold-out classifiers (5 + 1) ...", flush=True)
    base_cls = {}
    for k in range(1, 6):
        rows = foldsets["bases"][k]
        base_cls[k] = P3.fit_cls_model(cfg_c["ctx"], Xsub_c, rows, y_cls, seed=seed,
                                       params=cfg_c["params"],
                                       gap_strategy=cfg_c["gap_strategy"])
    G_cls_full = P3.fit_cls_model(cfg_c["ctx"], Xsub_c, foldsets["G_full"], y_cls,
                                  seed=seed, params=cfg_c["params"],
                                  gap_strategy=cfg_c["gap_strategy"])

    if verbose:
        print(f"[seed={seed}] fitting {len(set(cluster_labels.values()))}x6 cluster models ...", flush=True)
    cluster_models = {}
    for key, rows in cluster_rows.items():
        c, k = key
        assert len(rows) > 0, f"empty cluster rowset for {(c, k)}"
        cluster_models[key] = P3.fit_reg_model(cfg_r["ctx"], Xsub_r, rows, y_reg,
                                               seed=seed, params=cfg_r["params"],
                                               gap_strategy=cfg_r["gap_strategy"])

    # ------------------------------------------------ patient loop
    results_rows, long_rows = [], []
    ft_params = {**cfg_r["params"], **P3.A1_PARAMS_OVERRIDE}
    patients = sorted(splits.keys(), key=lambda x: int(x))
    for p in patients:
        info = splits[p]
        rows_p = np.where(pid_arr == int(p))[0]
        order = np.argsort(origin_vals[rows_p], kind="mergesort")
        rows_p = rows_p[order]
        cal_rows = rows_p[info["cal_pos"]]
        ev_rows = rows_p[info["ev_pos"]]
        k_p = info["fold"]
        c_p = cluster_labels[int(p)]

        base = base_reg[k_p] if k_p > 0 else G_full
        pred_cal = base.predict(Xsub_r[cal_rows])
        pred_ev = {
            "A0_base": base.predict(Xsub_r[ev_rows]),
        }
        ft = P3.fit_reg_model(cfg_r["ctx"], Xsub_r, cal_rows, y_reg, seed=seed,
                              params=ft_params,
                              gap_strategy=cfg_r["gap_strategy"],
                              xgb_model=base.get_booster())
        pred_ev["A1_finetune"] = ft.predict(Xsub_r[ev_rows])
        cm = cluster_models[(c_p, k_p)]
        pred_ev["A2_cluster"] = cm.predict(Xsub_r[ev_rows])
        a_p, b_p, a3_guarded = P3.fit_affine(y_reg[cal_rows], pred_cal)
        pred_ev["A3_calibration"] = a_p * pred_ev["A0_base"] + b_p

        yev = y_reg[ev_rows]
        row = {"patient_id": int(p), "split_role": info["split_role"],
               "cohort": info["cohort"], "fold": k_p, "cluster": c_p,
               "n_cal": info["n_cal"], "n_eval": info["n_eval"],
               "n_pos_eval": int(y_cls[ev_rows].sum()),
               "n_pos_cal": int(y_cls[cal_rows].sum()),
               "pred_cal_std": float(np.std(pred_cal)),
               "seed": seed}
        for ap in APPROACHES:
            row[f"rmse_{ap}"] = rmse(yev, pred_ev[ap])
            row[f"mae_{ap}"] = mae(yev, pred_ev[ap])
        row["a_p"], row["b_p"], row["a3_guarded"] = a_p, b_p, bool(a3_guarded)

        # ---- classification head (D14): A0-cls + A3-cls
        bc = base_cls[k_p] if k_p > 0 else G_cls_full
        sc_cal = bc.predict_proba(Xsub_c[cal_rows])[:, 1]
        sc_ev = bc.predict_proba(Xsub_c[ev_rows])[:, 1]
        tau_p, tau_guarded, j_best = P3.fit_threshold_youden(y_cls[cal_rows], sc_cal)
        yev_c = y_cls[ev_rows]
        npos, nneg = int(yev_c.sum()), int((yev_c == 0).sum())
        row["tau_p"], row["tau_guarded"], row["j_best"] = tau_p, bool(tau_guarded), j_best
        row["auc_cls"] = (float(roc_auc_score(yev_c, sc_ev))
                          if (npos > 0 and nneg > 0) else np.nan)
        for tag, thr in (("A0cls", 0.5), ("A3cls", tau_p)):
            lab = (sc_ev >= thr).astype(int)
            tp = int(((yev_c == 1) & (lab == 1)).sum())
            fp = int(((yev_c == 0) & (lab == 1)).sum())
            fn = int(((yev_c == 1) & (lab == 0)).sum())
            row[f"f1_{tag}"] = float(2 * tp / max(2 * tp + fp + fn, 1))
            row[f"sens_{tag}"] = float(tp / max(npos, 1))
            row[f"spec_{tag}"] = float((nneg - fp) / max(nneg, 1))
        results_rows.append(row)

        # ---- window-level long rows (P_eval only)
        ev_band = bands[ev_rows]
        for i, r in enumerate(ev_rows):
            long_rows.append({
                "row_idx": int(r), "patient_id": int(p),
                "split_role": info["split_role"], "band": ev_band[i],
                "y_true": float(yev[i]), "y_cls": int(yev_c[i]),
                "pred_A0": float(pred_ev["A0_base"][i]),
                "pred_A1": float(pred_ev["A1_finetune"][i]),
                "pred_A2": float(pred_ev["A2_cluster"][i]),
                "pred_A3": float(pred_ev["A3_calibration"][i]),
                "score_cls": float(sc_ev[i]),
                "label_A0cls": int(sc_ev[i] >= 0.5),
                "label_A3cls": int(sc_ev[i] >= tau_p),
            })
        if verbose and (len(results_rows) % 20 == 0):
            print(f"  ... {len(results_rows)}/66 patients", flush=True)

    results_df = pd.DataFrame(results_rows)
    long_df = pd.DataFrame(long_rows)

    # ------------------------------------------------ pooled summary (primary run only)
    meta_info = {"seed": seed, "elapsed_s": time.time() - T0,
                 "n_models": {"reg_bases": 5, "reg_G": 1, "cls_bases": 5,
                              "cls_G": 1, "cluster_models": len(cluster_models),
                              "finetunes": len(patients)}}
    if save:
        results_df.to_csv(P3.OUT / "personalization_results.csv", index=False)
        long_df.to_csv(P3.OUT / "predictions_long.csv", index=False)
        pooled = {}
        for layer, sub in long_df.groupby("split_role"):
            entry = {}
            for ap in APPROACHES:
                col = {"A0_base": "pred_A0", "A1_finetune": "pred_A1",
                       "A2_cluster": "pred_A2", "A3_calibration": "pred_A3"}[ap]
                rep = {"overall": {"rmse": rmse(sub["y_true"], sub[col]),
                                   "mae": mae(sub["y_true"], sub[col]),
                                   "n": int(len(sub))}, "per_band": {}}
                for b in ("short", "standard", "long"):
                    m = sub["band"] == b
                    rep["per_band"][b] = {
                        "rmse": rmse(sub.loc[m, "y_true"], sub.loc[m, col]),
                        "n": int(m.sum())}
                entry[ap] = rep
            # pooled cls metrics
            yt = sub["y_cls"].values
            for tag, labcol in (("A0cls", "label_A0cls"), ("A3cls", "label_A3cls")):
                lab = sub[labcol].values
                tp = int(((yt == 1) & (lab == 1)).sum())
                fp = int(((yt == 0) & (lab == 1)).sum())
                fn = int(((yt == 1) & (lab == 0)).sum())
                tn = int(((yt == 0) & (lab == 0)).sum())
                try:
                    auc = float(roc_auc_score(yt, sub["score_cls"].values))
                except ValueError:
                    auc = float("nan")
                entry[f"cls_{tag}"] = {"auc": auc,
                                       "f1": float(2 * tp / max(2 * tp + fp + fn, 1)),
                                       "sensitivity": float(tp / max(tp + fn, 1)),
                                       "specificity": float(tn / max(tn + fp, 1)),
                                       "n_pos": int(tp + fn), "n": int(len(sub))}
            pooled[layer] = entry
        summary = {"meta": meta_info, "pooled": pooled,
                   "protocol": {"base": "fold-out (train_cv) / G (test)",
                                "seed": seed}}
        write_json(summary, P3.OUT / "personalization_summary.json")
    return results_df, long_df, meta_info


if __name__ == "__main__":
    print("PHASE 3 - STEP 3.2 (+3.5): PERSONALIZATION PIPELINE (seed=42 primary)")
    print("=" * 70)
    results_df, long_df, meta = run_pipeline(seed=P3.SEED, save=True)
    print("")
    print(f"primary run done in {meta['elapsed_s']:.0f}s")
    print(results_df.groupby(["split_role"])[
        ["rmse_A0_base", "rmse_A1_finetune", "rmse_A2_cluster", "rmse_A3_calibration"]
    ].mean().round(2).to_string())
