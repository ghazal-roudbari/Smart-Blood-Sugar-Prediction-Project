#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
phase5_04_transfer_eval.py — گام ۵.۴ (spec doc 12 §5, E1+E2+E3, D24/D25)

Zero-shot transfer of the FROZEN models (G = bPSO_PSO reg, Hyb_PSO_cls head)
to the external CGM datasets + training-free baselines:
  - persistence        : y_hat = g_now
  - linear_extrap      : y_hat = g_now + roc * H
  - patient_mean       : expanding mean of the patient's prior valid readings
Metrics: RMSE/MAE (overall + per patient), Clarke/Parkes/ISO/MARD (E2),
alarm at locked tau*=0.3981 (E3) + episode analysis (D19 definition).
Statistics: patient-level Wilcoxon (G vs persistence), Friedman (4 models),
McNemar (window level, Clarke A), bootstrap 95% CI (patient level).

NOTE on training: the two model fits here are the phase-2/3/4 parity
reproduction of the FROZEN configurations on train_cv (same seed/params) —
NOT a new optimization. No model is trained on external data (D25).

Outputs: results/phase5/transfer_*.csv|json + external_predictions.npz
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sps

sys.path.insert(0, str(Path(__file__).parent))
import phase4_common as P4  # noqa: E402  (frozen EG engine)
import phase5_common as P5  # noqa: E402

LOG = P5.run_log_path("phase5_04_transfer_eval.log")
open(LOG, "w").close()


def log(m):
    P5.log(m, LOG)


TAU_STAR = P5.TAU_STAR
H_MIN = {"h30": 30, "h60": 60}


def expanding_patient_mean(patients):
    """Exact expanding mean of prior valid readings per patient.

    Returns dict pid -> (ts_min array, exp_mean array) where exp_mean[i] =
    mean of readings strictly before index i (NaN for i<1).
    """
    out = {}
    for pid, p in patients.items():
        ts = np.asarray(pd.DatetimeIndex(p["glu_ts"]).view("int64") // 10**9 // 60,
                        dtype=float)
        v = np.asarray(p["glu_val"], float)
        csum = np.concatenate([[0.0], np.cumsum(v)])
        n = len(v)
        idx = np.arange(n)
        with np.errstate(invalid="ignore", divide="ignore"):
            em = np.where(idx >= 1, csum[idx] / np.maximum(idx, 1), np.nan)
        out[pid] = (ts, em)
    return out


def attach_patient_mean(w, exp_means):
    vals = np.full(len(w), np.nan)
    om = np.asarray(pd.DatetimeIndex(w["origin_ts"]).view("int64") // 10**9 // 60)
    pids = w["patient_id"].to_numpy()
    pos = {pid: i for i, pid in enumerate(w["patient_id"].unique())}
    # group rows by patient for searchsorted
    order = np.argsort(pids, kind="mergesort")
    pids_s, om_s, order_s = pids[order], om[order], order
    start = 0
    n = len(pids_s)
    while start < n:
        end = start
        while end < n and pids_s[end] == pids_s[start]:
            end += 1
        pid = pids_s[start]
        if pid in exp_means:
            ts, em = exp_means[pid]
            idx = np.searchsorted(ts, om_s[start:end], side="right") - 1
            idx = np.clip(idx, 0, len(ts) - 1)
            vals[order_s[start:end]] = em[idx]
        start = end
    return vals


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
    # ---------------- frozen models (parity reproduction) ----------------
    log("[مدل‌های منجمد] بازتولید parity فاز ۲/۳/۴ (آموزش روی train_cv با تنظیمات قفل)...")
    models = P5.train_frozen_models()
    cfg = P5.load_frozen_configs()
    reg_names, cls_names = cfg["reg"]["names"], cfg["cls"]["names"]
    P5.write_json({"reg": reg_names, "cls": cls_names,
                   "reg_params": cfg["reg"]["params"],
                   "cls_params": cfg["cls"]["params"],
                   "note": "frozen configs; training = parity reproduction only"},
                  P5.OUT5 / "frozen_feature_lists.json")
    log(f"[مدل‌های منجمد] G: {len(reg_names)} ویژگی | سر هیپو: {len(cls_names)} ویژگی")

    # ---------------- data ----------------
    w = {}
    for ds in ("hupa", "t1duom"):
        w[ds] = pd.read_csv(P5.OUT5 / f"external_windows_{ds}.csv.gz",
                            low_memory=False)
        w[ds]["origin_ts"] = pd.to_datetime(w[ds]["origin_ts"])
        log(f"[داده] {ds}: {len(w[ds])} پنجره")
    exp_means = {}
    exp_means["hupa"] = expanding_patient_mean(P5.ingest_hupa()[0])
    exp_means["t1duom"] = expanding_patient_mean(P5.ingest_t1duom()[0])

    pred_rows = []
    metric_rows = []
    patient_rows = []
    eg_rows = []
    alarm_rows = []
    episode_rows = []
    stats_rows = []
    npz_store = {}

    model_ids = ["G_frozen", "persistence", "linear_extrap", "patient_mean"]

    for ds in ("hupa", "t1duom"):
        wds = w[ds]
        for h in ("h30", "h60"):
            sub = wds[wds["horizon"] == h].reset_index(drop=True)
            y = sub["y"].to_numpy(float)
            H = H_MIN[h]
            # ---------------- predictions ----------------
            Xr = build_X(sub, reg_names)
            pred_G = models["reg"]["model"].predict(Xr).astype(float)
            pred_pers = sub["g_now"].to_numpy(float)
            pred_extrap = sub["g_now"].to_numpy(float) + \
                sub["roc_mgdl_min"].to_numpy(float) * H
            pred_pmean = attach_patient_mean(sub, exp_means[ds])
            preds = {"G_frozen": pred_G, "persistence": pred_pers,
                     "linear_extrap": pred_extrap, "patient_mean": pred_pmean}
            # hypo head scores
            Xc = build_X(sub, cls_names)
            scores = models["cls"]["model"].predict_proba(Xc)[:, 1]

            # ---------------- metrics + EG per model ----------------
            key = f"{ds}_{h}"
            npz_store[f"{key}_y"] = y
            npz_store[f"{key}_origin"] = sub["origin_ts"].astype("int64").to_numpy()
            npz_store[f"{key}_pid"] = sub["patient_id"].to_numpy().astype(str)
            for mid, p in preds.items():
                rmse = P5.rmse(y, p)
                mae_ = P5.mae(y, p)
                metric_rows.append({"dataset": ds, "horizon": h, "model": mid,
                                    "n": len(y), "rmse": rmse, "mae": mae_})
                npz_store[f"{key}_pred_{mid}"] = p.astype(np.float32)
                eg = P4.error_grid_report(y, p, label=f"{key}|{mid}")
                eg_rows.append({
                    "dataset": ds, "horizon": h, "model": mid, "n": eg["n"],
                    "clarke_A": eg["clarke"]["percents"]["A"],
                    "clarke_AB": eg["clarke"]["AB_pct"],
                    "clarke_DE": eg["clarke"]["DE_pct"],
                    "parkes_A": eg["parkes"]["percents"]["A"],
                    "parkes_AB": eg["parkes"]["AB_pct"],
                    "parkes_DE": eg["parkes"]["DE_pct"],
                    "iso_frac": eg["iso"]["fraction"], "mard": eg["mard"],
                })
                log(f"[{key}] {mid}: RMSE={rmse:.2f} MAE={mae_:.2f} "
                    f"ClarkeA+B={eg_rows[-1]['clarke_AB']:.1f} "
                    f"ParkesA+B={eg_rows[-1]['parkes_AB']:.1f} "
                    f"ParkesD+E={eg_rows[-1]['parkes_DE']:.1f} MARD={eg['mard']:.1f}")
            npz_store[f"{key}_score_cls"] = scores.astype(np.float32)

            # ---------------- per-patient table ----------------
            pid = sub["patient_id"].to_numpy()
            for mid, p in preds.items():
                dfp = pd.DataFrame({"pid": pid, "y": y, "p": p})
                g = dfp.groupby("pid").apply(
                    lambda d: pd.Series({
                        "rmse": P5.rmse(d["y"], d["p"]),
                        "mae": P5.mae(d["y"], d["p"]), "n": len(d)}),
                    include_groups=False).reset_index()
                for _, r in g.iterrows():
                    patient_rows.append({"dataset": ds, "horizon": h, "model": mid,
                                         "patient_id": r["pid"], "rmse": r["rmse"],
                                         "mae": r["mae"], "n": int(r["n"])})

            # ---------------- alarm (E3) ----------------
            yh = sub["y_hypo"].to_numpy(int)
            from sklearn.metrics import roc_auc_score
            auc = roc_auc_score(yh, scores) if yh.min() != yh.max() else float("nan")
            sens, spec = P5.sens_spec(yh, scores, TAU_STAR)
            n_alarm = int((scores >= TAU_STAR).sum())
            pdays = pd.Series(sub["origin_ts"]).groupby(pid).agg(["min", "max"])
            total_days = float(((pdays["max"] - pdays["min"]).dt.total_seconds() / 86400).sum())
            burden = n_alarm / (total_days / 7.0) if total_days > 0 else float("nan")
            alarm_rows.append({"dataset": ds, "horizon": h, "tau": TAU_STAR,
                               "auc": auc, "sensitivity": sens, "specificity": spec,
                               "n_windows": len(yh), "hypo_rate": float(yh.mean()),
                               "n_alarms": n_alarm,
                               "alarms_per_patient_week": burden})
            log(f"[{key}] آلارم τ*={TAU_STAR}: AUC={auc:.3f} Sens={sens:.3f} "
                f"Spec={spec:.3f} بار={burden:.1f}/بیمار-هفته")

            # ---------------- episodes (D19 definition) ----------------
            sub_sorted = sub.sort_values(["patient_id", "origin_ts"])
            ep_id = np.full(len(sub), -1, dtype=int)
            yy = sub_sorted["y_hypo"].to_numpy(int)
            oo = pd.DatetimeIndex(sub_sorted["origin_ts"]).view("int64") // 10**9 // 60
            pp = sub_sorted["patient_id"].to_numpy()
            sc_s = pd.Series(scores).to_numpy()[sub.index.get_indexer(sub_sorted.index)]
            cur = -1
            prev_t, prev_p = None, None
            ep_counter = 0
            ep_bounds = []
            for i in range(len(sub_sorted)):
                if pp[i] != prev_p or (prev_t is not None and oo[i] - prev_t > 48 * 60):
                    if cur >= 0:
                        ep_bounds.append((prev_p, ep_start, ep_end))
                    cur = -1
                if yy[i] == 1:
                    if cur < 0:
                        cur = ep_counter
                        ep_counter += 1
                        ep_start = oo[i]
                    ep_end = oo[i]
                prev_t, prev_p = oo[i], pp[i]
                if cur >= 0:
                    ep_id[sub.index.get_indexer(sub_sorted.index)[i]] = cur
            if cur >= 0:
                ep_bounds.append((prev_p, ep_start, ep_end))
            # detection: >=1 alarm inside episode range
            alarm_mask = sc_s >= TAU_STAR
            det = 0
            fp_alarm = int(alarm_mask.sum())
            for p_, s_, e_ in ep_bounds:
                m = (pp == p_) & (oo >= s_) & (oo <= e_) & alarm_mask
                if m.any():
                    det += 1
                    fp_alarm -= int(m.sum())
            n_ep = len(ep_bounds)
            episode_rows.append({
                "dataset": ds, "horizon": h, "n_episodes": n_ep,
                "ep_sensitivity": det / n_ep if n_ep else float("nan"),
                "n_detected": det, "fp_alarms_outside_episodes": fp_alarm,
                "fp_per_30days": fp_alarm / (total_days / 30.0) if total_days > 0 else float("nan"),
            })
            log(f"[{key}] اپیزودها={n_ep} تشخیص‌شده={det} "
                f"(Sens رویدادی={det/max(n_ep,1):.3f}) FP خارج اپیزود={fp_alarm}")

            # ---------------- statistics ----------------
            pr = pd.DataFrame(patient_rows)
            pr = pr[(pr["dataset"] == ds) & (pr["horizon"] == h)]
            piv = pr.pivot_table(index="patient_id", columns="model", values="rmse")
            piv = piv.dropna()
            # Wilcoxon G vs persistence (patient level, paired)
            try:
                w_stat = sps.wilcoxon(piv["G_frozen"], piv["persistence"])
                wil_p = float(w_stat.pvalue)
            except ValueError:
                wil_p = float("nan")
            better = int((piv["G_frozen"] < piv["persistence"]).sum())
            # Friedman 4 models
            try:
                fr = sps.friedmanchisquare(*[piv[m] for m in model_ids])
                fr_p, fr_chi = float(fr.pvalue), float(fr.statistic)
            except ValueError:
                fr_p, fr_chi = float("nan"), float("nan")
            # bootstrap CI for G (patient level)
            rng = np.random.default_rng(P5.SEED)
            gv = piv["G_frozen"].to_numpy()
            bs = [float(np.mean(rng.choice(gv, size=len(gv), replace=True)))
                  for _ in range(10000)]
            ci_lo, ci_hi = float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))
            # McNemar (window level, Clarke A membership) G vs persistence
            czG = P4.clarke_zone(y, pred_G) == "A"
            czP = P4.clarke_zone(y, pred_pers) == "A"
            n01 = int((czP & ~czG).sum())
            n10 = int((czG & ~czP).sum())
            if n01 + n10 > 0:
                mc = sps.binomtest(min(n01, n10), n01 + n10, 0.5).pvalue
            else:
                mc = float("nan")
            stats_rows.append({
                "dataset": ds, "horizon": h, "n_patients": len(piv),
                "wilcoxon_G_vs_persistence_p": wil_p,
                "G_better_patients": better, "n_patients_total": len(piv),
                "friedman_chi2": fr_chi, "friedman_p": fr_p,
                "bootstrap_ci95_lo": ci_lo, "bootstrap_ci95_hi": ci_hi,
                "mcnemar_p": float(mc), "mcnemar_n01_persA_GnotA": n01,
                "mcnemar_n10_GA_persnotA": n10,
            })
            log(f"[{key}] Wilcoxon سطح بیمار p={wil_p:.4g} "
                f"(G بهتر در {better}/{len(piv)}) | Friedman p={fr_p:.4g} | "
                f"95%CI G=[{ci_lo:.2f},{ci_hi:.2f}] | McNemar p={mc:.3g}")

    # ---------------- save ----------------
    pd.DataFrame(metric_rows).to_csv(P5.OUT5 / "transfer_metrics.csv", index=False)
    pd.DataFrame(patient_rows).to_csv(P5.OUT5 / "patient_rmse.csv", index=False)
    pd.DataFrame(eg_rows).to_csv(P5.OUT5 / "error_grid_external.csv", index=False)
    pd.DataFrame(alarm_rows).to_csv(P5.OUT5 / "alarm_external.csv", index=False)
    pd.DataFrame(episode_rows).to_csv(P5.OUT5 / "episodes_external.csv", index=False)
    pd.DataFrame(stats_rows).to_csv(P5.OUT5 / "transfer_stats.csv", index=False)
    np.savez_compressed(P5.OUT5 / "external_predictions.npz", **npz_store)
    log("[ذخیره] همه‌ی جدول‌های فاز ۵ + external_predictions.npz")
    return 0


if __name__ == "__main__":
    sys.exit(main())
