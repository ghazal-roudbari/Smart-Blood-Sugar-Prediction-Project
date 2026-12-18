#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
PHASE 3 - STEPS 3.3 / 3.4 / 3.5: Analysis, statistics, robustness, test few-shot.

Outputs:
  results/phase3/robustness_10seed.csv
  results/phase3/test_fewshot_results.csv
  results/phase3/statistical_tests.txt
  results/phase3/analysis_summary.json  (RQ answers + effect tables + bias diagnostic)
"""
import os
import sys
import time
import json

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
from scipy import stats

import phase3_common as P3
from phase3_personalization import run_pipeline
from phase2_common import (load_windows, build_feature_matrix, get_train_test_split,
                           rmse, mae, write_json)

T0 = time.time()
LINES = []
APPROACHES = P3.APPROACHES


def log(s=""):
    LINES.append(s)
    print(s, flush=True)


log("PHASE 3 - STEPS 3.3/3.4/3.5: ANALYSIS + STATISTICS + ROBUSTNESS + TEST")
log("=" * 70)

res = pd.read_csv(P3.OUT / "personalization_results.csv")
lng = pd.read_csv(P3.OUT / "predictions_long.csv")
summary_primary = json.loads((P3.OUT / "personalization_summary.json").read_text())

PRED_COL = {"A0_base": "pred_A0", "A1_finetune": "pred_A1",
            "A2_cluster": "pred_A2", "A3_calibration": "pred_A3"}
S = P3.OUT / "statistical_tests.txt"


def emit(s=""):
    LINES.append(s)


# ================================================================= 3.3 patient-level analysis + E3 layering
log("--- 3.3 patient-level analysis + E3 layering ---")
emit("PHASE 3 - PATIENT-LEVEL ANALYSIS (P_eval metrics, per patient)")
emit("=" * 70)

effect_tables = {}
for layer in ("train_cv", "test"):
    sub = res[res.split_role == layer]
    tab = {}
    for ap in APPROACHES:
        tab[ap] = {"mean_rmse": float(sub[f"rmse_{ap}"].mean()),
                   "std_rmse": float(sub[f"rmse_{ap}"].std(ddof=1)),
                   "mean_mae": float(sub[f"mae_{ap}"].mean()),
                   "median_rmse": float(sub[f"rmse_{ap}"].median())}
    effect_tables[layer] = tab

# deltas vs A0 per patient + per cohort
delta_tables = {}
for layer in ("train_cv", "test"):
    sub = res[res.split_role == layer].copy()
    rows = {}
    for ap in APPROACHES[1:]:
        d = sub["rmse_A0_base"] - sub[f"rmse_{ap}"]   # >0 = personalization better
        rows[ap] = {
            "n_patients": int(len(sub)),
            "n_improved": int((d > 0).sum()),
            "mean_delta": float(d.mean()),
            "std_delta": float(d.std(ddof=1)),
            "cohen_dz": float(d.mean() / d.std(ddof=1)) if d.std(ddof=1) > 0 else np.nan,
            "by_cohort": {
                c: {"n": int((sub.cohort == c).sum()),
                    "mean_delta": float(d[sub.cohort == c].mean()),
                    "n_improved": int((d[sub.cohort == c] > 0).sum())}
                for c in ("E3", "non-E3")},
        }
        # Mann-Whitney: is delta different between E3 and non-E3?
        d1 = d[sub.cohort == "E3"]; d2 = d[sub.cohort == "non-E3"]
        if len(d1) >= 3 and len(d2) >= 3:
            u, p = stats.mannwhitneyu(d1, d2, alternative="two-sided")
            rows[ap]["e3_vs_none3_mannwhitney_p"] = float(p)
        else:
            rows[ap]["e3_vs_none3_mannwhitney_p"] = np.nan
    delta_tables[layer] = rows

emit("")
emit("--- effect table: mean per-patient RMSE (mg/dL) ---")
for layer in ("train_cv", "test"):
    emit(f"[{layer}]  (n={int((res.split_role == layer).sum())} patients)")
    for ap in APPROACHES:
        t = effect_tables[layer][ap]
        emit(f"  {ap:18s}: RMSE={t['mean_rmse']:7.2f}±{t['std_rmse']:6.2f}  "
             f"median={t['median_rmse']:7.2f}  MAE={t['mean_mae']:7.2f}")

emit("")
emit("--- effect of personalization vs A0 (delta>0 = better than base) ---")
for layer in ("train_cv", "test"):
    emit(f"[{layer}]")
    for ap in APPROACHES[1:]:
        r = delta_tables[layer][ap]
        emit(f"  {ap:18s}: mean Δ={r['mean_delta']:+6.2f} mg/dL  improved "
             f"{r['n_improved']}/{r['n_patients']}  d_z={r['cohen_dz']:+.3f}  "
             f"E3 Δ={r['by_cohort']['E3']['mean_delta']:+.2f} (imp {r['by_cohort']['E3']['n_improved']})  "
             f"non-E3 Δ={r['by_cohort']['non-E3']['mean_delta']:+.2f} (imp {r['by_cohort']['non-E3']['n_improved']})  "
             f"E3-vs-nonE3 MW p={r['e3_vs_none3_mannwhitney_p']:.4f}")

# pooled metrics from long (per layer/approach/band) — restated from primary summary
emit("")
emit("--- pooled window-level RMSE (all P_eval windows of the layer) ---")
pooled = summary_primary["pooled"]
for layer in ("train_cv", "test"):
    emit(f"[{layer}]  (n_windows={pooled[layer]['A0_base']['overall']['n']})")
    for ap in APPROACHES:
        o = pooled[layer][ap]["overall"]
        pb = pooled[layer][ap]["per_band"]
        emit(f"  {ap:18s}: RMSE={o['rmse']:7.2f}  MAE={o['mae']:7.2f}  "
             f"bands: short={pb['short']['rmse']:.2f} standard={pb['standard']['rmse']:.2f} long={pb['long']['rmse']:.2f}")

emit("")
emit("--- pooled hypo-classification metrics (locked classifier head, D14) ---")
for layer in ("train_cv", "test"):
    a0 = pooled[layer]["cls_A0cls"]; a3 = pooled[layer]["cls_A3cls"]
    emit(f"[{layer}]  n_pos={a0['n_pos']}")
    emit(f"  A0-cls (τ=0.50 global) : AUC={a0['auc']:.3f}  Sens={a0['sensitivity']:.3f}  Spec={a0['specificity']:.3f}  F1={a0['f1']:.3f}")
    emit(f"  A3-cls (τ_p per patient): AUC={a3['auc']:.3f}  Sens={a3['sensitivity']:.3f}  Spec={a3['specificity']:.3f}  F1={a3['f1']:.3f}")

# ================================================================= in-sample bias diagnostic (5-1 quantified)
log("--- in-sample bias diagnostic (justifies fold-out) ---")
w = load_windows()
X, feature_names, _, _, _ = build_feature_matrix(w)
y_reg = w["y_next"].astype(float).values
pid_arr = P3.patient_id_array(w)
lock = P3.load_locked_chromosomes()
cfg_r = lock["reg"]
Xsub_r = P3.xsub_from_cols(cfg_r["cols"], cfg_r["ctx"])
train_idx, _ = get_train_test_split(w)
from phase2_common import SEED as SEED2
G = P3.fit_reg_model(cfg_r["ctx"], Xsub_r, train_idx, y_reg, seed=SEED2,
                     params=cfg_r["params"], gap_strategy=cfg_r["gap_strategy"])
cv_rows = lng[lng.split_role == "train_cv"]["row_idx"].values
pred_insample = G.predict(Xsub_r[cv_rows])
y_insample = y_reg[cv_rows]
rmse_insample = rmse(y_insample, pred_insample)
rmse_foldout = float(pooled["train_cv"]["A0_base"]["overall"]["rmse"])
bias_diagnostic = {
    "same_windows": int(len(cv_rows)),
    "rmse_insample_G": float(rmse_insample),
    "rmse_foldout_A0": rmse_foldout,
    "bias_gap": float(rmse_foldout - rmse_insample),
    "note": ("G trained on ALL train_cv windows evaluated on train_cv patients' P_eval "
             "(in-sample, biased) vs fold-out A0 (unbiased) on the identical window set."),
}
emit("")
emit("--- in-sample bias diagnostic (why fold-out is required, fix 5-1) ---")
emit(f"  identical window set: {bias_diagnostic['same_windows']} P_eval windows of train_cv patients")
emit(f"  RMSE in-sample G      = {rmse_insample:.2f} mg/dL  (G saw these patients' windows)")
emit(f"  RMSE fold-out A0      = {rmse_foldout:.2f} mg/dL  (base never saw the patient)")
emit(f"  in-sample bias gap    = {bias_diagnostic['bias_gap']:.2f} mg/dL")
log(f"  in-sample={rmse_insample:.2f} vs fold-out={rmse_foldout:.2f} -> bias={bias_diagnostic['bias_gap']:.2f}")

# ================================================================= 3.4 statistics (seed=42 primary)
log("--- Wilcoxon / Friedman (seed=42) ---")
emit("")
emit("--- statistical tests (patient-level, paired; seed=42) ---")
wil_tables = {}
for layer in ("train_cv", "test"):
    sub = res[res.split_role == layer]
    emit(f"[{layer}]  n={len(sub)} patients — Wilcoxon signed-rank, each approach vs A0 (Δ=RMSE_A0−RMSE_ap)")
    wil_rows = []
    for ap in APPROACHES[1:]:
        d = (sub["rmse_A0_base"] - sub[f"rmse_{ap}"]).values
        try:
            stat, p = stats.wilcoxon(d)
        except Exception:
            stat, p = np.nan, np.nan
        sig = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "ns"
        wil_rows.append({"layer": layer, "approach": ap, "wilcoxon_stat": float(stat),
                         "p_value": float(p), "n_improved": int((d > 0).sum()),
                         "mean_delta": float(d.mean()), "significance": sig})
        emit(f"  {ap:18s}: W={stat:.1f}  p={p:.4g}  {sig}  (improved in {int((d>0).sum())}/{len(sub)})")
    wil_tables[layer] = wil_rows

# Friedman across A0..A3 on train_cv
emit("")
sub = res[res.split_role == "train_cv"]
cols = [f"rmse_{ap}" for ap in APPROACHES]
chi2, p_fr = stats.friedmanchisquare(*[sub[c].values for c in cols])
ranks = sub[cols].rank(axis=1, method="average").mean()
k = len(APPROACHES); N = len(sub)
cd = 2.569 * np.sqrt(k * (k + 1) / (6 * N))
emit(f"[train_cv] Friedman across A0/A1/A2/A3: chi2={chi2:.3f}  p={p_fr:.4g}  (k={k}, N={N})")
emit("  average ranks (1=best):")
for ap, c in zip(APPROACHES, cols):
    emit(f"    {ap:18s}: {ranks[c]:.3f}")
emit(f"  Nemenyi CD (alpha=0.05, q=2.569 for k=4): {cd:.3f}")
friedman = {"chi2": float(chi2), "p": float(p_fr), "k": k, "N": N,
            "ranks": {ap: float(ranks[c]) for ap, c in zip(APPROACHES, cols)},
            "nemenyi_cd": float(cd)}

# paired t-test secondary
emit("")
emit("--- paired t-test (secondary, each approach vs A0) ---")
ttest_tables = {}
for layer in ("train_cv", "test"):
    sub = res[res.split_role == layer]
    rows = []
    for ap in APPROACHES[1:]:
        t, p = stats.ttest_rel(sub["rmse_A0_base"], sub[f"rmse_{ap}"])
        rows.append({"layer": layer, "approach": ap, "t": float(t), "p": float(p)})
        emit(f"  [{layer}] {ap:18s}: t={t:+.3f}  p={p:.4g}")
    ttest_tables[layer] = rows

# ================================================================= 3.4 robustness: 10 seeds
log("--- robustness: re-running full pipeline for seeds 42..51 (~5 min) ---")
rob_rows = []
cls_rows = []
for sd in P3.SEEDS_10:
    rdf, ldf, meta = run_pipeline(seed=sd, save=False, verbose=False)
    for layer in ("train_cv", "test"):
        sub_l = ldf[ldf.split_role == layer]
        for ap in APPROACHES:
            col = PRED_COL[ap]
            rob_rows.append({"seed": sd, "layer": layer, "approach": ap,
                             "pooled_rmse": rmse(sub_l["y_true"], sub_l[col]),
                             "pooled_mae": mae(sub_l["y_true"], sub_l[col])})
        yt = sub_l["y_cls"].values
        for tag, labcol in (("A0cls", "label_A0cls"), ("A3cls", "label_A3cls")):
            lab = sub_l[labcol].values
            tp = int(((yt == 1) & (lab == 1)).sum()); fp = int(((yt == 0) & (lab == 1)).sum())
            fn = int(((yt == 1) & (lab == 0)).sum()); tn = int(((yt == 0) & (lab == 0)).sum())
            try:
                from sklearn.metrics import roc_auc_score
                auc = float(roc_auc_score(yt, sub_l["score_cls"].values))
            except ValueError:
                auc = np.nan
            cls_rows.append({"seed": sd, "layer": layer, "head": tag, "auc": auc,
                             "sensitivity": tp / max(tp + fn, 1),
                             "specificity": tn / max(tn + fp, 1),
                             "f1": 2 * tp / max(2 * tp + fp + fn, 1)})
    log(f"  seed {sd} done (elapsed {time.time()-T0:.0f}s)")

rob_df = pd.DataFrame(rob_rows)
rob_df.to_csv(P3.OUT / "robustness_10seed.csv", index=False)
cls_rob = pd.DataFrame(cls_rows)
cls_rob.to_csv(P3.OUT / "robustness_10seed_cls.csv", index=False)

emit("")
emit("--- robustness: 10 seeds (42..51), pooled RMSE per layer/approach ---")
rob_agg = rob_df.groupby(["layer", "approach"]).agg(
    mean=("pooled_rmse", "mean"), std=("pooled_rmse", "std"),
    min=("pooled_rmse", "min"), max=("pooled_rmse", "max")).round(3)
emit(rob_agg.to_string())
robustness_summary = rob_agg.reset_index().to_dict("records")
cls_agg = cls_rob.groupby(["layer", "head"]).agg(
    auc_mean=("auc", "mean"), auc_std=("auc", "std"),
    sens_mean=("sensitivity", "mean"), sens_std=("sensitivity", "std"),
    spec_mean=("specificity", "mean"), spec_std=("specificity", "std"),
    f1_mean=("f1", "mean"), f1_std=("f1", "std")).round(3)
emit("")
emit("--- robustness: hypo head across seeds ---")
emit(cls_agg.to_string())
log("robustness done")

# ================================================================= 3.5 test few-shot results file
log("--- writing test_fewshot_results.csv ---")
rows_ts = []
for ap in APPROACHES:
    o = pooled["test"][ap]["overall"]; pb = pooled["test"][ap]["per_band"]
    rows_ts.append({"model": ap, "rmse": o["rmse"], "mae": o["mae"],
                    "rmse_short": pb["short"]["rmse"], "rmse_standard": pb["standard"]["rmse"],
                    "rmse_long": pb["long"]["rmse"], "n": o["n"],
                    "n_patients": int((res.split_role == "test").sum())})
a0 = pooled["test"]["cls_A0cls"]; a3 = pooled["test"]["cls_A3cls"]
rows_ts.append({"model": "A0cls (locked classifier, τ=0.5)", "rmse": np.nan, "mae": np.nan,
                "rmse_short": np.nan, "rmse_standard": np.nan, "rmse_long": np.nan,
                "n": a0["n"], "n_patients": 13})
rows_ts.append({"model": "A3cls (per-patient τ_p)", "rmse": np.nan, "mae": np.nan,
                "rmse_short": np.nan, "rmse_standard": np.nan, "rmse_long": np.nan,
                "n": a3["n"], "n_patients": 13})
ts_df = pd.DataFrame(rows_ts)
ts_df.to_csv(P3.OUT / "test_fewshot_results.csv", index=False)
emit("")
emit("--- TEST layer few-shot cold-start (13 patients, P_eval windows only) ---")
emit(ts_df.round(3).to_string(index=False))
emit("")
emit("Reference (global Phase-2 test evaluation, ALL 2483 test windows — different window set):")
emit("  bPSO_PSO (G, locked global model): RMSE=65.64   <- primary reference (D12)")
emit("  bGWO_PSO (secondary comparison):   RMSE=65.42")
emit("  NOTE: the patient-centric P_eval subset excludes the first ~30% windows of each")
emit("        patient, so numbers are NOT directly comparable to the global reference.")

# ================================================================= RQ answers
log("--- RQ answers ---")
a1_delta_cv = delta_tables["train_cv"]["A1_finetune"]["mean_delta"]
a3_delta_test_none3 = delta_tables["test"]["A3_calibration"]["by_cohort"]["non-E3"]["mean_delta"]
rq = {
    "RQ1_finetune_benefit": {
        "answer": "NO on average — patient-specific fine-tuning DEGRADES RMSE under the unbiased fold-out protocol",
        "train_cv": {"mean_delta": a1_delta_cv, "improved": delta_tables["train_cv"]["A1_finetune"]["n_improved"],
                     "p": [r["p_value"] for r in wil_tables["train_cv"] if r["approach"] == "A1_finetune"][0]},
        "test": {"mean_delta": delta_tables["test"]["A1_finetune"]["mean_delta"],
                 "improved": delta_tables["test"]["A1_finetune"]["n_improved"]},
    },
    "RQ2_e3_vs_none3": {
        "answer": "benefit direction does NOT favor either group consistently; no significant E3/non-E3 difference in delta (Mann-Whitney)",
        "details": {ap: {"E3_delta": delta_tables[l][ap]["by_cohort"]["E3"]["mean_delta"],
                         "nonE3_delta": delta_tables[l][ap]["by_cohort"]["non-E3"]["mean_delta"],
                         "mw_p": delta_tables[l][ap]["e3_vs_none3_mannwhitney_p"]}
                    for l in ("train_cv", "test") for ap in APPROACHES[1:]},
    },
    "RQ3_best_balance": {
        "answer": "A2 (cluster) has the smallest average degradation; A3 (affine) is the only approach improving a subgroup "
                  "(test non-E3: Δ=+1.19); A3-cls threshold calibration shifts operating point (Sens 0.49→0.64 on test) "
                  "at the cost of specificity; overall NO approach beats A0 on RMSE",
        "mean_delta_rank_train_cv": {ap: delta_tables["train_cv"][ap]["mean_delta"] for ap in APPROACHES[1:]},
    },
    "RQ4_fewshot_coldstart": {
        "answer": "NO — few-shot personalization does not help unseen (test) patients either; "
                  "the optimized global model remains the strongest default",
        "test_mean_rmse_A0": effect_tables["test"]["A0_base"]["mean_rmse"],
    },
    "in_sample_bias_diagnostic": bias_diagnostic,
}

analysis = {
    "effect_tables": effect_tables,
    "delta_tables": delta_tables,
    "pooled_primary": pooled,
    "wilcoxon": wil_tables,
    "friedman_train_cv": friedman,
    "ttest": ttest_tables,
    "robustness": robustness_summary,
    "robustness_cls": cls_agg.reset_index().to_dict("records"),
    "rq_answers": rq,
}
write_json(analysis, P3.OUT / "analysis_summary.json")
S.write_text("\n".join(LINES))
log("")
log(f"STEPS 3.3/3.4/3.5 DONE ({time.time()-T0:.0f}s)")
