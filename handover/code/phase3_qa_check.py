#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
PHASE 3 - STEP 3.6: Independent QA (spec v1.1).

Checks:
  A. Leakage (fold-out): for EVERY patient, P_eval rows appear in NO training set
     (base / fine-tune / cluster model); P_cal ∩ P_eval = ∅; base never saw ANY row of p.
  B. Locked configs match Phase 2 + G reproduces test RMSE 65.64±0.5 (D12).
  C. Personal splits: floor rule, temporal order, no overlap, eligibility.
  D. Numbers: pooled RMSE recomputed from predictions_long.csv == summary json;
     per-patient RMSE spot-recomputed; Wilcoxon values reproduced.
  E. Clusters deterministic + profiles NaN-free.
  F. A3 / A3-cls guard flags consistent with recomputed conditions; A3-cls labels
     recomputed from (score, tau_p) match predictions_long.csv.
  G. Test-layer A0 == G predictions on the same P_eval rows (from npz).

Output: results/phase3/phase3_qa_report.txt (+ verdict line)
"""
import os
import sys
import json

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

import phase3_common as P3
from phase2_common import (load_windows, build_feature_matrix, rmse, mae,
                           get_train_test_split)

LINES = []
N_PASS = N_FAIL = 0


def check(name, ok, detail=""):
    global N_PASS, N_FAIL
    LINES.append(f"[{'OK' if ok else 'XX'}] {name} :: {detail}")
    if ok:
        N_PASS += 1
    else:
        N_FAIL += 1
    print(("  [OK] " if ok else "  [XX] ") + name + (" :: " + detail if detail else ""), flush=True)


print("PHASE 3 - STEP 3.6: INDEPENDENT QA")
print("=" * 70)

w = load_windows()
pid_arr = P3.patient_id_array(w)
origin_vals = w["origin_ts"].values
y_reg = w["y_next"].astype(float).values
y_cls = w["y_hypo_next"].astype(int).values
splits, table = P3.build_personal_splits(w)
res = pd.read_csv(P3.OUT / "personalization_results.csv")
lng = pd.read_csv(P3.OUT / "predictions_long.csv")
summ = json.loads((P3.OUT / "personalization_summary.json").read_text())
ana = json.loads((P3.OUT / "analysis_summary.json").read_text())

cl_df = pd.read_csv(P3.OUT / "patient_clusters.csv")
cluster_labels = {int(r.patient_id): int(r.cluster) for r in cl_df.itertuples()}
cluster_rows = P3.cluster_rowsets(w, cluster_labels, splits)
foldsets = P3.foldout_rowsets(w, splits)

# ---------------------------------------------------------------- A. leakage
print("A. fold-out leakage checks (independent re-derivation)")
fail_A = 0
for p in sorted(splits.keys(), key=lambda x: int(x)):
    info = splits[p]
    rows_p = np.where(pid_arr == int(p))[0]
    order = np.argsort(origin_vals[rows_p], kind="mergesort")
    rows_p = rows_p[order]
    cal_rows = rows_p[info["cal_pos"]]
    ev_rows = rows_p[info["ev_pos"]]
    ev_set, p_set = set(ev_rows.tolist()), set(rows_p.tolist())
    # base rows
    if info["fold"] > 0:
        base_rows = set(foldsets["bases"][info["fold"]].tolist())
    else:
        base_rows = set(foldsets["G_full"].tolist())
    if ev_set & base_rows or p_set & base_rows:
        fail_A += 1
    # fine-tune rows (must be exactly P_cal; P_eval never)
    ft_rows = set(cal_rows.tolist())
    if ev_set & ft_rows:
        fail_A += 1
    # cluster model rows
    key = (cluster_labels[int(p)], info["fold"])
    cl_rows = set(cluster_rows[key].tolist())
    if ev_set & cl_rows or p_set & cl_rows:
        fail_A += 1
check("A1: P_eval & all patient rows absent from base/fine-tune/cluster train sets",
      fail_A == 0, f"(violations={fail_A} over 66 patients x 3 model types)")

ov = [p for p in splits if set(splits[p]["cal_pos"].tolist()) & set(splits[p]["ev_pos"].tolist())]
check("A2: P_cal ∩ P_eval = ∅ for all patients", len(ov) == 0, f"(overlaps={len(ov)})")

# ---------------------------------------------------------------- B. configs
print("B. locked configs + G reproduction")
lock = P3.load_locked_chromosomes()
meta = json.loads((P3.BASE / "results" / "phase2" / "meta_optimization_summary.json").read_text())
res_by_algo = {r["algo"]: r for r in meta["results"]}
X, feature_names, *_ = build_feature_matrix(w)
for task, algo in (("reg", "bPSO_PSO"), ("cls", "Hyb_PSO_cls")):
    cfg = lock[task]
    ref = res_by_algo[algo]
    names = [feature_names[c] for c in cfg["cols"] if isinstance(c, int)]
    if "long_gap_flag" in cfg["cols"]:
        names.append("long_gap_flag")
    check(f"B1: {algo} features==json", set(names) == set(ref["selected_features"].split(",")),
          f"({len(names)} vs {ref['n_features']})")
    check(f"B2: {algo} gap==json", f"G{cfg['gap_strategy']}" == ref["gap_strategy"])
    okp = all(abs(float(cfg["params"][k]) - float(ref[k])) < 0.02 for k in
              ("n_estimators", "max_depth", "learning_rate", "subsample",
               "colsample_bytree", "min_child_weight", "reg_lambda"))
    check(f"B3: {algo} hyperparams==json", okp)

gz = np.load(P3.OUT / "g_test_predictions.npz")
rmse_g = float(rmse(gz["y_true"], gz["pred"]))
check("B4: G reproduces Phase-2 test RMSE 65.64±0.5 (D12)",
      abs(rmse_g - 65.63647068733891) <= 0.5, f"(reproduced={rmse_g:.4f})")

# ---------------------------------------------------------------- C. splits
print("C. personal splits")
bad_floor = [p for p in splits
             if splits[p]["n_cal"] != int(np.floor(min(P3.P_CAL_MAX, P3.P_CAL_FRAC * (splits[p]["n_cal"] + splits[p]["n_eval"]))))]
check("C1: floor rule n_cal == floor(min(50, 0.30n))", len(bad_floor) == 0,
      f"(violations={len(bad_floor)})")
bad_order = []
for p, g in w.groupby("patient_id", sort=True):
    p = str(int(p))
    g = g.sort_values("origin_ts", kind="mergesort").reset_index(drop=True)
    if g["origin_ts"].iloc[splits[p]["cal_pos"]].max() >= g["origin_ts"].iloc[splits[p]["ev_pos"]].min():
        bad_order.append(p)
check("C2: temporal order (max P_cal origin < min P_eval origin)", len(bad_order) == 0)
check("C3: all patients eligible (P_eval>=10)", bool(table["eligible"].all()),
      f"(min n_eval={table.n_eval.min()})")
check("C4: results CSV has 66 patient rows", len(res) == 66, f"(got {len(res)})")
check("C5: long CSV rows == sum(n_eval)",
      len(lng) == int(table["n_eval"].sum()),
      f"({len(lng)} vs {int(table['n_eval'].sum())})")

# ---------------------------------------------------------------- D. numbers
print("D. numbers vs files")
PRED_COL = {"A0_base": "pred_A0", "A1_finetune": "pred_A1",
            "A2_cluster": "pred_A2", "A3_calibration": "pred_A3"}
maxdiff = 0.0
for layer in ("train_cv", "test"):
    sub = lng[lng.split_role == layer]
    for ap in P3.APPROACHES:
        rec = summ["pooled"][layer][ap]["overall"]["rmse"]
        recalc = float(rmse(sub["y_true"], sub[PRED_COL[ap]]))
        maxdiff = max(maxdiff, abs(rec - recalc))
check("D1: pooled RMSE recomputed from long == summary json (all 8 cells)",
      maxdiff < 1e-9, f"(max abs diff={maxdiff:.2e})")

spot_bad = 0
for p in res["patient_id"].sample(5, random_state=7):
    sub = lng[lng.patient_id == p]
    r = res[res.patient_id == p].iloc[0]
    for ap in P3.APPROACHES:
        if abs(float(rmse(sub["y_true"], sub[PRED_COL[ap]])) - float(r[f"rmse_{ap}"])) > 1e-9:
            spot_bad += 1
check("D2: per-patient RMSE spot-recompute (5 patients x 4 approaches)", spot_bad == 0)

wil_bad = 0
for layer in ("train_cv", "test"):
    sub = res[res.split_role == layer]
    for row in ana["wilcoxon"][layer]:
        d = (sub["rmse_A0_base"] - sub[f"rmse_{row['approach']}"]).values
        stat, p = stats.wilcoxon(d)
        if abs(p - row["p_value"]) > 1e-12 or abs(stat - row["wilcoxon_stat"]) > 1e-6:
            wil_bad += 1
check("D3: Wilcoxon values reproduced from results CSV", wil_bad == 0)

# ---------------------------------------------------------------- E. clusters
print("E. clustering determinism")
glu = P3.glucose_events()
profiles = P3.patient_profiles(w, splits, glu=glu)
FEATS = ["hypo_rate", "g_mean", "g_std", "read_freq", "insulin_tot", "paper_rate"]
check("E1: cluster profiles NaN-free (D15)", int(profiles[FEATS].isna().sum().sum()) == 0)
Xs = StandardScaler().fit_transform(profiles[FEATS].values)
role = profiles["patient_id"].map(lambda p: splits[str(int(p))]["split_role"]).values
km = KMeans(n_clusters=3, random_state=P3.SEED, n_init=10).fit(Xs[role == "train_cv"])
same = int((km.predict(Xs) == cl_df.sort_values("patient_id")["cluster"].values).sum())
check("E2: KMeans k=3 reproducible (same labels on re-run)", same == len(profiles),
      f"({same}/{len(profiles)})")

# ---------------------------------------------------------------- F. guards + labels
print("F. A3 / A3-cls guards and labels")
bad_a3 = 0
for r in res.itertuples():
    expect = (r.n_cal < P3.A3_MIN_CAL) or (r.pred_cal_std < 1e-9)
    if bool(r.a3_guarded) != bool(expect):
        bad_a3 += 1
check("F1: A3 guard flag == (n_cal<5 or pred_cal_std==0)", bad_a3 == 0)

bad_tau = 0
for r in res.itertuples():
    expect = (r.n_pos_cal < P3.A3CLS_MIN_POS) or (r.n_cal < P3.A3CLS_MIN_CAL) or (r.j_best <= 0.0)
    if bool(r.tau_guarded) != bool(expect):
        bad_tau += 1
check("F2: A3-cls guard flag == (n_pos_cal<2 or n_cal<10 or J<=0)", bad_tau == 0)

merged = lng.merge(res[["patient_id", "tau_p"]], on="patient_id", how="left")
mism = int((merged["label_A3cls"] != (merged["score_cls"] >= merged["tau_p"]).astype(int)).sum())
check("F3: label_A3cls == (score >= tau_p) for all windows", mism == 0, f"(mismatches={mism})")
mism0 = int((merged["label_A0cls"] != (merged["score_cls"] >= 0.5).astype(int)).sum())
check("F4: label_A0cls == (score >= 0.5)", mism0 == 0, f"(mismatches={mism0})")

# ---------------------------------------------------------------- G. test A0 == G npz
print("G. test layer base == G (locked global model)")
gz_rows = set(gz["row_idx"].tolist())
test_rows = lng[lng.split_role == "test"]["row_idx"].values
inside = int(np.isin(test_rows, list(gz_rows)).sum())
check("G1: all test P_eval rows are covered by g_test_predictions.npz",
      inside == len(test_rows), f"({inside}/{len(test_rows)})")
gz_map = {int(r): float(v) for r, v in zip(gz["row_idx"], gz["pred"])}
sub = lng[lng.split_role == "test"]
g_pred = np.array([gz_map[int(r)] for r in sub["row_idx"]])
diff = float(np.max(np.abs(g_pred - sub["pred_A0"].values)))
check("G2: test A0 predictions == G npz predictions (identical model)",
      diff < 1e-6, f"(max abs diff={diff:.2e})")

# ---------------------------------------------------------------- verdict
rep = "\n".join(LINES)
verdict = f"TOTAL: {N_PASS} passed, {N_FAIL} failed"
rep += "\n\n" + "-" * 60 + "\n" + verdict + "\n"
rep += "VERDICT: " + ("Phase 3 QA passed -> ready for final check & report"
                     if N_FAIL == 0 else "PHASE 3 QA FAILED -> DO NOT PROCEED")
(P3.OUT / "phase3_qa_report.txt").write_text(rep)
print("")
print(verdict)
sys.exit(0 if N_FAIL == 0 else 2)
