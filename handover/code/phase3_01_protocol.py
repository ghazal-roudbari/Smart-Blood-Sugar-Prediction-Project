#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
PHASE 3 - STEP 3.1: Patient-centric protocol definition & validation (spec v1.1).

- Builds the temporal P_cal / P_eval split for all 66 patients (D16 floor).
- Validates: temporal order, no overlap, eligibility (P_eval>=10),
  E3/non-E3 size distribution.
- KMeans clustering (k=3, seed=42) on P_cal-only profiles (D13) + k-ablation (D16).

Outputs:
  results/phase3/personal_splits.csv
  results/phase3/personal_split_summary.json
  results/phase3/patient_clusters.csv
  results/phase3/cluster_profiles.csv
  results/phase3/cluster_ablation_k.csv
"""
import os
import sys
import time
import json

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score

import phase3_common as P3
from phase2_common import load_windows, write_json

T0 = time.time()
LINES = []


def log(s=""):
    LINES.append(s)
    print(s, flush=True)


log("PHASE 3 - STEP 3.1: PATIENT-CENTRIC PROTOCOL (spec v1.1)")
log("=" * 70)

w = load_windows()
splits, table = P3.build_personal_splits(w)

# ------------------------------------------------- validation
log("--- split validation ---")
assert len(table) == 66, "expected 66 patients"
bad_overlap, bad_order = [], []
for p, g in w.groupby("patient_id", sort=True):
    p = str(int(p))
    g = g.sort_values("origin_ts", kind="mergesort").reset_index(drop=True)
    cal_pos, ev_pos = splits[p]["cal_pos"], splits[p]["ev_pos"]
    if set(cal_pos) & set(ev_pos):
        bad_overlap.append(p)
    if g["origin_ts"].iloc[cal_pos].max() >= g["origin_ts"].iloc[ev_pos].min():
        bad_order.append(p)
assert not bad_overlap, f"overlap in {bad_overlap}"
assert not bad_order, f"order broken in {bad_order}"
log(f"  no overlap / temporal order OK for all 66 patients")

n_elig = int(table["eligible"].sum())
log(f"  eligible patients (P_eval>=10): {n_elig}/66")
inelig = table[~table["eligible"]]["patient_id"].tolist()
log(f"  ineligible: {inelig if inelig else 'none'}")
assert n_elig == 66, "spec expected all 66 eligible (smallest P_eval=19)"

# ------------------------------------------------- summary
layer = (table.groupby(["cohort", "split_role"])
              .agg(n_patients=("patient_id", "count"),
                   n_cal_mean=("n_cal", "mean"), n_cal_std=("n_cal", "std"),
                   n_eval_mean=("n_eval", "mean"), n_eval_std=("n_eval", "std"),
                   n_eval_min=("n_eval", "min"), n_eval_max=("n_eval", "max"))
              .round(2).to_dict("index"))
layer = {f"{k[0]}|{k[1]}": v for k, v in layer.items()}  # json keys must be str
summary = {
    "protocol": {"P_cal_max": P3.P_CAL_MAX, "P_cal_frac": P3.P_CAL_FRAC,
                 "rounding": "floor", "P_eval_min": P3.P_EVAL_MIN},
    "n_patients": 66, "n_eligible": n_elig, "ineligible": inelig,
    "cohort_layer_table": layer,
    "e3_patients": sorted(table[table.cohort == "E3"]["patient_id"].tolist()),
    "e3_count_by_layer": {"train_cv": int(((table.cohort == "E3") & (table.split_role == "train_cv")).sum()),
                          "test": int(((table.cohort == "E3") & (table.split_role == "test")).sum())},
    "temporal_check": "all 66 patients: max(cal origin) < min(eval origin), no overlap",
}
write_json(summary, P3.OUT / "personal_split_summary.json")
table.to_csv(P3.OUT / "personal_splits.csv", index=False)
log("")
log(table.groupby(["cohort", "split_role"]).size().to_string())
log("  layer stats: " + json.dumps(layer, ensure_ascii=False))

# ------------------------------------------------- clustering (D13)
log("")
log("--- KMeans clustering on P_cal-only profiles (k=3, seed=42) ---")
glu = P3.glucose_events()
profiles = P3.patient_profiles(w, splits, glu=glu)
FEATS = ["hypo_rate", "g_mean", "g_std", "read_freq", "insulin_tot", "paper_rate"]
assert profiles[FEATS].isna().sum().sum() == 0, "D15: profile features must be NaN-free"
log(f"  profiles: {profiles.shape}, NaN-free: True")

Xprof = profiles[FEATS].values
scaler = StandardScaler().fit(Xprof)
Xs = scaler.transform(Xprof)
role = profiles["patient_id"].map(lambda p: splits[str(int(p))]["split_role"]).values

km = KMeans(n_clusters=3, random_state=P3.SEED, n_init=10).fit(Xs[role == "train_cv"])
labels = km.predict(Xs)
profiles["cluster"] = labels
profiles["split_role"] = role
sil = float(silhouette_score(Xs[role == "train_cv"], labels[role == "train_cv"]))
sizes = profiles.groupby("cluster").size().to_dict()
log(f"  silhouette(train_cv)={sil:.3f}  sizes={sizes}")
log(profiles.groupby(["cluster", "split_role"]).size().to_string())

# per-cluster profile means for interpretation
prof_means = profiles.groupby("cluster")[FEATS + ["n_cal"]].mean().round(3)
log("")
log(prof_means.to_string())

# ablation k=2..5 (D16, report-only)
ab = []
for k in (2, 3, 4, 5):
    kmk = KMeans(n_clusters=k, random_state=P3.SEED, n_init=10).fit(Xs[role == "train_cv"])
    lab_k = kmk.predict(Xs)
    ab.append({"k": k, "silhouette_train_cv": float(silhouette_score(Xs[role == "train_cv"], lab_k[role == "train_cv"])),
               "sizes": json.dumps({int(c): int(n) for c, n in zip(*np.unique(lab_k, return_counts=True))})})
ab_df = pd.DataFrame(ab)
log("")
log(ab_df.to_string(index=False))

# ------------------------------------------------- save
profiles.to_csv(P3.OUT / "cluster_profiles.csv", index=False)
pd.DataFrame({"patient_id": profiles["patient_id"], "cluster": labels,
              "split_role": role,
              "n_cal": profiles["n_cal"]}).to_csv(P3.OUT / "patient_clusters.csv", index=False)
ab_df.to_csv(P3.OUT / "cluster_ablation_k.csv", index=False)

# determinism check (QA preview)
km2 = KMeans(n_clusters=3, random_state=P3.SEED, n_init=10).fit(Xs[role == "train_cv"])
same = int((km2.predict(Xs) == labels).sum())
summary["kmeans"] = {"k": 3, "seed": P3.SEED, "n_init": 10,
                     "silhouette_train_cv": sil,
                     "sizes": {int(k): int(v) for k, v in sizes.items()},
                     "determinism_recheck_same_labels": f"{same}/{len(labels)}",
                     "ablation": ab}
write_json(summary, P3.OUT / "personal_split_summary.json")
log("")
log(f"STEP 3.1 DONE ({time.time()-T0:.1f}s) — splits + clusters saved")
