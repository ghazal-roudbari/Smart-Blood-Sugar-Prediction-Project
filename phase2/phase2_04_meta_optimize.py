#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
PHASE 2 - STEP 2.4: Metaheuristic optimization (core of the paper's novelty).

Runs on train_cv only (5-fold GroupKFold). Test (13 patients) NEVER enters
the fitness loop.

Tracks (regression, fitness = mean 5-fold RMSE + 0.01*selected_ratio):
  1. bPSO+PSO  (joint mixed-variable: binary PSO selection + continuous PSO hyperparams)
  2. bGWO+PSO  (binary GWO selection [sigmoid transfer] + continuous PSO hyperparams)
  3. Hyb-PSO   (two-stage: bPSO selection with default HP, then PSO hyperparams)

Classification track (fitness = mean 5-fold AUC - 0.005*selected_ratio):
  4. Hyb-PSO-cls

Budget choices (from dry-run, ~1.8s/eval default, ~5.6s/eval heavy, 2 CPU cores):
  joint tracks: pop=20, gens=20 (~12 min each)
  hyb tracks  : pop=18, gens_sel=12, gens_hp=12 (~18 min each)
  cls track   : pop=15, gens_sel=10, gens_hp=10 (~10 min)
  Total target < 60 min.

Outputs:
  results/phase2/meta_runs_{algo}.csv        (best chromosome + fitness per algo)
  results/phase2/convergence_{algo}.csv      (per-gen history, checkpoint)
  results/phase2/feature_selection_frequency.csv  (how often each feature is selected)
  results/phase2/meta_optimization_summary.json
"""
import os
import sys
import time
import json

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd

from phase2_meta_core import (MetaContext, run_joint_optimizer, run_hyb_pso,
                              HP_BOUNDS, N_DISC, N_CONT, GROUP_A, GROUP_B,
                              GAP_FEATURES)
from phase2_common import OUT, SEED, write_json

T0 = time.time()
LINES = []


def log(s=""):
    LINES.append(s)
    print(s, flush=True)


log("PHASE 2 - STEP 2.4: METAHEURISTIC OPTIMIZATION")
log("=" * 70)
log(f"seed={SEED} | chromosome: {N_DISC} disc bits + {N_CONT} cont dims")
log("hyperparameter bounds:")
for name, lo, hi, is_int, is_log in HP_BOUNDS:
    log(f"  {name}: [{lo}, {hi}]  int={is_int}")
log("")

# --------------------------------------------------------------- regression tracks
ctx_reg = MetaContext(task="reg")
log(f"regression context ready | train_cv={len(ctx_reg.train_idx)} windows | "
    f"{len(ctx_reg.folds)} folds")

TRACKS_REG = [
    ("bPSO_PSO", "bps",  dict(kind="joint", pop=20, gens=20)),
    ("bGWO_PSO", "bgwo", dict(kind="joint", pop=20, gens=20)),
    ("Hyb_PSO",  None,   dict(kind="hyb", pop=18, gens_sel=12, gens_hp=12)),
]

all_best = []         # for feature-frequency analysis
all_convergence = {}
all_runs = []

for name, engine, cfg in TRACKS_REG:
    log("")
    log(f"=== REGRESSION TRACK: {name} ({cfg}) ===")
    t1 = time.time()
    if cfg["kind"] == "joint":
        bd, bc, bf, bi, hist = run_joint_optimizer(
            ctx_reg, engine, pop=cfg["pop"], gens=cfg["gens"], seed=SEED,
            log_fn=lambda s, _n=name: log(s), tag=name)
    else:
        bd, bc, bf, bi, hist = run_hyb_pso(
            ctx_reg, pop=cfg["pop"], gens_sel=cfg["gens_sel"],
            gens_hp=cfg["gens_hp"], seed=SEED,
            log_fn=lambda s, _n=name: log(s), tag=name)
    elapsed = time.time() - t1
    log(f"  {name} DONE in {elapsed:.1f}s | best fit={bf:.4f} "
        f"RMSE={bi['mean_rmse']:.3f} nfeat={bi['n_features']} gap=G{bi['gap_strategy']}")
    log(f"  params: {bi['params']}")
    log(f"  per-fold RMSE: {[round(r,2) for r in bi['per_fold_rmse']]}")

    # checkpoint convergence
    conv_df = pd.DataFrame(hist)
    conv_df["algo"] = name
    conv_df.to_csv(OUT / f"convergence_{name}.csv", index=False)
    all_convergence[name] = hist

    # run summary row
    sel_feats = [ctx_reg.feature_names[c] if isinstance(c, int) else c for c in bi["cols"]]
    run_row = {
        "algo": name, "task": "reg", "fitness": bf,
        "cv_rmse_mean": bi["mean_rmse"],
        "cv_rmse_std": float(np.std(bi["per_fold_rmse"], ddof=1)),
        "cv_rmse_per_fold": ";".join(f"{r:.3f}" for r in bi["per_fold_rmse"]),
        "n_features": bi["n_features"], "selected_ratio": bi["selected_ratio"],
        "gap_strategy": f"G{bi['gap_strategy']}",
        "n_estimators": bi["params"]["n_estimators"],
        "max_depth": bi["params"]["max_depth"],
        "learning_rate": bi["params"]["learning_rate"],
        "subsample": bi["params"]["subsample"],
        "colsample_bytree": bi["params"]["colsample_bytree"],
        "min_child_weight": bi["params"]["min_child_weight"],
        "reg_lambda": bi["params"]["reg_lambda"],
        "selected_features": ",".join(sel_feats),
        "elapsed_s": elapsed,
    }
    all_runs.append(run_row)
    all_best.append({"algo": name, "task": "reg", "disc": bd.tolist(),
                     "cont": bc.tolist(), "info": {k: v for k, v in bi.items()
                     if k not in ("cols",)}})
    # save best chromosome for step 2.5
    np.save(OUT / f"best_chrom_{name}.npy", np.array([bd, bc], dtype=object), allow_pickle=True)

# --------------------------------------------------------------- classification track
log("")
log("=== CLASSIFICATION TRACK: Hyb-PSO-cls (AUC fitness) ===")
ctx_cls = MetaContext(task="cls")
log(f"classification context ready | task=cls")
t1 = time.time()
cd, cc, cf, ci, chist = run_hyb_pso(
    ctx_cls, pop=15, gens_sel=10, gens_hp=10, seed=SEED,
    log_fn=lambda s: log(s), tag="Hyb_PSO_cls")
elapsed = time.time() - t1
log(f"  Hyb_PSO_cls DONE in {elapsed:.1f}s | best fit={cf:.4f} "
    f"AUC={ci['mean_auc']:.4f} nfeat={ci['n_features']} gap=G{ci['gap_strategy']}")
log(f"  params: {ci['params']}")
log(f"  per-fold AUC: {[round(a,4) for a in ci['per_fold_auc']]}")

conv_df = pd.DataFrame(chist)
conv_df["algo"] = "Hyb_PSO_cls"
conv_df.to_csv(OUT / "convergence_Hyb_PSO_cls.csv", index=False)
all_convergence["Hyb_PSO_cls"] = chist
sel_feats_c = [ctx_cls.feature_names[c] if isinstance(c, int) else c for c in ci["cols"]]
run_row_c = {
    "algo": "Hyb_PSO_cls", "task": "cls", "fitness": cf,
    "cv_auc_mean": ci["mean_auc"],
    "cv_auc_std": float(np.std(ci["per_fold_auc"], ddof=1)),
    "cv_auc_per_fold": ";".join(f"{a:.4f}" for a in ci["per_fold_auc"]),
    "n_features": ci["n_features"], "selected_ratio": ci["selected_ratio"],
    "gap_strategy": f"G{ci['gap_strategy']}",
    "n_estimators": ci["params"]["n_estimators"],
    "max_depth": ci["params"]["max_depth"],
    "learning_rate": ci["params"]["learning_rate"],
    "subsample": ci["params"]["subsample"],
    "colsample_bytree": ci["params"]["colsample_bytree"],
    "min_child_weight": ci["params"]["min_child_weight"],
    "reg_lambda": ci["params"]["reg_lambda"],
    "selected_features": ",".join(sel_feats_c),
    "elapsed_s": elapsed,
}
all_runs.append(run_row_c)
np.save(OUT / "best_chrom_Hyb_PSO_cls.npy",
        np.array([cd, cc], dtype=object), allow_pickle=True)

# --------------------------------------------------------------- feature selection frequency
log("")
log("--- feature selection frequency (across the 4 best solutions) ---")
feat_count = {f: 0 for f in ctx_reg.feature_names}
feat_count["long_gap_flag"] = 0
for b in all_best:
    bi_cols = None
    # re-decode to get cols
    ctx = ctx_reg if b["task"] == "reg" else ctx_cls
    disc = np.array(b["disc"])
    cont = np.array(b["cont"])
    _, _, _, _, = (None,) * 4
    cols, _, _, _ = ctx.decode(disc, cont)
    for c in cols:
        fname = ctx.feature_names[c] if isinstance(c, int) else c
        feat_count[fname] += 1
freq_df = pd.DataFrame([
    {"feature": f, "selected_count": c, "selection_freq_pct": 100 * c / len(all_best)}
    for f, c in feat_count.items()
]).sort_values("selected_count", ascending=False).reset_index(drop=True)
freq_df.to_csv(OUT / "feature_selection_frequency.csv", index=False)
for _, r in freq_df.head(15).iterrows():
    log(f"  {r['feature']:22s} selected {r['selected_count']}/{len(all_best)} "
        f"({r['selection_freq_pct']:.0f}%)")

# --------------------------------------------------------------- write runs table
runs_df = pd.DataFrame(all_runs)
runs_df.to_csv(OUT / "meta_runs_all.csv", index=False)
# also per-algo files for the spec naming
for r in all_runs:
    pd.DataFrame([r]).to_csv(OUT / f"meta_runs_{r['algo']}.csv", index=False)

summary = {
    "seed": SEED,
    "n_disc_bits": N_DISC, "n_cont_dims": N_CONT,
    "group_a": GROUP_A, "group_b": GROUP_B,
    "hp_bounds": [{"name": n, "lo": lo, "hi": hi, "int": ii, "log": lg}
                  for n, lo, hi, ii, lg in HP_BOUNDS],
    "tracks": [
        {"name": "bPSO_PSO", "task": "reg", "kind": "joint", "pop": 20, "gens": 20},
        {"name": "bGWO_PSO", "task": "reg", "kind": "joint", "pop": 20, "gens": 20},
        {"name": "Hyb_PSO", "task": "reg", "kind": "hyb", "pop": 18,
         "gens_sel": 12, "gens_hp": 12},
        {"name": "Hyb_PSO_cls", "task": "cls", "kind": "hyb", "pop": 15,
         "gens_sel": 10, "gens_hp": 10},
    ],
    "results": all_runs,
    "feature_selection_frequency": freq_df.to_dict(orient="records"),
    "elapsed_total_s": float(time.time() - T0),
}
write_json(summary, OUT / "meta_optimization_summary.json")

log("")
log("--- meta_runs_all.csv ---")
log(runs_df.to_string(index=False))
log("")
log(f"TOTAL elapsed: {time.time()-T0:.1f}s ({(time.time()-T0)/60:.1f} min)")
log("written: meta_runs_all.csv, meta_runs_{algo}.csv x4, convergence_{algo}.csv x4, "
    "feature_selection_frequency.csv, best_chrom_{algo}.npy x4, "
    "meta_optimization_summary.json")
