#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
PHASE 2 - STEP 2.4 dry-run: validate the metaheuristic core + measure per-eval time.
Small pop/gen so it finishes in a couple of minutes. NOT the final optimization.
"""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from phase2_meta_core import (MetaContext, run_joint_optimizer, run_hyb_pso,
                              HP_BOUNDS, N_DISC, N_CONT, GROUP_A, GROUP_B)

t0 = time.time()
ctx = MetaContext(task="reg")
print(f"context built in {time.time()-t0:.1f}s | X_np {ctx.X_np.shape} | task=reg")
print(f"chromosome: {N_DISC} disc bits + {N_CONT} cont dims")
print(f"GROUP_A({len(GROUP_A)}) GROUP_B({len(GROUP_B)})")

# single fitness timing
disc0 = np.array([1]*11 + [1,1] + [1]*21 + [0,1])  # G1, all features on
cont0 = np.array([100.0, 6.0, 0.3, 1.0, 1.0, 1.0, 1.0])
t1 = time.time()
f0, info0 = ctx.fitness(disc0, cont0)
dt1 = time.time() - t1
print(f"\nsingle fitness (all feats, default HP): fit={f0:.4f} RMSE={info0['mean_rmse']:.2f} "
      f"nfeat={info0['n_features']} gap={info0['gap_strategy']} time={dt1:.2f}s")

# a heavier eval (200 trees, depth 8)
cont_heavy = np.array([200.0, 8.0, 0.1, 0.8, 0.8, 5.0, 3.0])
t1 = time.time()
fh, infoh = ctx.fitness(disc0, cont_heavy)
print(f"heavy fitness (200 trees, d8, lr0.1): fit={fh:.4f} RMSE={infoh['mean_rmse']:.2f} "
      f"time={time.time()-t1:.2f}s")

# tiny bPSO+PSO joint run
print("\n--- dry-run joint bPSO+PSO (pop=8, gen=4) ---")
t1 = time.time()
gd, gc, gf, gi, hist = run_joint_optimizer(ctx, "bps", pop=8, gens=4, seed=42,
    log_fn=lambda s: print(s))
print(f"joint bPSO done in {time.time()-t1:.1f}s | best fit={gf:.4f} RMSE={gi['mean_rmse']:.2f} "
      f"nfeat={gi['n_features']} gap={gi['gap_strategy']}")
print(f"  per-fold RMSE: {[round(r,2) for r in gi['per_fold_rmse']]}")
print(f"  params: {gi['params']}")

# tiny Hyb-PSO run
print("\n--- dry-run Hyb-PSO (pop=8, gens_sel=4, gens_hp=4) ---")
t1 = time.time()
hd, hc, hf, hi, hhist = run_hyb_pso(ctx, pop=8, gens_sel=4, gens_hp=4, seed=42,
    log_fn=lambda s: print(s))
print(f"hyb done in {time.time()-t1:.1f}s | best fit={hf:.4f} RMSE={hi['mean_rmse']:.2f} "
      f"nfeat={hi['n_features']} gap={hi['gap_strategy']}")
print(f"  params: {hi['params']}")

# extrapolate
n_eval_joint = 8 * (4 + 1)
n_eval_hyb = 8 * (4 + 1) + 8 * (4 + 1)
joint_rate = (time.time() - t0) / (n_eval_joint + n_eval_hyb + 2)
print(f"\napprox eval rate: {joint_rate:.2f}s/eval (incl overhead)")
print(f"extrapolation for pop=20,gen=20 joint: {20*21*joint_rate/60:.1f} min/track")
