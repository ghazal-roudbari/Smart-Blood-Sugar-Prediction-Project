#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
phase2_meta_core.py — chromosome, fitness and metaheuristic engines for Phase 2.4.

Locked chromosome (4 gene groups, per roadmap doc 04):
  Gene 1 (discrete, 13 bits): selection over GROUP_A lag/window features (11)
                              + slot_bit (all 7 dummies on/off) + dt_bit.
  Gene 2 (discrete, 21 bits): selection over GROUP_B other numeric features.
  Gene 3 (discrete, 2 bits ): gap strategy in {G0, G1, G2, G3}.
  Gene 4 (continuous, 7 dims): XGBoost hyperparameters.

  Total discrete = 36 bits, continuous = 7 dims.

Gap strategies (pre-registered, doc 04):
  G0: drop gap_prev & gap_prev2 (overrides gene1 for those two)
  G1: keep gap features as governed by gene1 (baseline)
  G2: keep gap features + sample_weight = exp(-gap_prev/240) in XGBoost fit
  G3: keep gap features + add long_gap_flag = (gap_prev > 480 min)

Fitness:
  regression track : mean(5-fold RMSE) + 0.01 * selected_ratio   (minimize)
  classification   : mean(5-fold AUC)  - 0.005 * selected_ratio   (maximize)

Engines:
  - continuous PSO (gene 4)
  - binary PSO  (sigmoid transfer, Kennedy-Eberhart)
  - binary GWO  (sigmoid transfer, Emary et al. 2016)
  - joint mixed-variable swarm (disc via bPSO or bGWO + cont via PSO)
  - two-stage Hyb-PSO (bPSO for selection, then PSO for hyperparameters)

Test (13 patients) is NEVER used inside fitness — only train_cv folds.
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import roc_auc_score

from phase2_common import (SEED, BANDS,
                           load_windows, build_feature_matrix,
                           get_folds, get_train_test_split,
                           rmse)

# ------------------------------------------------------------------ gene structure
# 32 numeric features split into two groups
GROUP_A = ["g_prev", "g_prev2", "gap_prev", "gap_prev2", "roc_mgdl_min",
           "tw_mean_24h", "tw_mean_48h", "n_read_24h", "n_read_48h",
           "max_gap_48h", "read_per_day_7d"]                       # 11 lag/window
GROUP_B = ["g_now", "tod_sin", "tod_cos",
           "ins_u_0_2h", "ins_u_2_6h", "ins_u_6_12h", "ins_u_12_24h",
           "ins_reg_0_6h", "ins_long_0_6h", "iob_reg", "iob_long",
           "meal_0_1h", "meal_1_3h", "meal_3_6h",
           "ex_0_2h", "ex_2_12h", "hypo_sym_0_12h",
           "pt_med_hist", "pt_std_hist", "pt_hypo_rate_hist", "pt_n_hist"]  # 21 other

assert len(GROUP_A) == 11 and len(GROUP_B) == 21
GAP_FEATURES = {"gap_prev", "gap_prev2"}

SLOT_DUMMY_PREFIX = "slot_"   # 7 dummies
N_DISC = 11 + 1 + 1 + 21 + 2   # = 36 bits
N_CONT = 7

# continuous hyperparameter bounds: (lo, hi, is_int, is_log)
HP_BOUNDS = [
    ("n_estimators",    50,   300, True,  False),
    ("max_depth",        3,     8, True,  False),
    ("learning_rate",  0.01,  0.30, False, True),
    ("subsample",      0.60,  1.00, False, False),
    ("colsample_bytree", 0.50, 1.00, False, False),
    ("min_child_weight",  1,   10, True,  False),
    ("reg_lambda",     0.10,  10.0, False, True),
]
GAP_TAU = 240.0      # G2 sample-weight decay (min)
GAP_LONG = 480.0     # G3 long-gap threshold (min)
FITNESS_COMPLEXITY_PEN_REG = 0.01
FITNESS_COMPLEXITY_PEN_CLS = 0.005


# ------------------------------------------------------------------ decode
class MetaContext:
    """Holds all data needed for fitness evaluation, built once."""
    def __init__(self, task="reg"):
        self.task = task
        w = load_windows()
        X, feature_names, numeric_features, slot_features, dt_feature = build_feature_matrix(w)
        self.w = w
        self.X = X
        self.feature_names = feature_names
        self.numeric_features = numeric_features
        self.slot_features = slot_features
        self.y_reg = w["y_next"].astype(float).values
        self.y_cls = w["y_hypo_next"].astype(int).values
        self.bands = w["band"].values
        self.pid = w["patient_id"].values
        self.gap_prev = w["gap_prev"].astype(float).values
        self.train_idx, self.test_idx = get_train_test_split(w)
        self.folds = get_folds(w)
        # precompute long_gap_flag and sample weights (G3, G2)
        gp = self.gap_prev
        self.long_gap_flag = np.where(np.isnan(gp), 0.0, (gp > GAP_LONG).astype(float))
        self.sample_weights_g2 = np.where(np.isnan(gp), 1.0, np.exp(-gp / GAP_TAU))
        # column indices
        self.col_idx = {c: i for i, c in enumerate(feature_names)}
        self.col_group_a = [self.col_idx[c] for c in GROUP_A]
        self.col_group_b = [self.col_idx[c] for c in GROUP_B]
        self.col_slot = [self.col_idx[c] for c in slot_features]
        self.col_dt = self.col_idx["dt_next"]
        self.col_long_gap = None  # appended dynamically when G3
        self.n_features_total = len(feature_names)
        self.X_np = X.values.astype(float)  # dense numpy for fast subsetting

    def decode(self, disc, cont):
        """Decode chromosome -> (col_indices, gap_strategy, xgb_params, selected_ratio)."""
        # disc: 36-bit array. cont: 7-dim array.
        bits = disc.astype(int)
        a_bits = bits[0:11]                 # gene1 GROUP_A
        slot_bit = int(bits[11])
        dt_bit = int(bits[12])
        b_bits = bits[13:34]                # gene2 GROUP_B
        gap_bits = bits[34:36]              # gene3
        gap_strategy = int(gap_bits[0] * 2 + gap_bits[1])   # 0..3

        cols = []
        # GROUP_A
        for bit, ci in zip(a_bits, self.col_group_a):
            if bit:
                cols.append(ci)
        # gap override for G0
        if gap_strategy == 0:
            cols = [c for c in cols if self.feature_names[c] not in GAP_FEATURES]
        # GROUP_B
        for bit, ci in zip(b_bits, self.col_group_b):
            if bit:
                cols.append(ci)
        # slot
        if slot_bit:
            cols.extend(self.col_slot)
        # dt
        if dt_bit:
            cols.append(self.col_dt)
        # G3 adds long_gap_flag
        if gap_strategy == 3:
            cols = list(cols) + ["long_gap_flag"]

        # hyperparameters
        params = {}
        for (name, lo, hi, is_int, is_log), val in zip(HP_BOUNDS, cont):
            v = float(val)
            v = min(max(v, lo), hi)
            if is_log:
                # cont is in log space already? we keep raw linear here; clamp
                pass
            if is_int:
                params[name] = int(round(v))
            else:
                params[name] = round(v, 5)

        n_sel = len(cols)
        ratio = n_sel / self.n_features_total
        return cols, gap_strategy, params, ratio

    def build_Xsub(self, cols, gap_strategy):
        """Return (Xsub_train-ready matrix for ALL rows, sample_weight or None)."""
        numeric_cols = [c for c in cols if isinstance(c, int)]
        extra = [c for c in cols if isinstance(c, str)]  # 'long_gap_flag'
        Xsub = self.X_np[:, numeric_cols]
        if extra:
            extras = []
            for e in extra:
                if e == "long_gap_flag":
                    extras.append(self.long_gap_flag.reshape(-1, 1))
            if extras:
                Xsub = np.hstack([Xsub] + extras)
        if gap_strategy == 2:
            sw = self.sample_weights_g2
        else:
            sw = None
        return Xsub, sw

    def fitness(self, disc, cont, seed=SEED, verbose=False):
        cols, gap_strategy, params, ratio = self.decode(disc, cont)
        if len(cols) == 0:
            # no features -> degenerate; return worst fitness
            if self.task == "reg":
                return (1e9, {"per_fold_rmse": [1e9]*5, "selected_ratio": 1.0,
                              "gap_strategy": gap_strategy, "n_features": 0,
                              "params": params, "cols": cols})
            else:
                return (-1.0, {"per_fold_auc": [0.5]*5, "selected_ratio": 1.0,
                               "gap_strategy": gap_strategy, "n_features": 0,
                               "params": params, "cols": cols})
        Xsub, sw = self.build_Xsub(cols, gap_strategy)
        per_fold = []
        aucs = []
        for k, tr, va in self.folds:
            if self.task == "reg":
                model = xgb.XGBRegressor(
                    n_estimators=params["n_estimators"],
                    max_depth=params["max_depth"],
                    learning_rate=params["learning_rate"],
                    subsample=params["subsample"],
                    colsample_bytree=params["colsample_bytree"],
                    min_child_weight=params["min_child_weight"],
                    reg_lambda=params["reg_lambda"],
                    objective="reg:squarederror", tree_method="hist",
                    random_state=seed, n_jobs=2)
                if sw is not None:
                    model.fit(Xsub[tr], self.y_reg[tr], sample_weight=sw[tr])
                else:
                    model.fit(Xsub[tr], self.y_reg[tr])
                pred = model.predict(Xsub[va])
                per_fold.append(rmse(self.y_reg[va], pred))
            else:
                n_pos = int(self.y_cls[tr].sum())
                n_neg = int((self.y_cls[tr] == 0).sum())
                spw = n_neg / max(n_pos, 1)
                model = xgb.XGBClassifier(
                    n_estimators=params["n_estimators"],
                    max_depth=params["max_depth"],
                    learning_rate=params["learning_rate"],
                    subsample=params["subsample"],
                    colsample_bytree=params["colsample_bytree"],
                    min_child_weight=params["min_child_weight"],
                    reg_lambda=params["reg_lambda"],
                    objective="binary:logistic", tree_method="hist",
                    random_state=seed, n_jobs=2, scale_pos_weight=spw)
                if sw is not None:
                    model.fit(Xsub[tr], self.y_cls[tr], sample_weight=sw[tr])
                else:
                    model.fit(Xsub[tr], self.y_cls[tr])
                score = model.predict_proba(Xsub[va])[:, 1]
                try:
                    aucs.append(float(roc_auc_score(self.y_cls[va], score)))
                except ValueError:
                    aucs.append(0.5)
        if self.task == "reg":
            mean_rmse = float(np.mean(per_fold))
            fit = mean_rmse + FITNESS_COMPLEXITY_PEN_REG * ratio
            info = {"per_fold_rmse": per_fold, "selected_ratio": ratio,
                    "gap_strategy": gap_strategy, "n_features": len(cols),
                    "params": params, "cols": cols, "mean_rmse": mean_rmse}
            return (fit, info)
        else:
            mean_auc = float(np.mean(aucs))
            fit = mean_auc - FITNESS_COMPLEXITY_PEN_CLS * ratio   # maximize
            info = {"per_fold_auc": aucs, "selected_ratio": ratio,
                    "gap_strategy": gap_strategy, "n_features": len(cols),
                    "params": params, "cols": cols, "mean_auc": mean_auc}
            return (fit, info)


# ------------------------------------------------------------------ RNG helpers
def rng_init(seed):
    return np.random.RandomState(seed)


# ------------------------------------------------------------------ continuous PSO
def continuous_pso_step(particles, velocities, pbest, gbest, bounds, rng, w, c1=2.0, c2=2.0):
    """One PSO velocity+position update for continuous dims. In-place."""
    n, d = particles.shape
    r1 = rng.rand(n, d)
    r2 = rng.rand(n, d)
    velocities[:] = (w * velocities
                     + c1 * r1 * (pbest - particles)
                     + c2 * r2 * (gbest - particles))
    particles += velocities
    for j, (name, lo, hi, is_int, is_log) in enumerate(bounds):
        particles[:, j] = np.clip(particles[:, j], lo, hi)


# ------------------------------------------------------------------ binary PSO
def binary_pso_step(bits, vel_bits, pbest_bits, gbest_bits, rng, w, c1=2.0, c2=2.0):
    """Kennedy-Eberhart binary PSO update. Returns new bits."""
    n, d = bits.shape
    r1 = rng.rand(n, d)
    r2 = rng.rand(n, d)
    vel_bits[:] = w * vel_bits + c1 * r1 * (pbest_bits - bits) + c2 * r2 * (gbest_bits - bits)
    # clamp velocity to [-6, 6] (standard)
    vel_bits = np.clip(vel_bits, -6.0, 6.0)
    sig = 1.0 / (1.0 + np.exp(-vel_bits))
    r = rng.rand(n, d)
    new_bits = (r < sig).astype(int)
    return new_bits, vel_bits


# ------------------------------------------------------------------ binary GWO (Emary 2016)
def binary_gwo_step(bits, alpha, beta, delta, rng, a):
    """Emary et al. binary GWO. a decreases linearly 2->0 over generations."""
    n, d = bits.shape
    # for each wolf, compute X1, X2, X3 from alpha/beta/delta
    def X_from(leader):
        r1 = rng.rand(n, d)
        r2 = rng.rand(n, d)
        A = 2 * a * r1 - a
        C = 2 * r2
        D = np.abs(C * leader - bits)
        X = leader - A * D
        return X
    X1 = X_from(alpha)
    X2 = X_from(beta)
    X3 = X_from(delta)
    Xavg = (X1 + X2 + X3) / 3.0
    sig = 1.0 / (1.0 + np.exp(-Xavg))
    r = rng.rand(n, d)
    new_bits = (r < sig).astype(int)
    return new_bits


# ------------------------------------------------------------------ joint optimizer
def run_joint_optimizer(ctx, engine, pop, gens, seed, log_fn=None, tag=""):
    """Run a mixed-variable swarm: disc via `engine` ('bps' or 'bgwo'),
    cont via continuous PSO. Returns best (disc, cont, fit, info) + history.

    Minimizes for reg task, maximizes for cls task.
    """
    rng = rng_init(seed)
    better = (lambda a, b: a < b) if ctx.task == "reg" else (lambda a, b: a > b)

    # init
    disc = rng.randint(0, 2, size=(pop, N_DISC))
    # ensure non-empty initial chromosomes: force at least gene1 bit on
    for i in range(pop):
        if disc[i, :13].sum() == 0 and disc[i, 13:34].sum() == 0:
            disc[i, 0] = 1
    cont = np.zeros((pop, N_CONT))
    for j, (name, lo, hi, is_int, is_log) in enumerate(HP_BOUNDS):
        cont[:, j] = rng.uniform(lo, hi, pop)
    vel_cont = np.zeros((pop, N_CONT))
    vel_disc = rng.uniform(-1, 1, size=(pop, N_DISC)) * 0.5

    fit = np.full(pop, np.nan)
    info = [None] * pop
    for i in range(pop):
        f, inf = ctx.fitness(disc[i], cont[i], seed=seed)
        fit[i] = f
        info[i] = inf

    pbest_disc = disc.copy()
    pbest_cont = cont.copy()
    pbest_fit = fit.copy()
    gidx = int(np.argmin(fit)) if ctx.task == "reg" else int(np.argmax(fit))
    gbest_disc = disc[gidx].copy()
    gbest_cont = cont[gidx].copy()
    gbest_fit = fit[gidx]
    gbest_info = info[gidx]

    history = [{"gen": 0, "gbest_fit": float(gbest_fit),
                "mean_fit": float(np.mean(fit)),
                "gbest_rmse": float(gbest_info.get("mean_rmse", gbest_info.get("mean_auc", np.nan)))}]

    for gen in range(1, gens + 1):
        w = 0.9 - 0.5 * (gen - 1) / max(gens - 1, 1)   # inertia decay
        a_gwo = 2.0 - 2.0 * (gen - 1) / max(gens, 1)   # GWO a linear decay
        # continuous PSO step
        continuous_pso_step(cont, vel_cont, pbest_cont, gbest_cont, HP_BOUNDS, rng, w)
        # discrete step
        if engine == "bps":
            new_disc, vel_disc = binary_pso_step(disc, vel_disc, pbest_disc, gbest_disc, rng, w)
        elif engine == "bgwo":
            # rank wolves by fitness to pick alpha/beta/delta
            order = np.argsort(fit) if ctx.task == "reg" else np.argsort(-fit)
            alpha = disc[order[0]].copy()
            beta = disc[order[1] if len(order) > 1 else order[0]].copy()
            delta = disc[order[2] if len(order) > 2 else order[0]].copy()
            new_disc = binary_gwo_step(disc, alpha, beta, delta, rng, a_gwo)
        else:
            raise ValueError(engine)
        # ensure non-empty
        for i in range(pop):
            if new_disc[i, :13].sum() == 0 and new_disc[i, 13:34].sum() == 0:
                new_disc[i, 0] = 1
        disc = new_disc
        # evaluate
        for i in range(pop):
            f, inf = ctx.fitness(disc[i], cont[i], seed=seed)
            fit[i] = f
            info[i] = inf
            if better(f, pbest_fit[i]):
                pbest_fit[i] = f
                pbest_disc[i] = disc[i].copy()
                pbest_cont[i] = cont[i].copy()
        gidx_cand = int(np.argmin(fit)) if ctx.task == "reg" else int(np.argmax(fit))
        if better(fit[gidx_cand], gbest_fit):
            gbest_fit = fit[gidx_cand]
            gbest_disc = disc[gidx_cand].copy()
            gbest_cont = cont[gidx_cand].copy()
            gbest_info = info[gidx_cand]
        history.append({"gen": gen, "gbest_fit": float(gbest_fit),
                        "mean_fit": float(np.mean(fit)),
                        "gbest_rmse": float(gbest_info.get("mean_rmse", gbest_info.get("mean_auc", np.nan)))})
        if log_fn:
            log_fn(f"  [{tag}] gen {gen}/{gens}: gbest_fit={gbest_fit:.4f} "
                   f"mean_fit={np.mean(fit):.4f} gbest_{('rmse' if ctx.task=='reg' else 'auc')}="
                   f"{gbest_info.get('mean_rmse', gbest_info.get('mean_auc', np.nan)):.4f} "
                   f"nf={gbest_info['n_features']}")
    return gbest_disc, gbest_cont, float(gbest_fit), gbest_info, history


# ------------------------------------------------------------------ Hyb-PSO (two-stage)
def run_hyb_pso(ctx, pop, gens_sel, gens_hp, seed, log_fn=None, tag=""):
    """Stage 1: bPSO on discrete bits with DEFAULT hyperparams (feature selection).
    Stage 2: continuous PSO on hyperparams with best discrete fixed."""
    default_cont = np.array([100.0, 6.0, 0.3, 1.0, 1.0, 1.0, 1.0])  # XGB defaults mapped
    # Stage 1: optimize disc with fixed cont=defaults
    rng = rng_init(seed)
    better = (lambda a, b: a < b) if ctx.task == "reg" else (lambda a, b: a > b)

    disc = rng.randint(0, 2, size=(pop, N_DISC))
    for i in range(pop):
        if disc[i, :13].sum() == 0 and disc[i, 13:34].sum() == 0:
            disc[i, 0] = 1
    vel_disc = rng.uniform(-1, 1, size=(pop, N_DISC)) * 0.5
    fit = np.full(pop, np.nan)
    info = [None] * pop
    for i in range(pop):
        f, inf = ctx.fitness(disc[i], default_cont, seed=seed)
        fit[i] = f
        info[i] = inf
    pbest_disc = disc.copy()
    pbest_fit = fit.copy()
    gidx = int(np.argmin(fit)) if ctx.task == "reg" else int(np.argmax(fit))
    gbest_disc = disc[gidx].copy()
    gbest_fit = fit[gidx]
    gbest_info = info[gidx]
    history = [{"stage": 1, "gen": 0, "gbest_fit": float(gbest_fit),
                "gbest_rmse": float(gbest_info.get("mean_rmse", gbest_info.get("mean_auc", np.nan)))}]
    if log_fn:
        log_fn(f"  [{tag}] Hyb stage-1 (bPSO selection, default HP) starting...")
    for gen in range(1, gens_sel + 1):
        w = 0.9 - 0.5 * (gen - 1) / max(gens_sel - 1, 1)
        new_disc, vel_disc = binary_pso_step(disc, vel_disc, pbest_disc, gbest_disc, rng, w)
        for i in range(pop):
            if new_disc[i, :13].sum() == 0 and new_disc[i, 13:34].sum() == 0:
                new_disc[i, 0] = 1
        disc = new_disc
        for i in range(pop):
            f, inf = ctx.fitness(disc[i], default_cont, seed=seed)
            fit[i] = f
            info[i] = inf
            if better(f, pbest_fit[i]):
                pbest_fit[i] = f
                pbest_disc[i] = disc[i].copy()
        gidx_c = int(np.argmin(fit)) if ctx.task == "reg" else int(np.argmax(fit))
        if better(fit[gidx_c], gbest_fit):
            gbest_fit = fit[gidx_c]
            gbest_disc = disc[gidx_c].copy()
            gbest_info = info[gidx_c]
        history.append({"stage": 1, "gen": gen, "gbest_fit": float(gbest_fit),
                        "gbest_rmse": float(gbest_info.get("mean_rmse", gbest_info.get("mean_auc", np.nan)))})
        if log_fn and gen % 5 == 0:
            log_fn(f"  [{tag}] stage-1 gen {gen}/{gens_sel}: gbest_fit={gbest_fit:.4f}")
    if log_fn:
        log_fn(f"  [{tag}] Hyb stage-2 (PSO hyperparams, fixed selection={gbest_info['n_features']} feats) starting...")

    # Stage 2: PSO on cont with disc = gbest_disc fixed
    cont = np.zeros((pop, N_CONT))
    for j, (name, lo, hi, is_int, is_log) in enumerate(HP_BOUNDS):
        cont[:, j] = rng.uniform(lo, hi, pop)
    vel_cont = np.zeros((pop, N_CONT))
    fit = np.full(pop, np.nan)
    info = [None] * pop
    for i in range(pop):
        f, inf = ctx.fitness(gbest_disc, cont[i], seed=seed)
        fit[i] = f
        info[i] = inf
    pbest_cont = cont.copy()
    pbest_fit = fit.copy()
    gidx = int(np.argmin(fit)) if ctx.task == "reg" else int(np.argmax(fit))
    gbest_cont = cont[gidx].copy()
    gbest_fit2 = fit[gidx]
    gbest_info2 = info[gidx]
    history.append({"stage": 2, "gen": 0, "gbest_fit": float(gbest_fit2),
                    "gbest_rmse": float(gbest_info2.get("mean_rmse", gbest_info2.get('mean_auc', np.nan)))})
    for gen in range(1, gens_hp + 1):
        w = 0.9 - 0.5 * (gen - 1) / max(gens_hp - 1, 1)
        continuous_pso_step(cont, vel_cont, pbest_cont, gbest_cont, HP_BOUNDS, rng, w)
        for i in range(pop):
            f, inf = ctx.fitness(gbest_disc, cont[i], seed=seed)
            fit[i] = f
            info[i] = inf
            if better(f, pbest_fit[i]):
                pbest_fit[i] = f
                pbest_cont[i] = cont[i].copy()
        gidx_c = int(np.argmin(fit)) if ctx.task == "reg" else int(np.argmax(fit))
        if better(fit[gidx_c], gbest_fit2):
            gbest_fit2 = fit[gidx_c]
            gbest_cont = cont[gidx_c].copy()
            gbest_info2 = info[gidx_c]
        history.append({"stage": 2, "gen": gen, "gbest_fit": float(gbest_fit2),
                        "gbest_rmse": float(gbest_info2.get("mean_rmse", gbest_info2.get('mean_auc', np.nan)))})
        if log_fn and gen % 5 == 0:
            log_fn(f"  [{tag}] stage-2 gen {gen}/{gens_hp}: gbest_fit={gbest_fit2:.4f}")
    return gbest_disc, gbest_cont, float(gbest_fit2), gbest_info2, history
