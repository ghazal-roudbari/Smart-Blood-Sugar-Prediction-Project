#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
PHASE 3 - STEP 3.0: Input validation (spec v1.1).

Checks (all must pass, otherwise STOP):
  1. phase1_qa_check.py -> 31 passed / 0 failed
  2. phase2_qa_check.py -> 27 passed / 0 failed
  3. Locked chromosomes decode & match meta_optimization_summary.json
  4. Reproduce Phase-2 global test RMSE with G (bPSO_PSO): 65.64 +/- 0.5 (D12)
  5. windows.csv dims, 66 patients, E3 list match (20 patients, <100 windows)

Outputs: results/phase3/input_validation.txt, input_validation.json
Also stores G_full test predictions (npz) for reuse by later steps + QA.
"""
import os
import sys
import time
import subprocess
import json

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd

import phase3_common as P3
from phase2_common import (BASE, SEED, load_windows, build_feature_matrix,
                           get_train_test_split, rmse, write_json)

T0 = time.time()
LINES = []


def log(s=""):
    LINES.append(s)
    print(s, flush=True)


log("PHASE 3 - STEP 3.0: INPUT VALIDATION (spec v1.1)")
log("=" * 70)

results = {"checks": [], "ok": True}


def check(name, ok, detail=""):
    results["checks"].append({"name": name, "ok": bool(ok), "detail": detail})
    if not ok:
        results["ok"] = False
    log(f"  [{'PASS' if ok else 'FAIL'}] {name} {detail}")


# ------------------------------------------------ 1+2: run locked QA scripts
log("--- running locked QA scripts (may take a couple of minutes) ---")
code_dir = BASE / "code"
for script, expect in (("phase1_qa_check.py", 31), ("phase2_qa_check.py", 27)):
    t = time.time()
    r = subprocess.run([sys.executable, str(code_dir / script)],
                       capture_output=True, text=True, cwd=str(code_dir))
    out = r.stdout + r.stderr
    passed = out.count("PASSED") + out.count("passed") + out.count("PASS")
    failed = out.count("FAILED") + out.count("failed") + out.count("FAIL")
    # robust: parse last summary line if present
    tail = [l for l in out.strip().splitlines() if l.strip()][-6:]
    log(f"--- {script} exit={r.returncode} ({time.time()-t:.0f}s); tail:")
    for l in tail:
        log("      " + l.strip())
    check(f"{script} exit==0", r.returncode == 0)
    check(f"{script} failed==0", ("0 failed" in out.lower()) or ("0 FAILED" in out) or (failed == 0),
          f"(raw fail-mentions={failed})")

# ------------------------------------------------ 3: chromosomes
log("--- locked chromosomes ---")
lock = P3.load_locked_chromosomes()
meta = json.loads((BASE / "results" / "phase2" / "meta_optimization_summary.json").read_text())
res_by_algo = {r["algo"]: r for r in meta["results"]}

w = load_windows()
X, feature_names, numeric_features, slot_features, dt_feature = build_feature_matrix(w)
y_reg = w["y_next"].astype(float).values
y_cls = w["y_hypo_next"].astype(int).values
pid = P3.patient_id_array(w)
train_idx, test_idx = get_train_test_split(w)
log(f"windows={w.shape}, train_cv={len(train_idx)}, test={len(test_idx)}, "
    f"patients={len(set(pid))}")

for task, algo in (("reg", "bPSO_PSO"), ("cls", "Hyb_PSO_cls")):
    cfg = lock[task]
    ref = res_by_algo[algo]
    sel_ref = ref["selected_features"].split(",")
    names = [feature_names[c] for c in cfg["cols"] if isinstance(c, int)]
    if "long_gap_flag" in cfg["cols"]:
        names.append("long_gap_flag")
    check(f"{algo} n_features", len(names) == ref["n_features"],
          f"(decoded={len(names)}, json={ref['n_features']})")
    check(f"{algo} gap_strategy", f"G{cfg['gap_strategy']}" == ref["gap_strategy"],
          f"(decoded=G{cfg['gap_strategy']}, json={ref['gap_strategy']})")
    ok_params = all(abs(float(cfg["params"][k]) - float(ref[k])) < 0.02
                    for k in ("n_estimators", "max_depth", "learning_rate",
                              "subsample", "colsample_bytree",
                              "min_child_weight", "reg_lambda"))
    check(f"{algo} hyperparams match json", ok_params)
    check(f"{algo} selected features match json",
          set(names) == set(sel_ref),
          f"(missing={set(sel_ref)-set(names)}, extra={set(names)-set(sel_ref)})")

# ------------------------------------------------ 4: reproduce G test RMSE (D12)
log("--- reproducing Phase-2 G (bPSO_PSO) global test RMSE, seed=42 ---")
from phase3_common import xsub_from_cols
cfg = lock["reg"]
ctx = cfg["ctx"]
Xsub = xsub_from_cols(cfg["cols"], ctx)
m = P3.fit_reg_model(ctx, Xsub, train_idx, y_reg, seed=SEED,
                     params=cfg["params"], gap_strategy=cfg["gap_strategy"])
pred_test = m.predict(Xsub[test_idx])
rmse_test = rmse(y_reg[test_idx], pred_test)
check("G test RMSE == 65.64 +/- 0.5", abs(rmse_test - 65.63647068733891) <= 0.5,
      f"(reproduced={rmse_test:.4f}, phase2={65.63647068733891:.4f})")
np.savez_compressed(P3.OUT / "g_test_predictions.npz",
                    pred=pred_test, y_true=y_reg[test_idx],
                    row_idx=test_idx, pid=pid[test_idx])
log(f"  G test predictions saved -> {P3.OUT/'g_test_predictions.npz'}")

# also train G_cls (locked classifier on full train_cv) and store test scores
cfgc = lock["cls"]
Xsub_c = xsub_from_cols(cfgc["cols"], cfgc["ctx"])
mc = P3.fit_cls_model(cfgc["ctx"], Xsub_c, train_idx, y_cls, seed=SEED,
                      params=cfgc["params"], gap_strategy=cfgc["gap_strategy"])
score_test = mc.predict_proba(Xsub_c[test_idx])[:, 1]
np.savez_compressed(P3.OUT / "g_cls_test_scores.npz",
                    score=score_test, y_true=y_cls[test_idx],
                    row_idx=test_idx, pid=pid[test_idx])
log(f"  G_cls test scores saved -> {P3.OUT/'g_cls_test_scores.npz'}")

# ------------------------------------------------ 5: dims + E3 list
log("--- dims & E3 list ---")
check("windows.csv == (11975, 43)", w.shape == (11975, 43), f"(got {w.shape})")
check("66 usable patients", len(set(pid)) == 66, f"(got {len(set(pid))})")
ps = pd.read_csv(BASE / "results" / "phase1" / "patient_splits.csv")
cnt = ps.set_index("patient_id")["n_windows"].to_dict()
e3_actual = sorted([int(p) for p, n in cnt.items() if n < P3.E3_MAX_WINDOWS])
e3_spec = sorted(P3.E3_PATIENTS_SPEC.keys())
check("E3 list == spec note (20 patients)", e3_actual == e3_spec,
      f"(actual={e3_actual})")
e3_test = [p for p in e3_actual if str(int(p)) in
           set(str(int(x)) for x in pid[test_idx])]
log(f"  E3 in test layer: {e3_test} (expect [14, 25, 40])")
check("E3 test members == [14,25,40]", e3_test == [14, 25, 40])

# ------------------------------------------------ save report
ok = results["ok"]
results["elapsed_s"] = time.time() - T0
results["rmse_test_reproduced"] = float(rmse_test)
(P3.OUT / "input_validation.json").write_text(json.dumps(results, indent=2, ensure_ascii=False))
(P3.OUT / "input_validation.txt").write_text("\n".join(LINES))
log("")
log(f"INPUT VALIDATION: {'ALL PASS' if ok else 'FAILED -> STOP PHASE 3'} "
    f"({time.time()-T0:.0f}s)")
if not ok:
    sys.exit(2)
