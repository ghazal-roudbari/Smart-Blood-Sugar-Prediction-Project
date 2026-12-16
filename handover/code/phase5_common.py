#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
phase5_common.py — shared, locked definitions for Phase 5 (spec doc 12, v1.0).

External validation of the frozen AIM'94 models on dense CGM datasets
(HUPA-UCM + T1D-UOM) with fixed horizons 30/60 min.

Locked policies implemented here (pre-registered D22-D26):
  D22 domain mapping: bolus->ins_reg, basal->ins_long, meal events,
      exercise events (T1D-UOM only), hypo_sym=0, slot="unspecified",
      dt_next = H (fixed-horizon protocol), unit conversion mmol/L*18.
  D23 fixed-horizon protocol: origin rules identical to phase 1
      (>=3 prior readings, prev gap <= 1440 min), target at exactly
      t+H with tolerance (0 for HUPA, +-2.5 min for T1D-UOM),
      misses are logged (no interpolation of targets).
  D26 valid glucose range [15, 499] mg/dL.

Feature formulas replicate phase1_features_windows.py EXACTLY:
  tw_mean  : carry-forward staircase mean (exact via prefix sums)
  iob      : exp decay tau_reg=100, tau_long=900 over ALL prior events
             (exact via time-ordered incremental update)
  n_read_48h = total prior valid readings (phase-1 semantics, kept for parity)
  max_gap_48h = max consecutive gap over ALL prior history (phase-1 semantics)
  pt_*     : expanding stats over all prior history, min 5 readings else NaN
Everything seeded: SEED=42.
"""
import json
import sys
from bisect import insort
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from phase2_common import BASE, SEED  # noqa: E402

OUT5 = BASE / "results" / "phase5"
OUT5.mkdir(parents=True, exist_ok=True)
EXT = BASE / "data" / "external"
LOG5 = OUT5 / "run_logs"
LOG5.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------- locked constants
HORIZONS = [("h30", 30), ("h60", 60)]
TOL_BY_DS = {"hupa": 0.0, "t1duom": 2.5}      # minutes (D23)
GLU_LO, GLU_HI = 15.0, 499.0                   # mg/dL (D26)
MMOL_TO_MGDL = 18.0                            # D26 (T1D-UOM)
TAU_REG, TAU_LONG = 100.0, 900.0               # IOB decay (phase-1 parity)
MIN_HIST_READINGS = 3
MAX_PREV_GAP_MIN = 1440
MIN_PT_STATS = 5
EX_MET_MIN, EX_DUR_S = 3.0, 600                # T1D-UOM exercise event rule (D22)
MEAL_GAP_GROUP_MIN = 15                        # HUPA carb-window grouping (D22)
SPARSE_KEEP_FRAC = 1.0 / 72.0                  # D27 low-density mode
SPARSE_BANDS = {"h30": (15, 45), "h60": (45, 105)}   # AIM'94 matched bands
TAU_STAR = 0.3981                              # locked D18-b alarm threshold
# AIM'94 reference numbers (phase-4 global test layer — doc 08 §5-b.2)
AIM94_REF = {"clarke_AB": 82.3, "parkes_AB": 81.2, "parkes_DE": 4.2,
             "mard": 44.8, "rmse_test": 65.64}

SLOT_UNSP = "unspecified"
SLOT_DUMMIES = ["slot_post_lunch", "slot_post_supper", "slot_pre_breakfast",
                "slot_pre_lunch", "slot_pre_snack", "slot_pre_supper",
                "slot_unspecified"]

NUMERIC_FEATS = [
    "g_now", "g_prev", "gap_prev", "g_prev2", "gap_prev2", "roc_mgdl_min",
    "tw_mean_24h", "tw_mean_48h", "n_read_24h", "n_read_48h", "max_gap_48h",
    "read_per_day_7d", "tod_sin", "tod_cos",
    "ins_u_0_2h", "ins_u_2_6h", "ins_u_6_12h", "ins_u_12_24h",
    "ins_reg_0_6h", "ins_long_0_6h", "iob_reg", "iob_long",
    "meal_0_1h", "meal_1_3h", "meal_3_6h",
    "ex_0_2h", "ex_2_12h", "hypo_sym_0_12h",
    "pt_med_hist", "pt_std_hist", "pt_hypo_rate_hist", "pt_n_hist",
]


def log(msg, path=None):
    print(msg, flush=True)
    if path is not None:
        with open(path, "a", encoding="utf-8") as f:
            f.write(str(msg) + "\n")


def write_json(obj, path):
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=str))


def run_log_path(name):
    return LOG5 / name


# ---------------------------------------------------------------- frozen models
def load_frozen_configs():
    """Decode both frozen chromosomes (same code path as phase3_common)."""
    import phase2_common as P2
    from phase2_meta_core import MetaContext
    from phase3_common import load_locked_chromosomes
    locked = load_locked_chromosomes()
    w = P2.load_windows()
    X, feature_names, numeric_features, slot_features, dt_feat = \
        P2.build_feature_matrix(w)
    out = {}
    for task in ("reg", "cls"):
        L = locked[task]
        names = [feature_names[c] if isinstance(c, int) else c for c in L["cols"]]
        out[task] = {"names": names, "cols_raw": L["cols"],
                     "gap_strategy": L["gap_strategy"],
                     "params": L["params"], "ratio": L["ratio"]}
    return out


def train_frozen_models():
    """Train G (reg) and hypo head (cls) EXACTLY as phase2_05_final_eval did:
    frozen cols + params on the full train_cv set, seed=42.

    NOTE (QA): this is the ONLY training in phase 5 and it is the phase-2/3/4
    parity reproduction (not a new optimization). All external evaluations
    are zero-shot on these two frozen objects.
    """
    import xgboost as xgb
    import phase2_common as P2
    from phase2_meta_core import MetaContext

    w = P2.load_windows()
    X, feature_names, numeric_features, slot_features, dt_feat = P2.build_feature_matrix(w)
    ctx = MetaContext(task="reg")
    ctx_cls = MetaContext(task="cls")
    locked = load_frozen_configs()

    def xsub(cols, c):
        numeric_cols = [x for x in cols if isinstance(x, int)]
        extras = [x for x in cols if isinstance(x, str)]
        Xs = c.X_np[:, numeric_cols]
        for e in extras:
            if e == "long_gap_flag":
                Xs = np.hstack([Xs, c.long_gap_flag.reshape(-1, 1)])
        return Xs

    models = {}
    for task, c in (("reg", ctx), ("cls", ctx_cls)):
        L = locked[task]
        cols, params, gs = L["cols_raw"], L["params"], L["gap_strategy"]
        Xs = xsub(cols, c)
        sw = c.sample_weights_g2 if gs == 2 else None
        y = c.y_reg if task == "reg" else c.y_cls
        if task == "reg":
            m = xgb.XGBRegressor(
                n_estimators=params["n_estimators"], max_depth=params["max_depth"],
                learning_rate=params["learning_rate"], subsample=params["subsample"],
                colsample_bytree=params["colsample_bytree"],
                min_child_weight=params["min_child_weight"],
                reg_lambda=params["reg_lambda"], objective="reg:squarederror",
                tree_method="hist", random_state=SEED, n_jobs=2)
        else:
            m = xgb.XGBClassifier(
                n_estimators=params["n_estimators"], max_depth=params["max_depth"],
                learning_rate=params["learning_rate"], subsample=params["subsample"],
                colsample_bytree=params["colsample_bytree"],
                min_child_weight=params["min_child_weight"],
                reg_lambda=params["reg_lambda"], objective="binary:logistic",
                tree_method="hist", random_state=SEED, n_jobs=2)
        if sw is not None:
            m.fit(Xs[c.train_idx], y[c.train_idx], sample_weight=sw[c.train_idx])
        else:
            m.fit(Xs[c.train_idx], y[c.train_idx])
        models[task] = {"model": m, "cols": cols, "params": params,
                        "gap_strategy": gs, "names": L["names"]}
    return models


def setup_persian_fonts():
    """Register Vazirmatn (+ fallbacks) for matplotlib across environments.

    Returns the list of font files actually registered.
    """
    import matplotlib.font_manager as fm
    candidates = [
        "/home/z/.fonts/Vazirmatn-Regular.ttf",                    # friend-agent env
        "/home/z/my-project/scripts/docx_build/fonts/Vazirmatn-Regular.ttf",
        "/home/z/my-project/.local/share/fonts/Vazirmatn-Regular.ttf",
        "/tmp/my-project/scripts/docx_build/fonts/Vazirmatn-Regular.ttf",
    ]
    bold = [
        "/home/z/.fonts/Vazirmatn-Bold.ttf",
        "/home/z/my-project/scripts/docx_build/fonts/Vazirmatn-Bold.ttf",
        "/home/z/my-project/.local/share/fonts/Vazirmatn-Bold.ttf",
        "/tmp/my-project/scripts/docx_build/fonts/Vazirmatn-Bold.ttf",
    ]
    reg = [p for p in candidates if Path(p).exists()]
    boldf = [p for p in bold if Path(p).exists()]
    for p in reg + boldf:
        try:
            fm.fontManager.addfont(p)
        except Exception:
            pass
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Vazirmatn", "Noto Sans SC", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    return reg + boldf


# ---------------------------------------------------------------- ingestion
def ingest_hupa():
    """Parse official HUPA-UCM preprocessed CSVs (semicolon, 5-min grid).

    basal_rate / bolus_volume_delivered are amounts per 5-min window (official
    glUCModel preprocessing, doc 12 §2). Duplicate timestamps: averaged + logged.
    """
    root = EXT / "hupa_ucm_full" / "HUPA-UCM Diabetes Dataset" / "Preprocessed"
    if not root.exists():
        root = EXT / "hupa_ucm" / "HUPA-UCM Diabetes Dataset" / "Preprocessed"
    patients, logs = {}, []
    for f in sorted(root.glob("HUPA*.csv")):
        pid = f"HP_{f.stem}"
        df = pd.read_csv(f, sep=";")
        df["time"] = pd.to_datetime(df["time"], format="%Y-%m-%dT%H:%M:%S")
        n0 = len(df)
        dup = df["time"].duplicated(keep=False)
        if dup.any():
            logs.append((pid, "DUP_TIMESTAMP", f"{int(dup.sum())} rows",
                         "same-timestamp rows averaged"))
            df = df.groupby("time", as_index=False).mean(numeric_only=True)
        g = pd.to_numeric(df["glucose"], errors="coerce")
        bad = (g < GLU_LO) | (g > GLU_HI) | g.isna()
        for t, v in zip(df.loc[bad, "time"], g[bad]):
            logs.append((pid, "GLU_OUT_OF_RANGE", str(t), f"value={v}"))
        ok = ~bad
        # grid-break log (informational)
        ts_ok = df.loc[ok, "time"].reset_index(drop=True)
        breaks = int((ts_ok.diff().view("int64") // 10**9 // 60 > 5).sum())
        if breaks:
            logs.append((pid, "GRID_BREAKS", f"{breaks} gaps >5min in valid series",
                         "informational; h-targets will be missing there"))
        patients[pid] = {
            "glu_ts": ts_ok.to_numpy(), "glu_val": g[ok].to_numpy().astype(float),
            "ins_long_ts": df["time"].to_numpy(),
            "ins_long_val": pd.to_numeric(df["basal_rate"], errors="coerce").fillna(0.0).to_numpy(),
            "ins_reg_ts": df["time"].to_numpy(),
            "ins_reg_val": pd.to_numeric(df["bolus_volume_delivered"], errors="coerce").fillna(0.0).to_numpy(),
            "meal_ts_raw": df.loc[pd.to_numeric(df["carb_input"], errors="coerce").fillna(0) > 0,
                                  "time"].to_numpy(),
            "n_rows": int(n0), "n_valid_glu": int(ok.sum()),
            "n_grid_breaks": breaks, "ds": "hupa",
        }
    return patients, logs


def ingest_t1duom():
    """Parse official T1D-UOM GitHub v1.0.1 CSVs (comma, mmol/L -> x18)."""
    root = EXT / "t1duom" / "ManchesterCSCoordinatedDiabetesStudy-main"
    gdir = root / "Glucose Data"
    bdir, odir = root / "Insulin Data" / "Basal Data", root / "Insulin Data" / "Bolus Data"
    ndir, adir = root / "Nutrition Data", root / "Activity Data"
    patients, logs = {}, []
    for f in sorted(gdir.glob("UoMGlucose*.csv")):
        pid = f"UOM_{f.stem.replace('UoMGlucose', '')}"
        short = f.stem.replace("UoMGlucose", "")
        df = pd.read_csv(f)
        ts = pd.to_datetime(df["bg_ts"].astype(str).str.strip(),
                            format="%d/%m/%Y %H:%M", errors="coerce")
        val = pd.to_numeric(df["value"], errors="coerce") * MMOL_TO_MGDL  # D26
        bad = (val < GLU_LO) | (val > GLU_HI) | val.isna()
        for t, v in zip(ts[bad], val[bad]):
            logs.append((pid, "GLU_OUT_OF_RANGE", str(t), f"value_mmol={v/18.0}"))
        ok = ~bad
        glu = pd.DataFrame({"ts": ts[ok], "v": val[ok]}).sort_values("ts")
        dup = glu["ts"].duplicated(keep=False)
        if dup.any():
            logs.append((pid, "DUP_TIMESTAMP", f"{int(dup.sum())} rows",
                         "same-timestamp glucose readings averaged"))
            glu = glu.groupby("ts", as_index=False).mean()
        # basal semantics auto-detection (D22 refinement, logged):
        #   dense per-5-min samples (>=3 rows/day) = rate (U/h) -> amount/12
        #   sparse rows (<3 rows/day) = discrete long-acting injections (U)
        b_files = sorted(bdir.glob(f"*{short}.csv"))
        if b_files:
            b = pd.read_csv(b_files[0])
            b = b.loc[:, ~b.columns.str.contains("^Unnamed")]
            b["basal_ts"] = pd.to_datetime(b["basal_ts"].astype(str).str.strip(),
                                           format="%d/%m/%Y %H:%M", errors="coerce")
            b = b.loc[b["basal_ts"].notna()]
            b = b.sort_values("basal_ts")
            kinds = sorted(b["insulin_kind"].astype(str).unique())
            bdup = b["basal_ts"].duplicated(keep=False)
            if bdup.any():
                logs.append((pid, "BASAL_DUP_TS", f"{int(bdup.sum())} rows",
                             f"kinds={kinds}; same-ts basal averaged"))
            b = b.groupby("basal_ts", as_index=False)["basal_dose"].mean()
            span_days = max((b["basal_ts"].max() - b["basal_ts"].min()).days, 1)
            rpd = len(b) / span_days
            rate = pd.to_numeric(b["basal_dose"], errors="coerce").fillna(0)
            if rpd >= 3.0:
                bts = b["basal_ts"].to_numpy()
                bval = (rate / 12.0).to_numpy()
                logs.append((pid, "BASAL_SEMANTICS", f"rate ({rpd:.1f} rows/day)",
                             f"mean {rate.mean():.2f} U/h -> {rate.mean()*24:.1f} U/day"))
            else:
                bts = b["basal_ts"].to_numpy()
                bval = rate.to_numpy()
                logs.append((pid, "BASAL_SEMANTICS", f"injection ({rpd:.1f} rows/day)",
                             f"events of mean {rate.mean():.1f} U "
                             f"(-> {len(b)*rate.mean()/span_days:.1f} U/day)"))
        else:
            bts, bval, kinds = np.array([], dtype="datetime64[ns]"), np.array([]), []
            logs.append((pid, "BASAL_MISSING", "no basal file",
                         "ins_long/iob_long = 0 for this patient (flagged)"))
        # bolus events
        o_files = sorted(odir.glob(f"*{short}.csv"))
        if o_files:
            o = pd.read_csv(o_files[0])
            o["bolus_ts"] = pd.to_datetime(o["bolus_ts"].astype(str).str.strip(),
                                           format="%d/%m/%Y %H:%M", errors="coerce")
            o = o.loc[o["bolus_ts"].notna()]
            o = o.sort_values("bolus_ts")
            ots = o["bolus_ts"].to_numpy()
            oval = pd.to_numeric(o["bolus_dose"], errors="coerce").fillna(0).to_numpy()
        else:
            ots, oval = np.array([], dtype="datetime64[ns]"), np.array([])
        # meals: each nutrition row with carbs>0 = one event (D22)
        n_files = sorted(ndir.glob(f"*{short}.csv"))
        if n_files:
            n = pd.read_csv(n_files[0])
            n["meal_ts"] = pd.to_datetime(n["meal_ts"].astype(str).str.strip(),
                                          format="%d/%m/%Y %H:%M", errors="coerce")
            n = n.loc[n["meal_ts"].notna()]
            n = n.sort_values("meal_ts")
            mts = n.loc[pd.to_numeric(n["carbs_g"], errors="coerce").fillna(0) > 0,
                        "meal_ts"].to_numpy()
        else:
            mts = np.array([], dtype="datetime64[ns]")
        # exercise events (D22)
        a_files = sorted(adir.glob(f"*{short}.csv"))
        if a_files:
            a = pd.read_csv(a_files[0])
            a["activity_ts"] = pd.to_datetime(a["activity_ts"].astype(str).str.strip(),
                                              format="mixed", errors="coerce")
            a = a.loc[a["activity_ts"].notna()]
            a = a.sort_values("activity_ts")
            mask = (pd.to_numeric(a["met"], errors="coerce").fillna(0) >= EX_MET_MIN) & \
                   (pd.to_numeric(a["duration_s"], errors="coerce").fillna(0) >= EX_DUR_S)
            ets = a.loc[mask, "activity_ts"].to_numpy()
        else:
            ets = np.array([], dtype="datetime64[ns]")
        patients[pid] = {
            "glu_ts": glu["ts"].to_numpy(), "glu_val": glu["v"].to_numpy().astype(float),
            "ins_long_ts": bts, "ins_long_val": bval,
            "ins_reg_ts": ots, "ins_reg_val": oval,
            "meal_ts_raw": mts, "ex_ts": ets,
            "n_rows": int(len(df)), "n_valid_glu": int(ok.sum()),
            "basal_kind": kinds, "ds": "t1duom",
        }
    return patients, logs


def group_meal_events(meal_ts_raw):
    """Group carb windows <15 min apart into single meal events (D22)."""
    if meal_ts_raw is None or len(meal_ts_raw) == 0:
        return np.array([], dtype="datetime64[ns]")
    ts = pd.DatetimeIndex(meal_ts_raw)
    out, prev = [], None
    for t in ts:
        if prev is None or (t - prev).total_seconds() / 60.0 > MEAL_GAP_GROUP_MIN:
            out.append(t)
        prev = t
    return np.array(out, dtype="datetime64[ns]")


# ---------------------------------------------------------------- feature engine
def compute_windows_patient(pid, p, tol_min=0.0, sparse_mode=False, rng=None):
    """Build windows for ONE patient with exact phase-1 features.

    Default: fixed-horizon protocol (D23) with horizons h30/h60.
    sparse_mode=True (D27, exploratory): subsample the series to ~1/72 and
    switch to the AIM'94 task formulation — target = NEXT kept reading,
    dt_next = actual gap (variable horizon, band short/standard/long).

    Returns (rows dict-of-arrays or None, drop_log list of (j, reason, t)).
    """
    glu_ts = pd.DatetimeIndex(p["glu_ts"])
    vals = np.asarray(p["glu_val"], dtype=float)
    ts_min = np.asarray(glu_ts.view("int64") // 10**9 // 60).astype(float)
    order = np.argsort(ts_min, kind="mergesort")
    ts_min, vals, glu_ts = ts_min[order], vals[order], glu_ts[order]
    n = len(vals)
    drop_log = []

    if sparse_mode:
        keep = rng.random(n) < SPARSE_KEEP_FRAC
        keep[:30] = True  # guarantee a minimal prefix for warm-up
        vals, ts_min, glu_ts = vals[keep], ts_min[keep], glu_ts[keep]
        n = len(vals)
        if n < 40:
            return None, [(j, "SPARSE_TOO_FEW", float(ts_min[j]) if n else -1.0)
                          for j in range(min(1, n))]

    # ---- event arrays (minutes) ----
    def to_min(arr):
        if arr is None or len(arr) == 0:
            return np.array([])
        return np.asarray(pd.DatetimeIndex(arr).view("int64") // 10**9 // 60).astype(float)

    meal_ts = p.get("meal_ts_grouped", p.get("meal_ts_raw"))
    meal_min = to_min(meal_ts)
    ex_min = to_min(p.get("ex_ts", None))
    reg_ts, reg_v = to_min(p["ins_reg_ts"]), np.asarray(p["ins_reg_val"], float)
    lng_ts, lng_v = to_min(p["ins_long_ts"]), np.asarray(p["ins_long_val"], float)
    if len(reg_ts):
        m = reg_v > 0
        reg_ts, reg_v = reg_ts[m], reg_v[m]
    if len(lng_ts):
        m = lng_v > 0
        lng_ts, lng_v = lng_ts[m], lng_v[m]

    # ---- exact prefix structures ----
    seg = (ts_min[1:] - ts_min[:-1]) * vals[:-1]           # staircase segments
    P = np.concatenate([[0.0], np.cumsum(seg)])            # P[i] = sum_{a<=i} seg
    gap_seg = np.diff(ts_min)
    run_max_gap = np.maximum.accumulate(gap_seg)           # max gap among first i gaps
    csum = np.concatenate([[0.0], np.cumsum(vals)])
    csum2 = np.concatenate([[0.0], np.cumsum(vals ** 2)])
    chypo = np.concatenate([[0.0], np.cumsum((vals < 70).astype(float))])

    def pre(ev_ts, ev_v):
        if len(ev_ts) == 0:
            return None
        o = np.argsort(ev_ts, kind="mergesort")
        return ev_ts[o], np.concatenate([[0.0], np.cumsum(ev_v[o])])

    preR, preL = pre(reg_ts, reg_v), pre(lng_ts, lng_v)

    def win_sum(pref, lo, hi, t):
        if pref is None:
            return 0.0
        ts, C = pref
        a = np.searchsorted(ts, t - hi, side="right")
        b = np.searchsorted(ts, t - lo, side="right")
        return float(C[b] - C[a])

    # ---- pre-pass: expanding pt stats (median via insort; std/hypo via prefix) ----
    pt_med_c = np.full(n, np.nan)
    pt_std_c = np.full(n, np.nan)
    pt_hypo_c = np.full(n, np.nan)
    sorted_hist = []
    for j in range(n):
        if j >= 1:
            insort(sorted_hist, vals[j - 1])   # history = readings strictly before j
        jh = len(sorted_hist)
        if jh >= MIN_PT_STATS:
            if jh % 2 == 1:
                pt_med_c[j] = sorted_hist[jh // 2]
            else:
                pt_med_c[j] = 0.5 * (sorted_hist[jh // 2 - 1] + sorted_hist[jh // 2])
            var = (csum2[j] - csum[j] ** 2 / jh) / (jh - 1)
            pt_std_c[j] = float(np.sqrt(max(var, 0.0)))
            pt_hypo_c[j] = float(chypo[j] / jh)

    # ---- pre-pass: IOB incremental (exact; events ts<=t, decay exp) ----
    iobR_c = np.zeros(n)
    iobL_c = np.zeros(n)
    stR = stL = 0.0
    kR = kL = 0
    reg_o = np.argsort(reg_ts, kind="mergesort") if len(reg_ts) else np.array([], dtype=int)
    lng_o = np.argsort(lng_ts, kind="mergesort") if len(lng_ts) else np.array([], dtype=int)
    reg_s, reg_sv = reg_ts[reg_o] if len(reg_ts) else np.array([]), reg_v[reg_o] if len(reg_ts) else np.array([])
    lng_s, lng_lv = lng_ts[lng_o] if len(lng_ts) else np.array([]), lng_v[lng_o] if len(lng_ts) else np.array([])
    prev_t = None
    for j in range(n):
        t = ts_min[j]
        if prev_t is not None and t > prev_t:
            dt = t - prev_t
            stR *= np.exp(-dt / TAU_REG)
            stL *= np.exp(-dt / TAU_LONG)
        # add events with ts <= t (age >= 0), including ts == t (exp(0)=1)
        while kR < len(reg_s) and reg_s[kR] <= t:
            stR += reg_sv[kR] * np.exp(-(t - reg_s[kR]) / TAU_REG)
            kR += 1
        while kL < len(lng_s) and lng_s[kL] <= t:
            stL += lng_lv[kL] * np.exp(-(t - lng_s[kL]) / TAU_LONG)
            kL += 1
        iobR_c[j], iobL_c[j] = stR, stL
        prev_t = t

    # ---- main window loop ----
    cols = {k: [] for k in NUMERIC_FEATS}
    keys = {"patient_id": [], "origin_ts": [], "dt_next": [], "y": [],
            "y_hypo": [], "y_severe": [], "horizon": []}
    hmap = dict(HORIZONS)

    for j in range(n):
        t = ts_min[j]
        if j < MIN_HIST_READINGS:
            continue
        gap_prev = t - ts_min[j - 1]
        if gap_prev <= 0 or gap_prev > MAX_PREV_GAP_MIN:
            continue

        # ---- targets ----
        targets = {}
        if sparse_mode:
            # AIM'94 formulation (D6): target = the NEXT kept reading,
            # dt_next = actual gap, restricted to [20,1440] like phase 1.
            if j + 1 < n:
                dt_next = ts_min[j + 1] - t
                if 20 <= dt_next <= 1440:
                    band = ("short" if dt_next <= 120 else
                            "standard" if dt_next <= 360 else "long")
                    targets["next"] = (int(j + 1), float(dt_next), band)
                else:
                    drop_log.append((j, "NO_TARGET_NEXT", t))
            else:
                drop_log.append((j, "NO_TARGET_NEXT", t))
        else:
            for hname, H in HORIZONS:
                lo_t, hi_t = t + H - tol_min, t + H + tol_min
                a = np.searchsorted(ts_min, lo_t, side="left")
                if a < n and ts_min[a] <= hi_t and ts_min[a] > t:
                    targets[hname] = (int(a), float(ts_min[a] - t), None)
                else:
                    drop_log.append((j, f"NO_TARGET_{hname.upper()}", t))
        if not targets:
            continue

        # ---- expanding stats over ALL prior history ----
        n_hist = j
        k24 = np.searchsorted(ts_min, t - 1440, side="left")
        m24 = _tw_from_prefix(P, ts_min, k24, j, t) if k24 < j else np.nan
        m48 = _tw_from_prefix(P, ts_min, 0, j, t)
        n24 = int(j - k24)
        gap48 = float(run_max_gap[j - 1]) if j >= 2 else np.nan
        k7 = np.searchsorted(ts_min, t - 7 * 1440, side="left")
        rpd7 = (j - k7) / 7.0

        # ---- insulin windowed sums ----
        u02 = win_sum(preR, 0, 120, t) + win_sum(preL, 0, 120, t)
        u26 = win_sum(preR, 120, 360, t) + win_sum(preL, 120, 360, t)
        u612 = win_sum(preR, 360, 720, t) + win_sum(preL, 360, 720, t)
        u1224 = win_sum(preR, 720, 1441, t) + win_sum(preL, 720, 1441, t)
        reg06 = win_sum(preR, 0, 360, t)
        long06 = win_sum(preL, 0, 360, t)

        def cnt(arr, lo, hi):
            if len(arr) == 0:
                return 0
            a = t - arr
            return int(((a >= lo) & (a < hi)).sum())

        meal01, meal13, meal36 = cnt(meal_min, 0, 60), cnt(meal_min, 60, 180), cnt(meal_min, 180, 360)
        ex02, ex212 = cnt(ex_min, 0, 120), cnt(ex_min, 120, 720)

        g_now = vals[j]
        g_prev = vals[j - 1]
        g_prev2 = vals[j - 2]
        gap_prev2 = t - ts_min[j - 2]
        roc = (g_now - g_prev) / gap_prev if gap_prev > 0 else np.nan
        t_od = t % 1440
        tod_sin = float(np.sin(2 * np.pi * t_od / 1440))
        tod_cos = float(np.cos(2 * np.pi * t_od / 1440))

        for hname, (ti, dt_h, band) in targets.items():
            y = vals[ti]
            cols["g_now"].append(g_now)
            cols["g_prev"].append(g_prev)
            cols["gap_prev"].append(float(gap_prev))
            cols["g_prev2"].append(g_prev2)
            cols["gap_prev2"].append(float(gap_prev2))
            cols["roc_mgdl_min"].append(float(roc))
            cols["tw_mean_24h"].append(float(m24))
            cols["tw_mean_48h"].append(float(m48))
            cols["n_read_24h"].append(n24)
            cols["n_read_48h"].append(int(n_hist))
            cols["max_gap_48h"].append(gap48)
            cols["read_per_day_7d"].append(float(rpd7))
            cols["tod_sin"].append(tod_sin)
            cols["tod_cos"].append(tod_cos)
            cols["ins_u_0_2h"].append(u02)
            cols["ins_u_2_6h"].append(u26)
            cols["ins_u_6_12h"].append(u612)
            cols["ins_u_12_24h"].append(u1224)
            cols["ins_reg_0_6h"].append(reg06)
            cols["ins_long_0_6h"].append(long06)
            cols["iob_reg"].append(float(iobR_c[j]))
            cols["iob_long"].append(float(iobL_c[j]))
            cols["meal_0_1h"].append(meal01)
            cols["meal_1_3h"].append(meal13)
            cols["meal_3_6h"].append(meal36)
            cols["ex_0_2h"].append(ex02)
            cols["ex_2_12h"].append(ex212)
            cols["hypo_sym_0_12h"].append(0)          # D22: no symptom events
            cols["pt_med_hist"].append(float(pt_med_c[j]))
            cols["pt_std_hist"].append(float(pt_std_c[j]))
            cols["pt_hypo_rate_hist"].append(float(pt_hypo_c[j]))
            cols["pt_n_hist"].append(int(n_hist))
            keys["patient_id"].append(pid)
            keys["origin_ts"].append(glu_ts[j])
            keys["dt_next"].append(float(dt_h))
            keys["y"].append(float(y))
            keys["y_hypo"].append(int(y < 70))
            keys["y_severe"].append(int(y < 54))
            keys["horizon"].append(band if sparse_mode else hname)

    rows = {"cols": {k: np.asarray(v) for k, v in cols.items()},
            "keys": {k: np.asarray(v) for k, v in keys.items()}}
    return rows, drop_log


def _tw_from_prefix(P, ts_min, first_idx, j, t_min):
    """Carry-forward staircase mean over readings first_idx..j-1 (ends at t).

    P is the shifted prefix: P[i] = sum_{a=0}^{i-1} seg[a], so
    sum_{a=first_idx}^{j-1} seg[a] = P[j] - P[first_idx].
    """
    if first_idx >= j:
        return np.nan
    num = P[j] - P[first_idx]
    den = t_min - ts_min[first_idx]
    if den <= 0:
        return np.nan
    return float(num / den)


# ---------------------------------------------------------------- assembly
def build_external_windows(ds_name, patients, drop_log_all, sparse_mode=False, rng=None):
    """Iterate patients of one dataset and assemble the window table."""
    tol = TOL_BY_DS[ds_name]
    frames = []
    logs = []
    for pid, p in patients.items():
        p2 = dict(p)
        if not sparse_mode and p["ds"] == "hupa":
            p2["meal_ts_grouped"] = group_meal_events(p.get("meal_ts_raw"))
        else:
            p2["meal_ts_grouped"] = p.get("meal_ts_raw")
        rows, dlog = compute_windows_patient(pid, p2, tol_min=tol,
                                             sparse_mode=sparse_mode, rng=rng)
        logs.extend((pid, *d) for d in dlog)
        if rows is None or len(rows["keys"]["patient_id"]) == 0:
            continue
        df = pd.DataFrame(rows["cols"]).astype(np.float32)
        kd = pd.DataFrame(rows["keys"])
        kd["origin_ts"] = pd.to_datetime(kd["origin_ts"])
        frames.append(pd.concat([kd, df], axis=1))
    if not frames:
        return pd.DataFrame(), pd.DataFrame(logs,
            columns=["patient_id", "window_idx", "reason", "info"])
    w = pd.concat(frames, ignore_index=True)
    w["dataset"] = ds_name
    dl = pd.DataFrame(logs, columns=["patient_id", "window_idx", "reason", "info"])
    return w, dl


# ---------------------------------------------------------------- metrics helpers
def rmse(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    return float(np.sqrt(np.mean((y - p) ** 2)))


def mae(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    return float(np.mean(np.abs(y - p)))


def sens_spec(y, score, tau):
    y = np.asarray(y).astype(int)
    pred = (np.asarray(score) >= tau).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    sens = tp / (tp + fn) if (tp + fn) else float("nan")
    spec = tn / (tn + fp) if (tn + fp) else float("nan")
    return sens, spec
