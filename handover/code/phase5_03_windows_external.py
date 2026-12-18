#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
phase5_03_windows_external.py — گام ۵.۳ (spec doc 12 §5, D23+D24+E4)

Build fixed-horizon windows (h30/h60) for both external datasets with the
exact phase-1 feature formulas + D22 domain mapping. Also produce the
distribution-shift report E4 (AIM'94 train_cv vs external, G's 22 features).

Outputs:
  results/phase5/external_windows_hupa.csv.gz
  results/phase5/external_windows_t1duom.csv.gz
  results/phase5/window_coverage_summary.json
  results/phase5/drop_log_hupa.csv / drop_log_t1duom.csv
  results/phase5/distribution_shift_report.csv + .json
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import phase5_common as P5  # noqa: E402

LOG = P5.run_log_path("phase5_03_windows.log")
open(LOG, "w").close()


def log(m):
    P5.log(m, LOG)


G_FEATS = ["gap_prev", "gap_prev2", "roc_mgdl_min", "tw_mean_24h", "tw_mean_48h",
           "g_now", "tod_sin", "tod_cos", "ins_u_2_6h", "ins_reg_0_6h",
           "ins_long_0_6h", "iob_long", "meal_3_6h", "hypo_sym_0_12h",
           "slot_post_lunch", "slot_post_supper", "slot_pre_breakfast",
           "slot_pre_lunch", "slot_pre_snack", "slot_pre_supper",
           "slot_unspecified", "dt_next"]


def main():
    summary = {}
    for ds in ("hupa", "t1duom"):
        log(f"=== {ds} ===")
        patients, logs = (P5.ingest_hupa() if ds == "hupa" else P5.ingest_t1duom())
        w, dlog = P5.build_external_windows(ds, patients, None)
        n_h30 = int((w["horizon"] == "h30").sum())
        n_h60 = int((w["horizon"] == "h60").sum())
        log(f"[{ds}] پنجره‌ها: h30={n_h30}, h60={n_h60} | بیماران با پنجره="
            f"{w['patient_id'].nunique()} | حذف لاگ‌شده={len(dlog)}")
        # save (float32 + gzip to keep size sane)
        w.to_csv(P5.OUT5 / f"external_windows_{ds}.csv.gz", index=False,
                 compression="gzip")
        dlog.to_csv(P5.OUT5 / f"drop_log_{ds}.csv", index=False)
        reason_counts = dlog["reason"].str.replace(r"_H(30|60)$", "", regex=True) \
            .value_counts().to_dict()
        summary[ds] = {
            "n_windows_h30": n_h30, "n_windows_h60": n_h60,
            "n_patients_with_windows": int(w["patient_id"].nunique()),
            "n_drop_log_rows": int(len(dlog)),
            "drop_reason_counts": {k: int(v) for k, v in reason_counts.items()},
            "hypo_rate_h30": float(w.loc[w["horizon"] == "h30", "y_hypo"].mean()),
            "hypo_rate_h60": float(w.loc[w["horizon"] == "h60", "y_hypo"].mean()),
            "mean_y_h30": float(w.loc[w["horizon"] == "h30", "y"].mean()),
            "mean_y_h60": float(w.loc[w["horizon"] == "h60", "y"].mean()),
            "file": f"external_windows_{ds}.csv.gz",
        }
        log(f"[{ds}] شیوع هیپو هدف: h30={summary[ds]['hypo_rate_h30']*100:.2f}٪ "
            f"h60={summary[ds]['hypo_rate_h60']*100:.2f}٪")

    # ---------------- E4: distribution shift report ----------------
    log("=== E4: گزارش شیفت توزیع ===")
    aim = pd.read_csv(P5.BASE / "data/processed/windows.csv", low_memory=False)
    aim = aim[aim["split_role"] == "train_cv"]
    shift_rows = []
    for f in G_FEATS:
        if f.startswith("slot_"):
            a = (aim["slot"] == f.replace("slot_", "")).astype(float)
        else:
            a = pd.to_numeric(aim[f], errors="coerce")
        a = a.dropna()
        for ds in ("hupa", "t1duom"):
            wds = pd.read_csv(P5.OUT5 / f"external_windows_{ds}.csv.gz",
                              usecols=lambda c: c in G_FEATS or c == "patient_id",
                              low_memory=False)
            if f.startswith("slot_"):
                b = pd.Series(np.zeros(len(wds)))  # placeholder, replaced below
            # slot dummies are not stored in windows files; rebuild by policy
            ext_vals = _external_feature_values(wds, f, ds)
            b = ext_vals.dropna()
            smd = (b.mean() - a.mean()) / np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2) \
                if len(b) and a.var(ddof=1) + b.var(ddof=1) > 0 else float("nan")
            shift_rows.append({
                "feature": f, "dataset": ds,
                "aim_mean": float(a.mean()), "ext_mean": float(b.mean()),
                "aim_p50": float(a.median()), "ext_p50": float(b.median()),
                "aim_p95": float(a.quantile(0.95)), "ext_p95": float(b.quantile(0.95)),
                "aim_std": float(a.std(ddof=1)), "ext_std": float(b.std(ddof=1)),
                "smd": float(smd),
                "ext_outside_aim_p95_share": float((b > a.quantile(0.95)).mean()),
            })
            log(f"  [{f} | {ds}] SMD={shift_rows[-1]['smd']:+.2f} "
                f"(AIM p50={a.median():.2f} vs EXT p50={b.median():.2f})")

    sdf = pd.DataFrame(shift_rows)
    sdf.to_csv(P5.OUT5 / "distribution_shift_report.csv", index=False)
    top = sdf.reindex(sdf["smd"].abs().sort_values(ascending=False).index)
    summary["top_shift_features"] = [
        {"feature": r.feature, "dataset": r.dataset, "smd": round(float(r.smd), 3)}
        for r in top.head(10).itertuples()]
    P5.write_json(summary, P5.OUT5 / "window_coverage_summary.json")
    log("[ذخیره] window_coverage_summary.json + distribution_shift_report.csv")
    return 0


def _external_feature_values(wds, feat, ds):
    """Reconstruct an external feature column for the shift report.

    slot dummies are fixed by policy D22 (all-unspecified), dt_next is the
    protocol constant; other features are stored columns.
    """
    if feat.startswith("slot_"):
        v = 1.0 if feat == "slot_unspecified" else 0.0
        return pd.Series(np.full(len(wds), v))
    if feat == "dt_next":
        return wds["dt_next"].astype(float)
    return pd.to_numeric(wds[feat], errors="coerce")


if __name__ == "__main__":
    sys.exit(main())
