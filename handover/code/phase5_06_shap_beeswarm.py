#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
phase5_06_shap_beeswarm.py — گام ۵.۰b-۲ (بدهی فاز ۴، بند ۴-ب داوری)

Produce the SHAP beeswarm figures for G and the hypo head that the phase-4
spec (§5, D20) requested but phase 4 did not generate (only bar plots).
The sampling is EXACTLY the phase-4 sampling (seed=42, same background /
eval sizes), so the beeswarm is consistent with the existing bar figures.

Outputs (into the phase-4 SHAP folders, completing them):
  results/phase4/shap_G/fig_shap_G_beeswarm.png
  results/phase4/shap_cls/fig_shap_cls_beeswarm.png
  results/phase5/shap_beeswarm_log.txt
"""
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import phase4_common as P4  # noqa: E402
import phase5_common as P5  # noqa: E402
from phase2_common import SEED  # noqa: E402
from phase2_meta_core import MetaContext  # noqa: E402
from phase3_common import load_locked_chromosomes, xsub_from_cols  # noqa: E402

LOG = P5.run_log_path("phase5_06_beeswarm.log")
open(LOG, "w").close()


def log(m):
    P5.log(m, LOG)


def main():
    import shap
    import xgboost as xgb
    import matplotlib
    matplotlib.use("Agg")
    fonts = P5.setup_persian_fonts()
    import matplotlib.pyplot as plt

    log(f"shap version: {shap.__version__} — نمونه‌گیری عیناً فاز ۴ (seed=42)")
    chroms = load_locked_chromosomes()

    def beeswarm(shap_vals, Xeval, feat_names, title, out_png):
        exp = shap.Explanation(values=shap_vals,
                               data=Xeval,
                               feature_names=feat_names)
        fig = plt.figure()
        shap.plots.beeswarm(exp, max_display=22, show=False, color_bar=True)
        plt.title(f"Beeswarm SHAP — {title}", fontsize=11)
        plt.tight_layout()
        fig.savefig(out_png, dpi=130, bbox_inches="tight")
        plt.close("all")
        log(f"  [ذخیره] {out_png}")

    # ---------------- G (reg) ----------------
    ctx = chroms["reg"]["ctx"]
    reg = chroms["reg"]
    rng = np.random.default_rng(SEED)
    n_test = min(1000, len(ctx.test_idx))
    n_train = min(2000, len(ctx.train_idx))
    test_sample = rng.choice(ctx.test_idx, n_test, replace=False)
    train_sample = rng.choice(ctx.train_idx, n_train, replace=False)
    sample_idx = np.concatenate([train_sample, test_sample])
    Xsub_g = xsub_from_cols(reg["cols"], ctx)
    Xbg = Xsub_g[train_sample]
    Xeval = Xsub_g[sample_idx]
    params = reg["params"]
    m_g = xgb.XGBRegressor(
        n_estimators=params["n_estimators"], max_depth=params["max_depth"],
        learning_rate=params["learning_rate"], subsample=params["subsample"],
        colsample_bytree=params["colsample_bytree"],
        min_child_weight=params["min_child_weight"],
        reg_lambda=params["reg_lambda"], objective="reg:squarederror",
        tree_method="hist", random_state=SEED, n_jobs=2)
    sw = ctx.sample_weights_g2 if reg["gap_strategy"] == 2 else None
    if sw is not None:
        m_g.fit(Xsub_g[ctx.train_idx], ctx.y_reg[ctx.train_idx],
                sample_weight=sw[ctx.train_idx])
    else:
        m_g.fit(Xsub_g[ctx.train_idx], ctx.y_reg[ctx.train_idx])
    expl = shap.TreeExplainer(m_g, data=Xbg, feature_perturbation="interventional")
    sv_g = expl.shap_values(Xeval, check_additivity=False)
    names_g = [ctx.feature_names[c] if isinstance(c, int) else c for c in reg["cols"]]
    out_g = P4.OUT4 / "shap_G" / "fig_shap_G_beeswarm.png"
    beeswarm(sv_g, Xeval, names_g, "مدل G (رگرسیون گلوکز)", out_g)

    # ---------------- hypo head (cls) ----------------
    ctx_c = chroms["cls"]["ctx"]
    cls = chroms["cls"]
    rng_c = np.random.default_rng(SEED)
    tr = np.where((ctx_c.w["split_role"] == "train_cv").values)[0]
    test_c = rng_c.choice(ctx_c.test_idx, min(1000, len(ctx_c.test_idx)), replace=False)
    train_c = rng_c.choice(tr, min(2000, len(tr)), replace=False)
    sample_c = np.concatenate([train_c, test_c])
    Xsub_c = xsub_from_cols(cls["cols"], ctx_c)
    Xbg_c = Xsub_c[train_c]
    Xeval_c = Xsub_c[sample_c]
    cp = cls["params"]
    m_c = xgb.XGBClassifier(
        n_estimators=cp["n_estimators"], max_depth=cp["max_depth"],
        learning_rate=cp["learning_rate"], subsample=cp["subsample"],
        colsample_bytree=cp["colsample_bytree"],
        min_child_weight=cp["min_child_weight"],
        reg_lambda=cp["reg_lambda"], objective="binary:logistic",
        tree_method="hist", random_state=SEED, n_jobs=2)
    swc = ctx_c.sample_weights_g2 if cls["gap_strategy"] == 2 else None
    if swc is not None:
        m_c.fit(Xsub_c[tr], ctx_c.y_cls[tr], sample_weight=swc[tr])
    else:
        m_c.fit(Xsub_c[tr], ctx_c.y_cls[tr])
    expl_c = shap.TreeExplainer(m_c, data=Xbg_c, feature_perturbation="interventional")
    sv_c = expl_c.shap_values(Xeval_c, check_additivity=False)
    names_c = [ctx_c.feature_names[c] if isinstance(c, int) else c for c in cls["cols"]]
    out_c = P4.OUT4 / "shap_cls" / "fig_shap_cls_beeswarm.png"
    beeswarm(sv_c, Xeval_c, names_c, "سر هیپو (طبقه‌بندی)", out_c)

    P5.write_json({"shap_version": shap.__version__,
                   "n_eval_G": int(len(sample_idx)),
                   "n_eval_cls": int(len(sample_c)),
                   "sampling": "identical to phase 4 (seed=42)",
                   "outputs": [str(out_g), str(out_c)]},
                  P5.OUT5 / "shap_beeswarm_summary.json")
    log("[پایان] بدهی beeswarm فاز ۴ کامل شد")
    return 0


if __name__ == "__main__":
    sys.exit(main())
