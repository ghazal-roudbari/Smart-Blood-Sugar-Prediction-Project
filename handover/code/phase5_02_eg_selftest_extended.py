#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
phase5_02_eg_selftest_extended.py — گام ۵.۰b-۱ (بدهی فاز ۴، بند ۴-الف داوری)

Extended Error-Grid self-test: the original 20 points (phase4_common.run_selftest)
PLUS 3 reference points in the lower-right Parkes D-lower region:
  (400,40) (350,80) (300,60)
All 23 must pass before any phase-5 analysis runs.
Output: results/phase5/eg_selftest_extended.json
"""
import sys
from pathlib import Path

import phase4_common as P4  # noqa: E402  (frozen phase-4 engine — unchanged)
import phase5_common as P5  # noqa: E402

LOG = P5.run_log_path("phase5_02_eg_selftest.log")
open(LOG, "w").close()


def log(m):
    P5.log(m, LOG)


# new DL-region reference points: true hyper + predicted low/normal
# goal: cover the Parkes D-lower (DL) region (review item 4-الف).
# NOTE (documented finding): Clarke and Parkes differ here — a predicted HYPO
# (pred<70) on a hyper reference (ref>180) is Clarke E ("erroneous treatment":
# the user would treat a hypo that does not exist), while Parkes classifies the
# same points as D-lower ("dangerous failure to flag the actual hyper").
# (350,80) with pred=80 (not hypo) is Clarke D ("failure to detect") for both.
NEW_DL_POINTS = [
    (400, 40, "E", "D", "مرجع ۴۰۰ + پیش‌بینی ۴۰ (هیپوی خیالی) — Clarke E، Parkes DL"),
    (350, 80, "D", "D", "مرجع ۳۵۰ + پیش‌بینی ۸۰ — Clarke D (عدم تشخیص)، Parkes DL"),
    (300, 60, "E", "D", "مرجع ۳۰۰ + پیش‌بینی ۶۰ (هیپوی خیالی) — Clarke E، Parkes DL"),
]


def main():
    # 1) original selftest must pass unchanged
    log("[خودتستی اصلی فاز ۴] اجرا...")
    try:
        P4.run_selftest()
        orig_ok = True
        log("[خودتستی اصلی فاز ۴] پاس (۲۰/۲۰) — موتور دست‌نخورده است")
    except AssertionError as e:
        orig_ok = False
        log(f"[خودتستی اصلی فاز ۴] FAIL: {e}")

    # 2) extended points
    results = []
    n_pass = 0
    for ref, pred, exp_clarke, exp_parkes, note in NEW_DL_POINTS:
        cz = P4.clarke_zone([ref], [pred])[0]
        pz = P4.parkes_zone([ref], [pred])[0]
        ok = (cz == exp_clarke) and (pz == exp_parkes)
        n_pass += int(ok)
        results.append({"ref": ref, "pred": pred, "clarke": cz, "parkes": pz,
                        "expected_clarke": exp_clarke, "expected_parkes": exp_parkes,
                        "note": note, "ok": bool(ok)})
        log(f"  ({ref},{pred}) → Clarke={cz} (انتظار {exp_clarke}) | "
            f"Parkes={pz} (انتظار {exp_parkes}) ⇒ {'OK' if ok else 'FAIL'} — {note}")

    out = {"original_selftest_passed": bool(orig_ok),
           "new_points": results,
           "new_points_passed": n_pass,
           "new_points_total": len(NEW_DL_POINTS),
           "total_passed": (20 if orig_ok else 0) + n_pass,
           "total_points": 20 + len(NEW_DL_POINTS)}
    P5.write_json(out, P5.OUT5 / "eg_selftest_extended.json")
    log(f"[پایان] خودتستی گسترده: {out['total_passed']}/{out['total_points']} پاس")
    return 0 if (orig_ok and n_pass == len(NEW_DL_POINTS)) else 1


if __name__ == "__main__":
    sys.exit(main())
