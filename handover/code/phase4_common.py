#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
phase4_common.py — تعریف‌های مشترک و قفل‌شده‌ی فاز ۴ (ارزیابی بالینی و تفسیرپذیری).

این ماژول موتور Error Grid (Clarke + Parkes + ISO-تطبیقی + MARD) و توابع کمکی
آمار فاز ۴ را پیاده‌سازی می‌کند. منطق نواحی عیناً از منابع رسمی استخراج شده:

منابع (در گزارش فاز ۴ ذکر می‌شوند):
  [C1] Clarke WL et al., Diabetes Care 1987;10(5):622-628 — مرجع اصلی Clarke.
  [C2] پیاده‌سازی متن‌باز suetAndTie/ClarkeErrorGrid (MIT) — منطق قطعه‌ای استاندارد.
  [C3] بسته‌ی R «ega» v2.0.0 (Schmolze, CRAN, MIT) — منطق getClarkeZones/getParkesZones.
  [P1] Parkes JL et al., Diabetes Care 2000;23(8):1143-1148 — مرجع اصلی Parkes.
  [P2] Pfützner A et al., J Diabetes Sci Technol 2013;7(5):1275-1281 — مختصات دقیق Parkes (PMC3876371).
  [I1] ISO 15197:2013 — معیار دستگاه گلوکزمتر (تطبیق روی پیش‌بینی مدل، نه گواهی).

قواعد قفل‌شده (سند ۰۹):
  - هیچ ناحیه‌ی ساختگی ساخته نمی‌شود (گارد §۱).
  - test فقط ارزیابی تأییدی است؛ آستانه‌ی آلارم فقط روی train_cv.
  - همه‌ی اعداد از اجرای کد می‌آیند.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

# مسیر ریشه‌ی بسته (همان phase2_common)
BASE = Path("/home/z/my-project/work/handover")
OUT4 = BASE / "results" / "phase4"
OUT4.mkdir(parents=True, exist_ok=True)
SEED = 42

ZONE_LABELS = ["A", "B", "C", "D", "E"]
BANDS = ["short", "standard", "long"]


# =====================================================================
# ۱. Clarke Error Grid (منابع [C1], [C2], [C3])
# =====================================================================
def clarke_zone(ref, pred):
    """ناحیه‌ی Clarke برای جفت (ref, pred).

    ورودی می‌تواند اسکالر یا آرایه باشد. خروجی: 'A'..'E' (یا آرایه‌ای از آن‌ها).
    منطق قطعه‌ای از مرجع [C3] (بسته‌ی R ega) که با [C2] هم‌خوان است:
      ۱) zoneD: (ref<70 & 70<=test<180) یا (ref>240 & 70<=test<180)
      ۲) zoneC: (130<=ref<=180 & test<eq1) یا (ref>70 & test>180 & test>eq2)
         که eq1 = 1.4*(ref-130)، eq2 = ref+110
      ۳) zoneA: are<=20 یا (ref<70 & test<70)  [بعد از C، بخشی از A با C override]
      ۴) zoneE: (ref<=70 & test>=180) یا (ref>=180 & test<=70)
      ۵) بقیه = B
    ترتیب انتساب: D → C → A → E → B (همان R ega).
    """
    ref = np.asarray(ref, dtype=float)
    pred = np.asarray(pred, dtype=float)
    scalar = (ref.ndim == 0)
    ref = np.atleast_1d(ref)
    pred = np.atleast_1d(pred)

    are = np.abs(pred - ref) / np.where(ref == 0, np.nan, ref) * 100.0
    eq1 = (7.0 / 5.0) * (ref - 130.0)
    eq2 = ref + 110.0

    zones = np.array(["B"] * len(ref), dtype="<U1")

    test_D = (pred >= 70.0) & (pred < 180.0)
    zoneD = ((ref < 70.0) & test_D) | ((ref > 240.0) & test_D)
    zones[zoneD] = "D"

    zoneC = ((ref >= 130.0) & (ref <= 180.0) & (pred < eq1)) | \
            ((ref > 70.0) & (pred > 180.0) & (pred > eq2))
    zones[zoneC] = "C"

    zoneA = (are <= 20.0) | ((ref < 70.0) & (pred < 70.0))
    zones[zoneA] = "A"

    zoneE = ((ref <= 70.0) & (pred >= 180.0)) | \
            ((ref >= 180.0) & (pred <= 70.0))
    zones[zoneE] = "E"

    # بقیه B (پیش‌فرض)

    return zones[0] if scalar else zones


# =====================================================================
# ۲. Parkes (Consensus) Error Grid, Type 1 (منابع [P1], [P2], [C3])
# =====================================================================
def _line_through(x0, y0, xend, yend):
    """ضریب شیب خط عبوری از دو نقطه."""
    if xend == x0:
        raise ValueError("خط قائم — تابع غیرقابل‌اعمال")
    return (yend - y0) / (xend - x0)


def _endx(x0, y0, maxy, coef):
    """x نقطه‌ی پایان خط با y=maxy معلوم."""
    return (maxy - y0) / coef + x0


def _endy(x0, y0, maxx, coef):
    """y نقطه‌ی پایان خط با x=maxx معلوم."""
    return (maxx - x0) * coef + y0


def _point_in_polygon(px, py, poly):
    """آیا نقطه‌ی (px,py) داخل چندضلعی poly است؟ (الگوریتم ray-casting).

    poly = لیست [(x,y),...] با ترتیب (پادساعتگرد یا ساعتگرد).
    پیاده‌سازی استاندارد (matpath / matplotlib.path معادل).
    """
    n = len(poly)
    inside = False
    j = n - 1
    for i in range(n):
        xi, yi = poly[i]
        xj, yj = poly[j]
        if ((yi > py) != (yj > py)) and \
           (px < (xj - xi) * (py - yi) / ((yj - yi) + 1e-30) + xi):
            inside = not inside
        j = i
    return inside


def _build_parkes_type1_polygons(maxX, maxY):
    """ساخت چندضلعی‌های Parkes Type 1 با maxX/maxY وابسته به داده (همان R ega).

    هر چندضلعی لیستی از [(x,y),...] است (بسته).
    """
    n = 1  # واحد mg/dL
    ce = _line_through(35, 155, 50, 550)
    cdu = _line_through(80, 215, 125, 550)
    cdl = _line_through(250, 40, 550, 150)
    ccu = _line_through(70, 110, 260, 550)
    ccl = _line_through(260, 130, 550, 250)
    cbu = _line_through(280, 380, 430, 550)
    cbl = _line_through(385, 300, 550, 450)

    # E upper:  (0,150)-(35,155)-(endx, maxY)-(0,maxY)-(0,150)
    ex_e = _endx(35 / n, 155 / n, maxY, ce)
    poly_E = [(0, 150 / n), (35 / n, 155 / n), (ex_e, maxY), (0, maxY), (0, 150 / n)]

    # D lower:  (250,0)-(250,40)-(maxX, endy)-(maxX,0)-(250,0)
    ey_dl = _endy(410 / n, 110 / n, maxX, cdl)
    poly_DL = [(250 / n, 0), (250 / n, 40 / n), (maxX, ey_dl), (maxX, 0), (250 / n, 0)]

    # D upper:  (0,100)-(25,100)-(50,125)-(80,215)-(endx, maxY)-(0,maxY)-(0,100)
    ex_du = _endx(80 / n, 215 / n, maxY, cdu)
    poly_DU = [(0, 100 / n), (25 / n, 100 / n), (50 / n, 125 / n),
               (80 / n, 215 / n), (ex_du, maxY), (0, maxY), (0, 100 / n)]

    # C lower:  (120,0)-(120,30)-(260,130)-(maxX, endy)-(maxX,0)-(120,0)
    ey_cl = _endy(260 / n, 130 / n, maxX, ccl)
    poly_CL = [(120 / n, 0), (120 / n, 30 / n), (260 / n, 130 / n),
               (maxX, ey_cl), (maxX, 0), (120 / n, 0)]

    # C upper:  (0,60)-(30,60)-(50,80)-(70,110)-(endx, maxY)-(0,maxY)-(0,60)
    ex_cu = _endx(70 / n, 110 / n, maxY, ccu)
    poly_CU = [(0, 60 / n), (30 / n, 60 / n), (50 / n, 80 / n),
               (70 / n, 110 / n), (ex_cu, maxY), (0, maxY), (0, 60 / n)]

    # B lower:  (50,0)-(50,30)-(170,145)-(385,300)-(maxX, endy)-(maxX,0)-(50,0)
    ey_bl = _endy(385 / n, 300 / n, maxX, cbl)
    poly_BL = [(50 / n, 0), (50 / n, 30 / n), (170 / n, 145 / n),
               (385 / n, 300 / n), (maxX, ey_bl), (maxX, 0), (50 / n, 0)]

    # B upper:  (0,50)-(30,50)-(140,170)-(280,380)-(endx, maxY)-(0,maxY)-(0,50)
    ex_bu = _endx(280 / n, 380 / n, maxY, cbu)
    poly_BU = [(0, 50 / n), (30 / n, 50 / n), (140 / n, 170 / n),
               (280 / n, 380 / n), (ex_bu, maxY), (0, maxY), (0, 50 / n)]

    return {
        "E": poly_E,
        "DL": poly_DL, "DU": poly_DU,
        "CL": poly_CL, "CU": poly_CU,
        "BL": poly_BL, "BU": poly_BU,
    }


def parkes_zone(ref, pred, type_=1):
    """ناحیه‌ی Parkes (Consensus) برای جفت (ref, pred).

    منطق (از R ega getParkesZones): همه A پیش‌فرض؛ سپس ترتیب انتساب
    B → C → D → E (E آخرین override).
    """
    ref = np.asarray(ref, dtype=float)
    pred = np.asarray(pred, dtype=float)
    scalar = (ref.ndim == 0)
    ref = np.atleast_1d(ref)
    pred = np.atleast_1d(pred)
    n_pts = len(ref)

    maxX = max(float(np.max(ref)) + 20.0, 550.0)
    maxY = max(float(np.max(pred)) + 20.0, maxX, 550.0)
    polys = _build_parkes_type1_polygons(maxX, maxY)

    zones = np.array(["A"] * n_pts, dtype="<U1")

    # ترتیب انتساب: B (BL, BU) → C (CL, CU) → D (DL, DU) → E
    for key in ["BL", "BU"]:
        poly = polys[key]
        mask = np.array([_point_in_polygon(ref[i], pred[i], poly) for i in range(n_pts)])
        zones[mask] = "B"
    for key in ["CL", "CU"]:
        poly = polys[key]
        mask = np.array([_point_in_polygon(ref[i], pred[i], poly) for i in range(n_pts)])
        zones[mask] = "C"
    for key in ["DL", "DU"]:
        poly = polys[key]
        mask = np.array([_point_in_polygon(ref[i], pred[i], poly) for i in range(n_pts)])
        zones[mask] = "D"
    poly = polys["E"]
    mask = np.array([_point_in_polygon(ref[i], pred[i], poly) for i in range(n_pts)])
    zones[mask] = "E"

    return zones[0] if scalar else zones


# =====================================================================
# ۳. ISO 15197:2013 (تطبیقی) + MARD (منابع [I1])
# =====================================================================
def iso_15197_compliance(ref, pred):
    """سهم پیش‌بینی‌های درون معیار ISO 15197:2013 (تطبیقی).

    معیار: |pred-ref| <= 15 mg/dL برای ref<100؛ |pred-ref| <= 15% برای ref>=100.
    خروجی: (n_compliant, n_total, fraction). آستانه‌ی 95% = معیار «توافق».
    یادداشت: این تطبیق معیار دستگاه روی پیش‌بینی مدل است، نه گواهی.
    """
    ref = np.asarray(ref, dtype=float)
    pred = np.asarray(pred, dtype=float)
    err = np.abs(pred - ref)
    tol = np.where(ref < 100, 15.0, 0.15 * ref)
    compliant = err <= tol
    return int(compliant.sum()), int(len(ref)), float(compliant.mean())


def mard(ref, pred):
    """MARD = میانگین قدرمطلق خطای نسبی (٪).

    MARD = mean(|pred - ref| / ref) * 100. نقاط با ref=0 نادیده گرفته می‌شوند
    (در عمل گلوکز صفر وجود ندارد؛ محدوده‌ی مجاز [15,499]).
    """
    ref = np.asarray(ref, dtype=float)
    pred = np.asarray(pred, dtype=float)
    mask = ref > 0
    return float(np.mean(np.abs(pred[mask] - ref[mask]) / ref[mask]) * 100.0)


# =====================================================================
# ۴. گزارش کامل یک جفت (ref, pred)
# =====================================================================
def error_grid_report(ref, pred, label="model"):
    """گزارش کامل Error Grid برای یک جفت (ref, pred).

    خروجی dict با:
      - clarke: {A,B,C,D,E count + percent, A_pct, AB_pct}
      - parkes: {A,B,C,D,E count + percent, A_pct, AB_pct}
      - iso: {n_compliant, n_total, fraction}
      - mard: float
      - n: int
    """
    ref = np.asarray(ref, dtype=float)
    pred = np.asarray(pred, dtype=float)
    n = len(ref)

    cz = clarke_zone(ref, pred)
    pz = parkes_zone(ref, pred)

    def _zone_stats(zones):
        counts = {z: int((zones == z).sum()) for z in ZONE_LABELS}
        pcts = {z: counts[z] / n * 100.0 for z in ZONE_LABELS}
        return {
            "counts": counts,
            "percents": pcts,
            "A_pct": pcts["A"],
            "AB_pct": pcts["A"] + pcts["B"],
            "DE_pct": pcts["D"] + pcts["E"],
        }

    iso_n, iso_tot, iso_frac = iso_15197_compliance(ref, pred)

    return {
        "label": label,
        "n": int(n),
        "clarke": _zone_stats(cz),
        "parkes": _zone_stats(pz),
        "iso": {"n_compliant": iso_n, "n_total": iso_tot, "fraction": iso_frac},
        "mard": mard(ref, pred),
        # آرایه‌ی ناحیه‌ها برای تحلیل آماری (سطح بیمار/پنجره)
        "clarke_zones": cz.tolist(),
        "parkes_zones": pz.tolist(),
    }


# =====================================================================
# ۵. خودتستی اجباری (گام ۴.۱ — باید قبل از هر تحلیل پاس شود)
# =====================================================================
def run_selftest():
    """خودتستی نواحی EG با نقاط مرجع مستند.

    نقاط مرجع از مقالات اصلی + R ega + Tsue استخراج شده‌اند. هر نقطه ناحیه‌ی
    انتظاری روشنی دارد که باید با clarke_zone/parkes_zone هم‌خوان باشد.
    """
    # (ref, pred, clarke_expected, parkes_expected, note)
    # انتظارات از منطق مرجع R ega + Tsue (راستی‌آزمایی مرحله‌به‌مرحله).
    # توجه: Clarke و Parkes روی برخی نقاط ناحیه‌های متفاوتی می‌دهند — این تفاوت
    # شناخته‌شده‌ی بالینی است و خودش یک یافته‌ی آموزشی فاز ۴ است.
    cases = [
        # --- روی خط هم‌ترازی (عالی) ---
        (100, 100, "A", "A", "روی خط هم‌ترازی"),
        (200, 200, "A", "A", "روی خط هم‌ترازی"),
        (150, 152, "A", "A", "خطای ۱.۳٪ — داخل ۲۰٪"),
        # --- خطای نزدیک به مرز ۲۰٪ (Clarke) ---
        (100, 119, "A", "A", "خطای ۱۹٪ — داخل A"),
        (100, 121, "B", "A", "خطای ۲۱٪ — Clarke B، Parkes A (Parkes در ref≈100宽容‌تر)"),
        (100, 130, "B", "B", "خطای ۳۰٪ — هر دو B"),
        (100, 140, "B", "B", "خطای ۴۰٪ — B بالینی"),
        # --- هیپو واقعی و پیش‌بینی هم هیپو (هر دو A) ---
        (50, 55, "A", "A", "هیپو واقعی و پیش‌بینی <70 → A"),
        (60, 65, "A", "A", "هیپو واقعی و پیش‌بینی <70 → A"),
        # --- هیپو واقعی، پیش‌بینی نرمال: Clarke D، Parkes C (تفاوت شناخته‌شده) ---
        (40, 100, "D", "C", "هیپو واقعی، پیش‌بینی نرمال → Clarke D / Parkes C"),
        (50, 100, "D", "C", "هیپو واقعی، پیش‌بینی نرمال → Clarke D / Parkes C"),
        # --- هایپر واقعی، پیش‌بینی نرمال: Clarke D، Parkes C ---
        (250, 100, "D", "C", "هایپر واقعی (>240)، پیش‌بینی نرمال → Clarke D / Parkes C"),
        (350, 120, "D", "C", "هایپر واقعی، پیش‌بینی نرمال → Clarke D / Parkes C"),
        # --- بیش‌تصحیح (C در هر دو) ---
        (150, 350, "C", "C", "نرمال واقعی، پیش‌بینی هایپر → C (بیش‌تصحیح)"),
        (140, 300, "C", "C", "نرمال واقعی، پیش‌بینی هایپر → C"),
        # --- E در Clarke: هایپر واقعی، پیش‌بینی ≤70 ---
        (300, 60, "E", "D", "هایپر واقعی، پیش‌بینی ≤70 → Clarke E / Parkes D"),
        (200, 50, "E", "C", "هایپر واقعی، پیش‌بینی ≤70 → Clarke E / Parkes C"),
        # --- هایپر واقعی، پیش‌بینی نرمال (نه ≤70): Clarke D نه E ---
        (350, 100, "D", "C", "هایپر واقعی، پیش‌بینی نرمال (نه ≤70) → Clarke D / Parkes C"),
        # --- مرزهای بالا/پایین روی خط ---
        (550, 550, "A", "A", "مرز بالا روی خط"),
        (30, 30, "A", "A", "مرز پایین روی خط"),
    ]

    results = []
    n_pass = 0
    n_fail = 0
    for ref, pred, c_exp, p_exp, note in cases:
        c_got = clarke_zone(ref, pred)
        p_got = parkes_zone(ref, pred)
        c_ok = (c_got == c_exp)
        p_ok = (p_got == p_exp)
        ok = c_ok and p_ok
        if ok:
            n_pass += 1
        else:
            n_fail += 1
        results.append({
            "ref": ref, "pred": pred,
            "clarke_expected": c_exp, "clarke_got": c_got, "clarke_ok": c_ok,
            "parkes_expected": p_exp, "parkes_got": p_got, "parkes_ok": p_ok,
            "note": note, "pass": ok,
        })

    return {
        "n_cases": len(cases),
        "n_pass": n_pass,
        "n_fail": n_fail,
        "cases": results,
        "all_pass": (n_fail == 0),
    }


# =====================================================================
# ۶. توابع کمکی آمار (برای گام ۴.۲)
# =====================================================================
def per_patient_zone_fraction(ref, pred, pid, zone_letter):
    """سهم ناحیه‌ی zone_letter به‌ازای هر بیمار.

    خروجی: dict {pid: fraction_in_zone}.
    برای آزمون Wilcoxon/Friedman سطح بیمار.
    """
    ref = np.asarray(ref); pred = np.asarray(pred); pid = np.asarray(pid)
    zones = clarke_zone(ref, pred)
    out = {}
    for p in np.unique(pid):
        m = pid == p
        out[int(p)] = float((zones[m] == zone_letter).sum() / m.sum())
    return out


def write_json(obj, path):
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=str))
