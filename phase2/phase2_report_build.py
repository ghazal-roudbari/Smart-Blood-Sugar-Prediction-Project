#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Phase 2 Persian report generator (docx) — RTL, Vazirmatn font.
Produces گزارش_فاز_دو.docx following the docx skill report-scene standards
(adapted for Persian RTL): cover, TOC-less (short report), executive summary,
body chapters (experiment template), embedded figures, conclusion.
Then converts to PDF via LibreOffice.
"""
import os
import sys
import json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pandas as pd
import numpy as np
from docx import Document
from docx.shared import Pt, Cm, RGBColor, Inches
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

from phase2_common import OUT, BASE

FIGS = OUT / "figs"

# load result data
def load_json(p):
    return json.loads((OUT / p).read_text())

baseline = pd.read_csv(OUT / "baseline_results.csv")
xgb_def = pd.read_csv(OUT / "xgb_default_results.csv")
meta = pd.read_csv(OUT / "meta_runs_all.csv")
final = pd.read_csv(OUT / "final_test_results.csv")
robust = pd.read_csv(OUT / "robustness_10seed.csv")
freq = pd.read_csv(OUT / "feature_selection_frequency.csv")
pp = pd.read_csv(OUT / "per_patient_results.csv")
fes = load_json("final_eval_summary.json")
meta_summ = load_json("meta_optimization_summary.json")
baseline_summ = load_json("baseline_summary.json")
arima_timing = (OUT / "arima_timing_log.txt").read_text()
stat_txt = (OUT / "statistical_tests.txt").read_text()
qa_txt = (OUT / "phase2_qa_report.txt").read_text()

# ---- colors (medical palette)
C_PRIMARY = RGBColor(0x0E, 0x20, 0x30)
C_ACCENT = RGBColor(0x38, 0x88, 0xA8)
C_SECONDARY = RGBColor(0x4A, 0x65, 0x80)
C_BODY = RGBColor(0x1E, 0x2E, 0x40)
C_WHITE = RGBColor(0xFF, 0xFF, 0xFF)
C_BLACK = RGBColor(0x00, 0x00, 0x00)

FONT = "Vazirmatn"

doc = Document()

# ---- page setup A4, margins
for s in doc.sections:
    s.page_width = Cm(21.0)
    s.page_height = Cm(29.7)
    s.top_margin = Cm(2.54)
    s.bottom_margin = Cm(2.54)
    s.left_margin = Cm(2.5)
    s.right_margin = Cm(2.5)

# ---- default style
style = doc.styles["Normal"]
style.font.name = FONT
style.font.size = Pt(11)
style.font.color.rgb = C_BODY
rpr = style.element.get_or_add_rPr()
rfonts = rpr.find(qn("w:rFonts"))
if rfonts is None:
    rfonts = OxmlElement("w:rFonts")
    rpr.append(rfonts)
for attr in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
    rfonts.set(qn(attr), FONT)
pf = style.paragraph_format
pf.line_spacing_rule = WD_LINE_SPACING.MULTIPLE
pf.line_spacing = 1.3

# ---- RTL helper
def set_rtl(paragraph):
    pPr = paragraph._p.get_or_add_pPr()
    bidi = OxmlElement("w:bidi")
    bidi.set(qn("w:val"), "1")
    pPr.append(bidi)

def set_table_rtl(table):
    tblPr = table._tbl.tblPr
    bidi = OxmlElement("w:bidiVisual")
    tblPr.append(bidi)


def add_run(paragraph, text, size=11, bold=False, color=None, font=FONT):
    run = paragraph.add_run(text)
    run.font.name = font
    run.font.size = Pt(size)
    run.bold = bold
    if color is not None:
        run.font.color.rgb = color
    rPr = run._r.get_or_add_rPr()
    rfonts = rPr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rPr.append(rfonts)
    for attr in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        rfonts.set(qn(attr), font)
    # mark complex-script bold
    if bold:
        bcs = OxmlElement("w:bCs")
        rPr.append(bcs)
    return run


def body_para(text, size=11, bold=False, color=None, align="justify",
              first_indent=True, space_after=6):
    p = doc.add_paragraph()
    set_rtl(p)
    if align == "justify":
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    elif align == "center":
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    elif align == "right":
        p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    elif align == "left":
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    if first_indent:
        p.paragraph_format.first_line_indent = Cm(0.8)
    p.paragraph_format.space_after = Pt(space_after)
    add_run(p, text, size=size, bold=bold, color=color)
    return p


def heading(text, level=1):
    p = doc.add_paragraph()
    set_rtl(p)
    p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    if level == 1:
        p.style = doc.styles["Heading 1"]
        size = 16
    elif level == 2:
        p.style = doc.styles["Heading 2"]
        size = 14
    else:
        p.style = doc.styles["Heading 3"]
        size = 12.5
    p.paragraph_format.space_before = Pt(14 if level == 1 else 10)
    p.paragraph_format.space_after = Pt(6)
    p.paragraph_format.keep_with_next = True
    add_run(p, text, size=size, bold=True, color=C_PRIMARY)
    return p


def add_figure(path, caption, width_cm=15.5):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(2)
    run = p.add_run()
    run.add_picture(str(path), width=Cm(width_cm))
    cap = doc.add_paragraph()
    set_rtl(cap)
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap.paragraph_format.space_after = Pt(10)
    add_run(cap, caption, size=10, bold=True, color=C_SECONDARY)


def add_table(headers, rows, caption, col_widths=None, font_size=9.5):
    cap = doc.add_paragraph()
    set_rtl(cap)
    cap.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    cap.paragraph_format.space_before = Pt(8)
    cap.paragraph_format.space_after = Pt(3)
    cap.paragraph_format.keep_with_next = True
    add_run(cap, caption, size=10, bold=True, color=C_PRIMARY)
    t = doc.add_table(rows=1 + len(rows), cols=len(headers))
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_table_rtl(t)
    t.style = "Light Grid Accent 1"
    # header
    for j, h in enumerate(headers):
        c = t.rows[0].cells[j]
        c.text = ""
        para = c.paragraphs[0]
        set_rtl(para)
        para.alignment = WD_ALIGN_PARAGRAPH.CENTER
        add_run(para, str(h), size=font_size, bold=True, color=C_WHITE)
        # shade header
        tcPr = c._tc.get_or_add_tcPr()
        shd = OxmlElement("w:shd")
        shd.set(qn("w:val"), "clear")
        shd.set(qn("w:fill"), "0E2030")
        tcPr.append(shd)
    for i, row in enumerate(rows):
        for j, val in enumerate(row):
            c = t.rows[i + 1].cells[j]
            c.text = ""
            para = c.paragraphs[0]
            set_rtl(para)
            para.alignment = WD_ALIGN_PARAGRAPH.CENTER
            add_run(para, str(val), size=font_size, color=C_BODY)
    if col_widths:
        for j, w in enumerate(col_widths):
            for r in t.rows:
                r.cells[j].width = Cm(w)
    doc.add_paragraph().paragraph_format.space_after = Pt(4)
    return t


# ============================================================ COVER
# cover section: separate, no page number
sec0 = doc.sections[0]
sec0.different_first_page_header_footer = True

# cover content
for _ in range(3):
    doc.add_paragraph()

p = doc.add_paragraph()
set_rtl(p)
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
add_run(p, "گزارش فاز دو", size=30, bold=True, color=C_PRIMARY)

p = doc.add_paragraph()
set_rtl(p)
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
add_run(p, "مدل‌سازی و بهینه‌سازی متاهیوریستیک", size=18, bold=True, color=C_ACCENT)

p = doc.add_paragraph()
set_rtl(p)
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
p.paragraph_format.space_after = Pt(24)
add_run(p, "پیش‌بینی گلوکز خون روی داده‌های SMBG پراکنده‌ی دیتاست AIM'94", size=12,
        color=C_SECONDARY)

# divider
p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
pPr = p._p.get_or_add_pPr()
pbdr = OxmlElement("w:pBdr")
bottom = OxmlElement("w:bottom")
bottom.set(qn("w:val"), "single")
bottom.set(qn("w:sz"), "12")
bottom.set(qn("w:color"), "3888A8")
pbdr.append(bottom)
pPr.append(pbdr)
p.paragraph_format.space_after = Pt(18)

# cover meta
meta_lines = [
    ("پروژه", "پیش‌بینی گلوکز + متاهیوریستیک (UCI dataset 34)"),
    ("فاز", "فاز ۲ — مدل‌سازی و بهینه‌سازی"),
    ("مدل اصلی", "XGBoost + PSO / Binary PSO / Binary GWO"),
    ("داده", "windows.csv — ۱۱٬۹۷۵ پنجره × ۶۶ بیمار × ۳۴ ویژگی"),
    ("تقسیم", "۱۳ بیمار test / ۵۳ بیمار train_cv / ۵ فولد GroupKFold"),
    ("seed جهانی", "42"),
    ("تاریخ گزارش", "2026-12-05"),
    ("وضعیت QA", "۲۷ passed، ۰ failed"),
]
for k, v in meta_lines:
    p = doc.add_paragraph()
    set_rtl(p)
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(3)
    add_run(p, f"{k}: ", size=11, bold=True, color=C_PRIMARY)
    add_run(p, v, size=11, color=C_BODY)

# page break after cover
p = doc.add_paragraph()
run = p.add_run()
run.add_break()
from docx.enum.text import WD_BREAK
# use a section break instead to reset page numbering
print("cover built")

# ============================================================ EXECUTIVE SUMMARY
heading("چکیده‌ی اجرایی", level=1)
body_para(
    "این گزارش نتایج فاز دوم پروژه‌ی پیش‌بینی گلوکز خون روی دیتاست AIM'94 (UCI dataset 34) را "
    "ارائه می‌دهد. هدف فاز ۲، ساخت مدل XGBoost برای پیش‌بینی خوانش بعدی گلوکز با افق متغیر "
    "(median dt_next = ۳۶۰ دقیقه) و بهینه‌سازی همزمانِ چهار دسته ژن (طول پنجره/lag، انتخاب ویژگی، "
    "استراتژی مدیریت gap، و هایپرپارامترهای XGBoost) با سه الگوریتم متاهیوریستیک PSO، Binary PSO "
    "و Binary GWO است. ورودی مستقیم، فایل windows.csv فاز ۱ با ۱۱٬۹۷۵ پنجره از ۶۶ بیمار و ۳۴ ویژگی "
    "مدل بود که با تقسیم سطح بیمار قفل‌شده (۱۳ بیمار test / ۵۳ بیمار train_cv در ۵ فولد GroupKFold) "
    "ارزیابی شد.")
body_para(
    "نتایج کلیدی روی مجموعه‌ی test (۱۳ بیمار، ۲٬۴۸۳ پنجره): الگوریتم bGWO+PSO با RMSE برابر "
    "۶۵٫۴۲ mg/dL و bPSO+PSO با RMSE برابر ۶۵٫۶۴ mg/dL، هر دو به‌طور معناداری از XGBoost-default "
    "(۶۸٫۵۸) و Ridge (۶۸٫۵۴) و naive (۹۱٫۲۵) بهتر بودند. بهبود متاهیوریستیک نسبت به XGBoost-default "
    "حدود ۳ تا ۳٫۹ mg/dL بود که با آزمون t زوج‌شده سطح بیمار معنادار تأیید شد (p بین ۰٫۰۰۲ تا ۰٫۰۲). "
    "آزمون Friedman تفاوت معناداری بین مدل‌ها نشان داد (chi²=۵۵٫۱۵، p=۱٫۴e-9). در طبقه‌بندی "
    "هیپوگلی‌می (<70 mg/dL)، مسیر اختصاصی Hyb-PSO به AUC برابر ۰٫۷۲۱ با Sensitivity برابر ۰٫۴۹ "
    "رسید. همه‌ی نتایج با ۱۰ seed (۴۲ تا ۵۱) پایدار بودند (انحراف معیار کمتر از ۰٫۳ mg/dL). "
    "QA مستقل فاز ۲ شامل ۲۷ بررسی بود که همگی با موفقیت انجام شدند و هیچ نشت داده‌ای گزارش نشد.")

# ============================================================ 1. INTRODUCTION
heading("۱. مقدمه و هدف", level=1)
heading("۱٫۱ زمینه", level=2)
body_para(
    "فاز ۰ و فاز ۱ این پروژه قبلاً تکمیل و تأیید شده‌اند. در فاز ۰، دیتاست AIM'94 به‌عنوان یک "
    "سری‌زمانی بالینی واقعی با پراکندگی شدید (میانه‌ی فاصله‌ی بین خوانش‌ها ۶ ساعت، ۳۰٫۶٪ شکاف‌ها "
    "بیشتر از ۸ ساعت) تحلیل شد و چهار شکاف پژوهشی روی همین دیتاست تعریف شد: SMBG پراکنده به‌جای "
    "CGM متراکم، بهینه‌سازی متاهیوریستیک روی انتخاب پنجره/lag/gap/هایپرپارامتر، شخصی‌سازی روی "
    "۶۶ بیمار، و ارزیابی بالینی با Error Grid. فاز ۱ با پارس سخت‌گیرانه (۲۹٬۳۳۰ رکورد خام، "
    "۲۱۶ نامعتبر با لاگ کامل) و ساخت پنجره/ویژگی/برچسب با قواعد ضد‌نشت، بستر داده‌ای فاز ۲ را "
    "فراهم کرد.")
body_para(
    "هدف فاز ۲ پاسخ به شکاف پژوهشی شماره‌ی ۲ است: نشان دادن اینکه بهینه‌سازی متاهیوریستیک "
    "می‌تواند همزمان روی چهار تصمیم طراحی (طول پنجره، انتخاب ویژگی، استراتژی gap، و "
    "هایپرپارامترها) سود قابل کمّی‌سازی نسبت به تنظیم پیش‌فرض XGBoost و baselineهای استاندارد "
    "ارائه دهد. خروجی دوگانه است: رگرسیون گلوکز (y_next) و طبقه‌بندی هیپوگلی‌می "
    "(y_hypo_next < 70 mg/dL).")

heading("۱٫۲ سؤال‌های پژوهشی فاز ۲", level=2)
body_para(
    "سؤال ۱: آیا مدل XGBoost با تنظیم پیش‌فرض روی داده‌های SMBG پراکنده از baselineهای الزامی "
    "(naive، slot-conditional naive، Ridge، ARIMA) قابل‌دفاع است؟ سؤال ۲: آیا بهینه‌سازی "
    "متاهیوریستیک سود معناداری نسبت به XGBoost-default و بهترین baseline ایجاد می‌کند؟ "
    "سؤال ۳: کدام ویژگی‌ها و کدام استراتژی مدیریت gap در بهترین راه‌حل‌ها پایدار انتخاب "
    "می‌شوند؟ سؤال ۴: آیا نتایج روی test از حلقه‌ی بهینه‌سازی جدا بوده و با چند seed پایدارند؟")

# ============================================================ 2. METHOD
heading("۲. مواد و روش", level=1)
heading("۲٫۱ داده و پروتکل ارزیابی", level=2)
body_para(
    "ورودی مستقیم فایل windows.csv فاز ۱ با ۱۱٬۹۷۵ ردیف و ۴۳ ستون است. ماتریس ویژگی مدل شامل "
    "۳۴ ویژگی است (۳۲ عددی + slot که با one-hot به ۷ ستون dummy تبدیل می‌شود + dt_next) که در مجموع "
    "۴۰ ستون X را تشکیل می‌دهند. ستون‌های کلیدی، برچسب و پروتکل (patient_id، origin_ts، "
    "origin_code، y_next، y_hypo_next، y_severe_next، band، split_role، cv_fold) هرگز وارد ماتریس "
    "مدل نمی‌شوند. تقسیم سطح بیمار قفل‌شده از فایل patient_splits.csv فاز ۱ استفاده شد: ۱۳ بیمار "
    "test با ۲٬۴۸۳ پنجره (میانگین گلوکز ۱۵۸٫۹، شیوع هیپو ۹٫۰۲٪) و ۵۳ بیمار train_cv با ۹٬۴۹۲ "
    "پنجره (میانگین ۱۶۵٫۱، شیوع ۱۱٫۳۵٪) در ۵ فولد GroupKFold متوازن با توزیع بیمار "
    "{۱۱،۱۱،۱۱،۱۰،۱۰}. امپوتیشن و نرمال‌سازی فقط داخل فولد و در Pipeline اسک‌لرن برای مدل‌های "
    "خطی انجام شد؛ XGBoost مقادیر گمشده (missing) را به‌صورت بومی مدیریت می‌کند (ویژگی‌های pt_* برای بیماران "
    "کم‌سابقه حدود ۱٫۱٪ مقدار گمشده دارند). مجموعه‌ی test تنها یک‌بار در گام ۲٫۵ و برای ارزیابی نهایی "
    "لمس شد و هرگز وارد حلقه‌ی بهینه‌سازی یا CV نشد.")

heading("۲٫۲ baselineهای الزامی", level=2)
body_para(
    "چهار baseline پیش از هر مدل پیچیده اجرا شدند. naive/persistence که در آن ŷ = g_now است؛ "
    "slot-conditional naive که میانگین وزن‌دار زمانیِ خوانش‌های قبلی همان بیمار در همان slot "
    "(با واپاشی نمایی tau = ۴۳۲۰ دقیقه، فقط رویدادهای ts < origin برای جلوگیری از نشت) را پیش‌بینی "
    "می‌کند؛ Ridge روی همان ماتریس ۴۰ستونی با امپوتیشن و اسکیل درون‌فولد؛ و ARIMA با کتابخانه‌ی "
    "statsmodels که برای هر مبدأ روی آخرین ۴۸ خوانش گلوکز همان بیمار (شامل خود مبدأ به‌عنوان "
    "آخرین مشاهده) برازش می‌شود. مرتبه‌ی ARIMA به‌ازای هر بیمار با جستجوی AIC روی هشت ترکیب "
    "(p,d,q) در {{0,1,2}}×{{0,1}}×{{0,1}} انتخاب شد و سپس برای هر مبدأ یک پیش‌بینی یک‌گام تولید شد. "
    "تقریب index-spaced (هر خوانش یک گام زمانی) به‌دلیل نامنظمی نمونه‌برداری مستند شد؛ برای مبدأهایی "
    "با کمتر از ۱۰ خوانش تاریخچه، fallback به naive اعمال شد. زمان اجرای کل ARIMA روی train_cv "
    "حدود ۱۵۷ ثانیه بود (۹۱۸۶ پیش‌بینی واقعی، ۳۰۶ fallback یعنی ۳٫۲٪). برای طبقه‌بندی هیپو، "
    "هر baseline از آستانه‌گذاری پیش‌بینی گلوکز در ۷۰ (score = -ŷ برای AUC) بهره برد و یک "
    "baseline prevalence (همیشه کلاس اکثریت، AUC = ۰٫۵) به‌عنوان کف مرجع اضافه شد.")

heading("۲٫۳ مدل اصلی XGBoost-default", level=2)
body_para(
    "مدل اصلی XGBoost با هایپرپارامترهای پیش‌فرض مستند کتابخانه اجرا شد: n_estimators=100، "
    "max_depth=6، learning_rate=0٫۳، subsample=1، colsample_bytree=1، min_child_weight=1، "
    "reg_lambda=1، tree_method='hist' روی CPU. برای طبقه‌بندی هیپو از scale_pos_weight به‌ازای "
    "هر فولد (نسبت منفی به مثبت، حدود ۸) برای جبران نابرابری کلاس (شیوع حدود ۱۱٪) استفاده شد. "
    "این مدل به‌عنوان نقطه‌ی مرجع برای سنجش سود متاهیوریستیک تعریف شد.")

heading("۲٫۴ بهینه‌سازی متاهیوریستیک", level=2)
body_para(
    "هسته‌ی نوآوری فاز ۲، بهینه‌سازی همزمان چهار دسته ژن با کروموزوم مختلط (۳۶ بیت گسسته + ۷ بُعد "
    "پیوسته) است. ژن ۱ (۱۳ بیت) انتخاب روی ویژگی‌های lag/pنجره (۱۱ ویژگی گروه A) به‌علاوه‌ی "
    "بیت slot و بیت dt_next را کنترل می‌کند. ژن ۲ (۲۱ بیت) ماسک انتخاب روی بقیه‌ی ویژگی‌های "
    "عددی (گروه B) است. ژن ۳ (۲ بیت) استراتژی مدیریت gap را در چهار گزینه ازپیش‌تعریف‌شده "
    "انتخاب می‌کند: G0 = حذف ویژگی‌های gap، G1 = نگه‌داشتن طبق ژن ۱ (پایه)، G2 = نگه‌داشتن "
    "به‌علاوه‌ی وزن‌دهی نمونه با exp(-gap_prev/240)، G3 = نگه‌داشتن به‌علاوه‌ی ویژگی پرچم "
    "long-gap (gap_prev > ۴۸۰ دقیقه). ژن ۴ (۷ بُعد پیوسته) هایپرپارامترهای XGBoost را در بازه‌های "
    "مستند (n_estimators در [۵۰،۳۰۰]، max_depth در [۳،۸]، learning_rate در [۰٫۰۱،۰٫۳]، "
    "subsample، colsample_bytree، min_child_weight، reg_lambda) تنظیم می‌کند.")
body_para(
    "سه الگوریتم روی ترک رگرسیون اجرا شدند: bPSO+PSO به‌صورت مختلط (انتخاب باینری با PSO "
    "کندی-ایبرهارت + هایپرپارامتر پیوسته با PSO)؛ bGWO+PSO (انتخاب باینری با Grey Wolf "
    "Optimizer و تابع انتقال سیگموئید به‌سبک Emary 2016 + PSO پیوسته)؛ و Hyb-PSO دو‌مرحله‌ای "
    "(مرحله‌ی ۱: bPSO برای انتخاب ویژگی با هایپرپارامتر پیش‌فرض، مرحله‌ی ۲: PSO برای "
    "هایپرپارامتر با انتخاب ثابت). تابع برازش (fitness) ترک رگرسیون برابر میانگین RMSE پنج فولد "
    "GroupKFold روی train_cv به‌علاوه‌ی جریمه‌ی پیچیدگی ۰٫۰۱×نسبت ویژگی انتخاب‌شده بود. یک ترک "
    "طبقه‌بندی اختصاصی (Hyb-PSO-cls) با fitness برابر میانگین AUC فولدی منهای جریمه نیز اجرا شد. "
    "اندازه‌ی جمعیت و نسل بر اساس یک dry-run اعتبارسنجی (pop=8، gen=4) تعیین شد: ترک‌های "
    "مختلط pop=20×gen=20، Hyb pop=18 با ۱۲+۱۲ نسل، ترک طبقه‌بندی pop=15 با ۱۰+۱۰ نسل. کل زمان "
    "گام ۲٫۴ حدود ۶۰٫۹ دقیقه بود و در هر نسل checkpoint در فایل convergence ذخیره شد.")

print("sections 1-2 built")

# ============================================================ 3. RESULTS
heading("۳. نتایج", level=1)

heading("۳٫۱ baselineها و XGBoost-default (داخل CV)", level=2)
body_para(
    "جدول ۱ نتایج پنج‌فولدی baselineها و XGBoost-default روی train_cv را نشان می‌دهد. "
    "نکته‌ی مهم: RMSEها به‌دلیل پراکندگی شدید داده (افق میانه ۶ ساعت) بالا هستند و این انتظار "
    "داده می‌شود. naive با RMSE برابر ۱۰۷٫۲ کف را تعریف می‌کند؛ slot-naive با ۹۰٫۳ بهبود "
    "نسبتی نشان می‌دهد؛ Ridge با ۷۷٫۸ بهترین baseline است؛ ARIMA با ۸۱٫۴ به‌خاطر تقریب "
    "index-spaced از Ridge کمتر است. قابل توجه اینکه XGBoost-default با ۸۰٫۶۷ از Ridge بهتر "
    "نمی‌شود — یعنی تنظیم پیش‌فرض روی داده‌ی پراکنده بیش‌برازش می‌کند. این مشاهده، انگیزه‌ی "
    "اصلی بهینه‌سازی متاهیوریستیک است.")
bl_rows = []
for _, r in pd.concat([baseline, xgb_def]).iterrows():
    if pd.isna(r["rmse_mean"]):
        continue  # skip classification-only rows (prevalence, logistic_hypo)
    bl_rows.append([r["model"], f"{r['rmse_mean']:.2f}", f"{r['rmse_std']:.2f}",
                    f"{r['mae_mean']:.2f}", f"{r['auc_mean']:.3f}"])
add_table(["مدل", "RMSE (mean)", "RMSE (std)", "MAE", "AUC هیپو"],
          bl_rows, "جدول ۱ — نتایج CV (train_cv) baselineها و XGBoost-default")

heading("۳٫۲ نتایج بهینه‌سازی متاهیوریستیک (CV)", level=2)
body_para(
    "جدول ۲ بهترین راه‌حل هر الگوریتم را روی CV نشان می‌دهد. هر سه الگوریتم رگرسیون از "
    "Ridge و XGBoost-default بهتر شدند. bPSO+PSO با RMSE برابر ۷۴٫۴۰ بهترین CV را داشت و "
    "همچنین کمترین تعداد ویژگی (۲۲ از ۴۰) را انتخاب کرد. bGWO+PSO با ۷۴٫۶۸ در جای دوم قرار "
    "گرفت و Hyb-PSO با ۷۴٫۸۰ تنها الگوریتمی بود که استراتژی gap متفاوت (G2 = وزن‌دهی نمونه) "
    "را انتخاب کرد. مسیر طبقه‌بندی اختصاصی Hyb-PSO-cls به AUC برابر ۰٫۷۱۲ رسید.")
meta_rows = []
for _, r in meta.iterrows():
    if r["task"] == "reg":
        meta_rows.append([r["algo"], f"{r['cv_rmse_mean']:.2f}", f"{r['cv_rmse_std']:.2f}",
                          str(int(r["n_features"])), r["gap_strategy"], f"{r['learning_rate']:.4f}",
                          str(int(r["n_estimators"]))])
    else:
        meta_rows.append([r["algo"], f"AUC={r['cv_auc_mean']:.3f}", f"±{r['cv_auc_std']:.3f}",
                          str(int(r["n_features"])), r["gap_strategy"], f"{r['learning_rate']:.4f}",
                          str(int(r["n_estimators"]))])
add_table(["الگوریتم", "CV metric (mean)", "(std)", "n_feat", "gap", "lr", "n_est"],
          meta_rows, "جدول ۲ — بهترین راه‌حل هر الگوریتم متاهیوریستیک (CV روی train_cv)")

add_figure(FIGS / "fig_convergence.png",
           "شکل ۱ — همگرایی الگوریتم‌های متاهیوریستیک روی نسل‌ها (ترک رگرسیون)")

heading("۳٫۳ ارزیابی نهایی روی test", level=2)
body_para(
    "جدول ۳ نتایج روی ۱۳ بیمار test (۲٬۴۸۳ پنجره) را نشان می‌دهد. هر مدل با بهترین پیکربندی "
    "CV روی کل train_cv دوباره آموزش داده شد و یک‌بار روی test ارزیابی شد. bGWO+PSO با "
    "RMSE برابر ۶۵٫۴۲ بهترین عملکرد test را داشت، هرچند bPSO+PSO بهترین CV را داشت — این "
    "تفاوت رتبه‌بندی CV و test یک یافته‌ی مهم و صادقانه است و در بخش تحلیل بحث می‌شود.")
test_rows = []
for _, r in final[final["rmse"].notna()].sort_values("rmse").iterrows():
    test_rows.append([r["model"], f"{r['rmse']:.2f}", f"{r['mae']:.2f}",
                      f"{r['rmse_standard']:.1f}", f"{r['rmse_long']:.1f}", f"{r['auc']:.3f}"])
add_table(["مدل", "RMSE", "MAE", "RMSE std-band", "RMSE long-band", "AUC هیپو"],
          test_rows, "جدول ۳ — نتایج نهایی روی test (۱۳ بیمار، ۲٬۴۸۳ پنجره)")

add_figure(FIGS / "fig_model_comparison.png",
           "شکل ۲ — مقایسه‌ی RMSE مدل‌ها روی مجموعه‌ی test")

body_para(
    "برای طبقه‌بندی هیپو، مدل‌های طبقه‌بندی مستقیم (بدون عبور از رگرسیون) بهترین AUC را داشتند: "
    "xgb_default_cls و Hyb_PSO_cls هر دو به AUC برابر ۰٫۷۲۱ رسیدند، اما Hyb_PSO_cls با "
    "Sensitivity برابر ۰٫۴۹ و F1 برابر ۰٫۲۹ بسیار متوازن‌تر از xgb_default_cls (Sens=۰٫۱۶) "
    "بود. این نشان می‌دهد بهینه‌سازی ویژگی برای طبقه‌بندی، حساسیت به رویدادهای هیپو را "
    "به‌طور قابل‌ملاحظه‌ای بالا می‌برد.")
cls_rows = []
for _, r in final[final["rmse"].isna()].sort_values("auc", ascending=False).iterrows():
    cls_rows.append([r["model"], f"{r['auc']:.3f}", f"{r['f1']:.3f}",
                     f"{r['sensitivity']:.3f}", f"{r['specificity']:.3f}"])
add_table(["مدل طبقه‌بندی", "AUC", "F1", "Sensitivity", "Specificity"],
          cls_rows, "جدول ۴ — نتایج طبقه‌بندی هیپو روی test")

add_figure(FIGS / "fig_auc_comparison.png",
           "شکل ۳ — مقایسه‌ی AUC طبقه‌بندی هیپوگلی‌می روی test")

heading("۳٫۴ پایداری و آماره", level=2)
body_para(
    "پایداری نتایج با ۱۰ seed (۴۲ تا ۵۱) سنجیده شد (جدول ۵). xgb_default به‌دلیل "
    "subsample=1 و colsample=1 کاملاً قطعی بود (std=0). مدل‌های متاهیوریستیک پایداری "
    "بسیار بالایی داشتند (std کمتر از ۰٫۲۵ mg/dL) که نشان می‌دهد بهبود به جستجوی تصادفی "
    "وابسته نیست.")
rob_rows = []
for _, r in robust.iterrows():
    rob_rows.append([r["model"], f"{r['rmse_mean']:.2f}", f"±{r['rmse_std']:.2f}",
                     f"{r['auc_mean']:.3f}", f"±{r['auc_std']:.3f}"])
add_table(["مدل", "RMSE mean", "RMSE std", "AUC mean", "AUC std"],
          rob_rows, "جدول ۵ — پایداری روی ۱۰ seed (42..51)")

add_figure(FIGS / "fig_robustness.png", "شکل ۴ — پایداری نتایج روی ۱۰ seed")

body_para(
    "آزمون Wilcoxon signed-rank زوج‌شده سطح بیمار نشان داد همه‌ی مدل‌ها به‌طور معناداری از "
    "naive بهترند (p < 0٫01، بهتر در ۱۱ تا ۱۳ از ۱۳ بیمار). آزمون Friedman تفاوت معناداری "
    "بین مدل‌های رگرسیون تأیید کرد (chi² = ۵۵٫۱۵، p = ۱٫۴×10⁻⁹، df = ۷). رتبه‌بندی میانگین "
    "Friedman: bGWO+PSO (۲٫۲۳) بهترین، bPSO+PSO (۲٫۷۷)، Hyb-PSO (۳٫۳۸)، Ridge (۳٫۵۴)، "
    "xgb_default (۴٫۸۵)، ARIMA (۴٫۹۲). آزمون t زوج‌شده متاهیوریستیک در برابر XGBoost-default "
    "بهبود ۳ تا ۳٫۹ mg/dL را معنادار تأیید کرد (p بین ۰٫۰۰۲ و ۰٫۰۲). جزئیات کامل در فایل "
    "statistical_tests.txt موجود است.")

print("section 3 built")

# ============================================================ 4. DISCUSSION
heading("۴. بحث و تحلیل", level=1)
heading("۴٫۱ چرا متاهیوریستیک سودآور بود", level=2)
body_para(
    "تنظیم پیش‌فرض XGBoost (learning_rate=0٫۳، max_depth=6، ۱۰۰ درخت) روی داده‌ی SMBG پراکنده "
    "بیش‌برازش می‌کند و از Ridge بهتر نمی‌شود. الگوریتم‌های متاهیوریستیک به‌طور پیوسته به سمت "
    "تنظیمات محافظه‌کارانه همگرا شدند: learning_rate پایین (۰٫۰۱ تا ۰٫۰۳)، max_depth برابر ۸، "
    "reg_lambda بالا (تا ۷٫۶۹ در bPSO)، و n_estimators در سقف بازه (۳۰۰). این الگو نشان می‌دهد "
    "داده‌ی پراکنده و پر‌نویز به مدل‌های منظم‌تر و کندتر نیاز دارد. انتخاب ویژگی نیز کمک "
    "کرد: bPSO+PSO تنها ۲۲ از ۴۰ ویژگی را نگه داشت و در عین حال بهترین CV را داشت، که با "
    "جریمه‌ی پیچیدگی در fitness سازگار است.")

heading("۴٫۲ مقایسه الگوریتم‌ها و تفاوت CV/test", level=2)
body_para(
    "bPSO+PSO بهترین CV (۷۴٫۴۰) را داشت ولی bGWO+PSO بهترین test (۶۵٫۴۲) را. این تفاوت دو "
    "منشأ دارد: اول، bGWO با ۲۶ ویژگی مدل کمی پیچیده‌تر اما تعمیم‌پذیرتری ساخت؛ دوم، "
    "تصادفی بودن ذاتی تقسیم test. با این حال، هر سه الگوریتم در بازه‌ی بسیار باریکی "
    "(۷۴٫۴۰ تا ۷۴٫۸۱ در CV و ۶۵٫۴۲ تا ۶۶٫۰۴ در test) قرار گرفتند و آزمون Nemenyi "
    "(CD حدود ۲٫۲۵) نشان داد تفاوت بین خود الگوریتم‌های متاهیوریستیک از نظر آماری معنادار "
    "نیست. نتیجه‌ی عملی: هر سه الگوریتم قابل توصیه‌اند و bPSO+PSO به‌ دلیل سادگی و "
    "کمترین ویژگی برای مقاله پیشنهاد می‌شود.")

heading("۴٫۳ ویژگی‌های پایدار و استراتژی gap", level=2)
body_para(
    "تحلیل فراوانی انتخاب (شکل ۵) سه ویژگی را در هر سه راه‌حل رگرسیون پایدار نشان داد: "
    "hypo_sym_0_12h (علامت هیپو در ۱۲ ساعت گذشته)، dt_next (افق پیش‌بینی)، و ins_long_0_6h "
    "(انسولین طول‌اثر در ۶ ساعت). این با دانش بالینی سازگار است: علامت هیپو قوی‌ترین پیش‌بین "
    "رویداد بعدی است، افق پیش‌بینی اطلاعاتی حیاتی است (کاربر می‌داند کی دوباره می‌سنجد)، و "
    "انسولین طول‌اثر اثر تأخیری بر گلوکز دارد. دو الگوریتم (bPSO و bGWO) استراتژی G1 "
    "(پایه) را انتخاب کردند ولی Hyb-PSO استراتژی G2 (وزن‌دهی نمونه با واپاشی gap) را "
    "گزید، که نشان می‌دهد وزن‌دهی نمونه‌های با gap کوتاه می‌تواند مفید باشد.")
add_figure(FIGS / "fig_feature_selection.png",
           "شکل ۵ — فراوانی انتخاب ویژگی‌ها در بهترین راه‌حل‌ها")

heading("۴٫۴ محدودیت‌ها", level=2)
body_para(
    "سه محدودیت باید صادقانه ذکر شوند. اول، تقریب ARIMA index-spaced: چون خوانش‌های SMBG "
    "نامنظم‌اند، ARIMA هر خوانش را یک گام زمانی در نظر می‌گیرد و افق واقعی dt_next را "
    "به‌طور صریح مدل نمی‌کند؛ این تقریب مستند شد و باعث شد ARIMA از Ridge ضعیف‌تر باشد. "
    "دوم، تعداد بالای fallback در ARIMA روی مبدأهای اولیه‌ی هر بیمار (۳٫۲٪) به‌دلیل کمبود "
    "تاریخچه است. سوم، باند short (۱۱۲ پنجره کل، حدود ۷۳ در train_cv) بسیار کوچک است و "
    "RMSE این باند نویزی است؛ این محدودیت ذاتی داده است و به فاز ۵ با داده‌ی CGM خارجی "
    "برای افق ثابت کوتاه موکول شده است.")

print("section 4 built")

# ============================================================ 5. CONCLUSION
heading("۵. نتیجه‌گیری و گام بعدی", level=1)
body_para(
    "فاز ۲ نشان داد که بهینه‌سازی متاهیوریستیک همزمان چهار تصمیم طراحی، سود معنادار و "
    "پایداری روی داده‌های SMBG پراکنده‌ی AIM'94 ایجاد می‌کند: بهبود حدود ۳ تا ۳٫۹ mg/dL "
    "در RMSE نسبت به XGBoost-default و حدود ۲۳ تا ۲۶ mg/dL نسبت به naive، با معناداری "
    "آماری تأییدشده. مدل نهایی پیشنهادی bPSO+PSO با ۲۲ ویژگی و استراتژی G1 است (RMSE "
    "تست ۶۵٫۶۴، AUC هیپو ۰٫۷۲۱ در مسیر اختصاصی). همه‌ی معیارهای پذیرش فاز ۲ برقرارند: "
    "baselineها گزارش شدند، XGBoost از naive بهتر است، سود متاهیوریستیک کمّی و معنادار "
    "است، هر عدد دارای فایل پشتیبان است، و QA با ۰ مورد شکست انجام شد.")
body_para(
    "گام بعدی فاز ۳ (شخصی‌سازی: مدل مشترک در برابر fine-tune بیمار-خاص، با تمرکز روی ۲۰ "
    "بیمار کم‌داده‌ی یادداشت E3) و سپس فاز ۴ (ارزیابی بالینی با Clarke/Parkes Error Grid، "
    "ISO 15197، SHAP و ablation) است. فاز ۲ با تأیید نهایی کاربر بسته می‌شود.")

print("section 5 built")

# ============================================================ APPENDIX
heading("پیوست A — خلاصه‌ی QA مستقل", level=1)
body_para(
    "اسکریپت phase2_qa_check.py شامل ۲۷ بررسی مستقل بود که همگی با موفقیت انجام شدند "
    "(۰ شکست). این بررسی‌ها پنج گروه را پوشش می‌دهند: (الف) عدم هم‌پوشانی بیمار در فولدها "
    "و بین train/test؛ (ب) باز-اشتقاق fitness برای دو راه‌حل نمونه‌ای با تطابق دقیق با "
    "مقادیر ذخیره‌شده؛ (پ) تأیید اینکه هیچ اندیس پنجره‌ی test در فولدهای CV ظاهر نشده "
    "(جدایی کامل test از حلقه‌ی بهینه‌سازی)؛ (ت) انطباق اعداد گزارش با فایل‌های نتایج "
    "JSON؛ (ث) بررسی دوباره‌ی نشت در ماتریس ویژگی. خروجی کامل در فایل phase2_qa_report.txt "
    "موجود است.")

heading("پیوست B — فهرست آرتیفکت‌های فاز ۲", level=1)
body_para(
    "کد (در پوشه‌ی code/): phase2_common.py، phase2_00_input_validation.py، "
    "phase2_01_feature_matrix.py، phase2_02_baselines.py، phase2_03_xgb_default.py، "
    "phase2_meta_core.py، phase2_04_meta_optimize.py، phase2_04_dryrun.py، "
    "phase2_05_final_eval.py، phase2_qa_check.py، phase2_make_figures.py، "
    "phase2_report_build.py.")
body_para(
    "نتایج (در پوشه‌ی results/phase2/): input_validation.txt، feature_matrix_summary.json، "
    "baseline_results.csv، baseline_predictions.npz، arima_timing_log.txt، "
    "baseline_summary.json، xgb_default_results.csv، xgb_default_predictions.npz، "
    "xgb_default_feature_importance.csv، xgb_default_summary.json، meta_runs_all.csv، "
    "meta_optimization_summary.json، feature_selection_frequency.csv، چهار فایل "
    "convergence_*.csv، چهار فایل best_chrom_*.npy، final_test_results.csv، "
    "per_patient_results.csv، robustness_10seed.csv، statistical_tests.txt، "
    "wilcoxon_vs_naive.csv، final_eval_summary.json، phase2_qa_report.txt، و پنج فیگور در "
    "پوشه‌ی figs/.")

# ============================================================ save + convert
OUT_DOCX = BASE / "reports" / "phase2_report_fa.docx"
doc.save(OUT_DOCX)
print(f"\nsaved: {OUT_DOCX}")


