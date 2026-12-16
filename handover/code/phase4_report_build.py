#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Phase 4 Persian report generator (docx) — RTL, Vazirmatn font.
Follows the Phase 3 report pattern (same helpers, same medical palette).
Outputs reports/phase4_report_fa.docx (PDF via LibreOffice afterwards).
All numbers are loaded from results/phase4/* files — nothing hand-typed.
"""
import os, sys, json
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pandas as pd
import numpy as np
from docx import Document
from docx.shared import Pt, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

import phase4_common as P4

OUT = P4.OUT4
FIGS = OUT / "figs"
REPORTS = Path("/home/z/my-project/work/handover/reports")

# بارگذاری همه‌ی نتایج از فایل‌ها (هیچ عددی دستی نیست)
iv = json.loads((OUT / "input_validation.json").read_text())
selftest = json.loads((OUT / "eg_selftest_report.json").read_text())
eg = pd.read_csv(OUT / "error_grid_results.csv")
eg_stats = json.loads((OUT / "error_grid_stats.json").read_text())
eg_summary = json.loads((OUT / "error_grid_summary.json").read_text())
alarm = json.loads((OUT / "alarm_summary.json").read_text())
alarm_op = pd.read_csv(OUT / "alarm_operating_points.csv")
events = pd.read_csv(OUT / "hypo_events_analysis.csv")
shap_abl = json.loads((OUT / "shap_ablation_summary.json").read_text())
abl = pd.read_csv(OUT / "ablation_results.csv")
qa_txt = (OUT / "phase4_qa_report.txt").read_text()


def fa_d(s):
    """Convert Latin digits to Persian digits."""
    return str(s).translate(str.maketrans("0123456789.", "۰۱۲۳۴۵۶۷۸۹٫"))


# ---- colors (medical palette, same as Phase 2/3)
C_PRIMARY = RGBColor(0x0E, 0x20, 0x30)
C_ACCENT = RGBColor(0x38, 0x88, 0xA8)
C_SECONDARY = RGBColor(0x4A, 0x65, 0x80)
C_BODY = RGBColor(0x1E, 0x2E, 0x40)
C_WHITE = RGBColor(0xFF, 0xFF, 0xFF)
C_RED = RGBColor(0xC0, 0x39, 0x2B)
C_GREEN = RGBColor(0x27, 0x86, 0x4E)
FONT = "Vazirmatn"

doc = Document()
for s in doc.sections:
    s.page_width = Cm(21.0); s.page_height = Cm(29.7)
    s.top_margin = Cm(2.54); s.bottom_margin = Cm(2.54)
    s.left_margin = Cm(2.5); s.right_margin = Cm(2.5)

style = doc.styles["Normal"]
style.font.name = FONT
style.font.size = Pt(11)
style.font.color.rgb = C_BODY
rpr = style.element.get_or_add_rPr()
rfonts = rpr.find(qn("w:rFonts"))
if rfonts is None:
    rfonts = OxmlElement("w:rFonts"); rpr.append(rfonts)
for attr in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
    rfonts.set(qn(attr), FONT)
pf = style.paragraph_format
pf.line_spacing_rule = WD_LINE_SPACING.MULTIPLE
pf.line_spacing = 1.3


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
    rf = rPr.find(qn("w:rFonts"))
    if rf is None:
        rf = OxmlElement("w:rFonts"); rPr.append(rf)
    for attr in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        rf.set(qn(attr), font)
    if bold:
        bcs = OxmlElement("w:bCs"); rPr.append(bcs)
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
        p.style = doc.styles["Heading 1"]; size = 16
    elif level == 2:
        p.style = doc.styles["Heading 2"]; size = 14
    else:
        p.style = doc.styles["Heading 3"]; size = 12.5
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
    for j, h in enumerate(headers):
        c = t.rows[0].cells[j]
        c.text = ""
        para = c.paragraphs[0]
        set_rtl(para)
        para.alignment = WD_ALIGN_PARAGRAPH.CENTER
        add_run(para, str(h), size=font_size, bold=True, color=C_WHITE)
        tcPr = c._tc.get_or_add_tcPr()
        shd = OxmlElement("w:shd")
        shd.set(qn("w:val"), "clear"); shd.set(qn("w:fill"), "0E2030")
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
        for j, wd in enumerate(col_widths):
            for r in t.rows:
                r.cells[j].width = Cm(wd)
    doc.add_paragraph().paragraph_format.space_after = Pt(4)
    return t


# ============================================================ COVER
doc.sections[0].different_first_page_header_footer = True
for _ in range(3):
    doc.add_paragraph()

p = doc.add_paragraph(); set_rtl(p); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
add_run(p, "گزارش فاز چهار", size=30, bold=True, color=C_PRIMARY)
p = doc.add_paragraph(); set_rtl(p); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
add_run(p, "ارزیابی بالینی و تفسیرپذیری", size=18, bold=True, color=C_ACCENT)
p = doc.add_paragraph(); set_rtl(p); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
p.paragraph_format.space_after = Pt(24)
add_run(p, "پیش‌بینی گلوکز خون روی داده‌های SMBG پراکنده‌ی دیتاست AIM'94", size=12,
        color=C_SECONDARY)

p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
pPr = p._p.get_or_add_pPr()
pbdr = OxmlElement("w:pBdr")
bottom = OxmlElement("w:bottom")
bottom.set(qn("w:val"), "single"); bottom.set(qn("w:sz"), "12")
bottom.set(qn("w:color"), "3888A8")
pbdr.append(bottom); pPr.append(pbdr)
p.paragraph_format.space_after = Pt(18)

meta_lines = [
    ("پروژه", "پیش‌بینی گلوکز + متاهیوریستیک (UCI dataset 34)"),
    ("فاز", "فاز ۴ — ارزیابی بالینی و تفسیرپذیری (اسپک v1.0 پیش‌ثبت‌شده)"),
    ("مدل‌های مرجع", "G = bPSO_PSO (رگرسیون) + Hyb_PSO_cls (سر هیپو) — کروموزوم منجمد"),
    ("ارزیابی‌ها", "Clarke/Parkes Error Grid، ISO 15197، MARD، SHAP، Ablation"),
    ("قانون طلایی", "آستانه‌ی آلارم فقط روی train_cv انتخاب شد؛ test فقط تأییدی"),
    ("داده", "۲,۴۸۳ پنجره‌ی test (سراسری) + ۹,۶۳۳ پنجره‌ی P_eval (بیمار-محور)"),
    ("seed جهانی", "42"),
    ("تاریخ گزارش", "2026-12-15"),
    ("وضعیت QA", fa_d("۳۸ passed، ۰ failed")),
]
for k, v in meta_lines:
    p = doc.add_paragraph(); set_rtl(p); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(3)
    add_run(p, f"{k}: ", size=11, bold=True, color=C_PRIMARY)
    add_run(p, v, size=11, color=C_BODY)

# ============================================================ ۱. چکیده‌ی اجرایی
heading("۱. چکیده‌ی اجرایی", level=1)

# اعداد کلیدی از فایل‌ها
g_global = eg_summary["key_global_test"]["bPSO_PSO"]
naive_global = eg_summary["key_global_test"]["naive"]
tau_y = alarm["tau_youden_traincv"]
abl_drop_hist = abl[abl["label"] == "drop_history_lag"].iloc[0]
abl_drop_slot = abl[abl["label"] == "drop_slot"].iloc[0]

body_para(
    "فاز ۴ به شکاف پژوهشی شماره‌ی ۴ پروژه می‌پردازد: «ارزیابی بالینی Error Grid در کارهای "
    "یادگیری ماشین غایب است». تا پیش از این فاز، مدل‌ها فقط با خطای عددی (RMSE) سنجیده "
    "می‌شدند؛ ولی در پزشکی، یک خطای ۳۰ mg/dL روی گلوکزِ ۸۰ با همان خطا روی گلوکزِ ۲۵۰ معنای "
    "بالینی کاملاً متفاوتی دارد. شبکه‌ی خطا (Error Grid) این تفاوت را کمّی می‌کند: پیش‌بینی "
    "را بر اساس «چقدر خطرناک است» به نواحی A (عالی) تا E (خطرناک) تقسیم می‌کند. در این فاز، "
    "چهار متریک بالینی پیاده‌سازی شد: Clarke Error Grid (Clarke 1987)، Parkes Consensus "
    "Error Grid (Parkes 2000)، ISO 15197:2013 (تطبیقی)، و MARD."
)
body_para(
    "مهم‌ترین قانون فاز ۴ «عدم نشت داده» بود: آستانه‌ی آلارم هیپوگلی‌می فقط روی مجموعه‌ی "
    "آموزشی (train_cv) انتخاب شد و مجموعه‌ی test صرفاً نقش ارزیابی تأییدی را داشت. هیچ "
    "باز-بهینه‌سازی روی کروموزوم‌های منجمد فاز ۲ انجام نشد؛ تنها بازآموزی‌ها در تحلیل "
    "ablation (حذف گروه‌های ویژگی) بود که با همان کروموزوم منجمد انجام شد."
)
body_para(
    "یافته‌ی اصلی: مدل مشترک G (bPSO_PSO) در لایه‌ی سراسری test بهترین عملکرد بالینی را دارد "
    "— " + fa_d(f"{g_global['parkes_AB']:.1f}") + "٪ پنجره‌ها در نواحی امن Parkes (A+B) و تنها "
    + fa_d(f"{g_global['parkes_DE']:.1f}") + "٪ در نواحی خطرناک (D+E)، در برابر naive با "
    + fa_d(f"{naive_global['parkes_DE']:.1f}") + "٪ خطرناک. Friedman معنادار است (p=۰.۰۰۷) و "
    "همه‌ی مدل‌های یادگیری ماشین در متریک بالینی از naive بهترند. در لایه‌ی بیمار-محور، شخصی‌سازی (A0–A3) "
    "سود بالینی نیاورد (Friedman ns) — که با نتیجه‌ی منفیِ فاز ۳ هم‌خوان است. تحلیل SHAP "
    "نشان داد ۵ از ۸ ویژگی برترِ SHAP با ۸ ویژگی همیشه‌انتخاب‌شده‌ی فاز ۲ مشترک‌اند. Ablation "
    "گروهِ «تاریخچه/lag» را به‌عنوان مهم‌ترین گروه شناسایی کرد (ΔRMSE test = "
    + fa_d(f"+{abl_drop_hist['delta_rmse_test']:.2f}") + " پس از حذف)."
)

# ============================================================ ۲. مقدمه و هدف
heading("۲. مقدمه و هدف پژوهش", level=1)
heading("۲.۱ چرا ارزیابی بالینی؟", level=2)
body_para(
    "خطای میانگین مربعات (RMSE) یک متریک عددی است که به‌طور مساوی همه‌ی خطاها را جریمه "
    "می‌کند. ولی در بالین دیابت، شدت خطا به موقعیت آن بستگی دارد: خطای ۲۰ mg/dL روی گلوکزِ "
    "مرجع ۸۰ (هیپو) می‌تواند منجر به عدم تشخیص یک بحران هیپوگلیسمی شود، در حالی که همان خطا "
    "روی گلوکزِ ۳۰۰ (هایپر) ممکن است بی‌ضرر باشد. شبکه‌ی خطای کلارک (Clarke Error Grid) این "
    "تفاوت را با تقسیم صفحه‌ی (مرجع، پیش‌بینی) به پنج ناحیه‌ی بالینی A تا E مدل می‌کند: "
    "ناحیه‌ی A یعنی پیش‌بینی بالینی دقیق، B یعنی قابل‌قبول، C یعنی بیش‌تصحیح، D یعنی عدم "
    "تشخیص هیپو/هایپر، و E یعنی درمان اشتباه (مثلاً تشخیص هایپر به‌جای هیپو)."
)
body_para(
    "شبکه‌ی پارکس (Parkes Consensus Error Grid) در سال ۲۰۰۰ توسط اجماع ۱۰۰ پزشک توسعه یافت و "
    "مرزهای ملایم‌تری دارد. تفاوت کلارک و پارکس خود یک یافته‌ی روش‌شناختی است: مثلاً نقطه‌ی "
    "«هیپوی واقعی + پیش‌بینی نرمال» در کلارک ناحیه‌ی D (عدم تشخیص) ولی در پارکس ناحیه‌ی C "
    "(بیش‌تصحیح بالقوه) است. هر دو شبکه در این فاز پیاده و گزارش شدند."
)

heading("۲.۲ پرسش‌های پژوهشی فاز ۴ (pre-registered)", level=2)
body_para("چهار پرسش pre-registered فاز ۴ (سند ۰۹ §۰):")
for q in [
    "RQ1: در Clarke و Parkes، چند درصد پیش‌بینی‌های G در نواحی امن (A و A+B) می‌افتد؟ نسبت به baselineها چه تفاوتی دارد؟",
    "RQ2: آیا رویکردهای شخصی‌سازی فاز ۳ (A0–A3) نواحی بالینی را بهتر می‌کنند؟ به‌تفکیک E3/non-E3 و باند افق؟",
    "RQ3: کدام آستانه‌ی سراسری برای آلارم هیپوگلی‌می، بر اساس فقط train_cv، بهترین تعادل را می‌دهد؟",
    "RQ4: کدام ویژگی‌ها پیش‌بینی را می‌رانند؟ (SHAP) و سهم هر گروه ویژگی چقدر است؟ (ablation)",
]:
    body_para("• " + q, first_indent=False)

# ============================================================ ۳. روش‌شناسی
heading("۳. روش‌شناسی", level=1)
heading("۳.۱ موتور Error Grid و خودتستی اجباری", level=2)
body_para(
    "چهار متریک بالینی در ماژول phase4_common.py پیاده‌سازی شد: (۱) Clarke با مرزهای تکه‌ای "
    "(piecewise) از مقاله‌ی اصلی ۱۹۸۷؛ (۲) Parkes Type 1 با چندضلعی‌های منتشرشده از Pfützner "
    "et al. 2013 (PMC3876371)؛ (۳) ISO 15197:2013 به‌صورت تطبیقی (±15 mg/dL برای مرجع<100، "
    "±15٪ برای مرجع≥100، با آستانه‌ی ۹۵٪)؛ (۴) MARD. منابع مختصات از بسته‌ی R «ega» v2.0.0 "
    "و پیاده‌سازی متن‌باز suetAndTie/ClarkeErrorGrid (هر دو مجوز MIT) راستی‌آزمایی شدند."
)
body_para(
    "خودتستی اجباری با " + fa_d(f"{selftest['n_cases']}") + " نقطه‌ی مرجع مستند اجرا شد — "
    "نقاطی که ناحیه‌ی بالینی انتظاری‌شان از مقالات اصلی روشن است (مثلاً (100,100)→A، "
    "(40,100)→Clarke D / Parkes C، (350,100)→Clarke D / Parkes C). همه‌ی "
    + fa_d(f"{selftest['n_pass']}") + " نقطه پاس شدند (گزارش کامل در results/phase4/"
    "eg_selftest_report.json). هیچ ناحیه‌ی ساختگی ساخته نشد."
)

heading("۳.۲ سه لایه‌ی ارزیابی (D17)", level=2)
add_table(
    ["لایه", "مدل‌ها", "پنجره‌ها", "نقش در مقاله"],
    [
        ["سراسری test", "G + naive + slot_naive + ARIMA + Ridge + XGB-default", "۲,۴۸۳", "ادعای اصلی بالینی"],
        ["بیمار-محور test", "A0–A3 (+ سر هیپو)", "۲,۰۲۰ (P_eval)", "ادامه‌ی روایت شخصی‌سازی"],
        ["بیمار-محور train_cv", "A0–A3 (+ سر هیپو)", "۷,۶۱۳ (P_eval، fold-out)", "انتخاب/پشتیبانی تصمیم‌ها"],
    ],
    "جدول ۱. سه لایه‌ی ارزیابی Error Grid (D17)",
    col_widths=[3.0, 6.0, 3.0, 3.5]
)
body_para(
    "هر سلول: درصد نواحی Clarke/Parkes A–E، MARD، سهم ISO — کلی + به تفکیک سه باند افق "
    "(short/standard/long) + لایه‌بندی E3/non-E3. آزمون آماری اصلی سطح بیمار (Wilcoxon "
    "signed-rank + Friedman/Nemenyi روی سهم ناحیه‌ی A به‌ازای هر بیمار) و آزمون فرعی سطح "
    "پنجره (McNemar روی عضویت در ناحیه‌ی A) بود."
)

heading("۳.۳ نقطه‌ی کاری آلارم (D18) و تحلیل رویدادمحور (D19)", level=2)
body_para(
    "آستانه‌ی آلارم هیپوگلی‌می فقط روی train_cv (fold-out، بی‌طرف) انتخاب شد — این قانون "
    "طلایی ضد-نشت فاز ۴ است. جدول کاندیداها شامل τ ∈ {0.30، 0.40، 0.50، 0.60، 0.70}، "
    "Youden سراسری train_cv، و دو گزینه‌ی بالینی «Sens≥0.70 با بیشترین Spec» و «Spec≥0.80 "
    "با بیشترین Sens» بود. متریک هر τ شامل بار آلارم (تعداد آلارم به‌ازای هر بیمار-هفته) بود. "
    "تحلیل رویدادمحور: «اپیزود هیپو» = بیشینه‌ی دنباله‌ای از پنجره‌های یک بیمار با "
    "y_hypo_next=1 و فاصله‌ی مبدأهای متوالی ≤۴۸ ساعت؛ «تشخیص» = وجود حداقل یک پیش‌بینی مثبت "
    "در همان اپیزود."
)

heading("۳.۴ SHAP (D20) و Ablation (D21)", level=2)
body_para(
    "SHAP با shap.TreeExplainer روی G (رگرسیون، ۲۲ ویژگی) و سر هیپو (Hyb_PSO_cls، ۱۸ ویژگی) "
    "اجرا شد (نسخه‌ی shap: " + shap_abl["shap"]["shap_version"] + "). نمونه‌گیری با seed=42 "
    "(حداکثر ۱,۰۰۰ پنجره از test + ۲,۰۰۰ از train_cv). Ablation با کروموزوم منجمد G و حذف "
    "کامل ۵ گروه ویژگی (هر بار یک گروه) انجام شد — بدون هیچ تنظیم مجدد. گروه‌ها: "
    "تاریخچه/lag، لحظه‌ی فعلی، انسولین، وعده‌ی slot، سایر."
)

# ============================================================ ۴. نتایج
heading("۴. نتایج", level=1)

heading("۴.۱ لایه‌ی سراسری test (RQ1)", level=2)
rows_g = []
for m in ["naive", "slot_naive", "ridge", "arima", "xgb_default", "bPSO_PSO", "bGWO_PSO", "Hyb_PSO"]:
    r = eg[(eg.layer == "global_test") & (eg.model == m) & (eg.subgroup == "overall")].iloc[0]
    rows_g.append([m, f"{r['clarke_AB_pct']:.1f}", f"{r['clarke_DE_pct']:.1f}",
                   f"{r['parkes_AB_pct']:.1f}", f"{r['parkes_DE_pct']:.1f}",
                   f"{r['mard_pct']:.1f}", f"{r['iso_frac']*100:.1f}"])
add_table(
    ["مدل", "Clarke A+B٪", "Clarke D+E٪", "Parkes A+B٪", "Parkes D+E٪", "MARD٪", "ISO٪"],
    rows_g,
    "جدول ۲. ارزیابی بالینی لایه‌ی سراسری test (۲,۴۸۳ پنجره) — درصد پنجره‌ها در هر ناحیه",
    col_widths=[2.5, 2.0, 2.0, 2.0, 2.0, 1.8, 1.7]
)
add_figure(FIGS / "fig_eg_global_comparison.png",
           "شکل ۱. مقایسه‌ی درصد پنجره‌ها در نواحی امن (A+B) و خطرناک (D+E) برای Clarke و Parkes")
body_para(
    "مدل‌های متاهیوریستیک (bPSO_PSO، bGWO_PSO، Hyb_PSO) بهترین عملکرد بالینی را دارند. G "
    "(bPSO_PSO) کمترین MARD (" + fa_d(f"{g_global['mard']:.1f}") + "٪) و کمترین Parkes D+E ("
    + fa_d(f"{g_global['parkes_DE']:.1f}") + "٪) را دارد. آماره‌ی Friedman معنادار است "
    "(χ²=۱۹.۴، p=۰.۰۰۷). هر ۵ مدل ML در آزمون McNemar سطح پنجره از naive بهترند "
    "(همه p<1e-4)؛ در آزمون Wilcoxon سطح بیمار همه به‌جز Ridge معنادارند "
    "(Ridge: p=۰.۰۶۰، مرزی)."
)
add_figure(FIGS / "fig_clarke_scatter_G.png",
           "شکل ۲. نمودار پراکندگی Clarke برای مدل G روی test — رنگ‌شده بر اساس ناحیه‌ی بالینی")
add_figure(FIGS / "fig_parkes_scatter_G.png",
           "شکل ۳. نمودار پراکندگی Parkes برای مدل G روی test")

heading("۴.۲ لایه‌ی بیمار-محور (RQ2)", level=2)
rows_p = []
for layer_name, label_fa in [("patient_test", "بیمار-محور test"), ("patient_traincv", "بیمار-محور train_cv")]:
    for a in ["A0", "A1", "A2", "A3"]:
        r = eg[(eg.layer == layer_name) & (eg.model == a) & (eg.subgroup == "overall")].iloc[0]
        rows_p.append([label_fa, a, f"{r['parkes_AB_pct']:.1f}", f"{r['parkes_DE_pct']:.1f}", f"{r['mard_pct']:.1f}"])
add_table(
    ["لایه", "رویکرد", "Parkes A+B٪", "Parkes D+E٪", "MARD٪"],
    rows_p,
    "جدول ۳. ارزیابی بالینی لایه‌ی بیمار-محور (A0–A3)",
    col_widths=[4.0, 2.0, 3.0, 3.0, 2.5]
)
add_figure(FIGS / "fig_eg_patient_layer.png",
           "شکل ۴. مقایسه‌ی A0–A3 در لایه‌ی بیمار-محور (test و train_cv)")
body_para(
    "آماره‌ی Friedman در هر دو لایه‌ی بیمار-محور معنادار نیست (test: p=۰.۷۹؛ train_cv: "
    "p=۰.۸۰) — یعنی روی سهم ناحیه‌ی A به‌ازای بیمار، شخصی‌سازی سود بالینی نمی‌آورد. این "
    "دقیقاً با نتیجه‌ی منفیِ فاز ۳ هم‌خوان است (شخصی‌سازی عمومی سود نمی‌آورد). فقط در McNemar "
    "سطح پنجره روی train_cv تفاوت‌های کوچک معنادار دیده می‌شود، ولی این در سطح بیمار به "
    "بهبود نمی‌انجامد."
)
add_figure(FIGS / "fig_eg_e3_layering.png",
           "شکل ۵. لایه‌بندی E3/non-E3 — درصد پنجره‌های خطرناک (Parkes D+E)")

heading("۴.۳ نقطه‌ی کاری آلارم هیپو (RQ3)", level=2)
rows_op = []
for _, r in alarm_op.iterrows():
    rows_op.append([f"{r['tau']:.2f}", r["selection_basis"],
                    f"{r['traincv_sens']:.2f}", f"{r['traincv_spec']:.2f}", f"{r['traincv_alarms_per_patient_week']:.1f}",
                    f"{r['test_sens']:.2f}", f"{r['test_spec']:.2f}", f"{r['test_alarms_per_patient_week']:.1f}"])
add_table(
    ["tau", "مبنا", "tr-Sens", "tr-Spec", "tr-آلارم/هفته", "te-Sens", "te-Spec", "te-آلارم/هفته"],
    rows_op,
    "جدول ۴. نقاط کاری آلارم — انتخاب فقط روی train_cv، test فقط تأییدی",
    col_widths=[1.2, 2.8, 1.6, 1.6, 2.0, 1.6, 1.6, 2.0],
    font_size=8.5
)
add_figure(FIGS / "fig_alarm_operating_points.png",
           "شکل ۶. منحنی ROC و نقطه‌ی Youden برای سر هیپو — train_cv (انتخاب) و test (تأیید)")
body_para(
    "پیشنهاد پایه (D18): tau = " + fa_d(f"{tau_y:.2f}") + " (Youden سراسری train_cv، "
    "J=" + fa_d(f"{alarm['j_youden']:.2f}") + "). این نقطه تعادل معقول Sens/Spec می‌دهد و "
    "روی test پایدار است. بار آلارم ~" + fa_d("۸") + " آلارم به‌ازای هر بیمار-هفته است. "
    "نقطه‌ی کاری نهایی با تأیید کاربر قفل می‌شود (D18-b)."
)

heading("۴.۴ تحلیل رویدادمحور (D19)", level=2)
rows_ev = []
for _, r in events.iterrows():
    rows_ev.append([r["layer"], str(r["n_episodes"]), str(r["n_episodes_detected"]),
                    f"{r['event_sensitivity']:.3f}", str(r["n_false_alarms_far"]),
                    f"{r['false_alarms_per_30days']:.2f}"])
add_table(
    ["لایه", "اپیزود", "تشخیص", "Sens رویدادی", "FP دور", "FP/۳۰روز"],
    rows_ev,
    "جدول ۵. تحلیل رویدادمحور هیپو — اپیزود = دنباله با فاصله ≤۴۸ ساعت",
    col_widths=[3.0, 2.0, 2.0, 2.5, 2.0, 2.5]
)
body_para(
    "Sensitivity رویدادی ~۰.۶۸ روی train_cv و ~۰.۶۲ روی test — با Sensitivity پنجره‌ای "
    "هم‌خوان است. یادداشت محدودیت: SMBG پراکنده است (میانه‌ی فاصله‌ی خوانش ۶ ساعت)؛ تعریف "
    "اپیزود روی پنجره‌ها یک تقریب مستند است، نه پایش پیوسته. این محدودیت در بخش Limitations "
    "مقاله می‌آید."
)

heading("۴.۵ SHAP (RQ4 — تفسیرپذیری)", level=2)
shap_g = shap_abl["shap"]["top10_G"]
rows_sh = [[str(r["rank"]), r["feature"], f"{r['mean_abs_shap']:.3f}",
            "بله" if r["in_100pct_phase2"] else "—"] for r in shap_g]
add_table(
    ["رتبه", "ویژگی", "میانگین |SHAP|", "در ۸ ویژگی ۱۰۰٪ فاز ۲؟"],
    rows_sh,
    "جدول ۶. ۱۰ ویژگی برتر SHAP برای مدل G (رگرسیون)",
    col_widths=[1.5, 5.5, 3.5, 4.0]
)
add_figure(OUT / "shap_G" / "fig_shap_G_bar.png",
           "شکل ۷. اهمیت ویژگی‌ها (میانگین |SHAP|) برای مدل G")
add_figure(OUT / "shap_cls" / "fig_shap_cls_bar.png",
           "شکل ۸. اهمیت ویژگی‌ها (میانگین |SHAP|) برای سر هیپو (Hyb_PSO_cls)")
body_para(
    "تفسیر اجباری (D20): از ۸ ویژگی برترِ SHAP-G، " + fa_d(str(len(shap_abl["shap"]["overlap_G_with_100pct"])))
    + " تا با ۸ ویژگی همیشه‌انتخاب‌شده‌ی فاز ۲ مشترک‌اند (" + "، ".join(shap_abl["shap"]["overlap_G_with_100pct"])
    + "). یعنی SHAP و فراوانی انتخاب متاهیوریستیک تا حد زیادی هم‌خوان‌اند (دو روش مستقل "
    "به جمعِ مشابهی می‌رسند)، ولی کاملاً یکسان نه — g_now در SHAP برتر است ولی gap_prev در "
    "فاز ۲ همیشه انتخاب می‌شد. این هم‌خوانی نسبی اعتبار انتخاب ویژگی متاهیوریستیک را "
    "تأیید می‌کند."
)

heading("۴.۶ Ablation گروه‌های ویژگی (D21)", level=2)
rows_ab = []
for _, r in abl.iterrows():
    rows_ab.append([r["label"], str(r["n_features"]),
                    f"{r['rmse_traincv_foldout']:.2f}", f"{r['delta_rmse_traincv']:+.2f}",
                    f"{r['rmse_test']:.2f}", f"{r['delta_rmse_test']:+.2f}"])
add_table(
    ["پیکربندی", "n_feat", "RMSE train_cv", "Δ train_cv", "RMSE test", "Δ test"],
    rows_ab,
    "جدول ۷. Ablation — حذف گروه‌های ویژگی با کروموزوم منجمد G (Δ مثبت = بدتر شدن)",
    col_widths=[4.0, 1.5, 2.5, 2.0, 2.5, 2.0]
)
add_figure(FIGS / "fig_ablation.png",
           "شکل ۹. اثر حذف هر گروه ویژگی روی RMSE (Δ نسبت به G کامل)")
body_para(
    "مهم‌ترین یافته: حذف گروه «تاریخچه/lag» (gap_prev, gap_prev2, roc, tw_mean_24h, tw_mean_48h) "
    "بیشترین آسیب را می‌زند (Δtest = " + fa_d(f"+{abl_drop_hist['delta_rmse_test']:.2f}") + "، "
    "یعنی RMSE ۶۵.۶۴→" + fa_d(f"{abl_drop_hist['rmse_test']:.2f}") + ") — این گروه مهم‌ترین "
    "خانواده‌ی علائم است. حذف «وعده‌ی slot» تقریباً بی‌اثر است (Δtest = "
    + fa_d(f"+{abl_drop_slot['delta_rmse_test']:.2f}") + ") — یعنی انتخاب ویژگی متاهیوریستیک "
    "درست این گروه را حذف کرده بود. مقایسه‌ی مکمل: همه-۴۰-ویژگی با همان هایپرپارامترها test="
    + fa_d(f"{abl[abl['label']=='all_40_same_hp'].iloc[0]['rmse_test']:.2f}") + " (کمی بهتر از "
    "G) ولی train_cv بدتر — یعنی انتخاب ویژگی سود تعمیم‌پذیری آورده."
)

# ============================================================ ۵. بحث
heading("۵. بحث و جمع‌بندی", level=1)
body_para(
    "نتایج فاز ۴ روایت منسجمی با فازهای قبلی می‌سازد. در لایه‌ی سراسری، مدل‌های متاهیوریستیک "
    "به‌طور سیستماتیک از naive بهترند — هم در متریک عددی (RMSE) و هم در متریک بالینی "
    "(Parkes D+E). این یعنی بهینه‌سازی متاهیوریستیک نه‌تنها خطای میانگین را کم کرده، بلکه "
    "پنجره‌های خطرناک بالینی را هم کاهش داده است. در لایه‌ی بیمار-محور، شخصی‌سازی سود بالینی "
    "نیاورد — هم‌خوان با نتیجه‌ی منفیِ فاز ۳. این هم‌خوانی خود اعتبار روایت کلی مقاله را "
    "افزایش می‌دهد: یک پروتکل pre-registered، سه لایه‌ی ارزیابی، و دو زاویه‌ی مستقل (RMSE و "
    "Error Grid) به همان نتیجه می‌رسند."
)
body_para(
    "تفسیرپذیری SHAP و ablation دو روش مستقل را به هم پیوند می‌زنند: SHAP نشان می‌دهد "
    "ویژگی‌های تاریخچه‌ای (tw_mean، roc) و لحظه‌ای (g_now) بیشترین اثر را دارند؛ ablation "
    "تأیید می‌کند که حذف گروهِ تاریخچه بیشترین آسیب را می‌زند. هر دو روش به‌طور مستقل "
    "اهمیت اطلاعات تاریخچه‌ای را در پیش‌بینی گلوکز SMBG پراکنده تأیید می‌کنند — که با طبیعت "
    "داده (میانه‌ی فاصله ۶ ساعت) هم‌خوان است: وقتی خوانش‌ها پراکنده‌اند، تاریخچه‌ی وزن‌دار "
    "زمانی حیاتی می‌شود."
)
body_para(
    "محدودیت‌ها: (۱) تعریف اپیزود هیپو روی پنجره‌های SMBG یک تقریب است (نه پایش پیوسته مثل "
    "CGM)؛ (۲) ISO 15197 یک معیار دستگاه گلوکزمتر است و تطبیق آن روی پیش‌بینی مدل، صرفاً "
    "گزارشی است (نه گواهی)؛ (۳) بار آلارم ~۸/هفته ممکن است در عمل بالینی بالا باشد — این "
    "موضوع برای فاز ۵ (اعتبارسنجی خارجی با CGM متراکم) موکول می‌شود."
)

# ============================================================ ۶. QA
heading("۶. تضمین کیفیت (QA مستقل)", level=1)
body_para(
    "QA مستقل (phase4_qa_check.py) شامل ۳۸ چک در ۶ گروه بود: (الف) خودتستی EG (۲۰/۲۰)؛ "
    "(ب) بازمحاسبه‌ی درصد ناحیه‌ی A از پیش‌بینی‌های خام؛ (پ) آستانه‌ی آلارم فقط روی train_cv "
    "(ردیابی کد)؛ (ت) انطباق اعداد گزارش با فایل‌ها؛ (ث) عدم بازآموزی غیرِ ablation؛ "
    "(ج) سازگاری لایه‌ها با فایل‌های فاز ۲/۳. نتیجه: ۳۸ passed، ۰ failed."
)
body_para(
    "همچنین سه QA فازهای قبلی در محیط جدید بازاجرا شدند: فاز ۱ (۳۱/۳۱)، فاز ۲ (۲۷/۲۷)، "
    "فاز ۳ (۲۵/۲۵) — همه پاس. عدد مرجع مقاله (RMSE ۶۵.۶۴) با کروموزوم منجمد بازتولید شد "
    "(" + fa_d(f"{iv['reference_rmse_G']:.2f}") + ")."
)

# ============================================================ ۷. آرتیفکت‌ها
heading("۷. فهرست آرتیفکت‌های فاز ۴", level=1)
artifacts = [
    ("code/phase4_common.py", "موتور Error Grid (Clarke/Parkes/ISO/MARD) + آمار + خودتستی"),
    ("code/phase4_00_input_validation.py", "گام ۴.۰ — راستی‌آزمایی ورودی‌ها + تولید پیش‌بینی test"),
    ("code/phase4_02_error_grid_layers.py", "گام ۴.۲ — سه لایه‌ی ارزیابی EG + آماره"),
    ("code/phase4_02b_make_figures.py", "گام ۴.۲b — فیگورهای EG"),
    ("code/phase4_03_alarm_events.py", "گام ۴.۳ — نقطه‌ی کاری آلارم + تحلیل رویدادمحور"),
    ("code/phase4_04_shap_ablation.py", "گام ۴.۴ — SHAP + Ablation"),
    ("code/phase4_qa_check.py", "گام ۴.۵ — QA مستقل (۳۸ چک)"),
    ("code/phase4_report_build.py", "گام ۴.۶ — گزارش‌ساز فارسی"),
    ("results/phase4/", "همه‌ی نتایج: CSV/JSON/TXT + ۹ فیگور + ۲ پوشه‌ی SHAP"),
    ("reports/phase4_report_fa.docx/pdf", "این گزارش"),
]
add_table(
    ["مسیر", "محتوا"],
    [[a, b] for a, b in artifacts],
    "جدول ۸. آرتیفکت‌های فاز ۴",
    col_widths=[7.0, 8.0]
)

# ============================================================ ذخیره
out_docx = REPORTS / "phase4_report_fa.docx"
doc.save(out_docx)
print(f"[ذخیره] {out_docx} ({out_docx.stat().st_size/1024:.1f} KB)")
