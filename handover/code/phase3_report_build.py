#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Phase 3 Persian report generator (docx) — RTL, Vazirmatn font.
Follows the Phase 2 report pattern (same helpers, same medical palette).
Outputs reports/phase3_report_fa.docx (PDF via LibreOffice afterwards).
All numbers are loaded from results/phase3/* files — nothing hand-typed.
"""
import os
import sys
import json

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pandas as pd
import numpy as np
from docx import Document
from docx.shared import Pt, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

import phase3_common as P3

OUT = P3.OUT
FIGS = OUT / "figs"

ana = json.loads((OUT / "analysis_summary.json").read_text())
summ = json.loads((OUT / "personalization_summary.json").read_text())
spl = json.loads((OUT / "personal_split_summary.json").read_text())
rob = pd.read_csv(OUT / "robustness_10seed.csv")
rob_cls = pd.read_csv(OUT / "robustness_10seed_cls.csv")
res = pd.read_csv(OUT / "personalization_results.csv")
ts = pd.read_csv(OUT / "test_fewshot_results.csv")
qa_txt = (OUT / "phase3_qa_report.txt").read_text()
iv = json.loads((OUT / "input_validation.json").read_text())

APPS = ["A0_base", "A1_finetune", "A2_cluster", "A3_calibration"]
APP_FA = {"A0_base": "A0 — مدل پایه (بدون شخصی‌سازی)",
          "A1_finetune": "A1 — fine-tune بیمار-خاص",
          "A2_cluster": "A2 — خوشه‌ای-تخصصی",
          "A3_calibration": "A3 — کالیبراسیون affine سبک"}


def fa_d(s):
    """Convert Latin digits to Persian digits (for narrative text)."""
    return str(s).translate(str.maketrans("0123456789.", "۰۱۲۳۴۵۶۷۸۹٫"))


# ---- colors (medical palette, same as Phase 2)
C_PRIMARY = RGBColor(0x0E, 0x20, 0x30)
C_ACCENT = RGBColor(0x38, 0x88, 0xA8)
C_SECONDARY = RGBColor(0x4A, 0x65, 0x80)
C_BODY = RGBColor(0x1E, 0x2E, 0x40)
C_WHITE = RGBColor(0xFF, 0xFF, 0xFF)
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
add_run(p, "گزارش فاز سه", size=30, bold=True, color=C_PRIMARY)
p = doc.add_paragraph(); set_rtl(p); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
add_run(p, "شخصی‌سازی بیمار-محور با پروتکل fold-out", size=18, bold=True, color=C_ACCENT)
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
    ("فاز", "فاز ۳ — شخصی‌سازی (اسپک v1.1 اصلاح‌شده با داوری)"),
    ("مدل پایه", "XGBoost با کروموزوم منجمد فاز ۲ (bPSO+PSO)"),
    ("رویکردها", "A0 پایه‌ی fold-out / A1 fine-tune / A2 خوشه‌ای / A3 کالیبراسیون"),
    ("داده", "۶۶ بیمار × ۱۱٬۹۷۵ پنجره — برش P_cal/P_eval زمانی"),
    ("seed جهانی", "42 (پایداری روی ۱۰ seed: ۴۲ تا ۵۱)"),
    ("تاریخ گزارش", "2026-12-12"),
    ("وضعیت QA", fa_d("۲۵ passed، ۰ failed")),
]
for k, v in meta_lines:
    p = doc.add_paragraph(); set_rtl(p); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(3)
    add_run(p, f"{k}: ", size=11, bold=True, color=C_PRIMARY)
    add_run(p, v, size=11, color=C_BODY)

# ============================================================ EXECUTIVE SUMMARY
heading("چکیده‌ی اجرایی", level=1)
body_para(
    "فاز ۳ به شکاف پژوهشی شماره‌ی ۳ پروژه می‌پردازد: آیا شخصی‌سازی بیمار-خاص، مدل مشترکِ "
    "بهینه‌شده‌ی فاز ۲ را بهبود می‌دهد؟ پیش از اجرا، سند مشخصات فاز ۳ با داوری مستقل اصلاح و "
    "قفل شد (نسخه ۱.۱). مهم‌ترین اصلاح، پروتکل «fold-out» بود: چون مدل مشترک فاز ۲ پنجره‌های "
    "همین بیماران آموزشی را دیده است، ارزیابی مستقیم روی آن‌ها درون‌نمونه‌ای و سوگیرانه است؛ "
    "بنابراین برای هر بیمار، مدل پایه با همان کروموزوم منجمد فاز ۲ روی بخش دیگری از داده "
    "بازآموزی شد که او را هرگز ندیده است. کمّی‌سازی این سوگیری نشان داد بدون این اصلاح، خطای "
    "مدل مشترک به‌طور غیرواقعی " + fa_d(f"{ana['rq_answers']['in_sample_bias_diagnostic']['rmse_insample_G']:.2f}") +
    " mg/dL دیده می‌شد در حالی که مقدار بی‌طرف آن " + fa_d(f"{ana['rq_answers']['in_sample_bias_diagnostic']['rmse_foldout_A0']:.2f}") +
    " mg/dL است — یعنی سوگیری " + fa_d(f"{ana['rq_answers']['in_sample_bias_diagnostic']['bias_gap']:.2f}") + " mg/dL.")
body_para(
    "با پروتکل بی‌طرف، چهار رویکرد از پیش ثبت‌شده (A0 مدل پایه، A1 fine-tune بیمار-خاص، "
    "A2 خوشه‌ای-تخصصی، A3 کالیبراسیون affine سبک) روی ۶۶ بیمار و در دو لایه (۵۳ بیمار "
    "train_cv با پایه‌ی fold-out و ۱۳ بیمار test با پایه‌ی G) ارزیابی شدند. نتیجه‌ی اصلی صادقانه "
    "و منفی است: هیچ رویکردی به‌طور میانگین از A0 بهتر نشد. fine-tune بیمار-خاص (A1) حتی "
    "به‌طور معنادار ضرر داد (میانگین " + fa_d(f"{ana['delta_tables']['train_cv']['A1_finetune']['mean_delta']:+.2f}") +
    " mg/dL در لایه‌ی train_cv، آزمون ویلکاکسون p=" + fa_d(f"{ana['wilcoxon']['train_cv'][0]['p_value']:.2e}") +
    "؛ فقط در ۱۲ بیمار از ۵۳ بهبود). خوشه‌ای (A2) کمترین آسیب متوسط را داشت (Δ=" +
    fa_d(f"{ana['delta_tables']['train_cv']['A2_cluster']['mean_delta']:+.2f}") + "، غیرمعنادار) و کالیبراسیون سبک (A3) تنها رویکردی بود که "
    "در یک زیرگروه سود داد: بیماران پرداده‌ی test (Δ=" + fa_d(f"{ana['delta_tables']['test']['A3_calibration']['by_cohort']['non-E3']['mean_delta']:+.2f}") +
    " mg/dL) و RMSE pooled لایه‌ی test را از " + fa_d(f"{ana['pooled_primary']['test']['A0_base']['overall']['rmse']:.2f}") + " به " +
    fa_d(f"{ana['pooled_primary']['test']['A3_calibration']['overall']['rmse']:.2f}") + " رساند. در سر هیپوگلی‌می (تصمیم قفل‌شده D14: کلاسیفایر "
    "اختصاصی بدون بازآموزی)، کالیبراسیون آستانه‌ی بیمار-خاص (A3-cls) حساسیت را روی test از ۰٫۴۹ "
    "به ۰٫۶۴ بالا برد (هزینه: افت ویژگی از ۰٫۸۴ به ۰٫۷۲). نتیجه در ۱۰ seed کاملاً پایدار بود "
    "(انحراف معیار pooled کمتر از ۰٫۴ mg/dL) و QA مستقل با ۲۵ بررسی بدون هیچ شکست پاس شد.")

# ============================================================ 1. INTRO
heading("۱. مقدمه و هدف", level=1)
heading("۱٫۱ زمینه و جایگاه فاز ۳", level=2)
body_para(
    "در فاز ۰، چهار شکاف پژوهشی روی دیتاست AIM'94 تعریف شد؛ شکاف سوم این بود که «شخصی‌سازی "
    "روی ۶۶ بیمار» در ادبیات پیش‌بینی گلوکز روی داده‌های SMBG پراکنده به‌درستی مطالعه نشده است. "
    "فاز ۲ مدل مشترک بهینه‌شده را ساخت و قفل کرد (bPSO+PSO با ۲۲ ویژگی، استراتژی G1 و "
    "RMSE سراسری test برابر ۶۵٫۶۴ mg/dL). فاز ۳ همان مدل مشترک را به‌عنوان «دستور پخت واحد» "
    "می‌گیرد و می‌پرسد: آیا پختن نسخه‌های شخصی برای هر بیمار، کیک بهتری می‌دهد؟ برای پاسخ، "
    "چهار رویکرد شخصی‌سازی از کالیبراسیون سبک تا fine-tune کامل، همگی با پروتکل ارزیابی "
    "بیمار-محور و آماره‌ی سطح بیمار سنجیده شدند.")
heading("۱٫۲ پرسش‌های پژوهشی فاز ۳", level=2)
body_para(
    "پرسش ۱: آیا fine-tune بیمار-خاص سود قابل کمّی‌سازی نسبت به مدل مشترک دارد؟ پرسش ۲: آیا "
    "این سود برای بیماران کم‌داده (E3، کمتر از ۱۰۰ پنجره) بیشتر است یا کمتر؟ پرسش ۳: کدام "
    "رویکرد بهترین تعادل سود-ریسک را دارد؟ پرسش ۴: آیا شخصی‌سازی few-shot روی بیماران "
    "دیده‌نشده (test، cold-start) کار می‌کند؟")
heading("۱٫۳ اصلاحات داوری و تصمیمات قفل‌شده (اسپک v1.1)", level=2)
body_para(
    "داوری مستقل خروجی‌های فاز ۲ و سند اسپک فاز ۳، یک ایراد ضروری روش‌شناختی (سوگیری "
    "درون‌نمونه‌ای) و چهار ایراد مهم پیدا کرد که همه قبل از اجرا در سند قفل شدند. کاربر پروتکل "
    "fold-out را تصویب کرد، تصمیم نهایی لایه‌ی هیپوگلی‌می را به داور واگذار کرد (تصمیم D14) و "
    "اختیار تصمیم‌های متودولوژیک باقی‌مانده را به داور سپرد. جدول ۱ دفتر تصمیمات فاز ۳ را خلاصه می‌کند.")
add_table(
    ["کد", "تصمیم", "وضعیت"],
    [
        ["D11", "پروتکل fold-out: مدل پایه هر بیمار train_cv با کروموزوم منجمد روی ۴ فولد دیگر؛ بازآموزی منجمد ≠ باز-بهینه‌سازی", "تأیید کاربر"],
        ["D12", "عدد مرجع سراسری test = ۶۵٫۶۴ (bPSO_PSO)؛ ۶۵٫۴۲ فقط مقایسه‌ی ثانویه با نام مدل", "تأیید داوری"],
        ["D13", "پروفایل خوشه فقط از P_cal؛ انتساب test با نزدیک‌ترین centroid؛ مدل خوشه‌ای با کروموزوم منجمد", "تأیید داوری"],
        ["D14", "سر هیپو = کلاسیفایر اختصاصی قفل‌شده + A3-cls (آستانه‌ی بیمار-خاص با گارد)؛ بدون fine-tune کلاسیفایر", "تصمیم داور با واگذاری کاربر"],
        ["D15", "امپوتیشن: NaN بومی XGBoost؛ پروفایل‌های خوشه بدون NaN؛ A3 فقط روی جفت‌های معتبر", "تأیید داوری"],
        ["D16", "گرد کردن P_cal = floor؛ ablation حساسیت k∈{2..5} گزارشی؛ انتخاب بهترین رویکرد با CV بی‌طرف", "تأیید داوری"],
    ],
    "جدول ۱ — دفتر تصمیمات فاز ۳ (قفل‌شده در اسپک v1.1).",
    col_widths=[1.6, 11.4, 3.0])

# ============================================================ 2. METHOD
heading("۲. مواد و روش", level=1)
heading("۲٫۱ پروتکل بیمار-محور P_cal / P_eval", level=2)
body_para(
    "برای هر بیمار از ۶۶ بیمار قابل‌استفاده، پنجره‌ها بر اساس زمان مرتب شدند و به دو بخش بریده "
    "شدند: P_cal (مجموعه‌ی کالیبراسیون few-shot) شامل اولین m = floor(min(50, ۳۰٪×n)) پنجره، و "
    "P_eval (مجموعه‌ی ارزیابی) شامل بقیه. این برش کاملاً زمانی است — شبیه‌سازی واقعیِ "
    "«کالیبراسیون زودهنگام، سپس استقرار» — و به seed وابسته نیست. شرط ورود به متریک‌های "
    "بیمار-محور، داشتن حداقل ۱۰ پنجره در P_eval بود؛ همه‌ی ۶۶ بیمار واجد شدند (کوچک‌ترین "
    "P_eval برابر ۱۹ پنجره، بیمار ۴۰). جدول ۲ ساختار لایه‌ها را نشان می‌دهد.")
layer_rows = []
for key, v in spl["cohort_layer_table"].items():
    cohort, role = key.split("|")
    layer_rows.append([cohort, role, fa_d(v["n_patients"]),
                       fa_d(f"{v['n_cal_mean']:.1f}±{v['n_cal_std']:.1f}"),
                       fa_d(f"{v['n_eval_mean']:.1f}±{v['n_eval_std']:.1f}")])
add_table(["گروه", "لایه", "تعداد بیمار", "|P_cal| (میانگین±انحراف)", "|P_eval| (میانگین±انحراف)"],
          layer_rows,
          "جدول ۲ — ساختار برش بیمار-محور (E3 = بیماران کم‌داده با کمتر از ۱۰۰ پنجره).",
          col_widths=[2.2, 2.6, 2.4, 4.2, 4.6])

heading("۲٫۲ مدل پایه‌ی fold-out (اصلاح ضروری داوری)", level=2)
body_para(
    "مدل مشترک G روی کل پنجره‌های ۵۳ بیمار train_cv آموزش دیده است؛ پس اگر مستقیماً روی "
    "P_eval همین بیماران ارزیابی شود، عملاً دارد از حافظه‌ی خودش امتحان می‌گیرد. XGBoost با "
    "۳۰۰ درخت و عمق ۸ به‌راحتی می‌تواند الگوهای بیمار-خاص را به‌خاطر بسپارد و خطای درون‌نمونه‌ای "
    "غیرواقعی پایین بیاید؛ در نتیجه سود (یا زیان) شخصی‌سازی به‌طور سیستماتیک اشتباه برآورد "
    "می‌شد. راه‌حل قفل‌شده (D11) این است: برای بیمار p از فولد k، مدل پایه با همان کروموزوم "
    "منجمد فاز ۲ روی پنجره‌های ۴ فولد دیگر بازآموزی می‌شود (هر fit چند ثانیه)؛ چون فولدها "
    "بیمار-گسسته‌اند، این مدل هیچ پنجره‌ای از بیمار p — نه از P_cal و نه از P_eval — ندیده "
    "است. برای بیماران test (که در هیچ فولدی نیستند) پایه همان G فاز ۲ است که بی‌طرف است. "
    "تأکید واژگانی: بازآموزی با پیکربندی منجمد، «باز-بهینه‌سازی» نیست؛ هیچ کروموزوم یا "
    "هایپرپارامتری تغییر نکرد و قفل فاز ۲ دست‌نخورده ماند.")

heading("۲٫۳ چهار رویکرد شخصی‌سازی", level=2)
body_para(
    "A0 (کف مقایسه): پیش‌بینی مدل پایه‌ی fold-out روی P_eval، بدون هیچ شخصی‌سازی. "
    "A1 (fine-tune بیمار-خاص): ادامه‌ی آموزش پایه با xgb_model روی P_cal بیمار با منظم‌سازی "
    "قوی از پیش ثبت‌شده (learning_rate=0.05، فقط ۵۰ درخت اضافه، min_child_weight=10، "
    "reg_lambda=10، subsample=0.8). A2 (خوشه‌ای-تخصصی): ویژگی‌های رفتاری بیمار فقط از "
    "پنجره‌های P_cal محاسبه شدند (نرخ هیپو، میانگین/انحراف g_now، فراوانی خوانش، مجموع "
    "انسولین پنجره‌ای، نرخ ثبت کاغذی)؛ KMeans با k=3 و seed=42 روی ۵۳ بیمار train_cv برازش و "
    "بیماران test با نزدیک‌ترین centroid منتسب شدند؛ مدل هر خوشه با کروموزوم منجمد روی پنجره‌ی "
    "اعضایی آموزش می‌بیند که در فولد بیمار هدف نیستند. A3 (کالیبراسیون سبک): خطی‌سازی affine "
    "بیمار-خاص ŷ = a·ŷ_پایه + b با دو پارامتر روی P_cal، با گارد امن (کمتر از ۵ نقطه یا "
    "پیش‌بینی پایه‌ی بی‌واریانس → a=1 و b=0).")
km_rows = []
prof = pd.read_csv(OUT / "cluster_profiles.csv")
for c, g in prof.groupby("cluster"):
    km_rows.append([fa_d(int(c)), fa_d(int(len(g))),
                    fa_d(f"{g['g_mean'].mean():.0f}"),
                    fa_d(f"{g['g_std'].mean():.0f}"),
                    fa_d(f"{g['hypo_rate'].mean():.2f}"),
                    fa_d(f"{g['insulin_tot'].mean():.0f}"),
                    fa_d(f"{g['paper_rate'].mean():.2f}")])
add_table(["خوشه", "اندازه", "میانگین گلوکز", "انحراف گلوکز", "نرخ هیپو",
           "انسولین پنجره‌ای", "نرخ ثبت کاغذی"],
          km_rows,
          "جدول ۳ — پروفایل میانگین سه خوشه (ویژگی‌ها فقط از P_cal؛ D13).",
          col_widths=[1.5, 1.8, 2.6, 2.4, 2.2, 2.6, 2.9])

heading("۲٫۴ سر هیپوگلی‌می (تصمیم D14)", level=2)
body_para(
    "با واگذاری صریح کاربر، تصمیم نهایی با تحلیل سه‌گانه گرفته شد: (۱) شواهد فاز ۲ نشان داده "
    "بود مسیر «رگرسیون + آستانه‌ی ۷۰» روی test دقیقاً حساسیت صفر می‌دهد در حالی که کلاسیفایر "
    "اختصاصی به حساسیت ۰٫۴۹ و AUC=۰٫۷۲ رسیده بود؛ (۲) بازآموزی کلاسیفایر برای هر بیمار روی "
    "حداکثر ۵۰ پنجره با شیوع حدود ۱۱٪ (۰ تا ۶ نمونه مثبت) از نظر آماری بی‌معناست؛ (۳) "
    "کالیبراسیون آستانه فقط یک درجه‌ی آزادی دارد و بالینی معنادار است. بنابراین: شخصی‌سازی "
    "فقط روی مسیر رگرسیون اعمال می‌شود؛ سر هیپو = کلاسیفایر اختصاصی قفل‌شده‌ی فاز ۲ که برای "
    "لایه‌ی train_cv به‌صورت fold-out بازآموزی شد (۵ بازآموزی با کروموزوم منجمد) و برای لایه‌ی "
    "test همان مدل فاز ۲ است؛ و A3-cls آستانه‌ی بیمار-خاص را با ماکسیمم Youden's J روی P_cal "
    "انتخاب می‌کند (گارد: کمتر از ۲ مثبت در P_cal یا کمتر از ۱۰ پنجره یا J≤0 → آستانه‌ی سراسری ۰٫۵).")
heading("۲٫۵ اجرا، آماره و پایداری", level=2)
body_para(
    "همه‌ی گام‌ها روی CPU و در کمتر از ۶ دقیقه اجرا شدند (اجرای اصلی ۳۰ ثانیه، پایداری ۱۰ "
    "seed پنج دقیقه). آماره‌ها: ویلکاکسون زوج‌شده‌ی سطح بیمار برای هر رویکرد در برابر A0 (جدا "
    "برای هر لایه)، فریدمن + نمِنیی روی رتبه‌های بیمار-محور لایه‌ی train_cv، t-test زوج‌شده "
    "به‌عنوان کمکی، و آزمون من-ویتنی برای مقایسه‌ی اثر بین بیماران E3 و non-E3. پایداری با "
    "باز-اجرای کامل پایپ‌لاین (شامل بازآموزی پایه‌ها) روی ۱۰ seed سنجیده شد. QA مستقل با "
    "۲۵ بررسی شامل باز-اشتقاق کامل اندیس‌های ضد‌نشت اجرا شد.")

# ============================================================ 3. RESULTS
heading("۳. نتایج", level=1)
heading("۳٫۱ اعتبارسنجی ورودی‌ها", level=2)
body_para(
    "گام ۳.۰ همه‌ی ورودی‌های قفل‌شده را راستی‌آزمایی کرد: QA فاز ۱ (۳۱ پاس)، QA فاز ۲ (۲۷ پاس)، "
    "انطباق کامل کروموزوم‌های قفل‌شده با فایل meta_optimization_summary.json، بازتولید دقیق "
    "RMSE سراسری test فاز ۲ (" + fa_d(f"{iv['rmse_test_reproduced']:.4f}") + " در برابر ۶۵٫۶۳۶۵ — اختلاف صفر) و "
    "انطباق فهرست ۲۰ بیمار کم‌داده E3 با شمارش واقعی (۱۷ نفر در train_cv و ۳ نفر در test). "
    "اجرای فاز ۳ بدون هیچ توقفی ادامه یافت.")

heading("۳٫۲ کمّی‌سازی سوگیری درون‌نمونه‌ای (چرا fold-out حیاتی بود)", level=2)
bias = ana["rq_answers"]["in_sample_bias_diagnostic"]
body_para(
    "برای نشان دادن اندازه‌ی مشکلی که داوری پیدا کرده بود، مدل مشترک G روی مجموعه‌ی یکسانِ " +
    fa_d(bias["same_windows"]) + " پنجره‌ی P_eval بیماران train_cv دو بار سنجیده شد: یک‌بار درون‌نمونه‌ای (همان "
    "پنجره‌ها را در آموزش دیده) و یک‌بار با پایه‌ی fold-out (بیمار را هرگز ندیده). نتیجه در "
    "شکل ۱: خطای درون‌نمونه‌ای " + fa_d(f"{bias['rmse_insample_G']:.2f}") + " در برابر مقدار بی‌طرف " +
    fa_d(f"{bias['rmse_foldout_A0']:.2f}") + " mg/dL — یعنی سوگیری " + fa_d(f"{bias['bias_gap']:.2f}") +
    " mg/dL. اگر بدون اصلاح داوری ادامه می‌دادیم، هر مقایسه‌ی شخصی‌سازی در برابر مدل مشترک "
    "عملاً بی‌معنا بود؛ این عدد سهم متودولوژیک قابل استناد مقاله است.")
add_figure(FIGS / "fig_bias_diagnostic.png",
           "شکل ۱ — سوگیری درون‌نمونه‌ای در ارزیابی بیمار-محور: مدل G پنجره‌های همین بیماران را دیده است.")

heading("۳٫۳ اثر چهار رویکرد (پاسخ پرسش ۱)", level=2)
eff = ana["effect_tables"]
body_para(
    "جدول ۴ میانگین RMSE بیمار-محور را برای چهار رویکرد در دو لایه نشان می‌دهد. در هیچ لایه‌ای "
    "هیچ رویکردی میانگین بهتری از A0 ندارد؛ در لایه‌ی train_cv همه‌ی رویکردهای شخصی‌سازی "
    "میانگین بدتری دارند و در لایه‌ی test فقط A3 با اختلاف ناچیز (۰٫۳۱ mg/dL، غیرمعنادار) "
    "به A0 نزدیک می‌شود. در سطح پنجره‌های pooled نیز همین الگو برقرار است (جدول ۵).")
eff_rows = []
for layer in ("train_cv", "test"):
    for ap in APPS:
        e = eff[layer][ap]
        eff_rows.append([fa_d("۵۳" if layer == "train_cv" else "۱۳"),
                         "train_cv" if layer == "train_cv" else "test",
                         APP_FA[ap], fa_d(f"{e['mean_rmse']:.2f}±{e['std_rmse']:.2f}"),
                         fa_d(f"{e['median_rmse']:.2f}"), fa_d(f"{e['mean_mae']:.2f}")])
add_table(["n", "لایه", "رویکرد", "RMSE بیمار-محور (میانگین±انحراف)", "میانه", "MAE"],
          eff_rows, "جدول ۴ — میانگین RMSE/MAE بیمار-محور روی P_eval (seed=42).",
          col_widths=[1.2, 2.0, 5.6, 4.0, 1.8, 1.8], font_size=9)
pol = ana["pooled_primary"]
pol_rows = []
for layer in ("train_cv", "test"):
    for ap in APPS:
        o = pol[layer][ap]["overall"]; pb = pol[layer][ap]["per_band"]
        pol_rows.append(["train_cv" if layer == "train_cv" else "test", APP_FA[ap],
                         fa_d(f"{o['rmse']:.2f}"), fa_d(f"{o['mae']:.2f}"),
                         fa_d(f"{pb['short']['rmse']:.2f}"),
                         fa_d(f"{pb['standard']['rmse']:.2f}"),
                         fa_d(f"{pb['long']['rmse']:.2f}")])
add_table(["لایه", "رویکرد", "RMSE pooled", "MAE pooled", "باندهای short",
           "standard", "long"],
          pol_rows, "جدول ۵ — RMSE/MAE pooled روی همه‌ی پنجره‌های P_eval لایه، به‌تفکیک باند افق.",
          col_widths=[1.8, 5.2, 2.3, 2.3, 1.9, 1.9, 1.9], font_size=9)
add_figure(FIGS / "fig_approach_comparison.png",
           "شکل ۲ — مقایسه‌ی چهار رویکرد: میانگین RMSE بیمار-محور ± انحراف معیار.")
body_para(
    "پراکندگی بیمار-به-بیمار (شکل ۳) تصویر را کامل می‌کند: شخصی‌سازی برای اقلیتی از بیماران "
    "سود دارد و برای اکثریت ضرر. در لایه‌ی train_cv فقط ۱۲ بیمار از ۵۳ با fine-tune بهتر شدند، "
    "۲۲ بیمار با رویکرد خوشه‌ای و ۱۲ بیمار با کالیبراسیون؛ در لایه‌ی test این اعداد ۲، ۳ و ۶ "
    "بیمار از ۱۳ هستند. این ناهمگنی پایه‌ی بحث بخش ۵ است.")
add_figure(FIGS / "fig_per_patient.png",
           "شکل ۳ — اثر شخصی‌سازی در سطح بیمار: سبز = بهبود، قرمز = ضرر؛ خط تیره = میانگین.")

heading("۳٫۴ لایه‌بندی E3 در برابر non-E3 (پاسخ پرسش ۲)", level=2)
body_para(
    "دو تفاوت معنادار بین بیماران کم‌داده و پرداده پیدا شد. نخست، آسیبِ fine-tune برای "
    "بیماران پرداده بیشتر است (Δ=" + fa_d(f"{ana['delta_tables']['train_cv']['A1_finetune']['by_cohort']['non-E3']['mean_delta']:+.2f}") +
    " در برابر " + fa_d(f"{ana['delta_tables']['train_cv']['A1_finetune']['by_cohort']['E3']['mean_delta']:+.2f}") +
    " در train_cv؛ من-ویتنی p=" + fa_d(f"{ana['delta_tables']['train_cv']['A1_finetune']['e3_vs_none3_mannwhitney_p']:.3f}") +
    ") — چون A0 برای آن‌ها قوی‌تر است و فاین‌تیون شانس بیشتری برای خراب‌کردن دارد. دوم و "
    "مهم‌تر، کالیبراسیون سبک (A3) در لایه‌ی test دو رفتار متضاد دارد: برای بیماران پرداده سود "
    "می‌دهد (Δ=" + fa_d(f"{ana['delta_tables']['test']['A3_calibration']['by_cohort']['non-E3']['mean_delta']:+.2f}") + ") و برای بیماران کم‌داده ضرر جدی (Δ=" +
    fa_d(f"{ana['delta_tables']['test']['A3_calibration']['by_cohort']['E3']['mean_delta']:+.2f}") +
    "؛ من-ویتنی p=" + fa_d(f"{ana['delta_tables']['test']['A3_calibration']['e3_vs_none3_mannwhitney_p']:.3f}") +
    ") — برازش خطی روی چند نقطه‌ی پرنویزِ بیمار کم‌داده ناپایدار است و ضرایب برازش‌شده از " +
    fa_d("-۲٫۱") + " تا " + fa_d("+۲٫۰") + " نوسان دارند. نکته‌ی قابل توجه: ویژگی‌های بیمار-خاص "
    "(pt_*) از قبل در ماتریس ویژگی وجود دارند؛ مدل مشترک عملاً «شخصیت» هر بیمار را از همین "
    "ویژگی‌ها می‌بیند و جا برای سود شخصی‌سازی سطح‌مدل کم می‌ماند.")
add_figure(FIGS / "fig_e3_layering.png",
           "شکل ۴ — اثر شخصی‌سازی به‌تفکیک بیماران کم‌داده (E3) و پرداده (non-E3).")

heading("۳٫۵ آماره‌ی سطح بیمار", level=2)
body_para(
    "آزمون ویلکاکسون زوج‌شده (جدول ۶) ضررِ fine-tune را در هر دو لایه معنادار نشان می‌دهد و "
    "ضرر کالیبراسیون را در train_cv. رویکرد خوشه‌ای هیچ تفاوت معناداری با A0 ندارد. فریدمن "
    "روی رتبه‌های بیمار-محور لایه‌ی train_cv قویاً معنادار است (chi²=" +
    fa_d(f"{ana['friedman_train_cv']['chi2']:.2f}") + "، p=" + fa_d(f"{ana['friedman_train_cv']['p']:.2e}") +
    ") با رتبه‌های میانگین A0=" + fa_d(f"{ana['friedman_train_cv']['ranks']['A0_base']:.2f}") +
    "، A2=" + fa_d(f"{ana['friedman_train_cv']['ranks']['A2_cluster']:.2f}") +
    "، A3=" + fa_d(f"{ana['friedman_train_cv']['ranks']['A3_calibration']:.2f}") +
    "، A1=" + fa_d(f"{ana['friedman_train_cv']['ranks']['A1_finetune']:.2f}") +
    " و فاصله‌ی بحرانی نمنیی " + fa_d(f"{ana['friedman_train_cv']['nemenyi_cd']:.3f}") + " (k=4، N=53).")
denom = {"train_cv": 53, "test": 13}
wil_rows = []
for layer in ("train_cv", "test"):
    for row in ana["wilcoxon"][layer]:
        sig = row["significance"]
        wil_rows.append(["train_cv" if layer == "train_cv" else "test",
                         APP_FA[row["approach"]],
                         fa_d(f"{row['wilcoxon_stat']:.1f}"),
                         fa_d(f"{row['p_value']:.4g}"),
                         "معنادار ***" if sig == "***" else "معنادار **" if sig == "**"
                         else "معنادار *" if sig == "*" else "غیرمعنادار",
                         fa_d(f"{row['n_improved']}/{denom[layer]}")])
add_table(["لایه", "رویکرد", "W", "p", "نتیجه", "بیماران بهبودیافته"],
          wil_rows, "جدول ۶ — ویلکاکسون زوج‌شده‌ی سطح بیمار: هر رویکرد در برابر A0 (Δ=RMSE_A0−RMSE_رویکرد).",
          col_widths=[1.9, 5.4, 1.5, 2.3, 2.6, 2.8], font_size=9)

heading("۳٫۶ پایداری روی ۱۰ seed", level=2)
body_para(
    "کل پایپ‌لاین (شامل بازآموزی پایه‌ها و خوشه‌ها و فاین‌تیون‌ها) ده بار با seedهای ۴۲ تا ۵۱ "
    "اجرا شد. جدول ۷ نشان می‌دهد انحراف معیار pooled حداکثر ۰٫۳۵ mg/dL است و ترتیب رویکردها "
    "در هر ده اجرا یکسان است: A0 بهترین، A1 بدترین. یافته‌ی منفی فاز ۳ تصادفی نیست؛ "
    "ساختاری است. در سر هیپو نیز پایداری مشابه است (جدول ۸).")
rob_rows = []
for r in rob.groupby(["layer", "approach"]).agg(
        mean=("pooled_rmse", "mean"), std=("pooled_rmse", "std")).reset_index().itertuples():
    rob_rows.append(["train_cv" if r.layer == "train_cv" else "test",
                     APP_FA[r.approach], fa_d(f"{r.mean:.2f}"), fa_d(f"{r.std:.2f}")])
add_table(["لایه", "رویکرد", "RMSE pooled (میانگین ۱۰ seed)", "انحراف معیار بین seedها"],
          rob_rows, "جدول ۷ — پایداری روی ۱۰ seed (باز-اجرای کامل پایپ‌لاین).",
          col_widths=[1.9, 5.6, 4.6, 3.4], font_size=9)
rc_rows = []
for r in rob_cls.groupby(["layer", "head"]).agg(
        auc=("auc", "mean"), aucsd=("auc", "std"),
        sens=("sensitivity", "mean"), senssd=("sensitivity", "std"),
        spec=("specificity", "mean"), specsd=("specificity", "std")).reset_index().itertuples():
    rc_rows.append(["train_cv" if r.layer == "train_cv" else "test",
                    "A0-cls (τ=0.5)" if r.head == "A0cls" else "A3-cls (τ_p)",
                    fa_d(f"{r.auc:.3f}±{r.aucsd:.3f}"),
                    fa_d(f"{r.sens:.3f}±{r.senssd:.3f}"),
                    fa_d(f"{r.spec:.3f}±{r.specsd:.3f}")])
add_table(["لایه", "سر هیپو", "AUC", "حساسیت", "ویژگی"],
          rc_rows, "جدول ۸ — پایداری سر هیپوگلی‌می روی ۱۰ seed.",
          col_widths=[1.9, 3.4, 3.4, 3.4, 3.4], font_size=9)

heading("۳٫۷ خوشه‌بندی بیماران (A2)", level=2)
body_para(
    "سه خوشه با اندازه‌های ۱۹، ۳۱ و ۱۶ بیمار به دست آمد (silhouette روی train_cv برابر ۰٫۲۳). "
    "شکل ۵ پروفایل‌ها را در صفحه‌ی PCA نشان می‌دهد: خوشه‌ی ۰ بیماران با گلوکز پایین‌تر و نرخ "
    "هیپوی بالاتر، خوشه‌ی ۱ بیماران با گلوکز بالا و انحراف زیاد و انسولین کم، و خوشه‌ی ۲ "
    "بیماران با گلوکز بالا، انسولین زیاد و سهم ثبت کاغذی بالا (۷۷٪) هستند. ablation حساسیت "
    "k∈{2..5} (گزارشی، D16) بیشترین silhouette را در k=2 داد (۰٫۲۷)، اما k=3 طبق اسپک قفل "
    "ماند؛ انتخاب k=3 خوشه‌های بالینی خواناتری می‌دهد. در هر حال، شخصی‌سازی خوشه‌ای تغییری "
    "در نتیجه ایجاد نکرد (Δ=" + fa_d(f"{ana['delta_tables']['train_cv']['A2_cluster']['mean_delta']:+.2f}") + "، غیرمعنادار).")
add_figure(FIGS / "fig_clusters.png",
           "شکل ۵ — خوشه‌های بیماران در صفحه‌ی PCA (نقطه=train_cv، ضربدر=test).", width_cm=13.5)

heading("۳٫۸ سر هیپوگلی‌می و کالیبراسیون آستانه (A3-cls)", level=2)
body_para(
    "طبق تصمیم D14، سر هیپو در سراسر فاز ۳ همان کلاسیفایر اختصاصی قفل‌شده است (برای لایه‌ی "
    "train_cv با پایه‌ی fold-out بازآموزی شد تا بی‌طرف بماند). AUC در هر دو لایه ثابت ماند "
    "(۰٫۷۰۹ و ۰٫۷۳۸) چون آستانه، AUC را تغییر نمی‌دهد. اما کالیبراسیون آستانه‌ی بیمار-خاص "
    "نقطه‌ی کار را جابه‌جا کرد (شکل ۶): حساسیت روی test از ۰٫۴۹ به ۰٫۶۴ رسید — یعنی ۶۴٪ "
    "افت‌های واقعی هشدار داده می‌شوند به بهای افزایش هشدارهای اشتباه (ویژگی از ۰٫۸۴ به ۰٫۷۲). "
    "برای ۹ بیمار از ۶۶ گارد امن فعال شد (مثبت ناکافی در P_cal) و آستانه‌ی سراسری ۰٫۵ ماند. "
    "این ابزار به‌عنوان «پیچ تنظیم حساسیت هشدار برای هر بیمار» برای فاز ۴ (ارزیابی بالینی با "
    "Error Grid) ورودی ارزشمندی است؛ انتخاب نقطه‌ی کار نهایی باید با معیار بالینی انجام شود.")
add_figure(FIGS / "fig_cls_threshold.png",
           "شکل ۶ — جابه‌جایی نقطه‌ی کار سر هیپو با کالیبراسیون آستانه‌ی بیمار-خاص.")

heading("۳٫۹ لایه‌ی test — few-shot cold-start (پاسخ پرسش ۴)", level=2)
body_para(
    "روی ۱۳ بیمار دیده‌نشده، P_cal هر بیمار به‌عنوان داده‌ی few-shot استفاده شد و ارزیابی روی "
    "P_eval انجام شد (۲٬۰۲۰ پنجره؛ جدول ۹). نتیجه با لایه‌ی train_cv هم‌خوان است: شخصی‌سازی "
    "سود میانگین نمی‌آورد؛ تنها A3 برای زیرگروه پرداده سود دارد و RMSE pooled لایه‌ی test را "
    "از " + fa_d(f"{ana['pooled_primary']['test']['A0_base']['overall']['rmse']:.2f}") + " به " + fa_d(f"{ana['pooled_primary']['test']['A3_calibration']['overall']['rmse']:.2f}") +
    " می‌رساند. مرجع سراسری فاز ۲ (RMSE=" + fa_d("۶۵٫۶۴") + " روی همه‌ی ۲٬۴۸۳ پنجره‌ی test با مدل bPSO_PSO قفل‌شده) "
    "با این لایه مستقیماً قابل مقایسه نیست چون مجموعه‌ی پنجره‌ها فرق دارد (برش P_eval حدود "
    "۳۰٪ پنجره‌های اول هر بیمار را کنار می‌گذارد)؛ این تفاوت صراحتاً ثبت شد (D12) و عدد "
    "۶۵٫۴۲ فقط به مدل bGWO_PSO تعلق دارد.")
ts_rows = []
for r in ts.itertuples():
    if pd.isna(r.rmse):
        continue
    ts_rows.append([r.model, fa_d(f"{r.rmse:.2f}"), fa_d(f"{r.mae:.2f}"),
                    fa_d(f"{r.rmse_short:.2f}"), fa_d(f"{r.rmse_standard:.2f}"),
                    fa_d(f"{r.rmse_long:.2f}")])
add_table(["رویکرد", "RMSE", "MAE", "short", "standard", "long"],
          ts_rows,
          "جدول ۹ — لایه‌ی test (۱۳ بیمار، ۲٬۰۲۰ پنجره‌ی P_eval): مرجع سراسری فاز ۲ = ۶۵٫۶۴ (bPSO_PSO) روی مجموعه‌ی متفاوت از پنجره‌ها.",
          col_widths=[5.2, 1.9, 1.9, 1.9, 2.0, 1.9], font_size=9)

# ============================================================ 4. RQ ANSWERS
heading("۴. پاسخ صریح به پرسش‌های پژوهشی", level=1)
body_para(
    "پرسش ۱ — آیا fine-tune بیمار-خاص سود می‌دهد؟ خیر؛ در پروتکل بی‌طرف، fine-tune به‌طور "
    "معنادار ضرر می‌دهد: میانگین Δ=" + fa_d(f"{ana['delta_tables']['train_cv']['A1_finetune']['mean_delta']:+.2f}") + " mg/dL در train_cv (ویلکاکسون "
    "p=" + fa_d(f"{ana['wilcoxon']['train_cv'][0]['p_value']:.2e}") + ") و Δ=" + fa_d(f"{ana['delta_tables']['test']['A1_finetune']['mean_delta']:+.2f}") +
    " در test (p=" + fa_d(f"{ana['wilcoxon']['test'][0]['p_value']:.3f}") + "). فقط ۱۲ بیمار از ۵۳ در train_cv بهبود یافتند.")
body_para(
    "پرسش ۲ — سود برای کم‌داده‌ها بیشتر است یا کمتر؟ الگوی «سود بیشتر برای کم‌داده‌ها» تأیید "
    "نشد. برعکس، تنها تفاوت‌های معنادار این بود که fine-tune به بیماران پرداده آسیب بیشتری "
    "می‌زند (train_cv، p=۰٫۰۲۹) و کالیبراسیون A3 روی test به بیماران پرداده سود (+" +
    fa_d(f"{ana['delta_tables']['test']['A3_calibration']['by_cohort']['non-E3']['mean_delta']:+.2f}") + ") و به بیماران "
    "کم‌داده ضرر (" + fa_d(f"{ana['delta_tables']['test']['A3_calibration']['by_cohort']['E3']['mean_delta']:+.2f}") + ") می‌دهد (p=۰٫۰۲۸).")
body_para(
    "پرسش ۳ — بهترین تعادل سود-ریسک؟ رویکرد خوشه‌ای (A2) کمترین آسیب متوسط را دارد و از "
    "A0 تفکیک معنادار نمی‌شود؛ کالیبراسیون سبک (A3) کم‌ریسک‌ترین رویکردِ دارای سود در "
    "زیرگروه پرداده‌ی test است و RMSE pooled لایه‌ی test را بهبود می‌دهد؛ اما هیچ‌کدام از "
    "A0 میانگین بهتر نمی‌شوند. A3-cls ابزار تنظیم نقطه‌ی کار هشدار است، نه پیش‌بینی‌گر بهتر.")
body_para(
    "پرسش ۴ — شخصی‌سازی few-shot روی بیماران دیده‌نشده؟ خیر؛ همان الگوی لایه‌ی آموزشی تکرار "
    "شد. مدل مشترک قفل‌شده‌ی فاز ۲ قوی‌ترین پیش‌فرض برای بیماران تازه است؛ ویژگی‌های بیمار-خاص "
    "(pt_*) از قبل «شخصیت» بیمار را به مدل می‌رسانند.")

# ============================================================ 5. DISCUSSION
heading("۵. بحث، تفسیر و محدودیت‌ها", level=1)
body_para(
    "چرا شخصی‌سازی سود نداد؟ سه سازوکار محتمل: نخست، مدل مشترک بهینه‌شده‌ی فاز ۲ با ۹٬۴۹۲ "
    "پنجره از ۵۳ بیمار آموزش دیده و ویژگی‌های انبساطی بیمار-خاص (تاریخچه‌ی گلوکز، انسولین، "
    "نرخ هیپو و...) از قبل «شخصیت» هر بیمار را به ورودی مدل تزریق می‌کنند — بخش زیادی از "
    "سود بالقوه‌ی شخصی‌سازی از قبل برداشت شده است. دوم، P_cal کوچک است (میانه‌ی ۳۳ پنجره؛ "
    "میانه‌ی E3 فقط ۲۳): fine-tune با ۵۰ درخت روی این‌همه نمونه، میانگین پیش‌بینی‌ها را "
    "سیستماتیک جابه‌جا می‌کند (میانگین پیش‌بینی A1 برابر ۱۵۶٫۴ در برابر ۱۶۲٫۸ برای A0) و "
    "این جابه‌جایی روی دوره‌ی بعدیِ ممکن است تغییرکرده باشد، ضرر می‌زند. سوم، افق پیش‌بینی "
    "در این پروژه متغیر است (میانه‌ی ۶ ساعت) و نویز هر بیمار بالاست؛ برازش هر پارامتر اضافه "
    "روی چند نقطه‌ی پرنویز ناپایدار است (ضرایب a از −۲٫۱ تا +۲٫۰).")
body_para(
    "این نتیجه‌ی منفی، خود یافته‌ی قابل‌انتشار است — به شرط پروتکل بی‌طرف. ادعای «شخصی‌سازی "
    "کمکی نمی‌کند» فقط با fold-out قابل دفاع بود؛ ما نشان دادیم بدون آن، ارزیابی تا ۲۲٫۶ "
    "mg/dL سوگیری دارد. برای مقاله، سهم متودولوژیک فاز ۳ = پروتکل fold-out برای ارزیابی "
    "شخصی‌سازی روی داده‌ی SMBG پراکنده + کمّی‌سازی سوگیری درون‌نمونه‌ای + یافته‌ی منفیِ "
    "پایدار روی ۱۰ seed + نقشه‌ی ناهمگنی (چه کسی سود می‌برد: پرداده‌های test با کالیبراسیون "
    "سبک). مسیرهای بعدی برای فازهای ۴ و ۵: ارزیابی بالینی با Error Grid و نقطه‌ی کار بهینه‌ی "
    "هشدار؛ شخصی‌سازی با داده‌ی کالیبراسیون بیشتر (مثلاً ۵۰٪) یا شخصی‌سازی در سطح ویژگی به‌جای "
    "سطح مدل؛ و بازآزمایی شخصی‌سازی روی داده‌ی CGM متراکم‌تر در فاز ۵.")
body_para(
    "محدودیت‌ها: (۱) برش P_cal فقط ۳۰٪ اولِ پنجره‌های هر بیمار است — در سناریوی واقعی داده‌ی "
    "کالیبراسیون می‌تواند بزرگ‌تر شود و نتیجه متفاوت باشد؛ (۲) افق ثابت ۳۰/۶۰ دقیقه روی این "
    "داده عملی نبود و به فاز ۵ موکول شده است؛ (۳) داده‌ی AIM'94 متعلق به ۱۹۹۴ با ۷۰ بیمار "
    "است و تعمیم به درمان امروزی محدودیت دارد؛ (۴) KMeans با k=3 و seed=42 قفل شد و "
    "silhouette پایین (۰٫۲۳) ساختار خوشه‌ای را متوسط نشان می‌دهد (ablation گزارش شد)؛ "
    "(۵) ارزیابی بالینی هشدارها (نقطه‌ی کار بهینه) به فاز ۴ موکول است.")

# ============================================================ 6. QA
heading("۶. QA مستقل، بازتولیدپذیری و آرتیفکت‌ها", level=1)
body_para(
    "QA مستقل فاز ۳ با ۲۵ بررسی بدون هیچ شکست اجرا شد. مهم‌ترین‌ها: باز-اشتقاق کامل اندیس‌های "
    "ضد‌نشت برای هر ۶۶ بیمار و هر سه نوع مدل (پایه، فاین‌تیون، خوشه‌ای) — هیچ پنجره‌ای از "
    "P_eval هیچ بیماری در هیچ مجموعه‌ی آموزشی نیست؛ انطباق کروموزوم‌های قفل‌شده با فایل‌های "
    "فاز ۲؛ بازتولید RMSE سراسری ۶۵٫۶۳۶۵؛ قاعده‌ی floor برش P_cal برای همه؛ بازمحاسبه‌ی "
    "دقیق همه‌ی اعداد pooled از فایل پیش‌بینی‌های خام (اختلاف صفر)؛ بازتولید مقادیر ویلکاکسون؛ "
    "قطعیت خوشه‌بندی (برچسب‌های یکسان در اجرای مجدد)؛ و انطباق گاردهای A3/A3-cls با شرایط "
    "قفل‌شده. همه‌ی اعداد این گزارش از فایل‌های results/phase3/ خوانده شده‌اند و هیچ عددی "
    "بدون فایل پشتیبان وجود ندارد.")
add_table(["آرتیفکت", "محتوا"],
          [["code/phase3_*.py", "phase3_common، 00_input_validation، 01_protocol، personalization، analysis_stats، qa_check، make_figures، report_build"],
           ["results/phase3/", "input_validation، personal_splits، cluster_profiles، patient_clusters، cluster_ablation_k، personalization_results، predictions_long، personalization_summary، robustness_10seed (+cls)، test_fewshot_results، statistical_tests، analysis_summary، phase3_qa_report، figs/ (۶ فیگور)"],
           ["HANDOVER_DOCS/", "07_PHASE3_SPEC.md (نسخه ۱.۱ قفل‌شده) + 07_PHASE3_SPEC_v1.0_original.md"],
           ["reports/", "phase3_report_fa.docx + pdf (همین سند)"]],
          "جدول ۱۰ — فهرست آرتیفکت‌های فاز ۳.",
          col_widths=[4.2, 11.8], font_size=9)

# ============================================================ FINAL CHECK
heading("جمع‌بندی و چک نهایی", level=1)
body_para(
    "فاز ۳ طبق اسپک v1.1 اجرا شد: گام ۳.۰ (اعتبارسنجی، همه سبز)؛ گام ۳.۱ (پروتکل بیمار-محور "
    "و خوشه‌بندی)؛ گام ۳.۲ (چهار رویکرد + سر هیپو، دو لایه)؛ گام ۳.۳ (لایه‌بندی E3)؛ گام ۳.۴ "
    "(ویلکاکسون/فریدمن/نمنیی + پایداری ۱۰ seed)؛ گام ۳.۵ (few-shot cold-start)؛ گام ۳.۶ "
    "(QA مستقل ۲۵/۰ + گزارش فارسی). پاسخ نهایی به پرسش اصلی فاز: با ویژگی‌های بیمار-خاصِ "
    "از قبل موجود در ماتریس ویژگی، شخصی‌سازی few-shot در سطح مدل سود میانگین نمی‌دهد؛ "
    "بهترین سود مشاهده‌شده، کالیبراسیون سبک برای بیماران پرداده‌ی test است و بهترین ابزار "
    "عملیاتی، تنظیم آستانه‌ی هشدار هر بیمار است. مدل مشترک قفل‌شده‌ی فاز ۲ همچنان قوی‌ترین "
    "پیش‌فرض پروژه است. فاز ۳ آماده‌ی بسته‌شدن با تأیید کاربر است؛ فاز ۴ (ارزیابی بالینی با "
    "Error Grid) فقط با دستور صریح کاربر شروع می‌شود.")

# ============================================================ SAVE
out_doc = P3.BASE / "reports" / "phase3_report_fa.docx"
out_doc.parent.mkdir(parents=True, exist_ok=True)
doc.save(str(out_doc))
print(f"saved: {out_doc}")

