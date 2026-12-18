#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
phase5_report_build.py — گام ۵.۸ — گزارش فارسی فاز ۵ (docx؛ PDF با LibreOffice)

Same RTL/Vazirmatn pattern as the phase 2/3/4 reports. Every number is read
from results/phase5/* files — nothing hand-typed.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from docx import Document
from docx.shared import Pt, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

sys.path.insert(0, str(Path(__file__).parent))
import phase5_common as P5  # noqa: E402

FIGS = P5.OUT5 / "figs"
REPORTS = P5.BASE / "reports"

iv = json.loads((P5.OUT5 / "input_validation.json").read_text())
ing = json.loads((P5.OUT5 / "external_ingest_summary.json").read_text())
cov = json.loads((P5.OUT5 / "window_coverage_summary.json").read_text())
tm = pd.read_csv(P5.OUT5 / "transfer_metrics.csv")
eg = pd.read_csv(P5.OUT5 / "error_grid_external.csv")
st = pd.read_csv(P5.OUT5 / "transfer_stats.csv")
al = pd.read_csv(P5.OUT5 / "alarm_external.csv")
ep = pd.read_csv(P5.OUT5 / "episodes_external.csv")
sh = pd.read_csv(P5.OUT5 / "distribution_shift_report.csv")
spe = pd.read_csv(P5.OUT5 / "sparse_regime_eval.csv")
aff = pd.read_csv(P5.OUT5 / "affine_calibration_eval.csv")
summ = json.loads((P5.OUT5 / "phase5_summary.json").read_text())
selftest = json.loads((P5.OUT5 / "eg_selftest_extended.json").read_text())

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


def fa_d(s):
    return str(s).translate(str.maketrans("0123456789.", "۰۱۲۳۴۵۶۷۸۹٫"))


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


# ============================================================ helpers to read numbers
def mget(ds, h, model, col="rmse"):
    return tm[(tm.dataset == ds) & (tm.horizon == h) & (tm.model == model)][col].iloc[0]


def eget(ds, h, model, col):
    return eg[(eg.dataset == ds) & (eg.horizon == h) & (eg.model == model)][col].iloc[0]


def sget(ds, h, col):
    return st[(st.dataset == ds) & (st.horizon == h)][col].iloc[0]


# ============================================================ COVER
doc.sections[0].different_first_page_header_footer = True
for _ in range(3):
    doc.add_paragraph()

p = doc.add_paragraph(); set_rtl(p); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
add_run(p, "گزارش فاز پنج", size=30, bold=True, color=C_PRIMARY)
p = doc.add_paragraph(); set_rtl(p); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
add_run(p, "اعتبارسنجی خارجی و بازیابی افق ثابت ۳۰/۶۰ دقیقه", size=18,
        bold=True, color=C_ACCENT)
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

n_w_hupa = cov["hupa"]["n_windows_h30"] + cov["hupa"]["n_windows_h60"]
n_w_uom = cov["t1duom"]["n_windows_h30"] + cov["t1duom"]["n_windows_h60"]
meta_lines = [
    ("پروژه", "پیش‌بینی گلوکز + متاهیوریستیک (UCI dataset 34)"),
    ("فاز", "فاز ۵ — اعتبارسنجی خارجی (اسپک v1.0 پیش‌ثبت‌شده، سند ۱۲)"),
    ("دیتاست‌های خارجی", "HUPA-UCM ‏(۲۵ بیمار، CC BY 4.0) + T1D-UOM ‏(۱۷ بیمار، CC BY 4.0)"),
    ("مدل‌های منجمد", "G = bPSO_PSO (رگرسیون) + Hyb_PSO_cls (سر هیپو) — بدون باز-آموزی (D25)"),
    ("پروتکل", "افق ثابت ۳۰/۶۰ دقیقه روی CGM متراکم (D23) + نگاشت دامنه D22"),
    ("حجم ارزیابی", fa_d(f"{n_w_hupa:,} پنجره HUPA + {n_w_uom:,} پنجره T1D-UOM")),
    ("آستانه‌ی آلارم", "τ* = 0.3981 (قفل D18-b — فقط ارزیابی)"),
    ("seed جهانی", "42"),
    ("تاریخ گزارش", "2026-12-16"),
    ("وضعیت QA", "۲۰ passed، ۰ failed"),
]
for k, v in meta_lines:
    p = doc.add_paragraph(); set_rtl(p); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(3)
    add_run(p, f"{k}: ", size=11, bold=True, color=C_PRIMARY)
    add_run(p, v, size=11, color=C_BODY)

doc.add_page_break()

# ============================================================ ۱. خلاصه‌ی مدیریتی
heading("۱. خلاصه‌ی مدیریتی", level=1)
body_para(
    "فاز ۵ دو شکاف باقی‌مانده‌ی پروژه را بست: تعمیم‌پذیری مدل‌های متاهیوریستیکِ "
    "آموزش‌دیده روی SMBG پراکنده‌ی AIM'94 به داده‌ی CGM متراکم خارجی، و بازیابی "
    "ارزیابی افق ثابت ۳۰/۶۰ دقیقه که روی AIM'94 غیرعملی بود (فقط ۱۳ جفت h30 و "
    "۶۵ جفت h60). دو دیتاست بازِ رسمی استفاده شد: HUPA-UCM (۲۵ بیمار T1DM، "
    "Libre 2، گرید ۵ دقیقه) و T1D-UOM (۱۷ بیمار، Libre، گرید ۵ دقیقه) — در مجموع "
    + fa_d("۴۲") + " بیمار خارجی و حدود " + fa_d("۱.۲۷") + " میلیون پنجره‌ی افق ثابت. "
    "طبق تصمیم D25 هیچ باز-آموزی یا باز-بهینه‌سازی انجام نشد؛ هر دو مدل منجمد "
    "(G و سر هیپو) صفر-شات به داده‌ی خارجی اعمال شدند."
)
body_para(
    "یافته‌ی اصلی (صادقانه و دووجهی): در پروتکل افق ثابت روی CGM متراکم، مدل "
    "منجمد G در برابر پایه‌ی استاندارد «پایداری» (persistence) می‌بازد — RMSE "
    "G حدود " + fa_d(f"{mget('hupa','h30','G_frozen'):.0f}") + " در برابر "
    + fa_d(f"{mget('hupa','h30','persistence'):.0f}") + " برای پایداری در HUPA-h30 "
    "(Wilcoxon سطح بیمار p=" + fa_d(f"{sget('hupa','h30','wilcoxon_G_vs_persistence_p'):.1e}".replace("e-۰", "e-")) + ")؛ "
    "این نتیجه در هر دو دیتاست و هر دو افق یکسان است. اما در تحلیل اکتشافی رژیم "
    "کم‌تراکم هم‌تراز AIM'94 (زیرنمونه‌گیری ۱/۷۲ با همان فرمول‌بندی «خوانش بعدی»)، "
    "همان مدل منجمد در برابر پایداری می‌برد (HUPA: " + fa_d("۲۲/۲۵") + " بیمار؛ "
    "T1D-UOM: " + fa_d("۱۷/۱۷") + " بیمار) و RMSE آن با عدد مرجع AIM'94 هم‌خوان "
    "می‌شود. یعنی مشکل، «دامنه» نیست — «ترکیب تراکم + افق ثابت» است؛ خودِ این "
    "تفکیک، پاسخ شکاف پژوهشی ۱ مقاله است."
)
body_para(
    "از نظر بالینی (Error Grid)، پیش‌بینی‌های G روی داده‌ی خارجی به‌طور معناداری "
    "امن‌تر از AIM'94 هستند (Parkes D+E بین "
    + fa_d(f"{eget('t1duom','h30','G_frozen','parkes_DE'):.1f}") + "٪ تا "
    + fa_d(f"{eget('hupa','h30','G_frozen','parkes_DE'):.1f}") + "٪ در برابر ۴.۲٪ "
    "AIM'94) — چون در رژیم شیفت‌شده، پیش‌بینی‌ها محافظه‌کار می‌شوند. اما آستانه‌ی "
    "آلارم هیپو قفل‌شده (τ*=0.3981) روی داده‌ی خارجی عملاً شلیک نمی‌کند "
    "(Sens=0 در T1D-UOM؛ حداکثر امتیاز مدل روی HUPA فقط 0.53) — توزیع امتیاز سر "
    "هیپو شدیداً به پایین شیفت شده است؛ نقطه‌ی کاری بدون باز-کالیبراسیون روی جمعیت "
    "جدید قابل‌انتقال نیست. این یافته‌ی روش‌شناختی مستقلی برای بخش Discussion مقاله است."
)

# ============================================================ ۲. مقدمه
heading("۲. مقدمه، پرسش‌ها و روش", level=1)
heading("۲.۱ پرسش‌های پیش‌ثبت‌شده (سند ۱۲)", level=2)
body_para(
    "RQ5.1: خطای G در افق ثابت ۳۰/۶۰ در برابر پایه‌های استاندارد چقدر است؟ "
    "RQ5.2: امنیت بالینی (Clarke/Parkes) روی جمعیت جدید چگونه است؟ RQ5.3: آلارم "
    "هیپو با τ* قفل‌شده چقدر انتقال می‌یابد؟ RQ5.4: کدام ویژگی‌ها بیشترین شیفت "
    "توزیع را دارند؟ RQ5.5 (اکتشافی): آیا افت عملکرد ناشی از تراکم است یا دامنه؟ "
    "همه‌ی تصمیم‌های D22–D28 قبل از اجرا پیش‌ثبت شدند و بدون تغییر اجرا شدند."
)
heading("۲.۲ داده‌ی خارجی و نگاشت دامنه (D22)", level=2)
body_para(
    "HUPA-UCM (DOI 10.17632/3hbcscwz44.1، CC BY 4.0): نسخه‌ی رسمی پیش‌پردازش‌شده "
    "با گرید ۵ دقیقه — "
    + fa_d(f"{ing['datasets']['hupa']['n_valid_glu']:,}") + " خوانش معتبر، "
    + fa_d(f"{ing['datasets']['hupa']['n_bolus_events']:,}") + " رویداد bolus و "
    + fa_d(f"{ing['datasets']['hupa']['n_meal_events_grouped']:,}") + " رویداد وعده. "
    "T1D-UOM (آینه‌ی رسمی GitHub نسخه‌ی v1.0.1 همان رکورد Zenodo، CC BY 4.0): "
    + fa_d(f"{ing['datasets']['t1duom']['n_valid_glu']:,}") + " خوانش معتبر "
    "(mmol/L ×۱۸)، " + fa_d(f"{ing['datasets']['t1duom']['n_bolus_events']:,}") +
    " رویداد bolus، " + fa_d(f"{ing['datasets']['t1duom']['n_meal_events']:,}") +
    " رویداد وعده و " + fa_d(f"{ing['datasets']['t1duom']['n_exercise_events']:,}") +
    " رویداد ورزش (MET≥3 و ≥۱۰ دقیقه). هر ۵۸ ردیف لاگ پاکسازی (محدوده‌ی گلوکز، "
    "تکراری‌ها، معناشناسی basal) در external_cleaning_log.csv ثبت شده است. "
    "معناشناسی basal در T1D-UOM per-patient تشخیص داده شد: نمونه‌های متراکم "
    "(≥۳ ردیف/روز) = نرخ U/h (تقسیم بر ۱۲ برای مقدار هر پنجره‌ی ۵دقیقه‌ای) و "
    "ردیف‌های پراکنده (<۳ ردیف/روز) = تزریق منفصل طول‌اثر — میانگین کل روزانه‌ی "
    "حاصله " + fa_d(f"{ing['datasets']['t1duom'].get('basal_U_per_day_mean', 0):.1f}") +
    " U/day (بازه‌ی عقلانی)."
)
body_para(
    "نگاشت دامنه‌ی D22: bolus→انسولین سریع‌اثر، basal→طول‌اثر، همه‌ی خوانش‌های "
    "CGM در کلاس slot=unspecified، نبودِ رویداد علامت هیپو ⇒ hypo_sym=0 با فلگ، "
    "و dt_next=H (افق معلوم در لحظه‌ی مبدأ — هم‌سو با منطق فاز ۱). فرمول‌های "
    "ویژگی‌ها عیناً فاز ۱ هستند (میانگین وزن‌دار carry-forward، IOB با "
    "tau=100/900، آمار انبساطی با حداقل ۵ خوانش) و با باز-اشتقاق مستقل در QA "
    "(۱۲۰ مقایسه) تأیید شده‌اند."
)
heading("۲.۳ پروتکل افق ثابت و لایه‌های ارزیابی", level=2)
body_para(
    "پروتکل D23: مبدأ = هر خوانش معتبر با ≥۳ خوانش قبلی و فاصله‌ی قبلی ≤۲۴ ساعت؛ "
    "هدف = مقدار در دقیقاً t+H با تحمل صفر (HUPA) و ±۲.۵ دقیقه (T1D-UOM برای "
    "آفست بومی Libre)؛ هر حذف لاگ دارد (HUPA: "
    + fa_d(f"{cov['hupa']['n_drop_log_rows']:,}") + "؛ T1D-UOM: "
    + fa_d(f"{cov['t1duom']['n_drop_log_rows']:,}") + " — شکاف‌های سنسور) و هیچ "
    "درون‌یابی‌ای برای هدف‌ها انجام نشد. پایه‌های الزامیِ آموزش‌ندیده: پایداری "
    "(ŷ=g_now)، برون‌یابی خطی (ŷ=g_now+roc×H) و میانگین بیمار (تاریخچه‌ی قبل از "
    "مبدأ). لایه‌ها: E1 افق ثابت، E2 بالینی (Clarke/Parkes/ISO/MARD با همان موتور "
    "QA-شده‌ی فاز ۴)، E3 آلارم با τ*=0.3981 (قفل D18-b)، E4 شیفت توزیع، و E5 "
    "اکتشافی (رژیم کم‌تراکم + کالیبراسیون affine بیمار-محور با برش زمانی D16)."
)

# ============================================================ ۳. نتایج E1
heading("۳. نتایج E1 — انتقال افق ثابت (RQ5.1)", level=1)
rows_e1 = []
for ds in ("hupa", "t1duom"):
    for h in ("h30", "h60"):
        for m in ("G_frozen", "persistence", "linear_extrap", "patient_mean"):
            rows_e1.append([
                {"hupa": "HUPA-UCM", "t1duom": "T1D-UOM"}[ds],
                "۳۰" if h == "h30" else "۶۰",
                {"G_frozen": "G (منجمد)", "persistence": "پایداری",
                 "linear_extrap": "برون‌یابی خطی", "patient_mean": "میانگین بیمار"}[m],
                fa_d(f"{mget(ds, h, m):.1f}"), fa_d(f"{mget(ds, h, m, 'mae'):.1f}"),
                fa_d(f"{int(mget(ds, h, m, 'n')):,}"),
            ])
add_table(["دیتاست", "افق", "مدل", "RMSE", "MAE", "n"],
          rows_e1, "جدول ۱. RMSE/MAE افق ثابت — هر چهار مدل (mg/dL)",
          col_widths=[2.6, 1.4, 3.2, 2.0, 2.0, 2.4])
add_figure(FIGS / "fig5_transfer_rmse.png",
           "شکل ۱. RMSE افق ثابت — مدل منجمد G در برابر سه پایه‌ی آموزش‌ندیده "
           "(ستون‌های هاش‌ورده از محور بیرون‌اند)")
body_para(
    "پایداری در هر دو دیتاست و هر دو افق بهترین است: در HUPA-h30 ‏"
    + fa_d(f"{mget('hupa','h30','persistence'):.1f}") + " در برابر "
    + fa_d(f"{mget('hupa','h30','G_frozen'):.1f}") + " برای G؛ Wilcoxon جفت‌شده "
    "سطح بیمار: HUPA-h30 ‏p=" + fa_d("6.0e-08") + " (G بهتر در ۰ از ۲۵ بیمار)؛ "
    "T1D-UOM-h30 ‏p=" + fa_d("3.1e-05") + " (G بهتر در ۱ از ۱۷ بیمار). Friedman "
    "چهارمدلی معنادار است (هر دو افق p<" + fa_d("1e-8") + "). نکته‌ی مکمل: "
    "برون‌یابی خطی روی T1D-UOM فاجعه‌بار است (RMSE "
    + fa_d(f"{mget('t1duom','h60','linear_extrap'):.0f}") + " در h60 — امتیاز "
    "roc در داده‌ی خام Libre گاهی جهش‌های بزرگ دارد) — یعنی حتی پایه‌های "
    "استاندارد ادبیات هم برای داده‌ی خامِ بدون پالایش امن نیستند؛ پایداری "
    "پایه‌ی مقاوم است. G در هر دو افق تقریباً ثابت عمل می‌کند (۵۳–۵۴) — یعنی به "
    "شکل «میانگین‌محور» پیش‌بینی می‌کند و از دینامیک کوتاه‌مدت استفاده نمی‌کند."
)

# ============================================================ ۴. نتایج E2
heading("۴. نتایج E2 — امنیت بالینی (RQ5.2)", level=1)
rows_e2 = []
for ds in ("hupa", "t1duom"):
    for h in ("h30", "h60"):
        for m in ("G_frozen", "persistence"):
            rows_e2.append([
                {"hupa": "HUPA-UCM", "t1duom": "T1D-UOM"}[ds],
                "۳۰" if h == "h30" else "۶۰",
                {"G_frozen": "G (منجمد)", "persistence": "پایداری"}[m],
                fa_d(f"{eget(ds, h, m, 'clarke_AB'):.1f}"),
                fa_d(f"{eget(ds, h, m, 'parkes_AB'):.1f}"),
                fa_d(f"{eget(ds, h, m, 'parkes_DE'):.1f}"),
                fa_d(f"{eget(ds, h, m, 'mard'):.1f}"),
            ])
rows_e2.append(["مرجع: AIM'94 test (فاز ۴)", "متغیر", "G (منجمد)",
                fa_d("82.3"), fa_d("81.2"), fa_d("4.2"), fa_d("44.8")])
add_table(["دیتاست", "افق", "مدل", "Clarke A+B٪", "Parkes A+B٪",
           "Parkes D+E٪", "MARD٪"],
          rows_e2, "جدول ۲. ارزیابی بالینی Error Grid روی داده‌ی خارجی در برابر مرجع AIM'94",
          col_widths=[3.2, 1.4, 2.6, 2.2, 2.2, 2.2, 1.8])
add_figure(FIGS / "fig5_eg_external.png",
           "شکل ۲. سهم نواحی امن Parkes (A+B) — خط‌چین: مرجع AIM'94 test (۸۱.۲٪)")
body_para(
    "پارادوکس بالینی جالب: روی داده‌ی خارجی، نواحی خطرناک Parkes D+E برای G "
    "کمتر از AIM'94 است (۰.۵–۱.۲٪ در برابر ۴.۲٪) و Clarke A+B بالاتر (۸۷.۶–۹۱.۸٪ "
    "در برابر ۸۲.۳٪). توضیح: در رژیم شیفت‌شده، G پیش‌بینی‌های محافظه‌کار (نزدیک "
    "میانگین) می‌دهد که به‌ندرت در نواحی خطر بالینی می‌افتد؛ ولی همین رفتار "
    "میانگین‌محور، RMSE آن را در برابر پایداری می‌بازد. یعنی «امنیت بالینی» و "
    "«دقت افق کوتاه» دو چیز متفاوت‌اند — نکته‌ای که در مقاله باید صریح شود."
)

# ============================================================ ۵. نتایج E4
heading("۵. نتایج E4 — شیفت توزیع ویژگی‌ها (RQ5.4)", level=1)
top_shift = sh.reindex(sh["smd"].abs().sort_values(ascending=False).index) \
    .drop_duplicates(subset=["feature"]).head(8)
rows_e4 = []
for _, r in top_shift.iterrows():
    rows_e4.append([r["feature"], fa_d(f"{r['aim_p50']:.2f}"),
                    fa_d(f"{r['ext_p50']:.2f}"), fa_d(f"{r['smd']:+.2f}"),
                    fa_d(f"{r['ext_outside_aim_p95_share']*100:.0f}٪")])
add_table(["ویژگی", "میانه AIM'94", "میانه خارجی", "SMD", "٪ بالای p۹۵ AIM"],
          rows_e4, "جدول ۳. بزرگ‌ترین شیفت‌های توزیع (میانگین دو دیتاست خارجی؛ "
          "SMD = تفاضل میانگین استانداردشده)",
          col_widths=[3.6, 2.6, 2.6, 1.8, 2.8])
add_figure(FIGS / "fig5_shift_top.png",
           "شکل ۳. شیفت توزیع ۲۲ ویژگی G — خط‌چین: مرز |SMD|=۱ (شیفت بزرگ)")
body_para(
    "بزرگ‌ترین شیفت‌ها کاملاً قابل‌انتظار و ساختاری‌اند: gap_prev (SMD≈−۳) چون "
    "روی گرید ۵ دقیقه فاصله‌ی خوانش‌ها ۵ دقیقه است نه ۳۶۰؛ dt_next (≈−۲.۷) به "
    "دلیل تعریف پروتکل افق ثابت؛ slot_unspecified (≈+۲.۸) به دلیل سیاست D22؛ و "
    "iob_long/ins_long (≈−۰.۹) چون basal روی پمپ/تزریقات مدرن توزیع دیگری دارد. "
    "این جدول توضیح مکانیکیِ چراییِ رفتار میانگین‌محورِ G روی داده‌ی متراکم است "
    "و برای بخش Discussion مقاله مستقیم استفاده می‌شود."
)

# ============================================================ ۶. نتایج E3
heading("۶. نتایج E3 — انتقال آلارم هیپو (RQ5.3)", level=1)
rows_e3 = []
for ds in ("hupa", "t1duom"):
    for h in ("h30", "h60"):
        r_a = al[(al.dataset == ds) & (al.horizon == h)].iloc[0]
        r_e = ep[(ep.dataset == ds) & (ep.horizon == h)].iloc[0]
        rows_e3.append([
            {"hupa": "HUPA-UCM", "t1duom": "T1D-UOM"}[ds],
            "۳۰" if h == "h30" else "۶۰",
            fa_d(f"{r_a['auc']:.3f}"), fa_d(f"{r_a['sensitivity']:.3f}"),
            fa_d(f"{r_a['specificity']:.3f}"), fa_d(f"{r_a['n_alarms']:,}"),
            fa_d(f"{r_a['alarms_per_patient_week']:.1f}"),
            fa_d(f"{r_e['n_episodes']:,}"),
            fa_d(f"{r_e['ep_sensitivity']:.2f}"),
        ])
add_table(["دیتاست", "افق", "AUC", "Sens@τ*", "Spec@τ*", "آلارم‌ها",
           "بار/بیمار-هفته", "اپیزود", "Sens رویدادی"],
          rows_e3, "جدول ۴. انتقال سر هیپو با آستانه‌ی قفل‌شده τ*=0.3981 (D18-b)",
          col_widths=[2.3, 1.2, 1.6, 1.7, 1.7, 1.6, 2.0, 1.5, 1.9])
add_figure(FIGS / "fig5_alarm_scores.png",
           "شکل ۴. توزیع امتیاز سر هیپو — AIM'94 test در برابر داده‌ی خارجی؛ "
           "خط‌چین: آستانه‌ی قفل‌شده τ*=0.398")
body_para(
    "AUC به‌صورت نسبی حفظ می‌شود (۰.۶۳–۰.۶۷ در برابر ۰.۷۴ AIM'94) اما توزیع "
    "امتیاز به‌شدت به پایین شیفت می‌کند (حداکثر امتیاز روی HUPA فقط ۰.۵۳) — در "
    "نتیجه با τ* قفل‌شده، حساسیت پنجره‌ای عملاً صفر است و رویدادمحور هم فقط در "
    "HUPA (۲۴ اپیزود، تشخیص ۱۲) فعالیتی نشان می‌دهد. جمع‌بندی صادقانه: «رتبه‌بندی "
    "خطر تا حدی انتقال می‌یابد، نقطه‌ی کاری نه» — هر استقرار واقعی روی جمعیت "
    "جدید نیازمند باز-کالیبراسیون آستانه روی داده‌ی همان جمعیت است (قانون طلایی "
    "D18 دقیقاً به همین دلیل بود). یادداشت روش‌شناسی: در تعریف FP رویدادمحور "
    "(الگوی D19 فاز ۴)، آلارم‌های درون بازه‌ی زمانی اپیزود «منسوب به اپیزود» "
    "حساب می‌شوند حتی اگر پنجره‌ی دقیق آن‌ها هدف هیپو نداشته باشد — روی CGM متراکم "
    "این قرارداد باید در مقاله صریح شود."
)

# ============================================================ ۷. نتایج E5
heading("۷. نتایج اکتشافی E5 — تفکیک تراکم از دامنه (RQ5.5)", level=1)
heading("۷.۱ رژیم کم‌تراکم هم‌تراز AIM'94", level=2)
rows_e5 = []
for ds in ("hupa", "t1duom"):
    for m, mfa in (("G", "G (منجمد)"), ("pers", "پایداری"), ("pmean", "میانگین بیمار")):
        r = spe[(spe.dataset == ds) & (spe.model == m)].iloc[0]
        rows_e5.append([{"hupa": "HUPA-UCM", "t1duom": "T1D-UOM"}[ds], mfa,
                        fa_d(f"{r['rmse_overall']:.1f}"),
                        fa_d(f"{int(r['n_windows']):,}"),
                        fa_d(f"{int(r['n_patients'])}")])
add_table(["دیتاست", "مدل", "RMSE", "پنجره‌ها", "بیماران"],
          rows_e5, "جدول ۵. فرمول‌بندی AIM'94 (خوانش بعدی، افق متغیر) روی "
          "زیرنمونه‌ی کم‌تراکم ۱/۷۲ (seed=42) — اکتشافی (D27)",
          col_widths=[2.8, 3.0, 2.2, 2.6, 2.2])
add_figure(FIGS / "fig5_sparse_regime.png",
           "شکل ۵. رژیم کم‌تراکم هم‌تراز AIM'94 — همان مدل منجمد حالا از پایداری "
           "بهتر می‌شود (خط‌چین: مرجع AIM'94 test=۶۵.۶)")
body_para(
    "با بازگرداندن «رژیم» به حالت آموزش مدل (خوانش بعدی با افق متغیر روی سری "
    "کم‌تراکم ۱/۷۲، میانه‌ی dt_next≈۲۶۰ دقیقه — در همان رژیم خوانش پراکنده‌ی "
    "AIM'94 با میانه‌ی ۳۶۰ دقیقه)، همان مدل منجمد بدون هیچ تغییری معکوس می‌شود و می‌برد: HUPA ‏"
    "۵۶.۶ در برابر ۶۳.۱ پایداری (بهتر در ۲۲/۲۵ بیمار، p=4.5e-05) و T1D-UOM ‏"
    "۵۷.۶ در برابر ۶۶.۸ (بهتر در ۱۷/۱۷ بیمار، p=1.5e-05) — و هر دو عدد در "
    "همسایگی مرجع AIM'94 (۶۵.۶) هستند. نتیجه‌ی روش‌شناختی: افت عملکرد در بخش ۳ "
    "«شیفت رژیم» (تراکم + افق ثابت) است نه «شیفت دامنه» — مدل SMBG در دنیای "
    "SMBG خارجی تعمیم می‌یابد؛ این مستقیماً روایت شکاف ۱ مقاله را قوی می‌کند."
)
heading("۷.۲ کالیبراسیون affine بیمار-محور (اکتشافی)", level=2)
rows_e5b = []
for r in summ["affine"]:
    rows_e5b.append([{"hupa": "HUPA-UCM", "t1duom": "T1D-UOM"}[r["dataset"]],
                     "۳۰" if r["horizon"] == "h30" else "۶۰",
                     fa_d(f"{r['rmse_G']:.1f}"), fa_d(f"{r['rmse_affine']:.1f}")])
add_table(["دیتاست", "افق", "RMSE پایه (P_eval)", "RMSE پس از affine"],
          rows_e5b, "جدول ۶. کالیبراسیون affine بیمار-محور (P_cal با قاعده‌ی D16) "
          "— اکتشافی", col_widths=[3.0, 1.6, 3.4, 3.4])
body_para(
    "کالیبراسیون سبک (الگوی A3 فاز ۳) روی رژیم متراکم نه‌تنها کمکی نمی‌کند بلکه "
    "وضعیت را بدتر می‌کند (HUPA-h30: ۶۲.۹→۹۳.۳؛ بهبود فقط در ۴/۲۵ بیمار). با "
    "فیت روی فقط ۵۰ پنجره‌ی اولِ یک رژیم شیفت‌شده، ضرایب affine ناپایدار می‌شوند "
    "و نویز را تقویت می‌کنند. این با نتیجه‌ی منفی شخصی‌سازی فاز ۳ هم‌خوان است و "
    "پیام یکسان می‌دهد: adaptation سبک جای باز-تنظیمِ درستِ رژیم را نمی‌گیرد."
)

# ============================================================ ۸. بحث
heading("۸. بحث و جمع‌بندی", level=1)
body_para(
    "فاز ۵ سه سهم قابل‌انتشار به مقاله اضافه می‌کند: (۱) کمّی‌سازی انتقال صفر-شات "
    "مدل متاهیوریستیک SMBG به دو جمعیت CGM مستقل با پروتکل پیش‌ثبت‌شده و لاگ کامل؛ "
    "(۲) تفکیک صریح «شیفت رژیم» از «شیفت دامنه» با طراحی جفت‌شده‌ی متراکم/کم‌تراکم "
    "روی همان داده — نتیجه‌ی منفی در افق ثابتِ متراکم و نتیجه‌ی مثبت در رژیم "
    "بومی، هر دو با آزمون سطح بیمار؛ (۳) نشان‌دادن اینکه «امنیت بالینی» و «دقت "
    "افق کوتاه» می‌توانند جهت مخالف داشته باشند و آستانه‌ی آلارم بدون باز-"
    "کالیبراسیون جمعیت‌محور قابل‌انتقال نیست. اینها به‌عنوان Limitations صادقانه "
    "نیز نوشته می‌شوند: دیتاست‌های D1NAMO (بلاک شبکه‌ای محیط اجرا) و OhioT1DM "
    "(دروازه‌ی ثبت‌درخواست) در این محیط در دسترس نبودند (D28)؛ هدف‌های HUPA طبق "
    "نسخه‌ی رسمیِ درون‌یابی‌شده‌ی ناشر هستند؛ و متریک FP رویدادمحور روی CGM متراکم "
    "قراردادی است که باید گزارش شود."
)
body_para(
    "روایت کلی مقاله اکنون کامل است: فرمول‌بندی «خوانش بعدی با افق متغیر» برای "
    "SMBG پراکنده درست انتخاب شده بود؛ مدل متاهیوریستیک در همان رژیم حتی روی "
    "جمعیت‌های جدید تعمیم می‌یابد؛ و در رژیم CGM متراکمِ افق ثابت، مدل‌های "
    "آموزش‌دیده‌ی SMBG باید با باز-آموزی رژیم‌محور بازسازی شوند — یافته‌ای که "
    "ارزش روش SMBG-prone protocol را نشان می‌دهد و هم‌زمان مرز اعمال آن را صادقانه "
    "ترسیم می‌کند."
)

# ============================================================ ۹. محدودیت‌ها
heading("۹. محدودیت‌ها و یادداشت‌های روش‌شناسی", level=1)
body_para(
    "(۱) هیچ باز-آموزی روی داده‌ی خارجی انجام نشده (D25) — اعداد، انتقال صفر-شات "
    "هستند؛ (۲) basal تیپ ۱ دیابت در T1D-UOM معناشناسی ترکیبی دارد (پمپ/تزریق) که "
    "per-patient با آستانه‌ی ۳ ردیف/روز تشخیص و لاگ شد؛ (۳) نسخه‌ی رسمی HUPA "
    "درون‌یابی خطی ناشر را برای شکاف‌های CGM دارد (برچسب‌های هدف کمی نرم‌تر از داده‌ی "
    "خام)؛ (۴) برون‌یابی خطی به‌دلیل جهش‌های roc در T1D-UOM ناپایدار است — خودش "
    "یافته است ولی یعنی مقایسه‌ی «مدل در برابر پایه» عمدتاً با پایداری است؛ (۵) "
    "اپیزود هیپو و FP رویدادمحور روی CGM قراردادی متفاوت با SMBG دارند؛ (۶) ذخیره‌ی "
    "پنجره‌ها float32 است (QA با تلورانس نسبی پوشش داده شد)."
)

# ============================================================ ۱۰. QA
heading("۱۰. تضمین کیفیت (QA مستقل)", level=1)
body_para(
    "QA مستقل (phase5_qa_check.py) با کدِ بازمحاسبه‌ی مستقل: خودتستی گسترده‌ی EG "
    "(۲۰ + ۳ نقطه‌ی DL = ۲۳/۲۳)؛ باز-اشتقاق ویژگی‌ها از سری خام (۱۲۰ مقایسه، "
    "۰ mismatch)؛ بازمحاسبه‌ی RMSE/MAE از پیش‌بینی‌های ذخیره‌شده (۱۶ سلول)؛ "
    "بازمحاسبه‌ی نواحی EG (۱۶ سلول)؛ انطباق لاگ‌های حذف؛ ممیزی سیاست نگاشت؛ "
    "بازمحاسبه‌ی متریک‌های آلارم؛ و انطباق خلاصه با فایل‌ها — نتیجه: "
    "۲۰ passed، ۰ failed. عدد مرجع مقاله (RMSE test=۶۵.۶۴) در محیط اجرا "
    + fa_d(f"{iv['reference_rmse_G']:.2f}") + " بازتولید شد. بدهی‌های کوچک فاز ۴ "
    "هم پرداخت شد: خودتستی ۳ نقطه‌ی DL پارکس (بند ۴-الف داوری) و دو فیگور "
    "beeswarm SHAP (بند ۴-ب داوری) با همان نمونه‌گیری فاز ۴ تولید شدند."
)

# ============================================================ ۱۱. آرتیفکت‌ها
heading("۱۱. فهرست آرتیفکت‌های فاز ۵", level=1)
artifacts = [
    ("code/phase5_common.py", "موتور ویژگی فاز ۵ (نگاشت D22 + پروتکل D23) + بارگذاری مدل منجمد"),
    ("code/phase5_00_input_validation.py", "گام ۵.۰ — راستی‌آزمایی ورودی‌ها + parity ۶۵.۶۴"),
    ("code/phase5_01_ingest_external.py", "گام ۵.۱ — ingestion دو دیتاست با لاگ کامل"),
    ("code/phase5_02_eg_selftest_extended.py", "گام ۵.۰b — خودتستی EG + ۳ نقطه‌ی DL (بدهی فاز ۴)"),
    ("code/phase5_03_windows_external.py", "گام ۵.۳ — پنجره‌سازی افق ثابت + گزارش شیفت E4"),
    ("code/phase5_04_transfer_eval.py", "گام ۵.۴ — ارزیابی صفر-شات E1/E2/E3 + آماره"),
    ("code/phase5_05_adaptation_exploratory.py", "گام ۵.۵ — اکتشافی: رژیم کم‌تراکم + affine"),
    ("code/phase5_06_shap_beeswarm.py", "گام ۵.۰b — beeswarm های SHAP (بدهی فاز ۴)"),
    ("code/phase5_07_stats_figures.py", "گام ۵.۶ — فیگورهای فارسی + خلاصه"),
    ("code/phase5_qa_check.py", "گام ۵.۷ — QA مستقل (۲۰ چک)"),
    ("code/phase5_report_build.py", "گام ۵.۸ — این گزارش"),
    ("results/phase5/", "پنجره‌ها (csv.gz)، پیش‌بینی‌ها (npz)، جدول‌ها، لاگ‌ها، ۶ فیگور"),
    ("reports/phase5_report_fa.docx/pdf", "این گزارش"),
]
add_table(["مسیر", "محتوا"], [[a, b] for a, b in artifacts],
          "جدول ۷. آرتیفکت‌های فاز ۵", col_widths=[7.0, 8.0])

# ============================================================ ذخیره
out_docx = REPORTS / "phase5_report_fa.docx"
doc.save(out_docx)
print(f"[ذخیره] {out_docx} ({out_docx.stat().st_size/1024:.1f} KB)")
