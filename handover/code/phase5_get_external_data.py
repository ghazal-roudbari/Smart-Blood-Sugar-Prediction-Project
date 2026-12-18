#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
phase5_get_external_data.py — بازدریافت داده‌ی خارجی فاز ۵ از منابع رسمی

داده‌ی خام دو دیتاست خارجی در بسته‌ی handover حمل نمی‌شود (حجم بالا)؛ این
اسکریپت همان دو منبع رسمی را بازدریافت و در data/external/ می‌گذارد:

  1) HUPA-UCM v1  (CC BY 4.0)
     https://data.mendeley.com/datasets/3hbcscwz44/1
     (endpoint zip رسمی: /public-api/zip/3hbcscwz44/download/1)
     DOI: 10.17632/3hbcscwz44.1   — مقاله‌ی مرجع: Hidalgo et al., Data Brief 2024

  2) T1D-UOM v1.0.1  (CC BY 4.0)
     آینه‌ی رسمی نویسندگان: github.com/sharpic/ManchesterCSCoordinatedDiabetesStudy
     (= همان رکورد Zenodo 15169264؛ DOI 10.5281/zenodo.15169263)
     مقاله‌ی مرجع: Alsuhaymi et al., Scientific Data 2025

  نکته: D1NAMO (Zenodo 5651217) و OhioT1DM (فرم ثبت‌درخواست) در محیط اجرای
  این فاز در دسترس نبودند — سند ۱۳ (D28) و Limitations مقاله.
"""
import hashlib
import subprocess
import sys
import zipfile
from pathlib import Path

EXT = Path(__file__).resolve().parent.parent / "data" / "external"


def sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def download(url, dest, min_bytes=1_000_000):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size >= min_bytes:
        print(f"[موجود] {dest.name} ({dest.stat().st_size/1e6:.1f} MB)")
        return True
    print(f"[دریافت] {url}")
    r = subprocess.run(["curl", "-sL", "--max-time", "900", "-A", "Mozilla/5.0",
                        url, "-o", str(dest)], capture_output=True)
    ok = dest.exists() and dest.stat().st_size >= min_bytes
    print(f"  ⇒ {'OK' if ok else 'FAIL'} ({dest.stat().st_size/1e6:.1f} MB)" if dest.exists() else "  ⇒ FAIL")
    return ok


def main():
    ok_all = True
    # ---------------- HUPA-UCM ----------------
    hupa_zip = EXT / "hupa_ucm.zip"
    if download("https://data.mendeley.com/public-api/zip/3hbcscwz44/download/1",
                hupa_zip, min_bytes=70_000_000):
        print(f"  sha256 = {sha256(hupa_zip)}")
        target = EXT / "hupa_ucm_full"
        if not (target / "HUPA-UCM Diabetes Dataset" / "Preprocessed").exists():
            with zipfile.ZipFile(hupa_zip) as z:
                z.extractall(target)
            print(f"[استخراج] {target}")
    else:
        ok_all = False

    # ---------------- T1D-UOM ----------------
    uom_zip = EXT / "t1duom_github.zip"
    if download("https://codeload.github.com/sharpic/"
                "ManchesterCSCoordinatedDiabetesStudy/zip/refs/heads/main",
                uom_zip, min_bytes=5_000_000):
        print(f"  sha256 = {sha256(uom_zip)}")
        target = EXT / "t1duom"
        if not (target / "ManchesterCSCoordinatedDiabetesStudy-main").exists():
            with zipfile.ZipFile(uom_zip) as z:
                z.extractall(target)
            print(f"[استخراج] {target}")
    else:
        ok_all = False

    print("\n[پایان] " + ("هر دو دیتاست آماده است — اسکریپت‌های فاز ۵ می‌توانند اجرا شوند"
                        if ok_all else "دریافت ناقص — اتصال شبکه را بررسی کنید"))
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
