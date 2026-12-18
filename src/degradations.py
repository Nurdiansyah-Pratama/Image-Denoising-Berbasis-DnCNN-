"""Simulator degradasi spesifik domain & generator sampel untuk Fine-Tuning DnCNN.

Mendukung 3 domain target fine-tuning (Kelompok 1 HIHU):
    1. real_camera  : Noise kamera smartphone dunia nyata (Poisson-Gaussian shot+read,
                      chroma ISO noise, dan kompresi JPEG — acuan CBDNet, Guo et al., 2019).
    2. low_light    : Citra low-light / CCTV malam hari (pencahayaan redup + shot/read noise
                      ISO tinggi + mild horizontal banding — acuan LGIT, Chen et al., 2024).
    3. document_ocr : Dokumen scan / arsip (noda kertas, pencahayaan tidak rata, bintik debu
                      salt-and-pepper, scanner grain & artefak kompresi untuk pra-OCR).
"""

from __future__ import annotations

import io
import os
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


DOMAIN_INFO: dict[str, dict[str, str]] = {
    "standard": {
        "name": "Versi Awal — Umum (AWGN Standar)",
        "short_name": "Standar (AWGN)",
        "weight_file": "dncnn_color_blind.pth",
        "description": "Model dasar DnCNN-B (Zhang et al., 2017) untuk AWGN terkontrol (σ = 15, 25, 50) & evaluasi BSD68.",
        "badge": "BASE MODEL",
    },
    "real_camera": {
        "name": "Fine-Tuned — Real-World Camera / Smartphone",
        "short_name": "Real-World Camera",
        "weight_file": "dncnn_ft_real_camera.pth",
        "description": "Di-fine-tune untuk noise kamera HP (Poisson-Gaussian shot+read, chroma ISO, artefak JPEG — acuan CBDNet).",
        "badge": "FINE-TUNED",
    },
    "low_light": {
        "name": "Fine-Tuned — Low-Light / CCTV Malam Hari",
        "short_name": "Low-Light / CCTV",
        "weight_file": "dncnn_ft_low_light.pth",
        "description": "Di-fine-tune untuk citra gelap/CCTV malam dengan noise ISO tinggi, bayangan berbintik & banding ringan.",
        "badge": "FINE-TUNED",
    },
    "document_ocr": {
        "name": "Fine-Tuned — Restorasi Dokumen Scan / Pra-OCR",
        "short_name": "Dokumen Scan / OCR",
        "weight_file": "dncnn_ft_document_ocr.pth",
        "description": "Di-fine-tune untuk membersihkan bintik debu, grain scanner, noda kertas & menjaga ketajaman huruf OCR.",
        "badge": "FINE-TUNED",
    },
}


def degrade_real_camera(
    clean_img: np.ndarray,
    severity: float = 1.0,
    seed: int | None = None,
) -> np.ndarray:
    """Mensimulasikan noise foto smartphone nyata (Poisson-Gaussian + chroma + JPEG)."""
    rng = np.random.default_rng(seed)
    img = np.clip(clean_img.astype(np.float32), 0.0, 1.0)

    # 1. Signal-dependent Poisson shot noise + sensor read Gaussian noise
    sigma_s = float(rng.uniform(0.03, 0.085) * severity)
    sigma_c = float(rng.uniform(0.015, 0.055) * severity)
    var = np.maximum(img, 1e-4) * (sigma_s ** 2) + (sigma_c ** 2)
    noise = rng.normal(0.0, 1.0, size=img.shape).astype(np.float32) * np.sqrt(var)
    noisy = np.clip(img + noise, 0.0, 1.0)

    # 2. Sedikit chroma noise berkorelasi spasial (khas demosaicing ISP kamera HP)
    chroma_noise = rng.normal(0.0, 0.028 * severity, size=img.shape).astype(np.float32)
    chroma_noise = cv2.GaussianBlur(chroma_noise, (3, 3), sigmaX=0.8)
    noisy = np.clip(noisy + chroma_noise, 0.0, 1.0)

    # 3. Kompresi JPEG ringan-sedang (quality 45-80)
    q = int(np.clip(rng.integers(48, 82) - int((severity - 1.0) * 15), 30, 90))
    buf = io.BytesIO()
    Image.fromarray((noisy * 255.0).astype(np.uint8)).save(buf, format="JPEG", quality=q)
    buf.seek(0)
    out = np.asarray(Image.open(buf).convert("RGB"), dtype=np.float32) / 255.0
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def degrade_low_light(
    clean_img: np.ndarray,
    severity: float = 1.0,
    seed: int | None = None,
    darken_input: bool = False,
) -> np.ndarray:
    """Mensimulasikan citra low-light / CCTV malam dengan noise ISO tinggi & banding ringan.

    Catatan:
        - Jika darken_input=False (default untuk pasangan denoising target=clean pada kecerahan sama),
          noise dikonsentrasikan lebih kuat di area gelap/bayangan + high-ISO color grain + banding.
        - Jika darken_input=True, citra diredupkan lalu dinaikkan lagi (digital gain amplification)
          seperti kamera CCTV malam hari.
    """
    rng = np.random.default_rng(seed)
    img = np.clip(clean_img.astype(np.float32), 0.0, 1.0)

    if darken_input:
        gain = float(rng.uniform(2.2, 3.6) * max(0.7, severity))
        dark = img / gain
        shot = rng.normal(0.0, 1.0, size=img.shape).astype(np.float32) * np.sqrt(np.maximum(dark, 1e-4) * 0.015)
        read = rng.normal(0.0, 0.032 * severity, size=img.shape).astype(np.float32)
        noisy = np.clip((dark + shot + read) * gain, 0.0, 1.0)
    else:
        # Shadow-heavy ISO noise (lebih berat di piksel gelap seperti CCTV malam)
        luma = 0.299 * img[..., 0] + 0.587 * img[..., 1] + 0.114 * img[..., 2]
        shadow_weight = (1.35 - 0.65 * luma)[..., None]
        base_sigma = float(rng.uniform(28.0, 58.0) * severity) / 255.0
        iso_noise = rng.normal(0.0, base_sigma, size=img.shape).astype(np.float32) * shadow_weight
        noisy = np.clip(img + iso_noise, 0.0, 1.0)

    # Mild horizontal row-banding (khas sensor CMOS CCTV malam)
    h, w, c = noisy.shape
    row_band = rng.normal(0.0, 0.014 * severity, size=(h, 1, c)).astype(np.float32)
    noisy = np.clip(noisy + row_band, 0.0, 1.0)

    # Sedikit hot pixels (salt noise jarang)
    hot_mask = rng.random((h, w, 1)) < (0.0025 * severity)
    noisy = np.where(hot_mask, np.clip(noisy + 0.45, 0.0, 1.0), noisy)
    return noisy.astype(np.float32)


def degrade_document_scan(
    clean_img: np.ndarray,
    severity: float = 1.0,
    seed: int | None = None,
) -> np.ndarray:
    """Mensimulasikan artefak dokumen scan/arsip: noda kertas, gradien bayangan, debu & grain."""
    rng = np.random.default_rng(seed)
    img = np.clip(clean_img.astype(np.float32), 0.0, 1.0)
    h, w, _ = img.shape

    # 1. Gradien pencahayaan/bayangan scan tidak merata + efek kertas menguning ringan
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    xx /= max(1.0, float(w - 1))
    yy /= max(1.0, float(h - 1))
    angle = float(rng.uniform(0.0, 2.0 * np.pi))
    grad = np.cos(angle) * (xx - 0.5) + np.sin(angle) * (yy - 0.5)
    shade = 1.0 - np.clip((grad + 0.5) * 0.16 * severity, 0.0, 0.28)
    tint = np.array([1.0, 0.985, 0.945], dtype=np.float32)  # sedikit kekuningan kertas arsip
    degraded = img * shade[..., None] * tint[None, None, :]

    # 2. Tekstur kertas & scanner grain
    grain = rng.normal(0.0, 0.055 * severity, size=img.shape).astype(np.float32)
    degraded = np.clip(degraded + grain, 0.0, 1.0)

    # 3. Bintik debu & tinta (salt-and-pepper)
    sp = rng.random((h, w))
    pepper = sp < (0.012 * severity)
    salt = (sp >= (0.012 * severity)) & (sp < (0.018 * severity))
    degraded[pepper] = rng.uniform(0.05, 0.25)
    degraded[salt] = rng.uniform(0.85, 0.98)

    # 4. Artefak JPEG ringan (dokumen hasil foto/WhatsApp)
    q = int(np.clip(rng.integers(45, 75), 30, 85))
    buf = io.BytesIO()
    Image.fromarray((degraded * 255.0).astype(np.uint8)).save(buf, format="JPEG", quality=q)
    buf.seek(0)
    out = np.asarray(Image.open(buf).convert("RGB"), dtype=np.float32) / 255.0
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def apply_domain_degradation(
    clean_img: np.ndarray,
    domain: str,
    sigma: float = 25.0,
    seed: int | None = None,
) -> np.ndarray:
    """Dispatcher degradasi sesuai domain yang dipilih."""
    severity = float(sigma) / 25.0
    if domain == "real_camera":
        return degrade_real_camera(clean_img, severity=severity, seed=seed)
    if domain == "low_light":
        return degrade_low_light(clean_img, severity=severity, seed=seed, darken_input=False)
    if domain == "document_ocr":
        return degrade_document_scan(clean_img, severity=severity, seed=seed)
    # Default: AWGN standar
    rng = np.random.default_rng(seed)
    noise = rng.normal(0.0, float(sigma) / 255.0, size=clean_img.shape).astype(np.float32)
    return np.clip(clean_img.astype(np.float32) + noise, 0.0, 1.0).astype(np.float32)


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        r"C:\Windows\Fonts\segoeuib.ttf" if bold else r"C:\Windows\Fonts\segoeui.ttf",
        r"C:\Windows\Fonts\timesbd.ttf" if bold else r"C:\Windows\Fonts\times.ttf",
        r"C:\Windows\Fonts\arialbd.ttf" if bold else r"C:\Windows\Fonts\arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    for path in candidates:
        if os.path.exists(path):
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def generate_clean_document_image(w: int = 512, h: int = 384, seed: int = 42) -> np.ndarray:
    """Membuat citra dokumen/arsip bersih beresolusi tinggi (teks, tabel, angka) untuk training & demo OCR."""
    rng = np.random.default_rng(seed)
    img = Image.new("RGB", (w, h), (250, 250, 248))
    draw = ImageDraw.Draw(img)

    title_f = _load_font(int(rng.integers(18, 23)), bold=True)
    sub_f = _load_font(int(rng.integers(13, 16)), bold=True)
    body_f = _load_font(int(rng.integers(12, 15)), bold=False)

    # Header border & document title
    draw.rectangle([18, 16, w - 18, h - 16], outline=(35, 45, 65), width=2)
    draw.line([(28, 54), (w - 28, 54)], fill=(25, 35, 55), width=2)

    headers = [
        "LAPORAN ARSIP DIGITAL — KELOMPOK 1 HIHU",
        "BERITA ACARA PEMERIKSAAN DOKUMEN OCR",
        "REKAPITULASI DATA EVALUASI EKSPERIMEN",
        "SURAT KETERANGAN ARSIP AKADEMIK 2026",
    ]
    draw.text((30, 24), headers[int(rng.integers(0, len(headers)))], fill=(15, 23, 42), font=title_f)

    # Body paragraphs
    lines = [
        f"Nomor Dokumen : ARC-2026-{int(rng.integers(1000, 9999))}/DL-HIHU",
        f"Tanggal Uji   : {int(rng.integers(1, 28)):02d} Desember 2026   |   Kode: DnCNN-OCR",
        "Metode restorasi citra dokumen bertujuan membersihkan bintik debu,",
        "noda kertas, dan grain scanner agar akurasi pembacaan teks (OCR)",
        "meningkat secara signifikan tanpa mengaburkan goresan huruf kecil.",
    ]
    y = 66
    for idx, line in enumerate(lines):
        fnt = sub_f if idx < 2 else body_f
        draw.text((30, y), line, fill=(22, 28, 38), font=fnt)
        y += 24 if idx < 2 else 21

    # Structured mini table inside document
    ty = y + 10
    draw.rectangle([30, ty, w - 30, ty + 116], outline=(40, 50, 70), width=1)
    draw.rectangle([30, ty, w - 30, ty + 28], fill=(228, 234, 244), outline=(40, 50, 70), width=1)
    cols = [30, 180, 310, w - 30]
    for cx in cols[1:-1]:
        draw.line([(cx, ty), (cx, ty + 116)], fill=(60, 70, 90), width=1)
    for r in range(1, 4):
        draw.line([(30, ty + 28 + r * 22), (w - 30, ty + 28 + r * 22)], fill=(140, 150, 165), width=1)

    table_rows = [
        ("Metrik Uji", "Baseline", "DnCNN-FT"),
        ("PSNR (dB)", f"{rng.uniform(24.0, 27.5):.2f} dB", f"{rng.uniform(31.0, 35.5):.2f} dB"),
        ("SSIM Score", f"{rng.uniform(0.72, 0.84):.4f}", f"{rng.uniform(0.92, 0.97):.4f}"),
        ("Akurasi OCR", "82.4% (Blur)", "97.8% (Tajam)"),
    ]
    for r_idx, (c1, c2, c3) in enumerate(table_rows):
        ry = ty + (6 if r_idx == 0 else 31 + (r_idx - 1) * 22)
        fnt = sub_f if r_idx == 0 else body_f
        draw.text((38, ry), c1, fill=(15, 23, 42), font=fnt)
        draw.text((190, ry), c2, fill=(15, 23, 42), font=fnt)
        draw.text((320, ry), c3, fill=(15, 23, 42), font=fnt)

    # Footer stamp / barcode-like lines
    fy = h - 50
    draw.text((30, fy), "Catatan: Teks kontras tinggi & garis tipis untuk uji ketajaman tepi.", fill=(45, 55, 72), font=body_f)
    for bx in range(w - 125, w - 32, 4):
        bw = 2 if rng.random() > 0.45 else 1
        draw.line([(bx, fy - 4), (bx, fy + 18)], fill=(20, 20, 20), width=bw)

    return np.asarray(img, dtype=np.float32) / 255.0


def ensure_domain_demo_samples(samples_dir: str | Path) -> None:
    """Memastikan tersedia sampel khusus Low-Light & Dokumen Scan di folder samples/."""
    sdir = Path(samples_dir)
    sdir.mkdir(parents=True, exist_ok=True)

    doc_path = sdir / "sample_document_ocr.png"
    if not doc_path.exists():
        doc_arr = generate_clean_document_image(512, 384, seed=101)
        Image.fromarray((doc_arr * 255.0).astype(np.uint8)).save(doc_path)

    # Sampel low-light (gelap kontras malam berbasis sampel BSD jika ada)
    ll_path = sdir / "sample_lowlight_night.jpg"
    if not ll_path.exists():
        bsd_candidates = sorted(sdir.glob("sample_bsd_*.jpg"))
        if bsd_candidates:
            src_arr = np.asarray(Image.open(bsd_candidates[0]).convert("RGB"), dtype=np.float32) / 255.0
            # Simulasikan pencahayaan malam (gamma darkening) agar nuansa CCTV/low-light autentik
            dark_arr = np.clip(np.power(src_arr, 1.85) * 0.72, 0.0, 1.0)
            Image.fromarray((dark_arr * 255.0).astype(np.uint8)).save(ll_path, quality=95)
