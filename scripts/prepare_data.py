"""Script pengunduhan dan penyiapan dataset BSD500 (Train/Val) & BSD68 (Test).

Cara pakai:
    python scripts/prepare_data.py
"""

from __future__ import annotations

import shutil
import sys
import tarfile
import zipfile
from pathlib import Path

import numpy as np
import requests
from PIL import Image, ImageDraw

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

DATA_DIR = PROJECT_ROOT / "data"
SAMPLES_DIR = PROJECT_ROOT / "samples"

# Sumber publik BSD500 (Berkeley Segmentation Dataset) & CBSD68 (GitHub mirror publik)
BSD500_URLS = [
    "https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/grouping/BSR/BSR_bsds500.tgz",
    "https://github.com/BIDS/BSDS500/archive/refs/heads/master.zip",
]
CBSD68_ZIP_URL = "https://github.com/cszn/DnCNN/archive/refs/heads/master.zip"


def download_file(url: str, dest: Path, timeout: int = 60) -> bool:
    """Mengunduh file dengan streaming. Mengembalikan True jika berhasil."""
    try:
        print(f"[INFO] Mengunduh dari {url} ...")
        resp = requests.get(url, stream=True, timeout=timeout)
        resp.raise_for_status()
        dest.parent.mkdir(parents=True, exist_ok=True)
        with open(dest, "wb") as f:
            for chunk in resp.iter_content(chunk_size=1024 * 64):
                if chunk:
                    f.write(chunk)
        print(f"[OK] Tersimpan di {dest} ({dest.stat().st_size / 1e6:.2f} MB)")
        return True
    except Exception as exc:
        print(f"[WARN] Gagal mengunduh {url}: {exc}")
        return False


def prepare_bsd500() -> bool:
    """Mengunduh & mengekstrak BSD500 ke data/BSD500/{train,val,test}."""
    target_train = DATA_DIR / "BSD500" / "train"
    target_val = DATA_DIR / "BSD500" / "val"
    target_test = DATA_DIR / "BSD500" / "test"

    if target_train.exists() and len(list(target_train.glob("*.jpg"))) >= 100:
        print(f"[SKIP] BSD500 sudah tersedia ({len(list(target_train.glob('*.jpg')))} gambar train).")
        return True

    tmp_dir = DATA_DIR / "_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    # Coba GitHub BIDS/BSDS500 terlebih dahulu (cepat & stabil)
    gh_zip = tmp_dir / "BSDS500.zip"
    if download_file(BSD500_URLS[1], gh_zip):
        with zipfile.ZipFile(gh_zip, "r") as zf:
            zf.extractall(tmp_dir)
        img_root = tmp_dir / "BSDS500-master" / "BSDS500" / "data" / "images"
        if img_root.exists():
            for split in ("train", "val", "test"):
                src = img_root / split
                dst = DATA_DIR / "BSD500" / split
                dst.mkdir(parents=True, exist_ok=True)
                for p in src.glob("*.jpg"):
                    shutil.copy2(p, dst / p.name)
            shutil.rmtree(tmp_dir, ignore_errors=True)
            print("[OK] BSD500 siap di data/BSD500/{train,val,test}")
            return True

    # Fallback Berkeley official tgz
    tgz_path = tmp_dir / "BSR_bsds500.tgz"
    if download_file(BSD500_URLS[0], tgz_path):
        with tarfile.open(tgz_path, "r:gz") as tf:
            tf.extractall(tmp_dir)
        img_root = tmp_dir / "BSR" / "BSDS500" / "data" / "images"
        if img_root.exists():
            for split in ("train", "val", "test"):
                src = img_root / split
                dst = DATA_DIR / "BSD500" / split
                dst.mkdir(parents=True, exist_ok=True)
                for p in src.glob("*.jpg"):
                    shutil.copy2(p, dst / p.name)
            shutil.rmtree(tmp_dir, ignore_errors=True)
            print("[OK] BSD500 siap di data/BSD500/{train,val,test}")
            return True

    shutil.rmtree(tmp_dir, ignore_errors=True)
    return False


def prepare_bsd68() -> bool:
    """Mengunduh BSD68 dari repositori resmi penulis DnCNN (cszn/DnCNN)."""
    target_dir = DATA_DIR / "BSD68"
    if target_dir.exists() and len(list(target_dir.glob("*.png"))) >= 60:
        print(f"[SKIP] BSD68 sudah tersedia ({len(list(target_dir.glob('*.png')))} gambar).")
        return True

    tmp_dir = DATA_DIR / "_tmp_bsd68"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    zip_path = tmp_dir / "dncnn_repo.zip"

    if download_file(CBSD68_ZIP_URL, zip_path):
        with zipfile.ZipFile(zip_path, "r") as zf:
            for member in zf.namelist():
                if "testsets/BSD68/" in member and member.lower().endswith((".png", ".jpg")):
                    out_file = target_dir / Path(member).name
                    target_dir.mkdir(parents=True, exist_ok=True)
                    with zf.open(member) as src, open(out_file, "wb") as dst:
                        shutil.copyfileobj(src, dst)
        shutil.rmtree(tmp_dir, ignore_errors=True)
        count = len(list(target_dir.glob("*")))
        if count >= 60:
            print(f"[OK] BSD68 siap di data/BSD68 ({count} gambar).")
            return True

    shutil.rmtree(tmp_dir, ignore_errors=True)
    return False


def populate_demo_samples() -> None:
    """Menyiapkan folder samples/ untuk demo cepat Streamlit (dari BSD500/test atau fallback)."""
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    bsd_test = DATA_DIR / "BSD500" / "test"
    if bsd_test.exists():
        imgs = sorted(bsd_test.glob("*.jpg"))[:6]
        for idx, p in enumerate(imgs, start=1):
            shutil.copy2(p, SAMPLES_DIR / f"sample_bsd_{idx:02d}.jpg")
        if imgs:
            print(f"[OK] Menyalin {len(imgs)} citra sampel BSD500 ke samples/")
            return

    # Fallback jika offline: buat 3 citra sintetis bertekstur tajam
    if not list(SAMPLES_DIR.glob("*.png")):
        _create_synthetic_sample(SAMPLES_DIR / "sample_architecture.png")
        print("[OK] Membuat citra sampel sintetis fallback di samples/")


def _create_synthetic_sample(path: Path) -> None:
    w, h = 480, 320
    img = Image.new("RGB", (w, h), (28, 52, 92))
    draw = ImageDraw.Draw(img)
    for y in range(h):
        t = y / h
        draw.line([(0, y), (w, y)], fill=(int(24 + 45 * t), int(55 + 90 * t), int(105 + 95 * t)))
    draw.ellipse([360, 32, 430, 102], fill=(254, 240, 138), outline=(255, 255, 255), width=2)
    draw.polygon([(0, 220), (105, 135), (210, 200), (315, 118), (480, 180), (480, 320), (0, 320)], fill=(52, 82, 118))
    draw.rectangle([42, 92, 182, 320], fill=(226, 232, 240), outline=(15, 23, 42), width=2)
    for r in range(6):
        for c in range(4):
            x0, y0 = 56 + c * 30, 112 + r * 30
            draw.rectangle([x0, y0, x0 + 18, y0 + 18], fill=(14, 116, 144), outline=(15, 23, 42), width=1)
    draw.rectangle([210, 62, 325, 320], fill=(241, 245, 249), outline=(15, 23, 42), width=2)
    for y in range(74, 314, 14):
        draw.line([(212, y), (323, y)], fill=(51, 65, 85), width=2)
    draw.rectangle([0, 265, w, 280], fill=(15, 23, 42))
    draw.rectangle([382, 128, 400, 320], fill=(225, 29, 72), outline=(15, 23, 42), width=2)
    for tx in (290, 320, 350, 425, 455, 478):
        draw.line([(391, 136), (tx, 265)], fill=(248, 250, 252), width=2)
    img.save(path)


def main() -> None:
    print("=== Penyiapan Dataset BSD500 & BSD68 (Kelompok 1 HIHU) ===")
    ok_500 = prepare_bsd500()
    ok_68 = prepare_bsd68()
    populate_demo_samples()
    print(f"Ringkasan: BSD500={'OK' if ok_500 else 'FALLBACK'} | BSD68={'OK' if ok_68 else 'FALLBACK'}")


if __name__ == "__main__":
    main()
