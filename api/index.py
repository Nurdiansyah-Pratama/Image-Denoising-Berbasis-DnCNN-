"""Backend FastAPI Stateless + ONNX Runtime untuk Deployment Vercel (Branch main).

Mendukung 4 Profil Model DnCNN (tanpa PyTorch di bundle Vercel -> ~140 MB, sub-second cold start):
    1. standard     : weights_onnx/dncnn_standard.onnx     (Versi Awal — AWGN Standar)
    2. real_camera  : weights_onnx/dncnn_real_camera.onnx  (Fine-Tuned — Real-World Camera)
    3. low_light    : weights_onnx/dncnn_low_light.onnx    (Fine-Tuned — Low-Light / CCTV)
    4. document_ocr : weights_onnx/dncnn_document_ocr.onnx (Fine-Tuned — Dokumen Scan / OCR)
"""

from __future__ import annotations

import base64
import csv
import io
import json
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ONNX_DIR = PROJECT_ROOT / "weights_onnx"
SAMPLES_DIR = PROJECT_ROOT / "samples"
RESULTS_DIR = PROJECT_ROOT / "results"
PUBLIC_DIR = PROJECT_ROOT / "public"

MODELS_META: dict[str, dict[str, str]] = {
    "standard": {
        "key": "standard",
        "name": "Versi Awal — Umum (AWGN Standar)",
        "short_name": "Standar (AWGN)",
        "onnx_file": "dncnn_standard.onnx",
        "badge": "BASE MODEL",
        "default_sample": "sample_bsd_01.jpg",
        "input_title": "Input Noisy (AWGN σ = {s})",
        "input_caption": "Input terkorupsi AWGN standar",
        "description": "Model dasar DnCNN-B (Zhang et al., 2017) untuk AWGN terkontrol (σ = 15, 25, 50) & evaluasi BSD68.",
    },
    "real_camera": {
        "key": "real_camera",
        "name": "Fine-Tuned — Real-World Camera / Smartphone",
        "short_name": "Real-World Camera",
        "onnx_file": "dncnn_real_camera.onnx",
        "badge": "FINE-TUNED",
        "default_sample": "sample_bsd_02.jpg",
        "input_title": "Input Noisy Kamera HP (σ = {s})",
        "input_caption": "Simulasi Poisson-Gaussian + chroma + JPEG",
        "description": "Di-fine-tune untuk noise kamera HP (Poisson-Gaussian shot+read, chroma ISO, artefak JPEG — acuan CBDNet).",
    },
    "low_light": {
        "key": "low_light",
        "name": "Fine-Tuned — Low-Light / CCTV Malam Hari",
        "short_name": "Low-Light / CCTV",
        "onnx_file": "dncnn_low_light.onnx",
        "badge": "FINE-TUNED",
        "default_sample": "sample_lowlight_night.jpg",
        "input_title": "Input Low-Light / CCTV (σ = {s})",
        "input_caption": "Simulasi ISO tinggi malam + banding",
        "description": "Di-fine-tune untuk citra gelap/CCTV malam dengan noise ISO tinggi, bayangan berbintik & banding ringan.",
    },
    "document_ocr": {
        "key": "document_ocr",
        "name": "Fine-Tuned — Restorasi Dokumen Scan / Pra-OCR",
        "short_name": "Dokumen Scan / OCR",
        "onnx_file": "dncnn_document_ocr.onnx",
        "badge": "FINE-TUNED",
        "default_sample": "sample_document_ocr.png",
        "input_title": "Input Dokumen Scan Kotor (σ = {s})",
        "input_caption": "Simulasi noda kertas, debu & grain scanner",
        "description": "Di-fine-tune untuk membersihkan bintik debu, grain scanner, noda kertas & menjaga ketajaman huruf OCR.",
    },
}

app = FastAPI(
    title="Image Denoising Comparator API (DnCNN vs Gaussian Filter)",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Cache ringan ONNX Runtime session di memory instance Fluid Compute
_SESSION_CACHE: dict[str, ort.InferenceSession] = {}


def get_onnx_session(domain: str) -> ort.InferenceSession:
    if domain not in MODELS_META:
        raise HTTPException(status_code=400, detail=f"Domain tidak dikenal: {domain}")
    if domain not in _SESSION_CACHE:
        model_path = ONNX_DIR / MODELS_META[domain]["onnx_file"]
        if not model_path.exists():
            raise HTTPException(status_code=500, detail=f"File model tidak ditemukan: {model_path.name}")
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        _SESSION_CACHE[domain] = ort.InferenceSession(
            str(model_path), sess_options=opts, providers=["CPUExecutionProvider"]
        )
    return _SESSION_CACHE[domain]


def infer_onnx(domain: str, noisy_img: np.ndarray) -> tuple[np.ndarray, float]:
    sess = get_onnx_session(domain)
    inp = np.ascontiguousarray(noisy_img.transpose(2, 0, 1)[None, ...], dtype=np.float32)
    t0 = time.perf_counter()
    out = sess.run(None, {"noisy_input": inp})[0]
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    restored = np.clip(out[0].transpose(1, 2, 0), 0.0, 1.0).astype(np.float32)
    return restored, elapsed_ms


def compute_psnr(clean: np.ndarray, restored: np.ndarray) -> float:
    diff = clean.astype(np.float64) - restored.astype(np.float64)
    mse = float(np.mean(diff * diff))
    if mse <= 1e-12:
        return 100.0
    return float(10.0 * np.log10(1.0 / mse))


def compute_ssim(clean: np.ndarray, restored: np.ndarray) -> float:
    """Implementasi standar Wang et al. (2004) SSIM menggunakan OpenCV Gaussian window (tanpa scikit-image)."""
    c1 = (0.01 * 1.0) ** 2
    c2 = (0.03 * 1.0) ** 2
    vals = []
    for ch in range(3):
        x = clean[..., ch].astype(np.float64)
        y = restored[..., ch].astype(np.float64)
        mu_x = cv2.GaussianBlur(x, (7, 7), 1.5)
        mu_y = cv2.GaussianBlur(y, (7, 7), 1.5)
        mu_x2 = mu_x * mu_x
        mu_y2 = mu_y * mu_y
        mu_xy = mu_x * mu_y
        sigma_x2 = cv2.GaussianBlur(x * x, (7, 7), 1.5) - mu_x2
        sigma_y2 = cv2.GaussianBlur(y * y, (7, 7), 1.5) - mu_y2
        sigma_xy = cv2.GaussianBlur(x * y, (7, 7), 1.5) - mu_xy
        num = (2.0 * mu_xy + c1) * (2.0 * sigma_xy + c2)
        den = (mu_x2 + mu_y2 + c1) * (sigma_x2 + sigma_y2 + c2)
        vals.append(float(np.mean(num / (den + 1e-12))))
    return float(np.clip(np.mean(vals), 0.0, 1.0))


def apply_gaussian_filter(
    noisy_img: np.ndarray,
    noise_sigma: float = 25.0,
    kernel_size: int | None = None,
    sigma_spatial: float | None = None,
) -> tuple[np.ndarray, float]:
    if noise_sigma <= 18:
        rec_k, rec_s = 3, 0.9
    elif noise_sigma <= 35:
        rec_k, rec_s = 5, 1.2
    else:
        rec_k, rec_s = 7, 1.8
    k = rec_k if not kernel_size else int(kernel_size)
    if k < 3:
        k = 3
    if k % 2 == 0:
        k += 1
    s = rec_s if not sigma_spatial else float(sigma_spatial)
    t0 = time.perf_counter()
    out = cv2.GaussianBlur(noisy_img.astype(np.float32), (k, k), sigmaX=s, sigmaY=s)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return np.clip(out, 0.0, 1.0).astype(np.float32), elapsed_ms


def apply_degradation(clean_img: np.ndarray, domain: str, sigma: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = np.clip(clean_img.astype(np.float32), 0.0, 1.0)
    severity = float(sigma) / 25.0

    if domain == "real_camera":
        sigma_s = float(rng.uniform(0.03, 0.085) * severity)
        sigma_c = float(rng.uniform(0.015, 0.055) * severity)
        var = np.maximum(img, 1e-4) * (sigma_s ** 2) + (sigma_c ** 2)
        noisy = np.clip(img + rng.normal(0.0, 1.0, size=img.shape).astype(np.float32) * np.sqrt(var), 0.0, 1.0)
        chroma = cv2.GaussianBlur(rng.normal(0.0, 0.028 * severity, size=img.shape).astype(np.float32), (3, 3), 0.8)
        noisy = np.clip(noisy + chroma, 0.0, 1.0)
        q = int(np.clip(rng.integers(48, 82) - int((severity - 1.0) * 15), 30, 90))
        buf = io.BytesIO()
        Image.fromarray((noisy * 255.0).astype(np.uint8)).save(buf, format="JPEG", quality=q)
        buf.seek(0)
        return np.clip(np.asarray(Image.open(buf).convert("RGB"), dtype=np.float32) / 255.0, 0.0, 1.0)

    if domain == "low_light":
        luma = 0.299 * img[..., 0] + 0.587 * img[..., 1] + 0.114 * img[..., 2]
        shadow_weight = (1.35 - 0.65 * luma)[..., None]
        base_sig = float(rng.uniform(28.0, 58.0) * severity) / 255.0
        noisy = np.clip(img + rng.normal(0.0, base_sig, size=img.shape).astype(np.float32) * shadow_weight, 0.0, 1.0)
        h, w, c = noisy.shape
        noisy = np.clip(noisy + rng.normal(0.0, 0.014 * severity, size=(h, 1, c)).astype(np.float32), 0.0, 1.0)
        hot = rng.random((h, w, 1)) < (0.0025 * severity)
        return np.where(hot, np.clip(noisy + 0.45, 0.0, 1.0), noisy).astype(np.float32)

    if domain == "document_ocr":
        h, w, _ = img.shape
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        xx /= max(1.0, float(w - 1))
        yy /= max(1.0, float(h - 1))
        ang = float(rng.uniform(0.0, 2.0 * np.pi))
        grad = np.cos(ang) * (xx - 0.5) + np.sin(ang) * (yy - 0.5)
        shade = 1.0 - np.clip((grad + 0.5) * 0.16 * severity, 0.0, 0.28)
        tint = np.array([1.0, 0.985, 0.945], dtype=np.float32)
        deg = np.clip(img * shade[..., None] * tint[None, None, :] + rng.normal(0.0, 0.055 * severity, size=img.shape).astype(np.float32), 0.0, 1.0)
        sp = rng.random((h, w))
        deg[sp < (0.012 * severity)] = rng.uniform(0.05, 0.25)
        deg[(sp >= (0.012 * severity)) & (sp < (0.018 * severity))] = rng.uniform(0.85, 0.98)
        buf = io.BytesIO()
        Image.fromarray((deg * 255.0).astype(np.uint8)).save(buf, format="JPEG", quality=int(rng.integers(45, 75)))
        buf.seek(0)
        return np.clip(np.asarray(Image.open(buf).convert("RGB"), dtype=np.float32) / 255.0, 0.0, 1.0)

    # AWGN standar
    noise = rng.normal(0.0, float(sigma) / 255.0, size=img.shape).astype(np.float32)
    return np.clip(img + noise, 0.0, 1.0).astype(np.float32)


def img_to_data_url(img_f32: np.ndarray) -> str:
    arr_u8 = (np.clip(img_f32, 0.0, 1.0) * 255.0).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr_u8).save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


@app.get("/api/health")
def health() -> dict[str, Any]:
    available = [k for k, v in MODELS_META.items() if (ONNX_DIR / v["onnx_file"]).exists()]
    return {"status": "ok", "runtime": "onnxruntime-cpu", "models": available}


@app.get("/api/metadata")
def metadata() -> dict[str, Any]:
    samples = []
    if SAMPLES_DIR.exists():
        for p in sorted(SAMPLES_DIR.iterdir()):
            if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}:
                samples.append(p.name)

    ft_summary: list[dict[str, Any]] = []
    ft_path = RESULTS_DIR / "finetuning_summary.json"
    if ft_path.exists():
        ft_summary = json.loads(ft_path.read_text(encoding="utf-8"))

    eval_rows: list[dict[str, Any]] = []
    eval_path = RESULTS_DIR / "evaluation_summary.csv"
    if eval_path.exists():
        with open(eval_path, "r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                eval_rows.append({
                    "sigma": int(float(row["sigma"])),
                    "method": row["method"],
                    "psnr_db": round(float(row["psnr_db"]), 2),
                    "ssim": round(float(row["ssim"]), 4),
                    "time_ms": round(float(row["time_ms"]), 2),
                })

    return {
        "models": list(MODELS_META.values()),
        "samples": samples,
        "finetuning_summary": ft_summary,
        "bsd68_evaluation": eval_rows,
    }


@app.get("/api/asset/{folder}/{filename}")
def get_asset(folder: str, filename: str) -> FileResponse:
    if folder not in {"samples", "results"}:
        raise HTTPException(status_code=400, detail="Folder tidak diizinkan.")
    safe_name = Path(filename).name
    base_dir = SAMPLES_DIR if folder == "samples" else RESULTS_DIR
    target = base_dir / safe_name
    if not target.exists() or not target.is_file():
        raise HTTPException(status_code=404, detail="File tidak ditemukan.")
    return FileResponse(target)


@app.post("/api/denoise")
async def denoise(
    domain: str = Form("standard"),
    sigma: float = Form(25.0),
    real_photo: bool = Form(False),
    compare_base: bool = Form(False),
    seed: int = Form(42),
    max_side: int = Form(512),
    sample_name: str = Form(""),
    file: UploadFile | None = File(None),
) -> JSONResponse:
    if domain not in MODELS_META:
        raise HTTPException(status_code=400, detail=f"Profil model tidak valid: {domain}")

    max_side = int(np.clip(max_side, 128, 640))

    if file is not None and file.filename:
        raw = await file.read()
        if len(raw) > 4_200_000:
            raise HTTPException(status_code=413, detail="Ukuran file maksimal 4 MB.")
        pil_img = Image.open(io.BytesIO(raw)).convert("RGB")
        source_label = file.filename
    else:
        chosen = Path(sample_name).name if sample_name else MODELS_META[domain]["default_sample"]
        sp = SAMPLES_DIR / chosen
        if not sp.exists():
            cands = sorted(SAMPLES_DIR.glob("*"))
            if not cands:
                raise HTTPException(status_code=404, detail="Sampel citra tidak ditemukan.")
            sp = cands[0]
        pil_img = Image.open(sp).convert("RGB")
        source_label = sp.name

    if max(pil_img.size) > max_side:
        pil_img.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)

    base_img = np.asarray(pil_img, dtype=np.float32) / 255.0
    if real_photo:
        clean_img = None
        noisy_img = base_img
    else:
        clean_img = base_img
        noisy_img = apply_degradation(clean_img, domain=domain, sigma=sigma, seed=seed)

    gauss_img, gauss_ms = apply_gaussian_filter(noisy_img, noise_sigma=sigma)
    dncnn_img, dncnn_ms = infer_onnx(domain, noisy_img)

    base_dncnn_img = None
    base_dncnn_ms = 0.0
    if compare_base and domain != "standard":
        base_dncnn_img, base_dncnn_ms = infer_onnx("standard", noisy_img)

    metrics: dict[str, Any] = {
        "has_ground_truth": clean_img is not None,
        "gaussian_ms": round(gauss_ms, 1),
        "dncnn_ms": round(dncnn_ms, 1),
        "base_dncnn_ms": round(base_dncnn_ms, 1) if base_dncnn_img is not None else None,
        "width": int(base_img.shape[1]),
        "height": int(base_img.shape[0]),
        "source_label": source_label,
    }
    if clean_img is not None:
        n_psnr, n_ssim = compute_psnr(clean_img, noisy_img), compute_ssim(clean_img, noisy_img)
        g_psnr, g_ssim = compute_psnr(clean_img, gauss_img), compute_ssim(clean_img, gauss_img)
        d_psnr, d_ssim = compute_psnr(clean_img, dncnn_img), compute_ssim(clean_img, dncnn_img)
        metrics.update({
            "noisy_psnr": round(n_psnr, 2),
            "noisy_ssim": round(n_ssim, 4),
            "gaussian_psnr": round(g_psnr, 2),
            "gaussian_ssim": round(g_ssim, 4),
            "dncnn_psnr": round(d_psnr, 2),
            "dncnn_ssim": round(d_ssim, 4),
            "delta_psnr_vs_gaussian": round(d_psnr - g_psnr, 2),
            "delta_ssim_vs_gaussian": round(d_ssim - g_ssim, 4),
        })
        if base_dncnn_img is not None:
            bp, bs = compute_psnr(clean_img, base_dncnn_img), compute_ssim(clean_img, base_dncnn_img)
            metrics.update({
                "base_dncnn_psnr": round(bp, 2),
                "base_dncnn_ssim": round(bs, 4),
                "delta_psnr_vs_base": round(d_psnr - bp, 2),
                "delta_ssim_vs_base": round(d_ssim - bs, 4),
            })

    images: dict[str, str | None] = {
        "clean": img_to_data_url(clean_img) if clean_img is not None else None,
        "noisy": img_to_data_url(noisy_img),
        "gaussian": img_to_data_url(gauss_img),
        "dncnn": img_to_data_url(dncnn_img),
        "base_dncnn": img_to_data_url(base_dncnn_img) if base_dncnn_img is not None else None,
    }

    return JSONResponse({
        "domain": domain,
        "model_meta": MODELS_META[domain],
        "sigma": int(sigma),
        "real_photo": real_photo,
        "metrics": metrics,
        "images": images,
    })


@app.get("/")
def serve_root() -> FileResponse:
    index_path = PUBLIC_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="public/index.html tidak ditemukan.")
    return FileResponse(index_path)
