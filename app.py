"""Aplikasi Web Demo Streamlit — Image Denoising Comparator (DnCNN vs Gaussian Filter).

Mendukung 4 Profil Model Pilihan Pengguna:
    1. Versi Awal — Umum (AWGN Standar)           : weights/dncnn_color_blind.pth
    2. Fine-Tuned — Real-World Camera / Smartphone: weights/dncnn_ft_real_camera.pth
    3. Fine-Tuned — Low-Light / CCTV Malam Hari   : weights/dncnn_ft_low_light.pth
    4. Fine-Tuned — Restorasi Dokumen Scan / OCR  : weights/dncnn_ft_document_ocr.pth

Kelompok 1 HIHU (Proyek UAS Deep Learning):
    - Muhammad Ikhsan Hazamy (1237050138)
    - Nurdiansyah Pratama (1237050139)
    - Yoga Dwi Prayoga (1237050141)
    - Muhammad Satrio Pratama (1237050047)
"""

from __future__ import annotations

import base64
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import torch
from PIL import Image

from src.baseline import apply_gaussian_filter, get_recommended_gaussian_params
from src.degradations import DOMAIN_INFO, apply_domain_degradation, ensure_domain_demo_samples
from src.metrics import compute_psnr, compute_ssim, measure_inference_time
from src.model import DnCNN, count_parameters
from src.utils import infer_dncnn, load_dncnn_checkpoint

PROJECT_ROOT = Path(__file__).resolve().parent
WEIGHTS_DIR = PROJECT_ROOT / "weights"
SAMPLES_DIR = PROJECT_ROOT / "samples"
BSD68_DIR = PROJECT_ROOT / "data" / "BSD68"
RESULTS_DIR = PROJECT_ROOT / "results"


st.set_page_config(
    page_title="Image Denoising Comparator — DnCNN vs Gaussian Filter",
    page_icon="🖼️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Pastikan sampel khusus domain (low-light & dokumen OCR) tersedia
ensure_domain_demo_samples(SAMPLES_DIR)

# Custom CSS yang presisi mengikuti desain Pitch Deck Slide 5 + kartu pilihan 4 model
st.markdown(
    """
    <style>
        .block-container {
            padding-top: 1.3rem;
            padding-bottom: 2rem;
            max-width: 1340px;
        }
        section[data-testid="stSidebar"] {
            background-color: #F1F5F9;
            border-right: 1px solid #E2E8F0;
        }
        section[data-testid="stSidebar"] .stButton > button {
            width: 100%;
            border-radius: 10px;
            font-weight: 700;
            padding: 0.65rem 1rem;
        }
        section[data-testid="stSidebar"] .stDownloadButton > button {
            width: 100%;
            border-radius: 10px;
            font-weight: 700;
            padding: 0.58rem 1rem;
            background-color: #FFFFFF;
            color: #0F172A;
            border: 2px solid #0F172A;
        }
        section[data-testid="stSidebar"] .stDownloadButton > button:hover {
            background-color: #0F172A;
            color: #FFFFFF;
        }

        .main-title {
            font-size: 1.62rem;
            font-weight: 800;
            color: #0F172A;
            margin-bottom: 0.15rem;
            letter-spacing: -0.01em;
        }
        .main-subtitle {
            font-size: 0.94rem;
            color: #64748B;
            margin-bottom: 0.9rem;
        }
        .section-heading {
            font-size: 1.12rem;
            font-weight: 800;
            color: #0F172A;
            margin-top: 1.15rem;
            margin-bottom: 0.7rem;
        }

        /* Active Model Banner */
        .model-banner {
            background: linear-gradient(135deg, #EEF2FF 0%, #F0F9FF 100%);
            border: 1.5px solid #4F46E5;
            border-radius: 12px;
            padding: 0.75rem 1.05rem;
            margin-bottom: 1rem;
            display: flex;
            flex-wrap: wrap;
            justify-content: space-between;
            align-items: center;
            gap: 0.5rem;
        }
        .mb-badge {
            display: inline-block;
            background-color: #4F46E5;
            color: #FFFFFF;
            font-size: 0.72rem;
            font-weight: 800;
            padding: 0.18rem 0.55rem;
            border-radius: 999px;
            letter-spacing: 0.05em;
            margin-right: 0.45rem;
        }
        .mb-badge-base {
            background-color: #0284C7;
        }
        .mb-title {
            font-size: 0.98rem;
            font-weight: 800;
            color: #0F172A;
        }
        .mb-desc {
            font-size: 0.85rem;
            color: #334155;
            margin-top: 0.15rem;
        }
        .mb-meta {
            font-size: 0.8rem;
            font-weight: 600;
            color: #4F46E5;
            background: #FFFFFF;
            padding: 0.35rem 0.7rem;
            border-radius: 8px;
            border: 1px solid #C7D2FE;
        }

        /* Visual Comparison Cards (Rose / Amber / Emerald) */
        .viz-card {
            background-color: #F8FAFC;
            border-radius: 14px;
            padding: 0.85rem 0.95rem;
            margin-bottom: 0.5rem;
        }
        .viz-card-rose    { border: 2px solid #E11D48; }
        .viz-card-amber   { border: 2px solid #D97706; }
        .viz-card-emerald { border: 2px solid #059669; }
        .viz-card-sky     { border: 2px solid #0284C7; }

        .viz-card-title {
            font-size: 1.0rem;
            font-weight: 700;
            color: #0F172A;
            margin-bottom: 0.5rem;
        }
        .viz-card img {
            width: 100%;
            height: 225px;
            object-fit: cover;
            border-radius: 8px;
            border: 1px solid #E2E8F0;
            display: block;
        }
        .viz-card-caption {
            font-size: 0.84rem;
            font-weight: 700;
            margin-top: 0.5rem;
        }
        .cap-rose    { color: #E11D48; }
        .cap-amber   { color: #D97706; }
        .cap-emerald { color: #059669; }
        .cap-sky     { color: #0284C7; }

        /* Metric Summary Cards (Sky / Emerald / Indigo) */
        .metric-card {
            border-radius: 14px;
            padding: 0.95rem 1.05rem;
            height: 100%;
        }
        .mc-sky     { background-color: #F0F9FF; border: 2px solid #0284C7; }
        .mc-emerald { background-color: #ECFDF5; border: 2px solid #059669; }
        .mc-indigo  { background-color: #EEF2FF; border: 2px solid #4F46E5; }

        .mc-title {
            font-size: 1.08rem;
            font-weight: 800;
            margin-bottom: 0.18rem;
        }
        .mc-title-sky     { color: #0284C7; }
        .mc-title-emerald { color: #059669; }
        .mc-title-indigo  { color: #4F46E5; }

        .mc-sub {
            font-size: 0.86rem;
            color: #334155;
            margin-bottom: 0.65rem;
        }
        .mc-pill {
            background-color: #FFFFFF;
            border-radius: 8px;
            padding: 0.52rem 0.72rem;
            font-size: 0.9rem;
            font-weight: 700;
            color: #0F172A;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.05);
        }
        .mc-delta {
            font-size: 0.8rem;
            font-weight: 600;
            color: #475569;
            margin-top: 0.35rem;
        }
        .sb-section-lbl {
            font-size: 0.9rem;
            font-weight: 700;
            color: #334155;
            margin-top: 0.6rem;
            margin-bottom: 0.25rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


MODEL_CHOICES: list[tuple[str, str]] = [
    ("standard", "🔵 Versi Awal — Umum (AWGN Standar)"),
    ("real_camera", "📷 Fine-Tuned — Real-World Camera / Smartphone"),
    ("low_light", "🌙 Fine-Tuned — Low-Light / CCTV Malam Hari"),
    ("document_ocr", "📄 Fine-Tuned — Restorasi Dokumen Scan / OCR"),
]

DEGRADATION_LABELS: dict[str, tuple[str, str]] = {
    "standard": ("Input Noisy (AWGN σ = {s})", "Input terkorupsi AWGN standar"),
    "real_camera": ("Input Noisy Kamera HP (Level σ = {s})", "Simulasi Poisson-Gaussian + chroma + JPEG"),
    "low_light": ("Input Low-Light / CCTV (Level σ = {s})", "Simulasi ISO tinggi malam + banding"),
    "document_ocr": ("Input Dokumen Scan Kotor (Level σ = {s})", "Simulasi noda kertas, debu & grain scanner"),
}


@st.cache_resource(show_spinner="Memuat bobot model DnCNN...")
def get_cached_model(weight_path: str | None) -> tuple[torch.nn.Module, dict, str]:
    """Memuat dan men-cache model DnCNN agar inferensi cepat di CPU/GPU."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if weight_path and Path(weight_path).exists():
        model, ckpt = load_dncnn_checkpoint(weight_path, device=device)
        return model, ckpt, str(device)

    model = DnCNN(in_channels=3, out_channels=3, num_layers=17, features=64).to(device)
    model.eval()
    return model, {"epoch": 0, "best_psnr": 0.0, "untrained_fallback": True}, str(device)


def img_to_b64(img_f32: np.ndarray) -> str:
    arr_u8 = (np.clip(img_f32, 0.0, 1.0) * 255.0).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr_u8).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def to_png_bytes(img_f32: np.ndarray) -> bytes:
    arr_u8 = (np.clip(img_f32, 0.0, 1.0) * 255.0).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr_u8).save(buf, format="PNG")
    return buf.getvalue()


def load_pil_to_f32(pil_img: Image.Image, max_side: int) -> np.ndarray:
    img = pil_img.convert("RGB")
    if max(img.size) > max_side:
        img.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    return np.asarray(img, dtype=np.float32) / 255.0


def list_demo_images() -> list[tuple[str, Path]]:
    items: list[tuple[str, Path]] = []
    if SAMPLES_DIR.exists():
        for p in sorted(SAMPLES_DIR.iterdir()):
            if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}:
                items.append((f"Sampel: {p.name}", p))
    if BSD68_DIR.exists():
        for p in sorted(BSD68_DIR.iterdir())[:15]:
            if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}:
                items.append((f"BSD68: {p.name}", p))
    return items


def get_default_sample_index(demo_images: list[tuple[str, Path]], domain: str) -> int:
    """Memilih sampel bawaan yang paling cocok dengan profil domain aktif."""
    if not demo_images:
        return 0
    keyword_map = {
        "document_ocr": "document",
        "low_light": "lowlight",
        "real_camera": "sample_bsd_02",
        "standard": "sample_bsd_01",
    }
    kw = keyword_map.get(domain, "")
    for idx, (lbl, _) in enumerate(demo_images):
        if kw and kw in lbl.lower():
            return idx
    return 0


def render_viz_card(title: str, img_f32: np.ndarray, caption: str, theme: str) -> None:
    b64 = img_to_b64(img_f32)
    st.markdown(
        f"""
        <div class="viz-card viz-card-{theme}">
            <div class="viz-card-title">{title}</div>
            <img src="data:image/png;base64,{b64}" alt="{title}" />
            <div class="viz-card-caption cap-{theme}">{caption}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_metric_card(title: str, subtitle: str, primary_text: str, secondary_text: str, theme: str) -> None:
    st.markdown(
        f"""
        <div class="metric-card mc-{theme}">
            <div class="mc-title mc-title-{theme}">{title}</div>
            <div class="mc-sub">{subtitle}</div>
            <div class="mc-pill">{primary_text}</div>
            <div class="mc-delta">{secondary_text}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    # --- MAIN HEADER ---
    st.markdown('<div class="main-title">Image Denoising Comparator — DnCNN vs Gaussian Filter</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="main-subtitle">Pilih profil model DnCNN (Versi Awal Standar atau 3 Model Fine-Tuned Spesifik Domain) untuk restorasi citra &amp; evaluasi real-time</div>',
        unsafe_allow_html=True,
    )

    # --- PILIHAN PROFIL MODEL UTAMA (TAMPIL LANGSUNG SAAT USER MASUK) ---
    if "selected_domain" not in st.session_state:
        st.session_state.selected_domain = "standard"

    st.markdown("#### Pilih Profil Model DnCNN")
    pcols = st.columns(4, gap="small")
    for col, (dom_key, dom_label) in zip(pcols, MODEL_CHOICES):
        is_active = st.session_state.selected_domain == dom_key
        btn_type = "primary" if is_active else "secondary"
        with col:
            if st.button(
                DOMAIN_INFO[dom_key]["short_name"] + (" ✓" if is_active else ""),
                key=f"btn_domain_{dom_key}",
                type=btn_type,
                width="stretch",
                help=DOMAIN_INFO[dom_key]["description"],
            ):
                st.session_state.selected_domain = dom_key
                st.rerun()

    active_domain: str = st.session_state.selected_domain
    dom_info = DOMAIN_INFO[active_domain]
    weight_file_path = WEIGHTS_DIR / dom_info["weight_file"]
    if not weight_file_path.exists():
        # Fallback aman ke model base jika bobot fine-tuned belum ada
        weight_file_path = WEIGHTS_DIR / "dncnn_color_blind.pth"

    # --- SIDEBAR (Sesuai Mockup Slide 5 + Sinkron dengan Profil Model) ---
    with st.sidebar:
        st.markdown("## Pengaturan Demo")

        # Sinkronisasi pilihan model di sidebar juga
        st.markdown('<div class="sb-section-lbl">0. Profil Model Aktif</div>', unsafe_allow_html=True)
        choice_keys = [k for k, _ in MODEL_CHOICES]
        choice_labels = dict(MODEL_CHOICES)
        sb_domain = st.selectbox(
            "Pilih Profil Model DnCNN",
            options=choice_keys,
            index=choice_keys.index(active_domain),
            format_func=lambda k: choice_labels[k],
            label_visibility="collapsed",
        )
        if sb_domain != active_domain:
            st.session_state.selected_domain = sb_domain
            st.rerun()

        # 1. Input Citra (JPG / PNG)
        st.markdown('<div class="sb-section-lbl">1. Input Citra (JPG / PNG)</div>', unsafe_allow_html=True)
        uploaded = st.file_uploader(
            "Upload citra (JPG/PNG)",
            type=["jpg", "jpeg", "png", "bmp"],
            label_visibility="collapsed",
        )
        demo_images = list_demo_images()
        selected_demo_path: Path | None = None
        if uploaded is None and demo_images:
            labels = [lbl for lbl, _ in demo_images]
            def_idx = get_default_sample_index(demo_images, active_domain)
            chosen_lbl = st.selectbox(
                "Pilih BSD68 / Sampel",
                labels,
                index=def_idx,
                key=f"sample_select_{active_domain}",
                label_visibility="collapsed",
            )
            selected_demo_path = dict(demo_images)[chosen_lbl]

        mode_foto_nyata = st.toggle(
            "Mode Foto Nyata (tanpa simulasi noise)",
            value=False,
            help="Aktifkan jika foto yang diunggah sudah memiliki noise asli (tanpa ground truth).",
        )

        # 2. Tingkat Noise
        st.markdown('<div class="sb-section-lbl">2. Tingkat Noise (AWGN / Degradasi σ)</div>', unsafe_allow_html=True)
        noise_sigma = st.select_slider(
            "Tingkat Noise",
            options=[15, 25, 50],
            value=25,
            disabled=mode_foto_nyata,
            label_visibility="collapsed",
        )

        # 3. Model & Baseline
        st.markdown('<div class="sb-section-lbl">3. Model & Baseline</div>', unsafe_allow_html=True)
        use_dncnn = st.checkbox(f"DnCNN — {dom_info['short_name']}", value=True)
        use_gaussian = st.checkbox("Gaussian Filter (OpenCV)", value=True)
        compare_with_base = False
        if active_domain != "standard":
            compare_with_base = st.checkbox(
                "Bandingkan juga dengan Versi Awal (Base)",
                value=False,
                help="Menampilkan perbandingan langsung skor model Fine-Tuned vs Versi Awal Standar.",
            )

        with st.expander("Opsi Lanjutan (Seed & Resolusi)", expanded=False):
            noise_seed = int(st.number_input("Seed Noise", min_value=0, max_value=9999, value=42))
            max_side = st.select_slider("Maks Resolusi Pratinjau (px)", options=[256, 384, 512, 768], value=512)
            rec_k, rec_s = get_recommended_gaussian_params(noise_sigma)
            g_kernel = st.select_slider("Kernel Gaussian", options=[3, 5, 7, 9], value=rec_k)
            g_sigma = st.slider("Sigma Spasial Gaussian", 0.3, 3.5, float(rec_s), 0.1)

        run_clicked = st.button("Jalankan Denoising", type="primary", width="stretch")
        download_placeholder = st.empty()

        st.divider()
        st.caption(
            "**Kelompok 1 HIHU — UAS Deep Learning**\n"
            "M. Ikhsan Hazamy • Nurdiansyah Pratama • Yoga Dwi Prayoga • M. Satrio Pratama"
        )

    # Banner info profil model aktif
    badge_cls = "mb-badge mb-badge-base" if active_domain == "standard" else "mb-badge"
    st.markdown(
        f"""
        <div class="model-banner">
            <div>
                <span class="{badge_cls}">{dom_info['badge']}</span>
                <span class="mb-title">{dom_info['name']}</span>
                <div class="mb-desc">{dom_info['description']}</div>
            </div>
            <div class="mb-meta">Checkpoint: {weight_file_path.name}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab_demo, tab_ft, tab_eval = st.tabs([
        "🖼️ Demo Interaktif (Live Comparator)",
        "🎯 Hasil Fine-Tuning 3 Domain",
        "📊 Hasil Evaluasi BSD68 (Minggu 14)",
    ])

    # =========================================================================
    # TAB 1: LIVE COMPARATOR
    # =========================================================================
    with tab_demo:
        if uploaded is not None:
            pil_img = Image.open(uploaded)
            source_label = uploaded.name
        elif selected_demo_path is not None:
            pil_img = Image.open(selected_demo_path)
            source_label = selected_demo_path.name
        else:
            st.info("Unggah gambar melalui sidebar atau jalankan `python scripts/prepare_data.py`.")
            return

        base_img = load_pil_to_f32(pil_img, max_side=max_side)
        model, ckpt, device_str = get_cached_model(str(weight_file_path))

        # Injeksi degradasi sesuai domain yang dipilih (atau langsung foto nyata)
        if mode_foto_nyata:
            clean_img = None
            noisy_img = base_img
        else:
            clean_img = base_img
            noisy_img = apply_domain_degradation(clean_img, domain=active_domain, sigma=float(noise_sigma), seed=noise_seed)

        gauss_img, gauss_ms = (None, 0.0)
        if use_gaussian:
            gauss_img, gauss_ms = measure_inference_time(
                lambda: apply_gaussian_filter(
                    noisy_img, kernel_size=g_kernel, sigma_spatial=g_sigma, noise_sigma=noise_sigma
                ),
                sync_cuda=False,
            )

        dncnn_img, dncnn_ms = (None, 0.0)
        if use_dncnn:
            dncnn_img, dncnn_ms = measure_inference_time(
                lambda: infer_dncnn(model, noisy_img, device=device_str),
                sync_cuda=(device_str == "cuda"),
            )

        base_dncnn_img, base_dncnn_ms = (None, 0.0)
        if compare_with_base and active_domain != "standard":
            base_model, _, _ = get_cached_model(str(WEIGHTS_DIR / "dncnn_color_blind.pth"))
            base_dncnn_img, base_dncnn_ms = measure_inference_time(
                lambda: infer_dncnn(base_model, noisy_img, device=device_str),
                sync_cuda=(device_str == "cuda"),
            )

        # Tombol download di sidebar
        dl_img = dncnn_img if dncnn_img is not None else (gauss_img if gauss_img is not None else noisy_img)
        dl_name = f"hasil_dncnn_{active_domain}_sigma{noise_sigma}.png"
        download_placeholder.download_button(
            label="Unduh Citra Hasil (.png)",
            data=to_png_bytes(dl_img),
            file_name=dl_name,
            mime="image/png",
            width="stretch",
        )

        # Panel Visual Utama (3 kolom standar, atau 4 kolom jika membandingkan dengan Base DnCNN)
        if compare_with_base and base_dncnn_img is not None:
            col1, col2, col3, col4 = st.columns(4, gap="small")
        else:
            col1, col2, col3 = st.columns(3, gap="medium")
            col4 = None

        with col1:
            t_tpl, c_tpl = DEGRADATION_LABELS[active_domain]
            t_in = "Input Foto Asli" if mode_foto_nyata else t_tpl.format(s=noise_sigma)
            c_in = "Foto uji dunia nyata" if mode_foto_nyata else c_tpl
            render_viz_card(t_in, noisy_img, c_in, "rose")

        with col2:
            if gauss_img is not None:
                render_viz_card(
                    "Gaussian Filter (Baseline)",
                    gauss_img,
                    f"Cepat ({gauss_ms:.1f} ms), detail cenderung blur",
                    "amber",
                )
            else:
                st.info("Centang **Gaussian Filter (OpenCV)** di sidebar untuk menampilkan baseline.")

        if col4 is not None and base_dncnn_img is not None:
            with col3:
                render_viz_card(
                    "DnCNN Versi Awal (Base)",
                    base_dncnn_img,
                    f"Model umum AWGN ({base_dncnn_ms:.1f} ms)",
                    "sky",
                )
            with col4:
                if dncnn_img is not None:
                    render_viz_card(
                        f"DnCNN ({dom_info['short_name']})",
                        dncnn_img,
                        f"Fine-tuned ({dncnn_ms:.1f} ms), optimal domain",
                        "emerald",
                    )
        else:
            with col3:
                if dncnn_img is not None:
                    render_viz_card(
                        f"DnCNN — {dom_info['short_name']}",
                        dncnn_img,
                        f"Restorasi residual ({dncnn_ms:.1f} ms), tepi terjaga",
                        "emerald",
                    )
                else:
                    st.info("Centang **DnCNN** di sidebar untuk menampilkan model utama.")

        # Ringkasan Metrik Evaluasi (3 Cards: PSNR | SSIM | Processing Time)
        st.markdown('<div class="section-heading">Ringkasan Metrik Evaluasi (Output Real-Time)</div>', unsafe_allow_html=True)
        m1, m2, m3 = st.columns(3, gap="medium")
        if clean_img is not None:
            noisy_psnr = compute_psnr(clean_img, noisy_img)
            noisy_ssim = compute_ssim(clean_img, noisy_img)
            g_psnr = compute_psnr(clean_img, gauss_img) if gauss_img is not None else 0.0
            g_ssim = compute_ssim(clean_img, gauss_img) if gauss_img is not None else 0.0
            d_psnr = compute_psnr(clean_img, dncnn_img) if dncnn_img is not None else 0.0
            d_ssim = compute_ssim(clean_img, dncnn_img) if dncnn_img is not None else 0.0

            extra_p = ""
            extra_s = ""
            if base_dncnn_img is not None:
                bp = compute_psnr(clean_img, base_dncnn_img)
                bs = compute_ssim(clean_img, base_dncnn_img)
                extra_p = f" | vs Base: {d_psnr - bp:+.2f} dB"
                extra_s = f" | vs Base: {d_ssim - bs:+.4f}"

            with m1:
                render_metric_card(
                    "PSNR (dB)",
                    f"DnCNN ({dom_info['short_name']}) vs Gaussian",
                    f"DnCNN: {d_psnr:.2f} dB  |  Gaussian: {g_psnr:.2f} dB",
                    f"vs Gaussian: {d_psnr - g_psnr:+.2f} dB{extra_p} | Noisy: {noisy_psnr:.2f} dB",
                    "sky",
                )
            with m2:
                render_metric_card(
                    "SSIM (0 – 1)",
                    "Kemiripan Struktur & Ketajaman Tepi",
                    f"DnCNN: {d_ssim:.4f}  |  Gaussian: {g_ssim:.4f}",
                    f"vs Gaussian: {d_ssim - g_ssim:+.4f}{extra_s} | Noisy: {noisy_ssim:.4f}",
                    "emerald",
                )
            with m3:
                render_metric_card(
                    "Processing Time",
                    f"Latensi Inferensi ({device_str.upper()})",
                    f"DnCNN: {dncnn_ms:.1f} ms  |  Gaussian: {gauss_ms:.1f} ms",
                    f"Citra: {source_label} ({base_img.shape[1]}×{base_img.shape[0]} px)",
                    "indigo",
                )
        else:
            with m1:
                render_metric_card("PSNR (dB)", "Mode Foto Nyata", "N/A (Tanpa Ground Truth)", "Nonaktifkan toggle Foto Nyata untuk uji simulasi", "sky")
            with m2:
                render_metric_card("SSIM (0 – 1)", "Mode Foto Nyata", "N/A (Tanpa Ground Truth)", "Periksa ketajaman tepi di panel Zoom bawah", "emerald")
            with m3:
                render_metric_card(
                    "Processing Time",
                    f"Latensi Inferensi ({device_str.upper()})",
                    f"DnCNN: {dncnn_ms:.1f} ms  |  Gaussian: {gauss_ms:.1f} ms",
                    f"Citra: {source_label} ({base_img.shape[1]}×{base_img.shape[0]} px)",
                    "indigo",
                )

        # Inspeksi Zoom Detail
        with st.expander("🔍 Inspeksi Zoom Detail Tepi & Citra Asli (Ground Truth)", expanded=False):
            h, w, _ = noisy_img.shape
            crop = min(128, h // 2, w // 2)
            zc1, zc2 = st.columns(2)
            cx = zc1.slider("Posisi Horizontal Crop (X)", 0, max(1, w - crop), max(0, (w - crop) // 2))
            cy = zc2.slider("Posisi Vertikal Crop (Y)", 0, max(1, h - crop), max(0, (h - crop) // 2))
            cols_z = st.columns(4 if clean_img is not None else 3)
            idx_c = 0
            if clean_img is not None:
                cols_z[idx_c].image(clean_img[cy : cy + crop, cx : cx + crop], caption="Zoom: Clean Asli", width="stretch")
                idx_c += 1
            cols_z[idx_c].image(noisy_img[cy : cy + crop, cx : cx + crop], caption="Zoom: Input Noisy", width="stretch")
            if gauss_img is not None:
                cols_z[idx_c + 1].image(gauss_img[cy : cy + crop, cx : cx + crop], caption="Zoom: Gaussian Filter", width="stretch")
            if dncnn_img is not None:
                cols_z[idx_c + 2].image(dncnn_img[cy : cy + crop, cx : cx + crop], caption=f"Zoom: DnCNN ({dom_info['short_name']})", width="stretch")

        if run_clicked:
            st.toast(f"Denoising dengan profil {dom_info['short_name']} selesai!", icon="✅")

    # =========================================================================
    # TAB 2: HASIL FINE-TUNING 3 DOMAIN (BEFORE vs AFTER)
    # =========================================================================
    with tab_ft:
        st.markdown('<div class="section-heading">Benchmark Fine-Tuning DnCNN pada 3 Domain Target</div>', unsafe_allow_html=True)
        ft_json = RESULTS_DIR / "finetuning_summary.json"
        if ft_json.exists():
            ft_data = json.loads(ft_json.read_text(encoding="utf-8"))
            df_ft = pd.DataFrame(ft_data)
            st.dataframe(
                df_ft[[
                    "domain_name",
                    "weight_file",
                    "noisy_psnr",
                    "gaussian_psnr",
                    "base_dncnn_psnr",
                    "finetuned_dncnn_psnr",
                    "gain_vs_base_psnr",
                    "base_dncnn_ssim",
                    "finetuned_dncnn_ssim",
                    "gain_vs_base_ssim",
                ]].rename(
                    columns={
                        "domain_name": "Domain Target",
                        "weight_file": "File Bobot",
                        "noisy_psnr": "Noisy PSNR (dB)",
                        "gaussian_psnr": "Gaussian PSNR (dB)",
                        "base_dncnn_psnr": "Base DnCNN PSNR",
                        "finetuned_dncnn_psnr": "Fine-Tuned PSNR",
                        "gain_vs_base_psnr": "Δ PSNR vs Base",
                        "base_dncnn_ssim": "Base SSIM",
                        "finetuned_dncnn_ssim": "Fine-Tuned SSIM",
                        "gain_vs_base_ssim": "Δ SSIM vs Base",
                    }
                ),
                width="stretch",
                hide_index=True,
            )

            st.caption(
                "Catatan: Fine-tuning menggunakan *Charbonnier Loss*, optimizer *AdamW* dengan *CosineAnnealingLR*, "
                "dan pembekuan 12 layer ekstraktor fitur awal untuk menjaga ketajaman tepi dasar sekaligus mengadaptasi "
                "estimasi noise residual ke karakteristik masing-masing domain. Untuk skala penuh di GPU (SIDD-Small / LOL / NoisyOffice), "
                "gunakan `scripts/finetune.py --paired-noisy-dir ... --paired-clean-dir ...`."
            )
        else:
            st.info("Belum ada ringkasan fine-tuning. Jalankan `python scripts/finetune.py --domain all`.")

    # =========================================================================
    # TAB 3: HASIL EVALUASI BSD68 (MINGGU 14)
    # =========================================================================
    with tab_eval:
        st.markdown('<div class="section-heading">Hasil Eksperimen Terkontrol pada BSD68 (σ = 15, 25, 50)</div>', unsafe_allow_html=True)
        summary_csv = RESULTS_DIR / "evaluation_summary.csv"
        chart_png = RESULTS_DIR / "metrics_comparison.png"

        if summary_csv.exists():
            df_eval = pd.read_csv(summary_csv)
            st.dataframe(
                df_eval.rename(
                    columns={
                        "sigma": "Tingkat Noise (σ)",
                        "method": "Metode",
                        "psnr_db": "Rata-rata PSNR (dB)",
                        "ssim": "Rata-rata SSIM",
                        "time_ms": "Waktu Rata-rata (ms/citra)",
                    }
                ),
                width="stretch",
                hide_index=True,
            )
            if chart_png.exists():
                st.image(str(chart_png), caption="Grafik Perbandingan PSNR, SSIM & Processing Time pada BSD68", width="stretch")

            st.markdown('<div class="section-heading">Sampel Perbandingan Visual BSD68</div>', unsafe_allow_html=True)
            for s in (15, 25, 50):
                vp = RESULTS_DIR / f"visual_comparison_sigma{s}.png"
                if vp.exists():
                    st.image(str(vp), caption=f"Perbandingan Visual BSD68 — AWGN σ = {s}", width="stretch")
        else:
            st.info("Hasil evaluasi BSD68 belum tersedia. Jalankan `python scripts/evaluate.py`.")


if __name__ == "__main__":
    main()
