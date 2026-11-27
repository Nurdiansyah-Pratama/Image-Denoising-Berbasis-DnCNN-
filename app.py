"""Aplikasi Web Demo Streamlit — Image Denoising Comparator (DnCNN vs Gaussian Filter).

Kelompok 1 HIHU (Proyek UAS Deep Learning):
    - Muhammad Ikhsan Hazamy (1237050138)
    - Nurdiansyah Pratama (1237050139)
    - Yoga Dwi Prayoga (1237050141)
    - Muhammad Satrio Pratama (1237050047)

Jalankan secara lokal:
    streamlit run app.py
"""

from __future__ import annotations

import base64
import io
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import torch
from PIL import Image

from src.baseline import apply_gaussian_filter, get_recommended_gaussian_params
from src.metrics import compute_psnr, compute_ssim, measure_inference_time
from src.model import DnCNN, count_parameters
from src.utils import add_awgn, infer_dncnn, load_dncnn_checkpoint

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

# Custom CSS yang presisi mengikuti rancangan mockup Pitch Deck Slide 5
st.markdown(
    """
    <style>
        /* Layout & Typography */
        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2rem;
            max-width: 1320px;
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

        /* Header Main */
        .main-title {
            font-size: 1.65rem;
            font-weight: 800;
            color: #0F172A;
            margin-bottom: 0.15rem;
            letter-spacing: -0.01em;
        }
        .main-subtitle {
            font-size: 0.95rem;
            color: #64748B;
            margin-bottom: 1.15rem;
        }
        .section-heading {
            font-size: 1.15rem;
            font-weight: 800;
            color: #0F172A;
            margin-top: 1.25rem;
            margin-bottom: 0.75rem;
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
        .viz-card-slate   { border: 2px solid #94A3B8; }

        .viz-card-title {
            font-size: 1.02rem;
            font-weight: 700;
            color: #0F172A;
            margin-bottom: 0.55rem;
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
            font-size: 0.86rem;
            font-weight: 700;
            margin-top: 0.55rem;
        }
        .cap-rose    { color: #E11D48; }
        .cap-amber   { color: #D97706; }
        .cap-emerald { color: #059669; }
        .cap-slate   { color: #475569; }

        /* Metric Summary Cards (Sky / Emerald / Indigo) */
        .metric-card {
            border-radius: 14px;
            padding: 1rem 1.1rem;
            height: 100%;
        }
        .mc-sky     { background-color: #F0F9FF; border: 2px solid #0284C7; }
        .mc-emerald { background-color: #ECFDF5; border: 2px solid #059669; }
        .mc-indigo  { background-color: #EEF2FF; border: 2px solid #4F46E5; }

        .mc-title {
            font-size: 1.1rem;
            font-weight: 800;
            margin-bottom: 0.2rem;
        }
        .mc-title-sky     { color: #0284C7; }
        .mc-title-emerald { color: #059669; }
        .mc-title-indigo  { color: #4F46E5; }

        .mc-sub {
            font-size: 0.88rem;
            color: #334155;
            margin-bottom: 0.7rem;
        }
        .mc-pill {
            background-color: #FFFFFF;
            border-radius: 8px;
            padding: 0.55rem 0.75rem;
            font-size: 0.92rem;
            font-weight: 700;
            color: #0F172A;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.05);
        }
        .mc-delta {
            font-size: 0.82rem;
            font-weight: 600;
            color: #475569;
            margin-top: 0.35rem;
        }

        /* Sidebar Model Badge Boxes */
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


@st.cache_resource(show_spinner="Memuat model DnCNN...")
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


def list_available_weights() -> list[Path]:
    if not WEIGHTS_DIR.exists():
        return []
    return sorted(WEIGHTS_DIR.glob("*.pth"))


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
    # --- SIDEBAR (Sesuai Mockup Slide 5) ---
    with st.sidebar:
        st.markdown("## Pengaturan Demo")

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
            chosen_lbl = st.selectbox("Pilih BSD68 / Sampel", labels, label_visibility="collapsed")
            selected_demo_path = dict(demo_images)[chosen_lbl]

        mode_foto_nyata = st.toggle(
            "Mode Foto Nyata (tanpa injeksi AWGN)",
            value=False,
            help="Aktifkan jika foto yang diunggah sudah memiliki noise asli (tanpa ground truth).",
        )

        # 2. Tingkat Noise (AWGN sigma)
        st.markdown('<div class="sb-section-lbl">2. Tingkat Noise (AWGN σ)</div>', unsafe_allow_html=True)
        noise_sigma = st.select_slider(
            "Tingkat Noise AWGN",
            options=[15, 25, 50],
            value=25,
            disabled=mode_foto_nyata,
            label_visibility="collapsed",
        )

        # 3. Model & Baseline
        st.markdown('<div class="sb-section-lbl">3. Model & Baseline</div>', unsafe_allow_html=True)
        use_dncnn = st.checkbox("DnCNN (PyTorch .pth)", value=True)
        use_gaussian = st.checkbox("Gaussian Filter (OpenCV)", value=True)

        weight_files = list_available_weights()
        selected_weight: str | None = None
        if weight_files:
            # Utamakan bobot terbaik (dncnn_blind / dncnn_best) bila ada
            w_names = [p.name for p in weight_files]
            default_idx = 0
            for idx, name in enumerate(w_names):
                if "best" in name or "blind" in name:
                    default_idx = idx
                    break
            chosen_w = st.selectbox("Checkpoint Bobot (.pth)", w_names, index=default_idx)
            selected_weight = str(WEIGHTS_DIR / chosen_w)

        with st.expander("Opsi Lanjutan (Seed & Resolusi)", expanded=False):
            noise_seed = int(st.number_input("Seed AWGN", min_value=0, max_value=9999, value=42))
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

    # --- MAIN HEADER ---
    st.markdown('<div class="main-title">Image Denoising Comparator — DnCNN vs Gaussian Filter</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="main-subtitle">Pratinjau langsung hasil restorasi citra &amp; evaluasi kuantitatif (PSNR, SSIM, Waktu)</div>',
        unsafe_allow_html=True,
    )

    tab_demo, tab_eval = st.tabs(["🖼️ Demo Interaktif (Live Comparator)", "📊 Hasil Evaluasi BSD68 (Minggu 14)"])

    # =========================================================================
    # TAB 1: LIVE COMPARATOR (Sesuai Mockup Slide 5)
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
        model, ckpt, device_str = get_cached_model(selected_weight)

        if ckpt.get("untrained_fallback"):
            st.warning(
                "Belum ditemukan file bobot terlatih `.pth` di folder `weights/`. "
                "Model berjalan dengan bobot inisialisasi awal."
            )

        # Injeksi AWGN atau langsung foto nyata
        if mode_foto_nyata:
            clean_img = None
            noisy_img = base_img
        else:
            clean_img = base_img
            noisy_img = add_awgn(clean_img, sigma=float(noise_sigma), seed=noise_seed)

        # Proses inferensi kedua metode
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

        # Isi tombol download di sidebar (sesuai mockup)
        dl_img = dncnn_img if dncnn_img is not None else (gauss_img if gauss_img is not None else noisy_img)
        dl_name = f"hasil_dncnn_sigma{noise_sigma}.png" if dncnn_img is not None else f"hasil_gaussian_sigma{noise_sigma}.png"
        download_placeholder.download_button(
            label="Unduh Citra Hasil (.png)",
            data=to_png_bytes(dl_img),
            file_name=dl_name,
            mime="image/png",
            width="stretch",
        )

        # 3-Panel Visual Cards (Input Noisy | Gaussian Filter | DnCNN)
        col1, col2, col3 = st.columns(3, gap="medium")
        with col1:
            t_in = "Input Foto Asli" if mode_foto_nyata else f"Input Noisy (σ = {noise_sigma})"
            c_in = "Foto uji dunia nyata" if mode_foto_nyata else "Input terkorupsi AWGN"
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

        with col3:
            if dncnn_img is not None:
                render_viz_card(
                    "DnCNN (Model Utama)",
                    dncnn_img,
                    f"Restorasi residual ({dncnn_ms:.1f} ms), tepi terjaga",
                    "emerald",
                )
            else:
                st.info("Centang **DnCNN (PyTorch .pth)** di sidebar untuk menampilkan model utama.")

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

            with m1:
                delta_p = f"Selisih: {d_psnr - g_psnr:+.2f} dB vs Gaussian | Noisy: {noisy_psnr:.2f} dB"
                render_metric_card(
                    "PSNR (dB)",
                    "DnCNN vs Gaussian Filter",
                    f"DnCNN: {d_psnr:.2f} dB  |  Gaussian: {g_psnr:.2f} dB",
                    delta_p,
                    "sky",
                )
            with m2:
                delta_s = f"Selisih: {d_ssim - g_ssim:+.4f} vs Gaussian | Noisy: {noisy_ssim:.4f}"
                render_metric_card(
                    "SSIM (0 – 1)",
                    "Kemiripan Struktur & Tepi",
                    f"DnCNN: {d_ssim:.4f}  |  Gaussian: {g_ssim:.4f}",
                    delta_s,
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
                render_metric_card("PSNR (dB)", "Mode Foto Nyata", "N/A (Tanpa Ground Truth)", "Gunakan mode AWGN untuk skor PSNR", "sky")
            with m2:
                render_metric_card("SSIM (0 – 1)", "Mode Foto Nyata", "N/A (Tanpa Ground Truth)", "Inspeksi ketajaman tepi di panel Zoom", "emerald")
            with m3:
                render_metric_card(
                    "Processing Time",
                    f"Latensi Inferensi ({device_str.upper()})",
                    f"DnCNN: {dncnn_ms:.1f} ms  |  Gaussian: {gauss_ms:.1f} ms",
                    f"Citra: {source_label} ({base_img.shape[1]}×{base_img.shape[0]} px)",
                    "indigo",
                )

        # Panel Tambahan: Inspeksi Zoom Detail & Ground Truth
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
                cols_z[idx_c + 2].image(dncnn_img[cy : cy + crop, cx : cx + crop], caption="Zoom: DnCNN", width="stretch")

        if run_clicked:
            st.toast("Denoising & kalkulasi metrik berhasil diperbarui!", icon="✅")

    # =========================================================================
    # TAB 2: HASIL EVALUASI BSD68 (MINGGU 14)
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
            st.info(
                "Hasil evaluasi BSD68 belum tersedia. Jalankan:\n\n"
                "`python scripts/evaluate.py --weights weights/dncnn_initial.pth --test-dir data/BSD68 --sigmas 15 25 50 --max-images 0`"
            )


if __name__ == "__main__":
    main()
