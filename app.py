"""Aplikasi Web Riset — Restorasi Citra Medis (Low-Dose CT & USG) Berbasis Fine-Tuned DnCNN.

Branch Khusus: persiapan-model-skripsi (Pengembangan Lanjutan / Skripsi)
Fokus eksklusif pada 2 modalitas citra medis (tanpa model umum/non-medis):
    1. Low-Dose CT (LDCT)  -> weights/dncnn_medis_ldct.pth
    2. USG / Ultrasound    -> weights/dncnn_medis_usg.pth

Disclaimer: Aplikasi ini khusus untuk riset akademik / persiapan skripsi dan BUKAN alat diagnosis klinis.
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

from src.medical_data import (
    MEDICAL_MODALITIES,
    apply_medical_baseline,
    apply_medical_degradation,
    compute_epi,
    ensure_medical_samples,
)
from src.metrics import compute_psnr, compute_ssim, measure_inference_time
from src.model import DnCNN, count_parameters
from src.utils import infer_dncnn, load_dncnn_checkpoint

PROJECT_ROOT = Path(__file__).resolve().parent
WEIGHTS_DIR = PROJECT_ROOT / "weights"
SAMPLES_DIR = PROJECT_ROOT / "samples"
RESULTS_DIR = PROJECT_ROOT / "results"


st.set_page_config(
    page_title="Medical Image Denoising (Low-Dose CT & USG) — Persiapan Skripsi",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

ensure_medical_samples(SAMPLES_DIR)

st.markdown(
    """
    <style>
        .block-container {
            padding-top: 1.25rem;
            padding-bottom: 2rem;
            max-width: 1340px;
        }
        section[data-testid="stSidebar"] {
            background-color: #F0FDFA;
            border-right: 1px solid #CCFBF1;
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
            border: 2px solid #0F766E;
        }
        section[data-testid="stSidebar"] .stDownloadButton > button:hover {
            background-color: #0F766E;
            color: #FFFFFF;
        }

        .med-hero {
            background: linear-gradient(135deg, #0F172A 0%, #115E59 100%);
            padding: 1.15rem 1.45rem;
            border-radius: 14px;
            border-bottom: 4px solid #14B8A6;
            margin-bottom: 0.95rem;
        }
        .med-kicker {
            color: #5EEAD4;
            font-size: 0.76rem;
            font-weight: 800;
            letter-spacing: 0.09em;
            text-transform: uppercase;
            margin-bottom: 0.2rem;
        }
        .med-title {
            color: #FFFFFF;
            font-size: 1.58rem;
            font-weight: 800;
            margin: 0;
        }
        .med-sub {
            color: #CCFBF1;
            font-size: 0.91rem;
            margin-top: 0.22rem;
        }

        .mod-banner {
            background-color: #F0FDFA;
            border: 1.5px solid #0D9488;
            border-radius: 12px;
            padding: 0.72rem 1.05rem;
            margin-bottom: 0.95rem;
            display: flex;
            flex-wrap: wrap;
            justify-content: space-between;
            align-items: center;
            gap: 0.5rem;
        }
        .mod-badge {
            display: inline-block;
            background-color: #0F766E;
            color: #FFFFFF;
            font-size: 0.72rem;
            font-weight: 800;
            padding: 0.18rem 0.55rem;
            border-radius: 999px;
            letter-spacing: 0.05em;
            margin-right: 0.45rem;
        }
        .mod-title { font-size: 1.0rem; font-weight: 800; color: #0F172A; }
        .mod-desc  { font-size: 0.85rem; color: #334155; margin-top: 0.15rem; }
        .mod-meta  {
            font-size: 0.8rem;
            font-weight: 700;
            color: #0F766E;
            background: #FFFFFF;
            padding: 0.35rem 0.7rem;
            border-radius: 8px;
            border: 1px solid #99F6E4;
        }

        .section-heading {
            font-size: 1.12rem;
            font-weight: 800;
            color: #0F172A;
            margin-top: 1.15rem;
            margin-bottom: 0.7rem;
        }

        /* Visual Cards */
        .viz-card {
            background-color: #0F172A;
            border-radius: 14px;
            padding: 0.85rem 0.95rem;
            margin-bottom: 0.5rem;
        }
        .viz-card-rose { border: 2px solid #F43F5E; }
        .viz-card-amber { border: 2px solid #F59E0B; }
        .viz-card-teal { border: 2px solid #14B8A6; }

        .viz-card-title {
            font-size: 0.98rem;
            font-weight: 700;
            color: #F8FAFC;
            margin-bottom: 0.5rem;
        }
        .viz-card img {
            width: 100%;
            height: 260px;
            object-fit: contain;
            background-color: #020617;
            border-radius: 8px;
            border: 1px solid #334155;
            display: block;
        }
        .viz-card-caption {
            font-size: 0.83rem;
            font-weight: 700;
            margin-top: 0.5rem;
        }
        .cap-rose  { color: #FDA4AF; }
        .cap-amber { color: #FCD34D; }
        .cap-teal  { color: #5EEAD4; }

        /* Metric Cards */
        .metric-card {
            border-radius: 14px;
            padding: 0.95rem 1.05rem;
            height: 100%;
        }
        .mc-sky     { background-color: #F0F9FF; border: 2px solid #0284C7; }
        .mc-emerald { background-color: #ECFDF5; border: 2px solid #059669; }
        .mc-teal    { background-color: #F0FDFA; border: 2px solid #0D9488; }
        .mc-indigo  { background-color: #EEF2FF; border: 2px solid #4F46E5; }

        .mc-title { font-size: 1.02rem; font-weight: 800; margin-bottom: 0.15rem; }
        .mc-title-sky     { color: #0284C7; }
        .mc-title-emerald { color: #059669; }
        .mc-title-teal    { color: #0D9488; }
        .mc-title-indigo  { color: #4F46E5; }
        .mc-sub { font-size: 0.83rem; color: #334155; margin-bottom: 0.6rem; }
        .mc-pill {
            background-color: #FFFFFF;
            border-radius: 8px;
            padding: 0.48rem 0.68rem;
            font-size: 0.87rem;
            font-weight: 700;
            color: #0F172A;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.05);
        }
        .mc-delta { font-size: 0.78rem; font-weight: 600; color: #475569; margin-top: 0.32rem; }
        .sb-section-lbl { font-size: 0.89rem; font-weight: 700; color: #0F172A; margin-top: 0.6rem; margin-bottom: 0.25rem; }
        .disclaimer-box {
            background-color: #FFFBEB;
            border: 1px solid #F59E0B;
            border-radius: 10px;
            padding: 0.55rem 0.85rem;
            font-size: 0.82rem;
            color: #92400E;
            margin-top: 0.8rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Memuat model DnCNN Medis...")
def get_medical_model(weight_path: str) -> tuple[torch.nn.Module, dict, str]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    p = Path(weight_path)
    if p.exists():
        model, ckpt = load_dncnn_checkpoint(p, device=device)
        return model, ckpt, str(device)
    model = DnCNN(in_channels=3, out_channels=3, num_layers=17, features=64).to(device)
    model.eval()
    return model, {"epoch": 0, "untrained_fallback": True}, str(device)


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


def list_medical_samples(modality: str) -> list[Path]:
    if not SAMPLES_DIR.exists():
        return []
    prefix = "sample_ct_" if modality == "ldct" else "sample_usg_"
    matched = sorted([p for p in SAMPLES_DIR.glob(f"{prefix}*") if p.is_file()])
    if matched:
        return matched
    return sorted([p for p in SAMPLES_DIR.glob("*.png") if p.is_file()])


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


def render_metric_card(title: str, subtitle: str, primary: str, secondary: str, theme: str) -> None:
    st.markdown(
        f"""
        <div class="metric-card mc-{theme}">
            <div class="mc-title mc-title-{theme}">{title}</div>
            <div class="mc-sub">{subtitle}</div>
            <div class="mc-pill">{primary}</div>
            <div class="mc-delta">{secondary}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    st.markdown(
        """
        <div class="med-hero">
            <div class="med-kicker">Branch: persiapan-model-skripsi  •  Pengembangan Lanjutan Citra Medis</div>
            <div class="med-title">Medical Image Denoising — Fine-Tuned DnCNN (Low-Dose CT &amp; USG)</div>
            <div class="med-sub">
                Model DnCNN khusus domain klinis untuk mereduksi Quantum Mottle Low-Dose CT dan Multiplicative Speckle USG
                sambil menjaga ketajaman batas organ, pembuluh, dan lesi (PSNR, SSIM &amp; Edge Preservation Index).
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if "med_modality" not in st.session_state:
        st.session_state.med_modality = "ldct"

    # Selector eksklusif 2 modalitas medis (tanpa versi biasa & tanpa domain non-medis)
    mcol1, mcol2 = st.columns(2, gap="medium")
    with mcol1:
        is_ct = st.session_state.med_modality == "ldct"
        if st.button(
            "🫁 Modalitas 1: Low-Dose CT (LDCT)" + ("  ✓ Aktif" if is_ct else ""),
            key="btn_mod_ldct",
            type="primary" if is_ct else "secondary",
            width="stretch",
        ):
            st.session_state.med_modality = "ldct"
            st.rerun()
    with mcol2:
        is_usg = st.session_state.med_modality == "usg"
        if st.button(
            "🩺 Modalitas 2: USG / Ultrasound (B-Mode)" + ("  ✓ Aktif" if is_usg else ""),
            key="btn_mod_usg",
            type="primary" if is_usg else "secondary",
            width="stretch",
        ):
            st.session_state.med_modality = "usg"
            st.rerun()

    modality: str = st.session_state.med_modality
    mod_info = MEDICAL_MODALITIES[modality]
    weight_path = WEIGHTS_DIR / mod_info["weight_file"]

    # --- SIDEBAR ---
    with st.sidebar:
        st.markdown("## Pengaturan Uji Medis")

        st.markdown('<div class="sb-section-lbl">1. Input Citra Medis (PNG / JPG / TIF)</div>', unsafe_allow_html=True)
        uploaded = st.file_uploader(
            "Upload citra CT / USG",
            type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"],
            label_visibility="collapsed",
        )
        samples = list_medical_samples(modality)
        selected_sample: Path | None = None
        if uploaded is None and samples:
            chosen_name = st.selectbox(
                "Atau pilih phantom sampel",
                [p.name for p in samples],
                key=f"med_sample_{modality}",
                label_visibility="collapsed",
            )
            selected_sample = SAMPLES_DIR / chosen_name

        mode_klinis_asli = st.toggle(
            "Mode Citra Klinis Asli (tanpa simulasi)",
            value=False,
            help="Aktifkan bila citra CT/USG yang diunggah sudah terdegradasi asli (tanpa ground truth).",
        )

        st.markdown(
            '<div class="sb-section-lbl">2. Tingkat Degradasi Radiasi / Speckle</div>',
            unsafe_allow_html=True,
        )
        if modality == "ldct":
            sev_options = ["Ringan (35% Dosis)", "Sedang (18% Dosis)", "Berat (9% Ultra-Low)"]
        else:
            sev_options = ["Ringan (Speckle Rendah)", "Sedang (Speckle Menengah)", "Berat (Speckle Tinggi)"]
        chosen_sev = st.select_slider(
            "Level Degradasi",
            options=sev_options,
            value=sev_options[1],
            disabled=mode_klinis_asli,
            label_visibility="collapsed",
        )
        severity_key = chosen_sev.split()[0]  # Ringan / Sedang / Berat

        with st.expander("Opsi Lanjutan (Seed & Resolusi)", expanded=False):
            seed_val = int(st.number_input("Seed Simulasi Noise", min_value=0, max_value=9999, value=42))
            max_side = st.select_slider("Maks Resolusi (px)", options=[256, 384, 512], value=384)

        run_btn = st.button("Jalankan Restorasi Medis", type="primary", width="stretch")
        dl_slot = st.empty()

        st.divider()
        st.caption(
            f"**Model Aktif:** `{mod_info['weight_file']}`\n\n"
            f"**Karakter Noise:** {mod_info['noise_type']}\n\n"
            "**Branch:** `persiapan-model-skripsi`"
        )

    # Banner modalitas aktif
    st.markdown(
        f"""
        <div class="mod-banner">
            <div>
                <span class="mod-badge">MEDIS FINE-TUNED</span>
                <span class="mod-title">{mod_info['name']}</span>
                <div class="mod-desc"><b>Karakter Noise:</b> {mod_info['noise_type']} &nbsp;|&nbsp; <b>Dampak Klinis:</b> {mod_info['clinical_impact']}</div>
            </div>
            <div class="mod-meta">Bobot: {mod_info['weight_file']}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab_sim, tab_bench = st.tabs([
        "🩺 Restorasi Citra Medis (Live)",
        "📊 Hasil Fine-Tuning & Evaluasi Medis (PSNR, SSIM, EPI)",
    ])

    with tab_sim:
        if uploaded is not None:
            pil_img = Image.open(uploaded)
            src_name = uploaded.name
        elif selected_sample is not None:
            pil_img = Image.open(selected_sample)
            src_name = selected_sample.name
        else:
            st.info("Unggah citra CT/USG atau jalankan `python scripts/finetune_medical.py`.")
            return

        base_img = load_pil_to_f32(pil_img, max_side=max_side)
        model, ckpt, dev_str = get_medical_model(str(weight_path))

        if ckpt.get("untrained_fallback"):
            st.warning(f"File `{mod_info['weight_file']}` belum ditemukan. Jalankan `python scripts/finetune_medical.py`.")

        if mode_klinis_asli:
            clean_img = None
            noisy_img = base_img
        else:
            clean_img = base_img
            noisy_img = apply_medical_degradation(clean_img, modality=modality, severity_label=severity_key, seed=seed_val)

        level_num = {"Ringan": 0.75, "Sedang": 1.0, "Berat": 1.3}.get(severity_key, 1.0)
        baseline_img, base_ms = measure_inference_time(
            lambda: apply_medical_baseline(noisy_img, modality=modality, level=level_num)
        )
        dncnn_img, dncnn_ms = measure_inference_time(
            lambda: infer_dncnn(model, noisy_img, device=dev_str),
            sync_cuda=(dev_str == "cuda"),
        )

        dl_slot.download_button(
            label="Unduh Citra Restorasi (.png)",
            data=to_png_bytes(dncnn_img),
            file_name=f"restored_{modality}_{severity_key.lower()}.png",
            mime="image/png",
            width="stretch",
        )

        c1, c2, c3 = st.columns(3, gap="medium")
        with c1:
            t_in = f"Input Klinis Asli ({mod_info['short_name']})" if mode_klinis_asli else f"Input Degradasi — {chosen_sev}"
            render_viz_card(t_in, noisy_img, mod_info["noise_type"], "rose")
        with c2:
            render_viz_card(
                mod_info["baseline_name"],
                baseline_img,
                f"Cepat ({base_ms:.1f} ms), tepi organ/lesi cenderung blur",
                "amber",
            )
        with c3:
            render_viz_card(
                f"DnCNN Medis ({mod_info['short_name']})",
                dncnn_img,
                f"Restorasi klinis ({dncnn_ms:.1f} ms), kontur organ tajam",
                "teal",
            )

        st.markdown('<div class="section-heading">Ringkasan Metrik Klinis &amp; Kualitas Citra</div>', unsafe_allow_html=True)
        m1, m2, m3, m4 = st.columns(4, gap="small")
        if clean_img is not None:
            n_psnr = compute_psnr(clean_img, noisy_img)
            b_psnr, b_ssim, b_epi = compute_psnr(clean_img, baseline_img), compute_ssim(clean_img, baseline_img), compute_epi(clean_img, baseline_img)
            d_psnr, d_ssim, d_epi = compute_psnr(clean_img, dncnn_img), compute_ssim(clean_img, dncnn_img), compute_epi(clean_img, dncnn_img)

            with m1:
                render_metric_card(
                    "PSNR (dB)",
                    "Akurasi Rekonstruksi Piksel",
                    f"DnCNN: {d_psnr:.2f} dB",
                    f"vs Baseline: {d_psnr - b_psnr:+.2f} dB | Noisy: {n_psnr:.2f} dB",
                    "sky",
                )
            with m2:
                render_metric_card(
                    "SSIM (0 – 1)",
                    "Kemiripan Struktur Anatomi",
                    f"DnCNN: {d_ssim:.4f}",
                    f"vs Baseline: {d_ssim - b_ssim:+.4f} (Base: {b_ssim:.4f})",
                    "emerald",
                )
            with m3:
                render_metric_card(
                    "EPI (Edge Index)",
                    "Ketajaman Tepi Organ & Lesi",
                    f"DnCNN: {d_epi:.4f}",
                    f"vs Baseline: {d_epi - b_epi:+.4f} (Base: {b_epi:.4f})",
                    "teal",
                )
            with m4:
                render_metric_card(
                    "Processing Time",
                    f"Inferensi ({dev_str.upper()})",
                    f"DnCNN: {dncnn_ms:.1f} ms",
                    f"Baseline: {base_ms:.1f} ms | {src_name}",
                    "indigo",
                )
        else:
            with m1:
                render_metric_card("PSNR (dB)", "Mode Klinis Asli", "N/A (No Ground Truth)", "Gunakan mode simulasi untuk PSNR", "sky")
            with m2:
                render_metric_card("SSIM", "Mode Klinis Asli", "N/A (No Ground Truth)", "Inspeksi visual ROI di bawah", "emerald")
            with m3:
                render_metric_card("EPI (Edge Index)", "Mode Klinis Asli", "N/A (No Ground Truth)", "Periksa ketajaman batas lesi", "teal")
            with m4:
                render_metric_card("Processing Time", f"Inferensi ({dev_str.upper()})", f"DnCNN: {dncnn_ms:.1f} ms", f"Baseline: {base_ms:.1f} ms", "indigo")

        # ROI Zoom Inspector untuk memeriksa nodul / dinding kista
        with st.expander("🔍 Inspeksi ROI Zoom-In (Pemeriksaan Batas Organ, Nodul & Kista)", expanded=True):
            h, w, _ = noisy_img.shape
            crop = min(128, h // 2, w // 2)
            zc1, zc2 = st.columns(2)
            cx = zc1.slider("Posisi ROI Horizontal (X)", 0, max(1, w - crop), max(0, (w - crop) // 2))
            cy = zc2.slider("Posisi ROI Vertikal (Y)", 0, max(1, h - crop), max(0, (h - crop) // 2))
            cols_z = st.columns(4 if clean_img is not None else 3)
            i = 0
            if clean_img is not None:
                cols_z[i].image(clean_img[cy : cy + crop, cx : cx + crop], caption="ROI: Referensi Bersih", width="stretch")
                i += 1
            cols_z[i].image(noisy_img[cy : cy + crop, cx : cx + crop], caption="ROI: Input Degradasi", width="stretch")
            cols_z[i + 1].image(baseline_img[cy : cy + crop, cx : cx + crop], caption="ROI: Filter Baseline", width="stretch")
            cols_z[i + 2].image(dncnn_img[cy : cy + crop, cx : cx + crop], caption="ROI: DnCNN Medis (Fine-Tuned)", width="stretch")

        st.markdown(
            """
            <div class="disclaimer-box">
                ⚠️ <b>Catatan Riset Akademik (Persiapan Skripsi):</b> Model dan simulasi pada branch ini ditujukan
                sebagai purwarupa penelitian pengolahan citra medis dan <b>bukan perangkat diagnosis klinis resmi</b>.
                Untuk pengujian klinis lanjutan, latih ulang pada dataset pasien riil (Mayo/AAPM Low-Dose CT atau BUSI Ultrasound)
                melalui <code>scripts/finetune_medical.py --paired-noisy-dir ... --paired-clean-dir ...</code>.
            </div>
            """,
            unsafe_allow_html=True,
        )

        if run_btn:
            st.toast(f"Restorasi {mod_info['short_name']} selesai!", icon="🩺")

    with tab_bench:
        st.markdown('<div class="section-heading">Benchmark Fine-Tuning Medis (Before vs After)</div>', unsafe_allow_html=True)
        ft_json = RESULTS_DIR / "medical_finetuning_summary.json"
        if ft_json.exists():
            data = json.loads(ft_json.read_text(encoding="utf-8"))
            df = pd.DataFrame(data)
            st.dataframe(
                df[[
                    "modality_name",
                    "noise_type",
                    "noisy_psnr",
                    "baseline_psnr",
                    "base_dncnn_psnr",
                    "finetuned_psnr",
                    "gain_vs_base_psnr",
                    "finetuned_ssim",
                    "finetuned_epi",
                    "gain_vs_base_epi",
                ]].rename(
                    columns={
                        "modality_name": "Modalitas Medis",
                        "noise_type": "Karakter Noise",
                        "noisy_psnr": "Noisy PSNR",
                        "baseline_psnr": "Baseline PSNR",
                        "base_dncnn_psnr": "Base DnCNN PSNR",
                        "finetuned_psnr": "Fine-Tuned PSNR",
                        "gain_vs_base_psnr": "Δ PSNR vs Base",
                        "finetuned_ssim": "Fine-Tuned SSIM",
                        "finetuned_epi": "Fine-Tuned EPI",
                        "gain_vs_base_epi": "Δ EPI vs Base",
                    }
                ),
                width="stretch",
                hide_index=True,
            )

            st.markdown('<div class="section-heading">Perbandingan Visual Klinis (5 Panel)</div>', unsafe_allow_html=True)
            for mod_k, lbl in [("ldct", "Low-Dose CT (LDCT)"), ("usg", "USG / Ultrasound (B-Mode)")]:
                img_p = RESULTS_DIR / f"medical_visual_{mod_k}.png"
                if img_p.exists():
                    st.image(str(img_p), caption=f"Evaluasi Visual Fine-Tuning — {lbl}", width="stretch")
        else:
            st.info("Belum ada hasil benchmark medis. Jalankan `python scripts/finetune_medical.py --modality all`.")


if __name__ == "__main__":
    main()
