"""Script Evaluasi Komparatif Terkontrol (Minggu 14 — UAS): DnCNN vs Gaussian Filter.

Menguji kedua metode pada seluruh dataset uji BSD68 (68 citra) dengan tingkat
Additive White Gaussian Noise (AWGN) terkontrol (sigma = 15, 25, 50) menggunakan
metrik PSNR, SSIM, dan Processing Time (ms/citra).

Contoh penggunaan:
    python scripts/evaluate.py --weights weights/dncnn_color_blind.pth --test-dir data/BSD68 --sigmas 15 25 50 --max-images 0
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.baseline import apply_gaussian_filter
from src.dataset import list_image_files
from src.metrics import compute_psnr, compute_ssim, measure_inference_time
from src.utils import add_awgn, infer_dncnn, load_dncnn_checkpoint, load_image_rgb


def save_visual_grid(
    clean: np.ndarray,
    noisy: np.ndarray,
    gauss: np.ndarray,
    dncnn: np.ndarray,
    sigma: float,
    img_name: str,
    out_path: Path,
) -> None:
    """Menyimpan perbandingan visual 2x4 (Full Image + Zoom Detail Crop)."""
    h, w, _ = clean.shape
    crop = min(110, h // 2, w // 2)
    cy, cx = (h - crop) // 2, (w - crop) // 2

    fig, axes = plt.subplots(2, 4, figsize=(16, 7.6), dpi=160)
    panels = [
        ("Citra Asli (Clean)", clean, "Ground Truth", "#0F172A"),
        (
            f"Input Noisy (AWGN σ={sigma:g})",
            noisy,
            f"PSNR: {compute_psnr(clean, noisy):.2f} dB | SSIM: {compute_ssim(clean, noisy):.4f}",
            "#E11D48",
        ),
        (
            "Gaussian Filter (Baseline)",
            gauss,
            f"PSNR: {compute_psnr(clean, gauss):.2f} dB | SSIM: {compute_ssim(clean, gauss):.4f}",
            "#D97706",
        ),
        (
            "DnCNN (Model Utama)",
            dncnn,
            f"PSNR: {compute_psnr(clean, dncnn):.2f} dB | SSIM: {compute_ssim(clean, dncnn):.4f}",
            "#059669",
        ),
    ]

    for col_idx, (title, img, sub, color) in enumerate(panels):
        # Row 0: Full image with zoom rectangle
        ax_top = axes[0, col_idx]
        ax_top.imshow(np.clip(img, 0.0, 1.0))
        rect = plt.Rectangle((cx, cy), crop, crop, linewidth=2, edgecolor=color, facecolor="none")
        ax_top.add_patch(rect)
        ax_top.set_title(f"{title}\n{sub}", fontsize=9.8, fontweight="bold", color=color)
        ax_top.axis("off")

        # Row 1: Zoomed detail crop
        ax_bot = axes[1, col_idx]
        zoom_patch = np.clip(img[cy : cy + crop, cx : cx + crop], 0.0, 1.0)
        ax_bot.imshow(zoom_patch)
        ax_bot.set_title("Zoom Detail Tepi & Tekstur", fontsize=9, color="#334155")
        for spine in ax_bot.spines.values():
            spine.set_edgecolor(color)
            spine.set_linewidth(2.5)
        ax_bot.set_xticks([])
        ax_bot.set_yticks([])

    fig.suptitle(
        f"Perbandingan Visual BSD68 ({img_name}) — AWGN σ = {int(sigma)} | Kelompok 1 HIHU",
        fontsize=12.5,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def save_metrics_chart(summary_df: pd.DataFrame, out_path: Path) -> None:
    """Membuat grafik batang perbandingan PSNR, SSIM, dan Processing Time pada BSD68."""
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8), dpi=160)
    sigmas = sorted(summary_df["sigma"].unique())
    x = np.arange(len(sigmas))
    w = 0.26

    # Panel 1 & 2: Noisy vs Gaussian vs DnCNN
    for ax, metric, title, ylabel in [
        (axes[0], "psnr_db", "Rata-rata PSNR pada BSD68 (↑ Lebih Baik)", "PSNR (dB)"),
        (axes[1], "ssim", "Rata-rata SSIM pada BSD68 (↑ Lebih Baik)", "SSIM (0 – 1)"),
    ]:
        n_vals = [summary_df[(summary_df["sigma"] == s) & (summary_df["method"] == "Noisy Input")][metric].values[0] for s in sigmas]
        g_vals = [summary_df[(summary_df["sigma"] == s) & (summary_df["method"] == "Gaussian Filter")][metric].values[0] for s in sigmas]
        d_vals = [summary_df[(summary_df["sigma"] == s) & (summary_df["method"] == "DnCNN")][metric].values[0] for s in sigmas]

        b0 = ax.bar(x - w, n_vals, w, label="Noisy Input", color="#E11D48", alpha=0.85)
        b1 = ax.bar(x, g_vals, w, label="Gaussian Filter", color="#D97706")
        b2 = ax.bar(x + w, d_vals, w, label="DnCNN", color="#059669")

        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels([f"σ = {int(s)}" for s in sigmas])
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.legend(fontsize=8.5)

        for bars in (b0, b1, b2):
            for bar in bars:
                h = bar.get_height()
                fmt = f"{h:.3f}" if metric == "ssim" else f"{h:.2f}"
                ax.annotate(
                    fmt,
                    xy=(bar.get_x() + bar.get_width() / 2, h),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=7.8,
                    fontweight="bold",
                )

    # Panel 3: Processing Time (Gaussian vs DnCNN)
    ax_t = axes[2]
    w2 = 0.34
    g_t = [summary_df[(summary_df["sigma"] == s) & (summary_df["method"] == "Gaussian Filter")]["time_ms"].values[0] for s in sigmas]
    d_t = [summary_df[(summary_df["sigma"] == s) & (summary_df["method"] == "DnCNN")]["time_ms"].values[0] for s in sigmas]
    bt1 = ax_t.bar(x - w2 / 2, g_t, w2, label="Gaussian Filter", color="#D97706")
    bt2 = ax_t.bar(x + w2 / 2, d_t, w2, label="DnCNN", color="#4F46E5")
    ax_t.set_title("Waktu Pemrosesan Rata-rata (ms/citra)", fontsize=10.5, fontweight="bold")
    ax_t.set_xticks(x)
    ax_t.set_xticklabels([f"σ = {int(s)}" for s in sigmas])
    ax_t.set_ylabel("Processing Time (ms)")
    ax_t.grid(axis="y", linestyle="--", alpha=0.35)
    ax_t.legend(fontsize=8.5)
    for bars in (bt1, bt2):
        for bar in bars:
            h = bar.get_height()
            ax_t.annotate(
                f"{h:.1f}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
                fontweight="bold",
            )

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluasi BSD68: DnCNN vs Gaussian Filter")
    parser.add_argument("--weights", type=str, default=str(PROJECT_ROOT / "weights" / "dncnn_color_blind.pth"))
    parser.add_argument("--test-dir", type=str, default=str(PROJECT_ROOT / "data" / "BSD68"))
    parser.add_argument("--out-dir", type=str, default=str(PROJECT_ROOT / "results"))
    parser.add_argument("--sigmas", type=float, nargs="+", default=[15.0, 25.0, 50.0])
    parser.add_argument("--max-images", type=int, default=0, help="0 = semua citra uji (68 citra BSD68)")
    parser.add_argument("--sample-index", type=int, default=3, help="Indeks citra uji untuk panel visual")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device(
        "cuda" if (args.device == "auto" and torch.cuda.is_available()) or args.device == "cuda" else "cpu"
    )
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    test_files = list_image_files(args.test_dir)
    if not test_files:
        test_files = list_image_files(PROJECT_ROOT / "samples")
    if not test_files:
        raise FileNotFoundError("Tidak ada citra uji ditemukan.")
    if args.max_images > 0:
        test_files = test_files[: args.max_images]

    model, ckpt = load_dncnn_checkpoint(args.weights, device=device)
    print(f"=== Evaluasi BSD68 | Device: {device} | Total Citra Uji: {len(test_files)} ===")
    print(f"Bobot: {args.weights} | Info: {ckpt.get('epoch', '-')}")

    # Warmup 2x agar pengukuran waktu inferensi bebas overhead inisialisasi awal
    dummy = np.zeros((128, 128, 3), dtype=np.float32)
    for _ in range(2):
        _ = infer_dncnn(model, dummy, device=device)
        _ = apply_gaussian_filter(dummy, noise_sigma=25.0)

    sample_idx = min(args.sample_index, len(test_files) - 1)
    summary_rows: list[dict] = []
    per_image_rows: list[dict] = []

    for sigma in args.sigmas:
        noisy_psnrs, noisy_ssims = [], []
        g_psnrs, g_ssims, g_times = [], [], []
        d_psnrs, d_ssims, d_times = [], [], []

        for idx, img_path in enumerate(tqdm(test_files, desc=f"BSD68 σ={int(sigma)}")):
            clean = load_image_rgb(img_path)
            noisy = add_awgn(clean, sigma=sigma, seed=5000 + idx)

            n_psnr = compute_psnr(clean, noisy)
            n_ssim = compute_ssim(clean, noisy)
            noisy_psnrs.append(n_psnr)
            noisy_ssims.append(n_ssim)

            gauss_out, g_ms = measure_inference_time(
                lambda: apply_gaussian_filter(noisy, noise_sigma=sigma),
                sync_cuda=False,
            )
            dncnn_out, d_ms = measure_inference_time(
                lambda: infer_dncnn(model, noisy, device=device),
                sync_cuda=(device.type == "cuda"),
            )

            g_psnr = compute_psnr(clean, gauss_out)
            g_ssim = compute_ssim(clean, gauss_out)
            d_psnr = compute_psnr(clean, dncnn_out)
            d_ssim = compute_ssim(clean, dncnn_out)

            g_psnrs.append(g_psnr)
            g_ssims.append(g_ssim)
            g_times.append(g_ms)

            d_psnrs.append(d_psnr)
            d_ssims.append(d_ssim)
            d_times.append(d_ms)

            per_image_rows.append(
                {
                    "image": img_path.name,
                    "sigma": int(sigma),
                    "noisy_psnr": round(n_psnr, 4),
                    "noisy_ssim": round(n_ssim, 4),
                    "gaussian_psnr": round(g_psnr, 4),
                    "gaussian_ssim": round(g_ssim, 4),
                    "gaussian_time_ms": round(g_ms, 3),
                    "dncnn_psnr": round(d_psnr, 4),
                    "dncnn_ssim": round(d_ssim, 4),
                    "dncnn_time_ms": round(d_ms, 3),
                    "delta_psnr_db": round(d_psnr - g_psnr, 4),
                    "delta_ssim": round(d_ssim - g_ssim, 4),
                }
            )

            if idx == sample_idx:
                save_visual_grid(
                    clean,
                    noisy,
                    gauss_out,
                    dncnn_out,
                    sigma,
                    img_path.name,
                    out_dir / f"visual_comparison_sigma{int(sigma)}.png",
                )

        summary_rows.append(
            {
                "sigma": int(sigma),
                "method": "Noisy Input",
                "psnr_db": round(float(np.mean(noisy_psnrs)), 2),
                "psnr_std": round(float(np.std(noisy_psnrs)), 2),
                "ssim": round(float(np.mean(noisy_ssims)), 4),
                "ssim_std": round(float(np.std(noisy_ssims)), 4),
                "time_ms": 0.0,
            }
        )
        summary_rows.append(
            {
                "sigma": int(sigma),
                "method": "Gaussian Filter",
                "psnr_db": round(float(np.mean(g_psnrs)), 2),
                "psnr_std": round(float(np.std(g_psnrs)), 2),
                "ssim": round(float(np.mean(g_ssims)), 4),
                "ssim_std": round(float(np.std(g_ssims)), 4),
                "time_ms": round(float(np.mean(g_times)), 2),
            }
        )
        summary_rows.append(
            {
                "sigma": int(sigma),
                "method": "DnCNN",
                "psnr_db": round(float(np.mean(d_psnrs)), 2),
                "psnr_std": round(float(np.std(d_psnrs)), 2),
                "ssim": round(float(np.mean(d_ssims)), 4),
                "ssim_std": round(float(np.std(d_ssims)), 4),
                "time_ms": round(float(np.mean(d_times)), 2),
            }
        )

    df_summary = pd.DataFrame(summary_rows)
    df_per_img = pd.DataFrame(per_image_rows)

    summary_csv = out_dir / "evaluation_summary.csv"
    per_img_csv = out_dir / "evaluation_per_image.csv"
    df_summary.to_csv(summary_csv, index=False)
    df_per_img.to_csv(per_img_csv, index=False)
    save_metrics_chart(df_summary, out_dir / "metrics_comparison.png")

    print("\n=== Ringkasan Hasil Evaluasi BSD68 (N={} citra) ===".format(len(test_files)))
    print(df_summary.to_string(index=False))
    print(f"\n[OK] Tersimpan:\n - {summary_csv}\n - {per_img_csv}\n - {out_dir / 'metrics_comparison.png'}")


if __name__ == "__main__":
    main()
