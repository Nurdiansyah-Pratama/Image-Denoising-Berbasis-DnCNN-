"""Baseline konvensional: Gaussian Filter untuk perbandingan terkontrol dengan DnCNN."""

from __future__ import annotations

import cv2
import numpy as np


# Pemetaan parameter Gaussian Filter yang wajar berdasarkan tingkat AWGN (sigma 0-255).
# Dapat disesuaikan secara manual di Streamlit maupun eksperimen evaluasi.
DEFAULT_GAUSSIAN_PARAMS: dict[int, tuple[int, float]] = {
    15: (3, 0.9),
    25: (5, 1.2),
    50: (7, 1.8),
}


def get_recommended_gaussian_params(noise_sigma: float) -> tuple[int, float]:
    """Mengembalikan (kernel_size, sigma_spatial) yang direkomendasikan untuk level noise."""
    if noise_sigma <= 18:
        return (3, 0.9)
    if noise_sigma <= 35:
        return (5, 1.2)
    return (7, 1.8)


def apply_gaussian_filter(
    noisy_img: np.ndarray,
    kernel_size: int | None = None,
    sigma_spatial: float | None = None,
    noise_sigma: float = 25.0,
) -> np.ndarray:
    """Menerapkan Gaussian Filter pada citra float32 [0, 1] (H, W, C) atau (H, W).

    Args:
        noisy_img: Array numpy float32 dengan rentang [0, 1].
        kernel_size: Ukuran kernel ganjil (mis. 3, 5, 7). Jika None, otomatis dipilih.
        sigma_spatial: Standar deviasi spasial Gaussian kernel. Jika None, otomatis dipilih.
        noise_sigma: Tingkat AWGN (skala 0-255) untuk pemilihan parameter otomatis.

    Returns:
        Citra hasil denoising float32 pada rentang [0, 1].
    """
    rec_k, rec_s = get_recommended_gaussian_params(noise_sigma)
    k = rec_k if kernel_size is None else int(kernel_size)
    s = rec_s if sigma_spatial is None else float(sigma_spatial)

    if k < 3:
        k = 3
    if k % 2 == 0:
        k += 1

    img_f32 = np.asarray(noisy_img, dtype=np.float32)
    denoised = cv2.GaussianBlur(img_f32, (k, k), sigmaX=s, sigmaY=s)
    return np.clip(denoised, 0.0, 1.0).astype(np.float32)
