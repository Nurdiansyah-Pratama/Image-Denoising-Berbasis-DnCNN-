"""Metrik evaluasi kuantitatif: PSNR, SSIM, dan Processing Time."""

from __future__ import annotations

import time
from typing import Callable, TypeVar

import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

T = TypeVar("T")


def compute_psnr(clean: np.ndarray, restored: np.ndarray, data_range: float = 1.0) -> float:
    """Menghitung Peak Signal-to-Noise Ratio (dB). Nilai lebih tinggi = lebih baik."""
    c = np.clip(np.asarray(clean, dtype=np.float32), 0.0, data_range)
    r = np.clip(np.asarray(restored, dtype=np.float32), 0.0, data_range)
    return float(peak_signal_noise_ratio(c, r, data_range=data_range))


def compute_ssim(clean: np.ndarray, restored: np.ndarray, data_range: float = 1.0) -> float:
    """Menghitung Structural Similarity Index (0-1). Nilai mendekati 1 = lebih baik.

    Referensi: Wang et al. (2004), IEEE TIP.
    """
    c = np.clip(np.asarray(clean, dtype=np.float32), 0.0, data_range)
    r = np.clip(np.asarray(restored, dtype=np.float32), 0.0, data_range)
    channel_axis = -1 if c.ndim == 3 else None
    min_dim = min(c.shape[0], c.shape[1])
    win_size = min(7, min_dim if min_dim % 2 == 1 else min_dim - 1)
    win_size = max(3, win_size)
    return float(
        structural_similarity(
            c,
            r,
            data_range=data_range,
            channel_axis=channel_axis,
            win_size=win_size,
        )
    )


def measure_inference_time(fn: Callable[[], T], sync_cuda: bool = False) -> tuple[T, float]:
    """Mengukur waktu eksekusi fungsi dalam milidetik (ms)."""
    if sync_cuda:
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()
    t0 = time.perf_counter()
    result = fn()
    if sync_cuda:
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return result, elapsed_ms


def evaluate_pair(clean: np.ndarray, restored: np.ndarray) -> dict[str, float]:
    """Mengembalikan kamus metrik PSNR dan SSIM untuk sepasang citra [0, 1]."""
    return {
        "psnr": compute_psnr(clean, restored, data_range=1.0),
        "ssim": compute_ssim(clean, restored, data_range=1.0),
    }
