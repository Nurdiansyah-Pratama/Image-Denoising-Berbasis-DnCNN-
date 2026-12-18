"""Utilitas umum: seed reproducibility, konversi citra, checkpoint & visualisasi."""

from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image


def seed_everything(seed: int = 42) -> None:
    """Menetapkan random seed demi reproduksibilitas eksperimen."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_image_rgb(path: str | Path, max_side: int | None = None) -> np.ndarray:
    """Membaca citra menjadi numpy float32 RGB dengan rentang [0, 1]."""
    img = Image.open(path).convert("RGB")
    if max_side is not None and max(img.size) > max_side:
        img.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    return np.asarray(img, dtype=np.float32) / 255.0


def numpy_to_tensor(img: np.ndarray) -> torch.Tensor:
    """Konversi numpy (H, W, C) [0, 1] -> torch.Tensor (1, C, H, W)."""
    arr = np.asarray(img, dtype=np.float32)
    if arr.ndim == 2:
        arr = arr[:, :, None]
    tensor = torch.from_numpy(arr.transpose(2, 0, 1)).unsqueeze(0).contiguous()
    return tensor


def tensor_to_numpy(tensor: torch.Tensor) -> np.ndarray:
    """Konversi torch.Tensor (1, C, H, W) atau (C, H, W) -> numpy (H, W, C) [0, 1]."""
    t = tensor.detach().cpu()
    if t.ndim == 4:
        t = t.squeeze(0)
    arr = t.numpy().transpose(1, 2, 0)
    return np.clip(arr, 0.0, 1.0).astype(np.float32)


def add_awgn(
    clean_img: np.ndarray,
    sigma: float,
    seed: int | None = None,
) -> np.ndarray:
    """Menambahkan Additive White Gaussian Noise (AWGN) pada citra [0, 1].

    Args:
        clean_img: Citra bersih float32 pada rentang [0, 1].
        sigma: Standar deviasi noise dalam skala 0-255 (mis. 15, 25, 50).
        seed: Seed opsional agar noise identik saat membandingkan DnCNN vs Gaussian Filter.
    """
    rng = np.random.default_rng(seed)
    noise = rng.normal(0.0, sigma / 255.0, size=clean_img.shape).astype(np.float32)
    noisy = np.clip(clean_img.astype(np.float32) + noise, 0.0, 1.0)
    return noisy


def save_checkpoint(
    path: str | Path,
    model: torch.nn.Module,
    epoch: int,
    best_psnr: float,
    config: dict[str, Any],
    optimizer: torch.optim.Optimizer | None = None,
) -> None:
    """Menyimpan checkpoint model DnCNN beserta metadata eksperimen."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "model_state_dict": model.state_dict(),
        "epoch": epoch,
        "best_psnr": float(best_psnr),
        "config": config,
    }
    if optimizer is not None:
        payload["optimizer_state_dict"] = optimizer.state_dict()
    torch.save(payload, path)


def load_dncnn_checkpoint(
    path: str | Path,
    device: torch.device | str = "cpu",
) -> tuple[torch.nn.Module, dict[str, Any]]:
    """Memuat model DnCNN dari file checkpoint .pth (lokal maupun KAIR/Zhang et al.)."""
    from src.model import DnCNN

    ckpt = torch.load(path, map_location=device, weights_only=False)
    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        cfg = ckpt.get("config", {})
        state = ckpt["model_state_dict"]
        model = DnCNN(
            in_channels=int(cfg.get("in_channels", 3)),
            out_channels=int(cfg.get("out_channels", 3)),
            num_layers=int(cfg.get("num_layers", 17)),
            features=int(cfg.get("features", 64)),
            use_bn=bool(cfg.get("use_bn", True)),
        )
        model.load_state_dict(state)
        meta = ckpt
    else:
        # Format KAIR / Zhang et al. (2017): state_dict langsung dengan prefix 'model.' (BN-fused)
        raw_state = ckpt
        remapped = {}
        conv_count = 0
        in_ch = 3
        out_ch = 3
        feats = 64
        for k, v in raw_state.items():
            new_k = k.replace("model.", "dncnn.", 1) if k.startswith("model.") else k
            remapped[new_k] = v
            if new_k.endswith(".weight") and v.ndim == 4:
                if conv_count == 0:
                    feats, in_ch = int(v.shape[0]), int(v.shape[1])
                out_ch = int(v.shape[0])
                conv_count += 1
        has_bn = any("running_mean" in k for k in remapped.keys())
        model = DnCNN(
            in_channels=in_ch,
            out_channels=out_ch,
            num_layers=conv_count,
            features=feats,
            use_bn=has_bn,
        )
        model.load_state_dict(remapped)
        meta = {
            "epoch": "Pretrained (Zhang et al., 2017 — DnCNN-B)",
            "best_psnr": 0.0,
            "config": {
                "in_channels": in_ch,
                "out_channels": out_ch,
                "num_layers": conv_count,
                "features": feats,
                "use_bn": has_bn,
            },
        }

    model.to(device)
    model.eval()
    return model, meta


def infer_dncnn(
    model: torch.nn.Module,
    noisy_img: np.ndarray,
    device: torch.device | str = "cpu",
) -> np.ndarray:
    """Menjalankan inferensi DnCNN (otomatis mendukung model 1-channel grayscale maupun 3-channel RGB)."""
    arr = np.asarray(noisy_img, dtype=np.float32)
    first_conv = next((m for m in model.modules() if isinstance(m, torch.nn.Conv2d)), None)
    in_ch = int(first_conv.in_channels) if first_conv is not None else 3

    if in_ch == 1:
        if arr.ndim == 3:
            gray = (0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]).astype(np.float32)
        else:
            gray = arr
        x = torch.from_numpy(gray)[None, None, :, :].contiguous().to(device)
        with torch.no_grad():
            out = model(x)
        out_gray = np.clip(out.detach().cpu().squeeze().numpy(), 0.0, 1.0).astype(np.float32)
        if arr.ndim == 3:
            return np.repeat(out_gray[..., None], 3, axis=2)
        return out_gray

    x = numpy_to_tensor(arr).to(device)
    with torch.no_grad():
        out = model(x)
    return tensor_to_numpy(out)
