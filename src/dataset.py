"""Dataset PyTorch & pipeline preprocessing BSD500 / BSD68 untuk Image Denoising."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def list_image_files(directory: str | Path) -> list[Path]:
    """Mengembalikan daftar terurut seluruh file citra valid di dalam folder."""
    root = Path(directory)
    if not root.exists():
        return []
    files = [
        p for p in root.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    ]
    return sorted(files)


class DenoisingPatchDataset(Dataset):
    """Dataset patch acak dari citra bersih dengan injeksi AWGN on-the-fly.

    Mendukung:
        - Mode DnCNN-S (spesifik level noise): sigma = 25.0 (tuple (25, 25))
        - Mode DnCNN-B (blind denoising): sigma_range = (0.0, 55.0)
    """

    def __init__(
        self,
        image_paths: Sequence[str | Path],
        patch_size: int = 40,
        patches_per_image: int = 16,
        sigma_range: tuple[float, float] = (0.0, 55.0),
        augment: bool = True,
        preload: bool = True,
    ) -> None:
        self.image_paths = [Path(p) for p in image_paths]
        if not self.image_paths:
            raise ValueError("Daftar image_paths kosong. Pastikan dataset tersedia.")

        self.patch_size = int(patch_size)
        self.patches_per_image = int(patches_per_image)
        self.sigma_min = float(sigma_range[0])
        self.sigma_max = float(sigma_range[1])
        self.augment = augment
        self.preload = preload

        self._cache: list[np.ndarray] = []
        if self.preload:
            for p in self.image_paths:
                arr = np.asarray(Image.open(p).convert("RGB"), dtype=np.float32) / 255.0
                self._cache.append(arr)

    def __len__(self) -> int:
        return len(self.image_paths) * self.patches_per_image

    def _get_image(self, idx: int) -> np.ndarray:
        img_idx = idx % len(self.image_paths)
        if self.preload:
            return self._cache[img_idx]
        return np.asarray(
            Image.open(self.image_paths[img_idx]).convert("RGB"), dtype=np.float32
        ) / 255.0

    def _random_crop(self, img: np.ndarray) -> np.ndarray:
        h, w, _ = img.shape
        ps = self.patch_size
        if h < ps or w < ps:
            pil = Image.fromarray((img * 255.0).astype(np.uint8))
            pil = pil.resize((max(w, ps), max(h, ps)), Image.Resampling.BICUBIC)
            img = np.asarray(pil, dtype=np.float32) / 255.0
            h, w, _ = img.shape
        top = random.randint(0, h - ps)
        left = random.randint(0, w - ps)
        return img[top : top + ps, left : left + ps, :].copy()

    def _apply_augment(self, patch: np.ndarray) -> np.ndarray:
        if random.random() < 0.5:
            patch = np.fliplr(patch)
        if random.random() < 0.5:
            patch = np.flipud(patch)
        k = random.randint(0, 3)
        if k > 0:
            patch = np.rot90(patch, k)
        return np.ascontiguousarray(patch)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        img = self._get_image(idx)
        clean_patch = self._random_crop(img)
        if self.augment:
            clean_patch = self._apply_augment(clean_patch)

        if self.sigma_min == self.sigma_max:
            sigma = self.sigma_min
        else:
            sigma = random.uniform(self.sigma_min, self.sigma_max)

        noise = np.random.normal(0.0, sigma / 255.0, size=clean_patch.shape).astype(np.float32)
        noisy_patch = clean_patch + noise

        # Tensor (C, H, W)
        clean_t = torch.from_numpy(clean_patch.transpose(2, 0, 1)).contiguous()
        noisy_t = torch.from_numpy(noisy_patch.transpose(2, 0, 1)).contiguous()
        return noisy_t, clean_t


class FixedEvalDataset(Dataset):
    """Dataset evaluasi dengan noise AWGN deterministik (seed tetap per citra)."""

    def __init__(
        self,
        image_paths: Sequence[str | Path],
        sigma: float = 25.0,
        base_seed: int = 1000,
    ) -> None:
        self.image_paths = [Path(p) for p in image_paths]
        self.sigma = float(sigma)
        self.base_seed = int(base_seed)

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, str]:
        p = self.image_paths[idx]
        clean = np.asarray(Image.open(p).convert("RGB"), dtype=np.float32) / 255.0
        rng = np.random.default_rng(self.base_seed + idx)
        noise = rng.normal(0.0, self.sigma / 255.0, size=clean.shape).astype(np.float32)
        noisy = np.clip(clean + noise, 0.0, 1.0).astype(np.float32)

        clean_t = torch.from_numpy(clean.transpose(2, 0, 1)).contiguous()
        noisy_t = torch.from_numpy(noisy.transpose(2, 0, 1)).contiguous()
        return noisy_t, clean_t, p.name
