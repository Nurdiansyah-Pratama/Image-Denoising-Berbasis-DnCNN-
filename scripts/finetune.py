"""Script Fine-Tuning DnCNN dari Base Checkpoint ke 3 Domain Spesifik.

Domain yang didukung:
    - real_camera  : Real-World Camera / Smartphone Noise (SIDD-style Poisson-Gaussian + JPEG)
    - low_light    : Citra Low-Light / CCTV Malam Hari (shadow-heavy high-ISO + banding)
    - document_ocr : Restorasi Dokumen Scan / Arsip (pra-pemrosesan OCR)

Juga mendukung dataset pasangan nyata (--paired-noisy-dir & --paired-clean-dir),
misalnya SIDD-Small, LOL Dataset, atau NoisyOffice di Google Colab / Kaggle GPU!

Contoh:
    python scripts/finetune.py --domain all --steps 60 --batch-size 12
    python scripts/finetune.py --domain real_camera --paired-noisy-dir data/SIDD/noisy --paired-clean-dir data/SIDD/clean --steps 500
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.baseline import apply_gaussian_filter
from src.dataset import list_image_files
from src.degradations import (
    DOMAIN_INFO,
    apply_domain_degradation,
    ensure_domain_demo_samples,
    generate_clean_document_image,
)
from src.metrics import compute_psnr, compute_ssim
from src.utils import (
    infer_dncnn,
    load_dncnn_checkpoint,
    load_image_rgb,
    save_checkpoint,
    seed_everything,
)


class CharbonnierEdgeLoss(nn.Module):
    """Kombinasi Charbonnier Loss + Edge Gradient Loss untuk menjaga PSNR & SSIM."""

    def __init__(self, eps: float = 1e-3, edge_weight: float = 0.25) -> None:
        super().__init__()
        self.eps_sq = eps * eps
        self.edge_weight = edge_weight

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        diff = pred - target
        charb = torch.mean(torch.sqrt(diff * diff + self.eps_sq))
        # Edge gradient preservation (langsung membantu ketajaman tepi & skor SSIM)
        dx_p = pred[:, :, :, 1:] - pred[:, :, :, :-1]
        dx_t = target[:, :, :, 1:] - target[:, :, :, :-1]
        dy_p = pred[:, :, 1:, :] - pred[:, :, :-1, :]
        dy_t = target[:, :, 1:, :] - target[:, :, :-1, :]
        edge = torch.mean(torch.abs(dx_p - dx_t)) + torch.mean(torch.abs(dy_p - dy_t))
        return charb + self.edge_weight * edge


def build_clean_pool(domain: str, train_dir: Path, max_imgs: int = 80) -> list[np.ndarray]:
    """Menyiapkan kumpulan citra bersih untuk fine-tuning domain."""
    if domain == "document_ocr":
        # Bangkitkan 24 dokumen bersih beragam (teks, tabel, angka, barcode)
        return [generate_clean_document_image(512, 384, seed=100 + i) for i in range(24)]

    paths = list_image_files(train_dir)
    if not paths:
        paths = list_image_files(PROJECT_ROOT / "samples")
    paths = paths[:max_imgs]
    pool: list[np.ndarray] = []
    for p in paths:
        arr = load_image_rgb(p, max_side=480)
        if domain == "low_light":
            # Variasi citra redup seperti suasana malam / CCTV
            arr = np.clip(np.power(arr, 1.55) * 0.78, 0.0, 1.0).astype(np.float32)
        pool.append(arr)
    return pool


def build_val_pairs(domain: str, val_dir: Path, max_val: int = 8) -> list[tuple[np.ndarray, np.ndarray]]:
    """Menyiapkan pasangan (noisy, clean) deterministik untuk evaluasi before vs after."""
    pairs: list[tuple[np.ndarray, np.ndarray]] = []
    if domain == "document_ocr":
        for i in range(max_val):
            clean = generate_clean_document_image(384, 288, seed=900 + i)
            noisy = apply_domain_degradation(clean, domain=domain, sigma=25.0, seed=950 + i)
            pairs.append((noisy, clean))
        return pairs

    paths = list_image_files(val_dir)
    if not paths:
        paths = list_image_files(PROJECT_ROOT / "samples")
    for i, p in enumerate(paths[:max_val]):
        clean = load_image_rgb(p, max_side=384)
        if domain == "low_light":
            clean = np.clip(np.power(clean, 1.6) * 0.75, 0.0, 1.0).astype(np.float32)
        noisy = apply_domain_degradation(clean, domain=domain, sigma=25.0, seed=850 + i)
        pairs.append((noisy, clean))
    return pairs


def sample_domain_batch(
    clean_pool: list[np.ndarray],
    domain: str,
    batch_size: int,
    patch_size: int,
    paired_pool: list[tuple[np.ndarray, np.ndarray]] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Menghasilkan satu batch (noisy_t, clean_t) secara efisien untuk 1 step fine-tuning."""
    noisy_list: list[np.ndarray] = []
    clean_list: list[np.ndarray] = []

    for _ in range(batch_size):
        if paired_pool:
            noisy_full, clean_full = random.choice(paired_pool)
            h, w, _ = clean_full.shape
            top = random.randint(0, max(0, h - patch_size))
            left = random.randint(0, max(0, w - patch_size))
            clean_p = clean_full[top : top + patch_size, left : left + patch_size, :].copy()
            noisy_p = noisy_full[top : top + patch_size, left : left + patch_size, :].copy()
        else:
            img = random.choice(clean_pool)
            h, w, _ = img.shape
            top = random.randint(0, max(0, h - patch_size))
            left = random.randint(0, max(0, w - patch_size))
            clean_p = img[top : top + patch_size, left : left + patch_size, :].copy()
            # Augmentasi flip (untuk dokumen hanya slight crop, tanpa flip teks terbalik agar struktur huruf alami)
            if domain != "document_ocr":
                if random.random() < 0.5:
                    clean_p = np.fliplr(clean_p)
                if random.random() < 0.5:
                    clean_p = np.flipud(clean_p)
            sigma = random.uniform(15.0, 40.0)
            noisy_p = apply_domain_degradation(clean_p, domain=domain, sigma=sigma)

        clean_list.append(np.ascontiguousarray(clean_p).transpose(2, 0, 1))
        noisy_list.append(np.ascontiguousarray(noisy_p).transpose(2, 0, 1))

    noisy_t = torch.from_numpy(np.stack(noisy_list, axis=0)).float()
    clean_t = torch.from_numpy(np.stack(clean_list, axis=0)).float()
    return noisy_t, clean_t


def evaluate_pairs(
    model: nn.Module,
    val_pairs: list[tuple[np.ndarray, np.ndarray]],
    device: torch.device,
) -> tuple[float, float]:
    """Menghitung rata-rata PSNR & SSIM model pada val_pairs."""
    model.eval()
    psnrs, ssims = [], []
    for noisy, clean in val_pairs:
        pred = infer_dncnn(model, noisy, device=device)
        psnrs.append(compute_psnr(clean, pred))
        ssims.append(compute_ssim(clean, pred))
    return float(np.mean(psnrs)), float(np.mean(ssims))


def freeze_early_layers(model: nn.Module, freeze_conv_layers: int = 12) -> tuple[int, int]:
    """Membekukan N layer konvolusi awal agar fitur tepi dasar tetap terjaga & training cepat."""
    conv_idx = 0
    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            requires = conv_idx >= freeze_conv_layers
            for p in m.parameters():
                p.requires_grad = requires
            conv_idx += 1
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return trainable, total


def finetune_domain(
    domain: str,
    base_weights: Path,
    train_dir: Path,
    val_dir: Path,
    steps: int,
    batch_size: int,
    patch_size: int,
    lr: float,
    freeze_layers: int,
    paired_noisy_dir: Path | None = None,
    paired_clean_dir: Path | None = None,
    seed: int = 42,
) -> dict:
    """Menjalankan fine-tuning satu domain + evaluasi before vs after + menyimpan bobot terbaik."""
    seed_everything(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    info = DOMAIN_INFO[domain]
    save_path = PROJECT_ROOT / "weights" / info["weight_file"]

    print(f"\n============================================================")
    print(f"FINE-TUNING DOMAIN: {info['name']} ({domain})")
    print(f"Base Weights: {base_weights} | Device: {device}")
    print(f"============================================================")

    model, base_meta = load_dncnn_checkpoint(base_weights, device=device)
    base_cfg = dict(base_meta.get("config", {}))

    paired_pool: list[tuple[np.ndarray, np.ndarray]] | None = None
    if paired_noisy_dir and paired_clean_dir and paired_noisy_dir.exists() and paired_clean_dir.exists():
        n_files = list_image_files(paired_noisy_dir)
        c_files = list_image_files(paired_clean_dir)
        paired_pool = [
            (load_image_rgb(nf, max_side=512), load_image_rgb(cf, max_side=512))
            for nf, cf in zip(n_files, c_files)
        ]
        print(f"[INFO] Memuat {len(paired_pool)} pasangan citra nyata dari {paired_noisy_dir}")

    clean_pool = build_clean_pool(domain, train_dir, max_imgs=60)
    val_pairs = build_val_pairs(domain, val_dir, max_val=8)

    # 1. Evaluasi Baseline (Noisy, Gaussian Filter, dan Base DnCNN sebelum fine-tuning)
    noisy_psnr = float(np.mean([compute_psnr(c, n) for n, c in val_pairs]))
    noisy_ssim = float(np.mean([compute_ssim(c, n) for n, c in val_pairs]))
    gauss_psnr = float(np.mean([compute_psnr(c, apply_gaussian_filter(n, noise_sigma=25.0)) for n, c in val_pairs]))
    gauss_ssim = float(np.mean([compute_ssim(c, apply_gaussian_filter(n, noise_sigma=25.0)) for n, c in val_pairs]))
    base_psnr, base_ssim = evaluate_pairs(model, val_pairs, device)

    print(f"  [Before FT] Noisy          : PSNR={noisy_psnr:.2f} dB | SSIM={noisy_ssim:.4f}")
    print(f"  [Before FT] Gaussian Filter: PSNR={gauss_psnr:.2f} dB | SSIM={gauss_ssim:.4f}")
    print(f"  [Before FT] Base DnCNN-B   : PSNR={base_psnr:.2f} dB | SSIM={base_ssim:.4f}")

    # 2. Freeze layer awal & siapkan optimizer + Charbonnier Loss
    trainable_params, total_params = freeze_early_layers(model, freeze_conv_layers=freeze_layers)
    print(f"  Trainable params: {trainable_params:,} / {total_params:,} (freeze {freeze_layers} layer awal)")

    criterion = CharbonnierEdgeLoss(eps=1e-3, edge_weight=0.25)
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=lr,
        weight_decay=1e-5,
    )
    warmup_steps = max(4, steps // 6)

    def lr_lambda(cur_step: int) -> float:
        if cur_step < warmup_steps:
            return float(cur_step + 1) / float(warmup_steps)
        prog = float(cur_step - warmup_steps) / float(max(1, steps - warmup_steps))
        return 0.1 + 0.9 * 0.5 * (1.0 + np.cos(np.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)

    best_score = base_psnr + 10.0 * base_ssim
    best_psnr = base_psnr
    best_ssim = base_ssim
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    eval_every = max(12, steps // 4)
    t0 = time.perf_counter()

    for step in range(1, steps + 1):
        model.train()
        noisy_t, clean_t = sample_domain_batch(
            clean_pool, domain=domain, batch_size=batch_size, patch_size=patch_size, paired_pool=paired_pool
        )
        noisy_t = noisy_t.to(device)
        clean_t = clean_t.to(device)

        optimizer.zero_grad(set_to_none=True)
        pred_clean = model(noisy_t)
        loss = criterion(pred_clean, clean_t)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.5)
        optimizer.step()
        scheduler.step()

        if step % eval_every == 0 or step == steps:
            cur_psnr, cur_ssim = evaluate_pairs(model, val_pairs, device)
            cur_score = cur_psnr + 10.0 * cur_ssim
            mark = ""
            if cur_score > best_score and cur_psnr >= base_psnr - 0.05:
                best_score = cur_score
                best_psnr = cur_psnr
                best_ssim = cur_ssim
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                mark = "  [IMPROVED]"
            print(
                f"  Step {step:03d}/{steps:03d} | Loss: {loss.item():.5f} | "
                f"Val PSNR: {cur_psnr:.2f} dB | SSIM: {cur_ssim:.4f}{mark}"
            )

    elapsed = time.perf_counter() - t0
    model.load_state_dict(best_state)

    ft_cfg = {
        **base_cfg,
        "domain": domain,
        "domain_name": info["name"],
        "finetuned_from": base_weights.name,
        "finetune_steps": steps,
        "loss": "CharbonnierLoss",
        "freeze_layers": freeze_layers,
        "base_val_psnr": round(base_psnr, 4),
        "ft_val_psnr": round(best_psnr, 4),
        "ft_val_ssim": round(best_ssim, 4),
    }
    save_checkpoint(save_path, model, epoch=f"Fine-Tuned ({domain}, {steps} steps)", best_psnr=best_psnr, config=ft_cfg)

    delta_psnr = best_psnr - base_psnr
    delta_ssim = best_ssim - base_ssim
    print(
        f"  [SAVED] {save_path.name} ({save_path.stat().st_size / 1e6:.2f} MB) | "
        f"After FT: PSNR={best_psnr:.2f} dB ({delta_psnr:+.2f} dB vs Base) | "
        f"SSIM={best_ssim:.4f} ({delta_ssim:+.4f}) | {elapsed:.1f}s"
    )

    return {
        "domain": domain,
        "domain_name": info["short_name"],
        "weight_file": info["weight_file"],
        "noisy_psnr": round(noisy_psnr, 2),
        "noisy_ssim": round(noisy_ssim, 4),
        "gaussian_psnr": round(gauss_psnr, 2),
        "gaussian_ssim": round(gauss_ssim, 4),
        "base_dncnn_psnr": round(base_psnr, 2),
        "base_dncnn_ssim": round(base_ssim, 4),
        "finetuned_dncnn_psnr": round(best_psnr, 2),
        "finetuned_dncnn_ssim": round(best_ssim, 4),
        "gain_vs_base_psnr": round(delta_psnr, 2),
        "gain_vs_base_ssim": round(delta_ssim, 4),
        "steps": steps,
        "time_sec": round(elapsed, 1),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-Tuning DnCNN ke 3 Domain Spesifik")
    parser.add_argument(
        "--domain",
        type=str,
        default="all",
        choices=["all", "real_camera", "low_light", "document_ocr"],
    )
    parser.add_argument("--base-weights", type=str, default=str(PROJECT_ROOT / "weights" / "dncnn_color_blind.pth"))
    parser.add_argument("--train-dir", type=str, default=str(PROJECT_ROOT / "data" / "BSD500" / "train"))
    parser.add_argument("--val-dir", type=str, default=str(PROJECT_ROOT / "data" / "BSD500" / "val"))
    parser.add_argument("--paired-noisy-dir", type=str, default="")
    parser.add_argument("--paired-clean-dir", type=str, default="")
    parser.add_argument("--steps", type=int, default=45, help="Jumlah langkah gradient update per domain")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--patch-size", type=int, default=48)
    parser.add_argument("--lr", type=float, default=1.5e-4)
    parser.add_argument("--freeze-layers", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ensure_domain_demo_samples(PROJECT_ROOT / "samples")

    domains = ["real_camera", "low_light", "document_ocr"] if args.domain == "all" else [args.domain]
    paired_n = Path(args.paired_noisy_dir) if args.paired_noisy_dir else None
    paired_c = Path(args.paired_clean_dir) if args.paired_clean_dir else None

    summary: list[dict] = []
    for idx, dom in enumerate(domains):
        res = finetune_domain(
            domain=dom,
            base_weights=Path(args.base_weights),
            train_dir=Path(args.train_dir),
            val_dir=Path(args.val_dir),
            steps=args.steps,
            batch_size=args.batch_size,
            patch_size=args.patch_size,
            lr=args.lr,
            freeze_layers=args.freeze_layers,
            paired_noisy_dir=paired_n,
            paired_clean_dir=paired_c,
            seed=args.seed + idx * 17,
        )
        summary.append(res)

    out_json = PROJECT_ROOT / "results" / "finetuning_summary.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    # Gabungkan jika menjalankan 1 domain saja agar summary sebelumnya tidak hilang
    if args.domain != "all" and out_json.exists():
        prev = json.loads(out_json.read_text(encoding="utf-8"))
        prev_map = {item["domain"]: item for item in prev}
        for item in summary:
            prev_map[item["domain"]] = item
        summary = list(prev_map.values())

    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[OK] Ringkasan fine-tuning tersimpan di {out_json}")


if __name__ == "__main__":
    main()
