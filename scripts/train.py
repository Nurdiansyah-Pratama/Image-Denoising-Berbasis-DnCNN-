"""Script Training Model DnCNN (PyTorch) — Minggu 13 Implementasi Awal.

Mendukung:
    1. DnCNN-B (Blind Denoising, sigma acak [0, 55]) -> 1 model untuk semua level sigma di Streamlit
    2. DnCNN-S (Specific sigma, mis. --sigma-min 25 --sigma-max 25) -> model khusus per level noise

Contoh penggunaan:
    # Training cepat lokal (CPU smoke-test / model awal):
    python scripts/train.py --epochs 5 --patches-per-image 8 --batch-size 32 --save-path weights/dncnn_initial.pth

    # Training penuh di GPU (Google Colab T4 / Kaggle P100):
    python scripts/train.py --epochs 50 --patches-per-image 64 --batch-size 64 --lr 1e-3 --save-path weights/dncnn_blind.pth
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset import DenoisingPatchDataset, FixedEvalDataset, list_image_files
from src.metrics import compute_psnr, compute_ssim
from src.model import DnCNN, count_parameters
from src.utils import save_checkpoint, seed_everything, tensor_to_numpy


def evaluate_val(
    model: nn.Module,
    val_loader: DataLoader,
    device: torch.device,
) -> tuple[float, float]:
    """Menghitung rata-rata PSNR & SSIM pada validation set."""
    model.eval()
    psnrs: list[float] = []
    ssims: list[float] = []
    with torch.no_grad():
        for noisy_t, clean_t, _ in val_loader:
            noisy_t = noisy_t.to(device)
            pred_t = torch.clamp(model(noisy_t), 0.0, 1.0)
            pred_np = tensor_to_numpy(pred_t)
            clean_np = tensor_to_numpy(clean_t)
            psnrs.append(compute_psnr(clean_np, pred_np))
            ssims.append(compute_ssim(clean_np, pred_np))
    return float(np.mean(psnrs)), float(np.mean(ssims))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Training PyTorch DnCNN untuk Image Denoising")
    parser.add_argument("--train-dir", type=str, default=str(PROJECT_ROOT / "data" / "BSD500" / "train"))
    parser.add_argument("--val-dir", type=str, default=str(PROJECT_ROOT / "data" / "BSD500" / "val"))
    parser.add_argument("--save-path", type=str, default=str(PROJECT_ROOT / "weights" / "dncnn_best.pth"))
    parser.add_argument("--history-csv", type=str, default=str(PROJECT_ROOT / "results" / "train_history.csv"))
    parser.add_argument("--num-layers", type=int, default=17)
    parser.add_argument("--features", type=int, default=64)
    parser.add_argument("--patch-size", type=int, default=40)
    parser.add_argument("--patches-per-image", type=int, default=32)
    parser.add_argument("--sigma-min", type=float, default=0.0, help="Batas bawah AWGN (0-255)")
    parser.add_argument("--sigma-max", type=float, default=55.0, help="Batas atas AWGN (0-255)")
    parser.add_argument("--val-sigma", type=float, default=25.0, help="Level AWGN evaluasi validasi")
    parser.add_argument("--max-train-images", type=int, default=0, help="0 = pakai semua gambar train")
    parser.add_argument("--max-val-images", type=int, default=20, help="Jumlah citra validasi per epoch (0 = semua)")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Training DnCNN | Device: {device} ===")

    train_files = list_image_files(args.train_dir)
    val_files = list_image_files(args.val_dir)
    if not train_files:
        raise FileNotFoundError(
            f"Tidak ada gambar di {args.train_dir}. Jalankan 'python scripts/prepare_data.py' terlebih dahulu."
        )
    if not val_files:
        val_files = train_files[-10:]

    if args.max_train_images > 0:
        train_files = train_files[: args.max_train_images]
    if args.max_val_images > 0:
        val_files = val_files[: args.max_val_images]

    train_ds = DenoisingPatchDataset(
        image_paths=train_files,
        patch_size=args.patch_size,
        patches_per_image=args.patches_per_image,
        sigma_range=(args.sigma_min, args.sigma_max),
        augment=True,
        preload=True,
    )
    val_ds = FixedEvalDataset(image_paths=val_files, sigma=args.val_sigma, base_seed=2026)

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=0)

    model = DnCNN(
        in_channels=3,
        out_channels=3,
        num_layers=args.num_layers,
        features=args.features,
    ).to(device)

    total_params = count_parameters(model)
    print(f"Arsitektur : DnCNN (D={args.num_layers}, C={args.features}) | Parameters: {total_params:,}")
    print(f"Dataset    : {len(train_files)} train imgs ({len(train_ds)} patches/epoch) | {len(val_files)} val imgs")
    print(f"Noise AWGN : train sigma=[{args.sigma_min}, {args.sigma_max}] | val sigma={args.val_sigma}")

    # Residual MSE Loss: ||R(y) - (y - x)||^2  (ekuivalen dengan ||(y - R(y)) - x||^2)
    criterion = nn.MSELoss(reduction="mean")
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs), eta_min=1e-5)

    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    config = {
        "in_channels": 3,
        "out_channels": 3,
        "num_layers": args.num_layers,
        "features": args.features,
        "sigma_min": args.sigma_min,
        "sigma_max": args.sigma_max,
        "patch_size": args.patch_size,
        "total_params": total_params,
    }

    history_path = Path(args.history_csv)
    history_path.parent.mkdir(parents=True, exist_ok=True)
    best_psnr = -1.0

    with open(history_path, "w", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(["epoch", "train_mse_loss", "val_psnr_db", "val_ssim", "lr", "epoch_time_sec"])

        for epoch in range(1, args.epochs + 1):
            t0 = time.perf_counter()
            model.train()
            running_loss = 0.0

            pbar = tqdm(train_loader, desc=f"Epoch {epoch:02d}/{args.epochs:02d}", leave=False)
            for noisy_t, clean_t in pbar:
                noisy_t = noisy_t.to(device, non_blocking=True)
                clean_t = clean_t.to(device, non_blocking=True)
                target_noise = noisy_t - clean_t

                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=use_amp):
                    pred_noise = model.predict_noise(noisy_t)
                    loss = criterion(pred_noise, target_noise)

                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

                running_loss += float(loss.item()) * noisy_t.size(0)
                pbar.set_postfix(loss=f"{loss.item():.5f}")

            avg_loss = running_loss / len(train_ds)
            val_psnr, val_ssim = evaluate_val(model, val_loader, device)
            cur_lr = optimizer.param_groups[0]["lr"]
            scheduler.step()
            elapsed = time.perf_counter() - t0

            writer.writerow([epoch, f"{avg_loss:.6f}", f"{val_psnr:.4f}", f"{val_ssim:.4f}", f"{cur_lr:.6f}", f"{elapsed:.2f}"])
            csv_file.flush()

            mark = ""
            if val_psnr > best_psnr:
                best_psnr = val_psnr
                save_checkpoint(args.save_path, model, epoch, best_psnr, config, optimizer)
                mark = "  [BEST SAVED]"

            print(
                f"Epoch {epoch:02d}/{args.epochs:02d} | Loss: {avg_loss:.5f} | "
                f"Val PSNR (σ={args.val_sigma:g}): {val_psnr:.2f} dB | SSIM: {val_ssim:.4f} | "
                f"LR: {cur_lr:.1e} | {elapsed:.1f}s{mark}"
            )

    print(f"\nTraining selesai! Best Val PSNR: {best_psnr:.2f} dB -> {args.save_path}")


if __name__ == "__main__":
    main()
