"""Script Fine-Tuning DnCNN Khusus Citra Medis: Low-Dose CT (LDCT) & USG (Ultrasound).

Branch: persiapan-model-skripsi (Pengembangan Lanjutan / Skripsi)

Mendukung dua mode data:
    1. Default (Siap jalan langsung): Phantom anatomi CT & USG + degradasi fisik
       (Poisson-Gaussian quantum mottle + FBP streak untuk CT; Multiplicative Speckle untuk USG).
    2. Dataset Klinis Nyata (--paired-noisy-dir & --paired-clean-dir):
       Siap untuk Mayo/AAPM Low-Dose CT atau BUSI/Clinical Ultrasound di Colab/Kaggle GPU!

Contoh:
    python scripts/finetune_medical.py --modality all --steps 60 --batch-size 8 --lr 5e-5
    python scripts/finetune_medical.py --modality ldct --paired-noisy-dir data/MayoLDCT/quarter --paired-clean-dir data/MayoLDCT/full --steps 500
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset import list_image_files
from src.medical_data import (
    MEDICAL_MODALITIES,
    apply_medical_baseline,
    apply_medical_degradation,
    compute_epi,
    degrade_low_dose_ct,
    degrade_usg_speckle,
    ensure_medical_samples,
    generate_ct_phantom,
    generate_usg_phantom,
)
from src.metrics import compute_psnr, compute_ssim, measure_inference_time
from src.utils import (
    infer_dncnn,
    load_dncnn_checkpoint,
    load_image_rgb,
    save_checkpoint,
    seed_everything,
)


class MedicalEdgeCharbonnierLoss(nn.Module):
    """Loss khusus citra medis: Charbonnier + Edge Gradient Loss untuk menjaga batas organ/lesi."""

    def __init__(self, eps: float = 1e-3, edge_weight: float = 0.30) -> None:
        super().__init__()
        self.eps_sq = eps * eps
        self.edge_weight = edge_weight

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        diff = pred - target
        charb = torch.mean(torch.sqrt(diff * diff + self.eps_sq))
        dx_p = pred[:, :, :, 1:] - pred[:, :, :, :-1]
        dx_t = target[:, :, :, 1:] - target[:, :, :, :-1]
        dy_p = pred[:, :, 1:, :] - pred[:, :, :-1, :]
        dy_t = target[:, :, 1:, :] - target[:, :, :-1, :]
        edge = torch.mean(torch.abs(dx_p - dx_t)) + torch.mean(torch.abs(dy_p - dy_t))
        return charb + self.edge_weight * edge


def build_medical_train_pool(modality: str, count: int = 36) -> list[np.ndarray]:
    """Menyiapkan pool citra anatomi bersih untuk fine-tuning CT atau USG."""
    pool: list[np.ndarray] = []
    if modality == "ldct":
        for i in range(count):
            region = "thorax" if i % 2 == 0 else "abdomen"
            pool.append(generate_ct_phantom(384, seed=1000 + i, region=region))
    else:
        for i in range(count):
            pool.append(generate_usg_phantom(384, seed=2000 + i))
    return pool


def build_medical_val_pairs(modality: str, count: int = 8) -> list[tuple[np.ndarray, np.ndarray]]:
    """Pasangan validasi deterministik (noisy, clean) untuk evaluasi before vs after."""
    pairs: list[tuple[np.ndarray, np.ndarray]] = []
    for i in range(count):
        if modality == "ldct":
            region = "thorax" if i % 2 == 0 else "abdomen"
            clean = generate_ct_phantom(384, seed=5000 + i, region=region)
            noisy = apply_medical_degradation(clean, "ldct", severity_label="Sedang", seed=5100 + i)
        else:
            clean = generate_usg_phantom(384, seed=6000 + i)
            noisy = apply_medical_degradation(clean, "usg", severity_label="Sedang", seed=6100 + i)
        pairs.append((noisy, clean))
    return pairs


def sample_medical_batch(
    clean_pool: list[np.ndarray],
    modality: str,
    batch_size: int,
    patch_size: int,
    paired_pool: list[tuple[np.ndarray, np.ndarray]] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sampling patch acak untuk 1 step fine-tuning medis."""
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
            # Hindari area hitam total di luar tubuh/sektor agar gradien kaya informasi
            margin = max(16, h // 8)
            top = random.randint(margin, max(margin, h - patch_size - margin))
            left = random.randint(margin, max(margin, w - patch_size - margin))
            clean_p = img[top : top + patch_size, left : left + patch_size, :].copy()
            if random.random() < 0.5:
                clean_p = np.fliplr(clean_p)
            if modality == "ldct":
                dose = random.uniform(0.08, 0.38)
                noisy_p = degrade_low_dose_ct(clean_p, dose_factor=dose)
            else:
                svar = random.uniform(0.07, 0.30)
                noisy_p = degrade_usg_speckle(clean_p, speckle_var=svar)

        clean_gray = clean_p[..., 0:1] if clean_p.ndim == 3 else clean_p[..., None]
        noisy_gray = noisy_p[..., 0:1] if noisy_p.ndim == 3 else noisy_p[..., None]
        clean_list.append(np.ascontiguousarray(clean_gray).transpose(2, 0, 1))
        noisy_list.append(np.ascontiguousarray(noisy_gray).transpose(2, 0, 1))

    return (
        torch.from_numpy(np.stack(noisy_list, axis=0)).float(),
        torch.from_numpy(np.stack(clean_list, axis=0)).float(),
    )


def evaluate_medical_pairs(
    model: nn.Module,
    val_pairs: list[tuple[np.ndarray, np.ndarray]],
    device: torch.device,
) -> tuple[float, float, float, float]:
    """Mengembalikan (PSNR, SSIM, EPI, avg_time_ms)."""
    model.eval()
    psnrs, ssims, epis, times = [], [], [], []
    for noisy, clean in val_pairs:
        pred, ms = measure_inference_time(lambda: infer_dncnn(model, noisy, device=device))
        psnrs.append(compute_psnr(clean, pred))
        ssims.append(compute_ssim(clean, pred))
        epis.append(compute_epi(clean, pred))
        times.append(ms)
    return float(np.mean(psnrs)), float(np.mean(ssims)), float(np.mean(epis)), float(np.mean(times))


def freeze_early_layers(model: nn.Module, freeze_conv_layers: int = 12) -> tuple[int, int]:
    conv_idx = 0
    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            req = conv_idx >= freeze_conv_layers
            for p in m.parameters():
                p.requires_grad = req
            conv_idx += 1
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return trainable, total


def save_medical_visual(
    clean: np.ndarray,
    noisy: np.ndarray,
    baseline: np.ndarray,
    base_dncnn: np.ndarray,
    ft_dncnn: np.ndarray,
    modality: str,
    out_path: Path,
) -> None:
    """Menyimpan panel perbandingan klinis 5 kolom (Clean, Noisy, Baseline, Base DnCNN, Fine-Tuned Medis)."""
    info = MEDICAL_MODALITIES[modality]
    fig, axes = plt.subplots(1, 5, figsize=(20, 4.3), dpi=150)
    panels = [
        ("Referensi Bersih\n(Full-Dose / Clean)", clean),
        (f"Input Degradasi\nPSNR {compute_psnr(clean, noisy):.2f} | SSIM {compute_ssim(clean, noisy):.3f}", noisy),
        (f"{info['baseline_name']}\nPSNR {compute_psnr(clean, baseline):.2f} | EPI {compute_epi(clean, baseline):.3f}", baseline),
        (f"Base DnCNN (Umum)\nPSNR {compute_psnr(clean, base_dncnn):.2f} | EPI {compute_epi(clean, base_dncnn):.3f}", base_dncnn),
        (f"DnCNN Medis (Fine-Tuned)\nPSNR {compute_psnr(clean, ft_dncnn):.2f} | EPI {compute_epi(clean, ft_dncnn):.3f}", ft_dncnn),
    ]
    for ax, (title, img) in zip(axes, panels):
        ax.imshow(np.clip(img, 0.0, 1.0))
        ax.set_title(title, fontsize=9.5, fontweight="bold")
        ax.axis("off")

    fig.suptitle(f"Evaluasi Fine-Tuning Citra Medis — {info['name']} ({info['noise_type']})", fontsize=12, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.91])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def finetune_modality(
    modality: str,
    base_weights: Path,
    steps: int,
    batch_size: int,
    patch_size: int,
    lr: float,
    freeze_layers: int,
    paired_noisy_dir: Path | None = None,
    paired_clean_dir: Path | None = None,
    seed: int = 42,
) -> dict:
    seed_everything(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    info = MEDICAL_MODALITIES[modality]
    save_path = PROJECT_ROOT / "weights" / info["weight_file"]

    print(f"\n============================================================")
    print(f"FINE-TUNING MEDIS: {info['name']} ({modality})")
    print(f"Karakter Noise   : {info['noise_type']}")
    print(f"Base Weights     : {base_weights.name} | Device: {device}")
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
        print(f"[INFO] Menggunakan {len(paired_pool)} pasangan citra klinis nyata.")

    clean_pool = build_medical_train_pool(modality, count=36)
    val_pairs = build_medical_val_pairs(modality, count=8)

    # Evaluasi Before Fine-Tuning
    noisy_psnr = float(np.mean([compute_psnr(c, n) for n, c in val_pairs]))
    noisy_ssim = float(np.mean([compute_ssim(c, n) for n, c in val_pairs]))
    noisy_epi = float(np.mean([compute_epi(c, n) for n, c in val_pairs]))

    base_filter_outs = [apply_medical_baseline(n, modality=modality, level=1.0) for n, _ in val_pairs]
    filt_psnr = float(np.mean([compute_psnr(c, f) for (_, c), f in zip(val_pairs, base_filter_outs)]))
    filt_ssim = float(np.mean([compute_ssim(c, f) for (_, c), f in zip(val_pairs, base_filter_outs)]))
    filt_epi = float(np.mean([compute_epi(c, f) for (_, c), f in zip(val_pairs, base_filter_outs)]))

    base_psnr, base_ssim, base_epi, _ = evaluate_medical_pairs(model, val_pairs, device)
    sample_base_pred = infer_dncnn(model, val_pairs[0][0], device=device)

    print(f"  [Before FT] Input Noisy     : PSNR={noisy_psnr:.2f} dB | SSIM={noisy_ssim:.4f} | EPI={noisy_epi:.4f}")
    print(f"  [Before FT] Baseline Filter : PSNR={filt_psnr:.2f} dB | SSIM={filt_ssim:.4f} | EPI={filt_epi:.4f}")
    print(f"  [Before FT] Base DnCNN-B    : PSNR={base_psnr:.2f} dB | SSIM={base_ssim:.4f} | EPI={base_epi:.4f}")

    trainable_params, total_params = freeze_early_layers(model, freeze_conv_layers=freeze_layers)
    print(f"  Trainable params: {trainable_params:,} / {total_params:,} (freeze {freeze_layers} layer awal)")

    criterion = MedicalEdgeCharbonnierLoss(eps=1e-3, edge_weight=0.30)
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=lr,
        weight_decay=1e-5,
    )
    warmup = max(5, steps // 6)

    def lr_lambda(s: int) -> float:
        if s < warmup:
            return float(s + 1) / float(warmup)
        prog = float(s - warmup) / float(max(1, steps - warmup))
        return 0.1 + 0.9 * 0.5 * (1.0 + np.cos(np.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)

    best_score = base_psnr + 10.0 * base_ssim + 5.0 * base_epi
    best_psnr, best_ssim, best_epi = base_psnr, base_ssim, base_epi
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    eval_every = max(12, steps // 4)
    t0 = time.perf_counter()

    for step in range(1, steps + 1):
        model.train()
        noisy_t, clean_t = sample_medical_batch(
            clean_pool, modality=modality, batch_size=batch_size, patch_size=patch_size, paired_pool=paired_pool
        )
        noisy_t = noisy_t.to(device)
        clean_t = clean_t.to(device)

        optimizer.zero_grad(set_to_none=True)
        pred = model(noisy_t)
        loss = criterion(pred, clean_t)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.5)
        optimizer.step()
        scheduler.step()

        if step % eval_every == 0 or step == steps:
            p, s, e, _ = evaluate_medical_pairs(model, val_pairs, device)
            sc = p + 10.0 * s + 5.0 * e
            mark = ""
            if sc > best_score and p >= base_psnr - 0.05:
                best_score = sc
                best_psnr, best_ssim, best_epi = p, s, e
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                mark = "  [IMPROVED]"
            print(f"  Step {step:03d}/{steps:03d} | Loss: {loss.item():.5f} | PSNR: {p:.2f} dB | SSIM: {s:.4f} | EPI: {e:.4f}{mark}")

    elapsed = time.perf_counter() - t0
    model.load_state_dict(best_state)
    ft_psnr, ft_ssim, ft_epi, ft_ms = evaluate_medical_pairs(model, val_pairs, device)

    # Simpan visual comparison 5 kolom
    sample_ft_pred = infer_dncnn(model, val_pairs[0][0], device=device)
    save_medical_visual(
        clean=val_pairs[0][1],
        noisy=val_pairs[0][0],
        baseline=base_filter_outs[0],
        base_dncnn=sample_base_pred,
        ft_dncnn=sample_ft_pred,
        modality=modality,
        out_path=PROJECT_ROOT / "results" / f"medical_visual_{modality}.png",
    )

    ft_cfg = {
        **base_cfg,
        "modality": modality,
        "modality_name": info["name"],
        "noise_type": info["noise_type"],
        "finetuned_from": base_weights.name,
        "finetune_steps": steps,
        "loss": "MedicalEdgeCharbonnierLoss",
        "freeze_layers": freeze_layers,
        "base_val_psnr": round(base_psnr, 4),
        "ft_val_psnr": round(ft_psnr, 4),
        "ft_val_ssim": round(ft_ssim, 4),
        "ft_val_epi": round(ft_epi, 4),
    }
    save_checkpoint(save_path, model, epoch=f"Fine-Tuned Medis ({info['short_name']}, {steps} steps)", best_psnr=ft_psnr, config=ft_cfg)

    print(
        f"  [SAVED] {save_path.name} ({save_path.stat().st_size / 1e6:.2f} MB) | "
        f"PSNR={ft_psnr:.2f} dB ({ft_psnr - base_psnr:+.2f} dB vs Base) | "
        f"SSIM={ft_ssim:.4f} ({ft_ssim - base_ssim:+.4f}) | "
        f"EPI={ft_epi:.4f} ({ft_epi - base_epi:+.4f}) | {elapsed:.1f}s"
    )

    return {
        "modality": modality,
        "modality_name": info["name"],
        "noise_type": info["noise_type"],
        "weight_file": info["weight_file"],
        "noisy_psnr": round(noisy_psnr, 2),
        "noisy_ssim": round(noisy_ssim, 4),
        "noisy_epi": round(noisy_epi, 4),
        "baseline_psnr": round(filt_psnr, 2),
        "baseline_ssim": round(filt_ssim, 4),
        "baseline_epi": round(filt_epi, 4),
        "base_dncnn_psnr": round(base_psnr, 2),
        "base_dncnn_ssim": round(base_ssim, 4),
        "base_dncnn_epi": round(base_epi, 4),
        "finetuned_psnr": round(ft_psnr, 2),
        "finetuned_ssim": round(ft_ssim, 4),
        "finetuned_epi": round(ft_epi, 4),
        "gain_vs_base_psnr": round(ft_psnr - base_psnr, 2),
        "gain_vs_base_ssim": round(ft_ssim - base_ssim, 4),
        "gain_vs_base_epi": round(ft_epi - base_epi, 4),
        "avg_inference_ms": round(ft_ms, 1),
        "steps": steps,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-Tuning DnCNN 1-Channel Grayscale Khusus Citra Medis (Low-Dose CT & USG)")
    parser.add_argument("--modality", type=str, default="all", choices=["all", "ldct", "usg"])
    parser.add_argument("--base-weights", type=str, default=str(PROJECT_ROOT / "weights" / "dncnn_gray_blind.pth"))
    parser.add_argument("--paired-noisy-dir", type=str, default="")
    parser.add_argument("--paired-clean-dir", type=str, default="")
    parser.add_argument("--steps", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--patch-size", type=int, default=48)
    parser.add_argument("--lr", type=float, default=4e-5)
    parser.add_argument("--freeze-layers", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ensure_medical_samples(PROJECT_ROOT / "samples")

    base_w = Path(args.base_weights)
    if not base_w.exists():
        # Unduh otomatis base weights 1-channel Grayscale DnCNN-B (Zhang et al., 2017)
        import requests
        print("[INFO] Mengunduh base weights 1-channel Grayscale DnCNN-B (Zhang et al., 2017)...")
        base_w.parent.mkdir(parents=True, exist_ok=True)
        r = requests.get("https://github.com/cszn/KAIR/releases/download/v1.0/dncnn_gray_blind.pth", timeout=60)
        r.raise_for_status()
        base_w.write_bytes(r.content)

    modalities = ["ldct", "usg"] if args.modality == "all" else [args.modality]
    paired_n = Path(args.paired_noisy_dir) if args.paired_noisy_dir else None
    paired_c = Path(args.paired_clean_dir) if args.paired_clean_dir else None

    results: list[dict] = []
    for idx, mod in enumerate(modalities):
        res = finetune_modality(
            modality=mod,
            base_weights=base_w,
            steps=args.steps,
            batch_size=args.batch_size,
            patch_size=args.patch_size,
            lr=args.lr,
            freeze_layers=args.freeze_layers,
            paired_noisy_dir=paired_n,
            paired_clean_dir=paired_c,
            seed=args.seed + idx * 31,
        )
        results.append(res)

    out_json = PROJECT_ROOT / "results" / "medical_finetuning_summary.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    if args.modality != "all" and out_json.exists():
        prev = json.loads(out_json.read_text(encoding="utf-8"))
        prev_map = {item["modality"]: item for item in prev}
        for item in results:
            prev_map[item["modality"]] = item
        results = [prev_map[k] for k in ("ldct", "usg") if k in prev_map]
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\n[OK] Ringkasan fine-tuning medis tersimpan di {out_json}")


if __name__ == "__main__":
    main()
