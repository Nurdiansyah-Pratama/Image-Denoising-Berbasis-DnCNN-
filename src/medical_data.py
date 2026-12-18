"""Pipeline Citra Medis, Simulator Degradasi & Metrik Klinis (Low-Dose CT & USG).

Branch: persiapan-model-skripsi (Pengembangan Lanjutan / Skripsi)
Fokus eksklusif pada 2 modalitas citra medis dengan karakter noise unik:
    1. ldct : Low-Dose CT (Poisson photon starvation quantum mottle + electronic noise + FBP streak)
    2. usg  : Ultrasonografi / USG (Multiplicative spatially-correlated Rayleigh/Gamma speckle noise)
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

MEDICAL_MODALITIES: dict[str, dict[str, str]] = {
    "ldct": {
        "name": "Low-Dose CT (LDCT)",
        "short_name": "Low-Dose CT",
        "weight_file": "dncnn_medis_ldct.pth",
        "noise_type": "Poisson-Gaussian Quantum Mottle + FBP Streak",
        "clinical_impact": "Menurunkan dosis radiasi sinar-X pasien sambil menjaga batas organ & nodul/lesi kontras rendah.",
        "baseline_name": "Gaussian Filter (CT Baseline)",
    },
    "usg": {
        "name": "USG / Ultrasound (B-Mode)",
        "short_name": "USG / Ultrasound",
        "weight_file": "dncnn_medis_usg.pth",
        "noise_type": "Multiplicative Correlated Speckle Noise",
        "clinical_impact": "Mereduksi granularitas speckle khas gelombang ultrasonik tanpa mengaburkan dinding kista & jaringan.",
        "baseline_name": "Median-Gaussian Filter (USG Baseline)",
    },
}


def compute_epi(clean: np.ndarray, restored: np.ndarray) -> float:
    """Edge Preservation Index (EPI) berbasis operator Laplacian — metrik standar citra medis.

    Nilai mendekati 1.0 menunjukkan ketajaman tepi organ/lesi dipertahankan dengan sangat baik.
    """
    c_gray = cv2.cvtColor(np.clip(clean, 0.0, 1.0).astype(np.float32), cv2.COLOR_RGB2GRAY) if clean.ndim == 3 else clean.astype(np.float32)
    r_gray = cv2.cvtColor(np.clip(restored, 0.0, 1.0).astype(np.float32), cv2.COLOR_RGB2GRAY) if restored.ndim == 3 else restored.astype(np.float32)

    lap_c = cv2.Laplacian(c_gray, cv2.CV_32F, ksize=3)
    lap_r = cv2.Laplacian(r_gray, cv2.CV_32F, ksize=3)

    dc = lap_c - float(np.mean(lap_c))
    dr = lap_r - float(np.mean(lap_r))
    num = float(np.sum(dc * dr))
    den = float(np.sqrt(np.sum(dc * dc) * np.sum(dr * dr))) + 1e-8
    return float(np.clip(num / den, 0.0, 1.0))


def apply_medical_baseline(
    noisy_img: np.ndarray,
    modality: str,
    level: float = 1.0,
) -> np.ndarray:
    """Filter konvensional pembanding untuk citra medis (Gaussian untuk CT, Median+Gaussian untuk USG)."""
    img = np.clip(noisy_img.astype(np.float32), 0.0, 1.0)
    if modality == "usg":
        # Median filter klasik untuk speckle + smoothing ringan
        u8 = (img * 255.0).astype(np.uint8)
        k = 5 if level >= 1.0 else 3
        med = cv2.medianBlur(u8, k).astype(np.float32) / 255.0
        out = cv2.GaussianBlur(med, (3, 3), sigmaX=0.8)
        return np.clip(out, 0.0, 1.0).astype(np.float32)

    # Low-Dose CT baseline: Gaussian Filter
    k = 5 if level >= 0.9 else 3
    sig = 1.15 * max(0.7, level)
    out = cv2.GaussianBlur(img, (k, k), sigmaX=sig, sigmaY=sig)
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def generate_ct_phantom(size: int = 384, seed: int = 42, region: str = "thorax") -> np.ndarray:
    """Menghasilkan phantom anatomi irisan aksial CT bersih (grayscale-in-RGB [0, 1]).

    Memuat struktur khas CT: batas tubuh, tulang belakang & rusuk (HU tinggi/terang),
    paru-paru/organ jaringan lunak (HU rendah-sedang), pembuluh & nodul/lesi kontras rendah.
    """
    rng = np.random.default_rng(seed)
    canvas = Image.new("L", (size, size), 6)
    draw = ImageDraw.Draw(canvas)
    cx, cy = size // 2, size // 2
    s = size / 384.0

    # 1. Kontur tubuh (jaringan lunak)
    rx = int((148 + rng.integers(-8, 9)) * s)
    ry = int((118 + rng.integers(-8, 9)) * s)
    draw.ellipse([cx - rx, cy - ry, cx + rx, cy + ry], fill=int(rng.integers(108, 128)))
    # Lapisan lemak subkutan lebih gelap di tepi luar
    draw.ellipse([cx - rx + int(8 * s), cy - ry + int(8 * s), cx + rx - int(8 * s), cy + ry - int(8 * s)],
                 fill=int(rng.integers(126, 146)))

    if region == "thorax":
        # 2. Dua bidang paru (udara = gelap, HU rendah)
        lx1, ly1 = cx - int(62 * s), cy - int(6 * s)
        rx1, ry1 = cx + int(62 * s), cy - int(6 * s)
        lw, lh = int(50 * s), int(76 * s)
        draw.ellipse([lx1 - lw, ly1 - lh, lx1 + lw, ly1 + lh], fill=int(rng.integers(24, 36)))
        draw.ellipse([rx1 - lw, ry1 - lh, rx1 + lw, ry1 + lh], fill=int(rng.integers(24, 36)))

        # 3. Mediastinum / jantung di tengah-kiri
        hx, hy = cx + int(14 * s), cy + int(18 * s)
        draw.ellipse([hx - int(38 * s), hy - int(44 * s), hx + int(38 * s), hy + int(44 * s)],
                     fill=int(rng.integers(148, 168)))
        # Aorta terang
        draw.ellipse([cx - int(18 * s), cy + int(18 * s), cx + int(6 * s), cy + int(42 * s)], fill=185)

        # 4. Pembuluh halus & nodul kecil paru (uji ketajaman klinis!)
        for _ in range(10):
            side = -1 if rng.random() < 0.5 else 1
            vx = cx + side * int(rng.integers(32, 95) * s)
            vy = cy + int(rng.integers(-55, 45) * s)
            vr = int(rng.integers(3, 8) * s)
            draw.ellipse([vx - vr, vy - vr, vx + vr, vy + vr], fill=int(rng.integers(85, 138)))

        # 5. Tulang belakang (vertebra) & tulang rusuk (sangat terang)
        draw.ellipse([cx - int(22 * s), cy + int(56 * s), cx + int(22 * s), cy + int(92 * s)], fill=236)
        draw.ellipse([cx - int(9 * s), cy + int(65 * s), cx + int(9 * s), cy + int(81 * s)], fill=90)
        for ang in np.linspace(-2.5, 2.5, 10):
            rib_x = int(cx + (rx - 14 * s) * np.cos(ang))
            rib_y = int(cy + (ry - 12 * s) * np.sin(ang))
            rr = int(6 * s)
            draw.ellipse([rib_x - rr, rib_y - rr, rib_x + rr, rib_y + rr], fill=228)
    else:
        # Abdomen CT: hati (liver), limpa (spleen), ginjal & lesi kontras rendah
        # Liver (kanan-atas)
        draw.ellipse([cx - int(112 * s), cy - int(74 * s), cx + int(18 * s), cy + int(32 * s)], fill=152)
        # Lesi halus low-contrast di dalam liver (target penting Low-Dose CT denoising!)
        for _ in range(3):
            nx = cx - int(rng.integers(25, 85) * s)
            ny = cy - int(rng.integers(-10, 48) * s)
            nr = int(rng.integers(7, 15) * s)
            draw.ellipse([nx - nr, ny - nr, nx + nr, ny + nr], fill=int(rng.integers(112, 128)))
        # Lambung / limpa
        draw.ellipse([cx + int(28 * s), cy - int(66 * s), cx + int(108 * s), cy + int(22 * s)], fill=136)
        # Ginjal kiri & kanan
        draw.ellipse([cx - int(72 * s), cy + int(24 * s), cx - int(26 * s), cy + int(76 * s)], fill=166)
        draw.ellipse([cx + int(26 * s), cy + int(24 * s), cx + int(72 * s), cy + int(76 * s)], fill=166)
        # Vertebra
        draw.ellipse([cx - int(22 * s), cy + int(54 * s), cx + int(22 * s), cy + int(90 * s)], fill=240)
        draw.ellipse([cx - int(8 * s), cy + int(64 * s), cx + int(8 * s), cy + int(80 * s)], fill=95)

    arr = np.asarray(canvas, dtype=np.float32) / 255.0
    # Sedikit softening PSF rekonstruksi CT + tekstur parenkim halus
    arr = cv2.GaussianBlur(arr, (3, 3), sigmaX=0.7)
    tissue_tex = rng.normal(0.0, 0.012, size=arr.shape).astype(np.float32)
    tissue_tex = cv2.GaussianBlur(tissue_tex, (5, 5), sigmaX=1.2)
    mask = (arr > 0.05).astype(np.float32)
    arr = np.clip(arr + tissue_tex * mask, 0.0, 1.0)
    return np.repeat(arr[..., None], 3, axis=2).astype(np.float32)


def generate_usg_phantom(size: int = 384, seed: int = 42) -> np.ndarray:
    """Menghasilkan phantom B-Mode USG (Ultrasound) bersih dengan geometri sektor probe konveks."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    ox, oy = size / 2.0, -size * 0.16
    dx = xx - ox
    dy = yy - oy
    r = np.sqrt(dx * dx + dy * dy)
    theta = np.arctan2(dx, dy)  # 0 = lurus ke bawah

    r_min = size * 0.24
    r_max = size * 1.06
    half_angle = np.deg2rad(38.0)
    sector_mask = (r >= r_min) & (r <= r_max) & (np.abs(theta) <= half_angle)

    # Latar parenkim jaringan dengan atenuasi kedalaman akustik
    depth_norm = np.clip((r - r_min) / (r_max - r_min), 0.0, 1.0)
    img = (0.48 - 0.18 * depth_norm + 0.08 * np.sin(depth_norm * 14.0 + float(rng.uniform(0, 3))))
    img = np.clip(img, 0.12, 0.72).astype(np.float32)

    # Lapisan fascia / dinding jaringan ekogenik melengkung (terang)
    for layer_r in [0.38, 0.56, 0.76]:
        rr = r_min + (r_max - r_min) * (layer_r + float(rng.uniform(-0.04, 0.04)))
        band = np.exp(-((r - rr) ** 2) / (2.0 * (size * 0.011) ** 2))
        img = np.clip(img + 0.28 * band, 0.0, 0.95)

    # 2-3 kista hipoekoik / lesi gelap (struktur target klinis utama USG!)
    for _ in range(int(rng.integers(2, 4))):
        cr = r_min + (r_max - r_min) * float(rng.uniform(0.28, 0.74))
        ct = float(rng.uniform(-0.36, 0.36))
        cx_l = ox + cr * np.sin(ct)
        cy_l = oy + cr * np.cos(ct)
        rad_x = float(rng.uniform(18, 42)) * (size / 384.0)
        rad_y = float(rng.uniform(14, 32)) * (size / 384.0)
        dist = ((xx - cx_l) / rad_x) ** 2 + ((yy - cy_l) / rad_y) ** 2
        inside = dist <= 1.0
        rim = (dist > 0.88) & (dist <= 1.18)
        img[inside] = float(rng.uniform(0.06, 0.14))
        img[rim] = np.clip(img[rim] + 0.24, 0.0, 0.95)

    # 1 fokus kalsifikasi hiperekoik terang + bayangan akustik posterior ringan
    kr = r_min + (r_max - r_min) * float(rng.uniform(0.32, 0.55))
    kt = float(rng.uniform(-0.28, 0.28))
    kx = ox + kr * np.sin(kt)
    ky = oy + kr * np.cos(kt)
    k_rad = float(rng.uniform(7, 13)) * (size / 384.0)
    k_mask = ((xx - kx) ** 2 + (yy - ky) ** 2) <= (k_rad ** 2)
    img[k_mask] = 0.92
    shadow = (r > kr + k_rad) & (np.abs(theta - kt) < 0.055)
    img[shadow] *= 0.68

    img = cv2.GaussianBlur(img, (3, 3), sigmaX=0.8)
    img = np.where(sector_mask, img, 0.02).astype(np.float32)
    return np.repeat(img[..., None], 3, axis=2)


def degrade_low_dose_ct(
    clean_img: np.ndarray,
    dose_factor: float = 0.20,
    seed: int | None = None,
) -> np.ndarray:
    """Simulasi fisik Low-Dose CT: Poisson quantum mottle + electronic noise + streak FBP ringan.

    Args:
        dose_factor: Fraksi dosis radiasi (mis. 0.35 = 35% dosis, 0.20 = 20% dosis, 0.10 = 10% ultra-low).
                     Semakin rendah dosis, semakin kuat quantum mottle & streak.
    """
    rng = np.random.default_rng(seed)
    img = np.clip(clean_img.astype(np.float32), 0.0, 1.0)
    gray = img[..., 0] if img.ndim == 3 else img

    # 1. Poisson photon starvation (quantum mottle proporsional dengan akar intensitas / dosis)
    photon_scale = max(18.0, 260.0 * float(dose_factor))
    poisson_noisy = rng.poisson(np.clip(gray, 0.0, 1.0) * photon_scale).astype(np.float32) / photon_scale

    # 2. Electronic detector readout noise
    elec_sigma = 0.020 / np.sqrt(max(0.05, float(dose_factor)))
    elec = rng.normal(0.0, elec_sigma, size=gray.shape).astype(np.float32)

    # 3. Directional streak artifacts ringan (khas Filtered Back-Projection pada low-dose CT)
    raw_streak = rng.normal(0.0, 0.032 / np.sqrt(max(0.08, float(dose_factor))), size=gray.shape).astype(np.float32)
    angle = float(rng.uniform(-35.0, 35.0))
    klen = 9
    kern = np.zeros((klen, klen), dtype=np.float32)
    kern[klen // 2, :] = 1.0 / klen
    rot_m = cv2.getRotationMatrix2D((klen / 2.0 - 0.5, klen / 2.0 - 0.5), angle, 1.0)
    kern = cv2.warpAffine(kern, rot_m, (klen, klen))
    kern /= (float(np.sum(kern)) + 1e-6)
    streak = cv2.filter2D(raw_streak, -1, kern)

    # Hanya aplikasikan streak/noise kuat di area tubuh + sedikit di udara
    out = np.clip(poisson_noisy + elec + 0.55 * streak, 0.0, 1.0)
    if img.ndim == 3:
        return np.repeat(out[..., None], 3, axis=2).astype(np.float32)
    return out.astype(np.float32)


def degrade_usg_speckle(
    clean_img: np.ndarray,
    speckle_var: float = 0.14,
    seed: int | None = None,
) -> np.ndarray:
    """Simulasi fisik USG B-Mode: Multiplicative spatially-correlated speckle noise.

    Model: y = x * eta, dimana eta adalah medan speckle Gamma/Rayleigh berkorelasi PSF ultrasonik.
    """
    rng = np.random.default_rng(seed)
    img = np.clip(clean_img.astype(np.float32), 0.0, 1.0)
    gray = img[..., 0] if img.ndim == 3 else img

    # Correlated multiplicative speckle field (mean = 1.0, variance ~ speckle_var)
    std = float(np.sqrt(max(0.01, speckle_var)))
    raw = rng.normal(0.0, 1.0, size=gray.shape).astype(np.float32)
    # Korelasi spasial PSF transduser USG (sedikit melebar lateral)
    corr = cv2.GaussianBlur(raw, (3, 3), sigmaX=0.95, sigmaY=0.65)
    corr = corr / (float(np.std(corr)) + 1e-6)

    # Transformasi log-normal / multiplicative agar selalu positif & khas speckle USG
    mult = np.exp(corr * std - 0.5 * (std ** 2)).astype(np.float32)
    noisy = gray * mult

    # Sedikit additive electronic floor di dalam area sektor (bukan di latar hitam luar sektor)
    active = (gray > 0.04).astype(np.float32)
    floor_n = rng.normal(0.0, 0.018 * std, size=gray.shape).astype(np.float32) * active
    out = np.clip(noisy + floor_n, 0.0, 1.0)

    if img.ndim == 3:
        return np.repeat(out[..., None], 3, axis=2).astype(np.float32)
    return out.astype(np.float32)


def apply_medical_degradation(
    clean_img: np.ndarray,
    modality: str,
    severity_label: str = "Sedang",
    seed: int | None = None,
) -> np.ndarray:
    """Dispatcher degradasi medis berdasarkan modalitas & level klinis."""
    if modality == "usg":
        var_map = {"Ringan": 0.08, "Sedang": 0.16, "Berat": 0.30}
        return degrade_usg_speckle(clean_img, speckle_var=var_map.get(severity_label, 0.16), seed=seed)

    # Low-Dose CT: semakin berat degradasi = semakin rendah dosis radiasi
    dose_map = {"Ringan": 0.35, "Sedang": 0.18, "Berat": 0.09}
    return degrade_low_dose_ct(clean_img, dose_factor=dose_map.get(severity_label, 0.18), seed=seed)


def ensure_medical_samples(samples_dir: str | Path) -> None:
    """Membuat 4 citra sampel medis bersih (2 CT & 2 USG) di folder samples/."""
    sdir = Path(samples_dir)
    sdir.mkdir(parents=True, exist_ok=True)

    specs = [
        ("sample_ct_thorax.png", lambda: generate_ct_phantom(384, seed=101, region="thorax")),
        ("sample_ct_abdomen.png", lambda: generate_ct_phantom(384, seed=202, region="abdomen")),
        ("sample_usg_abdomen.png", lambda: generate_usg_phantom(384, seed=303)),
        ("sample_usg_lesion.png", lambda: generate_usg_phantom(384, seed=404)),
    ]
    for fname, fn in specs:
        fpath = sdir / fname
        if not fpath.exists():
            arr = fn()
            Image.fromarray((np.clip(arr, 0.0, 1.0) * 255.0).astype(np.uint8)).save(fpath)
