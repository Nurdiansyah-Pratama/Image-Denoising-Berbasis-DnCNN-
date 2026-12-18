# Persiapan Model Skripsi — Medical Image Denoising (Low-Dose CT & USG) Berbasis DnCNN

Branch khusus **`persiapan-model-skripsi`** ini didedikasikan **100% untuk restorasi citra medis** (tanpa mode umum AWGN maupun 3 domain non-medis dari branch `main`).

## Fokus Modalitas Medis

| Modalitas | File Bobot (`weights/`) | Karakteristik Noise Unik | Dampak Klinis |
| :--- | :--- | :--- | :--- |
| **Low-Dose CT (LDCT)** | `dncnn_medis_ldct.pth` | Poisson-Gaussian *quantum mottle* + *FBP streak* | Mengurangi dosis radiasi pasien sambil menjaga detail nodul & batas organ |
| **USG / Ultrasound (B-Mode)** | `dncnn_medis_usg.pth` | *Multiplicative correlated speckle noise* | Mereduksi bintik speckle tanpa mengaburkan dinding kista & jaringan |

## Metrik Evaluasi Khusus Citra Medis
- **PSNR (dB):** Akurasi rekonstruksi intensitas piksel.
- **SSIM (0–1):** Kemiripan struktur anatomi.
- **EPI (*Edge Preservation Index*):** Mengukur seberapa tajam tepi organ, pembuluh, dan lesi dipertahankan pasca-denoising.
- **Processing Time (ms):** Efisiensi inferensi.

## Cara Menjalankan

```bash
# 1. Jalankan aplikasi web khusus citra medis (Low-Dose CT & USG)
streamlit run app.py

# 2. Jalankan ulang fine-tuning medis (phantom fisik default)
python scripts/finetune_medical.py --modality all --steps 64 --batch-size 8 --lr 5e-5

# 3. Fine-tuning dengan dataset klinis riil untuk Skripsi (Mayo LDCT / BUSI USG)
python scripts/finetune_medical.py \
    --modality ldct \
    --paired-noisy-dir path/to/quarter_dose_ct \
    --paired-clean-dir path/to/full_dose_ct \
    --steps 800 --batch-size 16 --lr 5e-5
```

> **Catatan:** Untuk keperluan UAS (versi standar AWGN + 3 domain umum + Docker), seluruh kode tetap tersimpan utuh di branch `main`.
