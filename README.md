# Image Denoising for Low-Quality Visual Data (DnCNN vs Gaussian Filter)

**Kelompok 1 HIHU — Proyek UAS Deep Learning**
- Muhammad Ikhsan Hazamy (1237050138)
- Nurdiansyah Pratama (1237050139)
- Yoga Dwi Prayoga (1237050141)
- Muhammad Satrio Pratama (1237050047)

---

## Struktur Proyek

```text
├── app.py                              # Aplikasi Web Demo Streamlit (DnCNN vs Gaussian Filter)
├── requirements.txt                    # Dependensi Python (Lokal & Streamlit Community Cloud)
├── src/
│   ├── model.py                        # Arsitektur DnCNN 17-Layer Residual Learning (Zhang et al., 2017)
│   ├── dataset.py                      # Dataset patch BSD500/BSD68, augmentasi & injeksi AWGN
│   ├── baseline.py                     # Baseline konvensional Gaussian Filter (OpenCV)
│   ├── metrics.py                      # Metrik PSNR, SSIM (Wang et al., 2004) & Processing Time
│   └── utils.py                        # Seed, konversi citra, checkpoint & helper inferensi
├── scripts/
│   ├── prepare_data.py                 # Unduh otomatis BSD500 & BSD68 + sampel demo
│   ├── train.py                        # Training PyTorch DnCNN (CPU/GPU, AMP, checkpoint terbaik)
│   └── evaluate.py                     # Evaluasi komparatif DnCNN vs Gaussian Filter (σ = 15, 25, 50)
├── notebooks/
│   └── Train_DnCNN_Colab_Kaggle.ipynb  # Notebook 1-klik untuk training penuh di GPU Colab/Kaggle
├── samples/                            # Sampel citra untuk demo cepat Streamlit
├── weights/                            # Bobot model terlatih (.pth)
└── results/                            # Hasil evaluasi (CSV, grafik batang & perbandingan visual)
```

---

## Cara Menjalankan (Lokal)

### 1. Instal Dependensi
```bash
pip install -r requirements.txt
```

### 2. Siapkan Dataset (BSD500 & BSD68)
```bash
python scripts/prepare_data.py
```

### 3. Training Model DnCNN
- **Training Cepat / Model Awal (CPU lokal):**
```bash
python scripts/train.py --epochs 5 --patches-per-image 8 --batch-size 32 --save-path weights/dncnn_initial.pth
```
- **Training Penuh (Direkomendasikan di GPU Google Colab T4 / Kaggle P100):**
Buka `notebooks/Train_DnCNN_Colab_Kaggle.ipynb` atau jalankan:
```bash
python scripts/train.py --epochs 50 --patches-per-image 64 --batch-size 64 --sigma-min 0 --sigma-max 55 --save-path weights/dncnn_blind_50ep.pth
```

### 4. Evaluasi Komparatif (DnCNN vs Gaussian Filter)
```bash
python scripts/evaluate.py --weights weights/dncnn_initial.pth --test-dir data/BSD68 --sigmas 15 25 50
```
Hasil evaluasi tersimpan otomatis di `results/evaluation_summary.csv`, `results/metrics_comparison.png`, dan `results/visual_comparison_sigma*.png`.

### 5. Jalankan Aplikasi Demo Streamlit
```bash
streamlit run app.py
```

---

## Deployment ke Streamlit Community Cloud (Minggu 15–16)
1. *Push* seluruh kode (termasuk file bobot terbaik `weights/dncnn_*.pth` yang hanya ~2,2 MB dan folder `samples/`) ke repositori GitHub publik.
2. Buka [share.streamlit.io](https://share.streamlit.io), pilih repositori & branch, atur *Main file path* ke `app.py`, lalu klik **Deploy**.
