# Laporan Hasil Eksperimen dan Analisis (Minggu 14 — UAS)

**Judul Proyek:** Image Denoising for Low-Quality Visual Data — Peningkatan Kualitas Citra Digital Berkualitas Rendah Melalui Image Denoising Menggunakan Deep Learning Berbasis DnCNN  
**Model Utama:** DnCNN (Denoising Convolutional Neural Network — Residual Learning, Zhang et al., 2017)  
**Metode Pembanding (Baseline):** Gaussian Filter (OpenCV)  
**Kelompok:** Kelompok 1 HIHU  
- Muhammad Ikhsan Hazamy (1237050138)  
- Nurdiansyah Pratama (1237050139)  
- Yoga Dwi Prayoga (1237050141)  
- Muhammad Satrio Pratama (1237050047)  

---

## 1. Protokol Eksperimen Terkontrol

Evaluasi komparatif dilakukan secara terkontrol menggunakan perangkat dan kondisi pengujian yang identik (CPU lokal, *seed* AWGN deterministik per citra) pada seluruh **68 citra uji independen BSD68** yang tidak digunakan pada tahap pelatihan:

- **Dataset Pelatihan & Validasi (Pipeline Minggu 13):** BSD500 (`200 train`, `100 val`) melalui `scripts/train.py` (verifikasi *smoke-run* lokal menghasilkan checkpoint awal `weights/dncnn_initial.pth`, sementara pelatihan penuh 50 epoch disediakan pada `notebooks/Train_DnCNN_Colab_Kaggle.ipynb`).
- **Model Evaluasi Penuh (Minggu 14):** Bobot konvergen **DnCNN-B** (*color blind residual denoiser*, 20-layer, Zhang et al., 2017 — `weights/dncnn_color_blind.pth`) agar evaluasi pada seluruh variasi $\sigma \in \{15, 25, 50\}$ mencerminkan performa model DnCNN yang telah konvergen penuh.
- **Variasi Tingkat Noise:** *Additive White Gaussian Noise* (AWGN) pada 3 level standar literatur: **$\sigma = 15$ (ringan)**, **$\sigma = 25$ (sedang)**, dan **$\sigma = 50$ (berat)**.
- **Parameter Baseline Gaussian Filter:** Kernel dan $\sigma_{\text{spatial}}$ disesuaikan per tingkat noise — `(3×3, 0.9)` untuk $\sigma=15$, `(5×5, 1.2)` untuk $\sigma=25$, dan `(7×7, 1.8)` untuk $\sigma=50$.
- **Metrik Evaluasi:** **PSNR (dB)**, **SSIM (0–1)** (Wang et al., 2004), **Processing Time (ms/citra)**, serta **inspeksi visual *zoom-in*** pada tepi dan tekstur.

---

## 2. Hasil Evaluasi Kuantitatif pada BSD68 (N = 68 Citra)

Data lengkap tersimpan di `results/evaluation_summary.csv` dan divisualisasikan pada `results/metrics_comparison.png`.

| Tingkat Noise (AWGN) | Metode | Rata-rata PSNR (dB) | Selisih PSNR vs Baseline | Rata-rata SSIM | Selisih SSIM vs Baseline | Processing Time (ms/citra, CPU) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **$\sigma = 15$** | Noisy Input | 24,80 | — | 0,5900 | — | — |
| | Gaussian Filter (Baseline) | 27,99 | 0,00 dB | 0,7851 | 0,0000 | **7,45 ms** |
| | **DnCNN (Model Utama)** | **34,14** | **+6,15 dB** | **0,9375** | **+0,1524** | 2.028,82 ms |
| **$\sigma = 25$** | Noisy Input | 20,48 | — | 0,4161 | — | — |
| | Gaussian Filter (Baseline) | 25,71 | 0,00 dB | 0,6927 | 0,0000 | **8,67 ms** |
| | **DnCNN (Model Utama)** | **31,14** | **+5,43 dB** | **0,8907** | **+0,1980** | 2.080,79 ms |
| **$\sigma = 50$** | Noisy Input | 14,91 | — | 0,2181 | — | — |
| | Gaussian Filter (Baseline) | 23,19 | 0,00 dB | 0,5620 | 0,0000 | **6,00 ms** |
| | **DnCNN (Model Utama)** | **26,92** | **+3,73 dB** | **0,7840** | **+0,2221** | 1.747,41 ms |

---

## 3. Analisis Hasil Eksperimen

### A. Perbandingan Kualitas Rekonstruksi (PSNR & SSIM)
1. **Keunggulan Konsisten DnCNN di Seluruh Tingkat Noise:** Pada seluruh skenario pengujian BSD68, DnCNN mengungguli Gaussian Filter secara signifikan dengan peningkatan **PSNR sebesar +3,73 dB hingga +6,15 dB** dan peningkatan **SSIM sebesar +0,1524 hingga +0,2221**.
2. **Efektivitas Residual Learning:** Dibandingkan citra noisy awal, DnCNN mampu mendongkrak PSNR sebesar **+9,34 dB** (pada $\sigma=15$), **+10,66 dB** (pada $\sigma=25$), hingga **+12,01 dB** (pada $\sigma=50$). Hal ini mengonfirmasi temuan Zhang et al. (2017) bahwa memprediksi peta noise residual $\mathcal{R}(y)$ lebih efektif memisahkan sinyal asli dari gangguan acak dibanding penyaringan spasial tetap.

### B. Pengaruh Variasi Tingkat Noise ($\sigma = 15, 25, 50$)
1. Seiring meningkatnya standar deviasi noise dari $\sigma = 15$ ke $\sigma = 50$, nilai PSNR dan SSIM kedua metode menurun karena tingkat kerusakan informasi piksel awal semakin parah (PSNR input turun dari 24,80 dB menjadi 14,91 dB).
2. **Pola Menarik pada SSIM:** Selisih keunggulan SSIM DnCNN terhadap Gaussian Filter justru **semakin besar pada tingkat noise lebih tinggi** (`+0,1524` di $\sigma=15$ → `+0,1980` di $\sigma=25$ → **`+0,2221` di $\sigma=50$**). Penyebabnya adalah Gaussian Filter memerlukan kernel yang semakin lebar (`7×7`) pada noise tinggi sehingga menyebabkan efek *over-smoothing* berat yang menghancurkan struktur dan tekstur, sedangkan DnCNN tetap mempertahankan kontur utama objek.

### C. Pemeriksaan Visual (Zoom Detail Tepi & Tekstur)
Berdasarkan hasil perbandingan visual pada `results/visual_comparison_sigma15.png`, `results/visual_comparison_sigma25.png`, dan `results/visual_comparison_sigma50.png` (sampel `test004.png` BSD68):
- **Gaussian Filter** mampu meredam bintik warna pada latar belakang, tetapi pada area *zoom-in* bulu leher burung terlihat jelas kehilangan ketajaman tepi (*blurring*) serta masih menyisakan bercak warna halus pada $\sigma=25$ dan $\sigma=50$.
- **DnCNN** menghilangkan bintik noise secara bersih sekaligus mempertahankan garis bulu, batas objek, dan tekstur batu secara tajam.

### D. Analisis Efisiensi Waktu (Processing Time & Trade-Off)
- **Gaussian Filter** sangat cepat pada CPU (**6,00 – 8,67 ms/citra**), karena hanya melakukan satu kali konvolusi spasial kernel tetap.
- **DnCNN** membutuhkan rata-rata **1.747 – 2.081 ms (~1,7 – 2,1 detik) per citra** pada CPU untuk resolusi penuh BSD68 (`481×321` piksel) karena melewati 20 lapisan konvolusi 64-channel.
- **Implikasi Praktis:** Terdapat *trade-off* yang jelas antara kecepatan eksekusi (Gaussian Filter) dan kualitas restorasi struktural (DnCNN). Pada aplikasi web **Streamlit**, waktu ~1–2 detik di CPU masih sangat nyaman untuk demo interaktif, terutama dengan optimasi `@st.cache_resource` dan pembatasan resolusi pratinjau.

---

## 4. Keterbatasan Eksperimen & Rekomendasi Lanjutan

1. **Domain Gap Noise Sintetis vs Dunia Nyata:** Evaluasi kuantitatif dilakukan pada AWGN sintetis agar *ground truth* tersedia untuk kalkulasi PSNR dan SSIM. Noise pada foto kamera dunia nyata bersifat lebih kompleks (terkait *signal-dependent shot noise* dan *ISP pipeline*), sesuai ulasan Guo et al. (2019 — CBDNet).
2. **Arah Pengembangan:** Untuk penelitian lanjutan dapat dieksplorasi pelatihan pada dataset foto nyata (mis. SIDD/DND), pendekatan *self-supervised* (Tan et al., 2024 — Noise2Variance), atau arsitektur berbasis Transformer untuk kondisi *low-light* (Chen et al., 2024 — LGIT).

---

## 5. Kesimpulan

Eksperimen komparatif terkontrol pada 68 citra BSD68 membuktikan bahwa **DnCNN secara signifikan mengungguli Gaussian Filter** dalam meningkatkan kualitas citra digital bernoise AWGN pada $\sigma = 15, 25,$ dan $50$, baik secara kuantitatif (**PSNR unggul +3,73 s.d. +6,15 dB**; **SSIM unggul +0,15 s.d. +0,22**) maupun secara visual (detail tepi & tekstur terjaga tanpa *over-smoothing*), dengan kompensasi waktu pemrosesan CPU yang lebih tinggi (~1,8–2,1 detik vs ~6–9 ms). Seluruh model, hasil evaluasi, dan antarmuka interaktif telah terintegrasi ke dalam aplikasi web **Streamlit (`app.py`)** yang siap didemokan pada Minggu 15–16.
