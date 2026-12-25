# FlowerInsight AI

**FlowerInsight AI: Klasifikasi 102 Kategori Bunga Menggunakan ResNet50, MobileNetV2, dan Grad-CAM**

FlowerInsight AI adalah proyek klasifikasi citra berbasis web untuk mengidentifikasi 102 kategori bunga menggunakan dataset **Oxford Flowers 102**. Proyek membandingkan dua arsitektur deep learning, yaitu ResNet50 dan MobileNetV2, serta menyediakan visualisasi Explainable AI (XAI) menggunakan Grad-CAM pada model ResNet50.

## Gambaran Umum

| Komponen | Keterangan |
|---|---|
| Nama proyek | FlowerInsight AI |
| Jenis data | Citra/gambar |
| Dataset | Oxford Flowers 102 |
| Jumlah gambar | 8.189 |
| Jumlah kelas | 102 kategori bunga |
| Model | ResNet50 dan MobileNetV2 |
| Explainable AI | Grad-CAM (ResNet50) |
| Framework web | Flask |
| Antarmuka | HTML, CSS, dan JavaScript |

## Tujuan

- Mengembangkan sistem klasifikasi citra untuk 102 kategori bunga.
- Melatih dan membandingkan ResNet50 dengan MobileNetV2.
- Mengevaluasi model menggunakan accuracy, macro precision, macro recall, dan macro F1-score.
- Menampilkan tiga prediksi teratas dari masing-masing model.
- Menyediakan visualisasi Grad-CAM untuk membantu memahami area citra yang berkontribusi terhadap prediksi ResNet50.

## Dataset

Dataset yang digunakan adalah **Oxford Flowers 102**, disediakan oleh Visual Geometry Group (VGG), University of Oxford.

- Halaman resmi: https://www.robots.ox.ac.uk/~vgg/data/flowers/102/
- Arsip gambar: https://www.robots.ox.ac.uk/~vgg/data/flowers/102/102flowers.tgz
- Label gambar: https://www.robots.ox.ac.uk/~vgg/data/flowers/102/imagelabels.mat
- Pembagian data resmi: https://www.robots.ox.ac.uk/~vgg/data/flowers/102/setid.mat

Dataset berisi 8.189 gambar dalam 102 kategori. Pembagian resmi yang digunakan:

| Subset | Jumlah gambar |
|---|---:|
| Train | 1.020 |
| Validation | 1.020 |
| Test | 6.149 |
| **Total** | **8.189** |

Pemeriksaan dataset yang dilakukan pada tahap eksplorasi mencatat 8.189 gambar valid, tanpa gambar rusak atau hilang. Dataset tidak disertakan dalam repositori. Unduh dari sumber resmi dan siapkan sesuai struktur yang dibutuhkan skrip proyek.

## Struktur Proyek

```text
flowerinsight-ai/
├── app/
│   ├── app.py
│   ├── templates/
│   │   └── index.html
│   └── static/
│       └── uploads/
├── dataset/
│   └── OxfordFlowers102/
│       ├── jpg/
│       ├── imagelabels.mat
│       └── setid.mat
├── models/
│   ├── resnet50.keras
│   └── mobilenetv2.keras
├── notebooks/
│   └── 01_eksplorasi_data.ipynb
├── results/
├── src/
│   ├── common.py
│   ├── 01_eda.py
│   ├── 02_persiapan_data.py
│   ├── train_utils.py
│   ├── 03_latih_resnet50.py
│   ├── 04_latih_mobilenetv2.py
│   ├── 05_evaluasi.py
│   ├── 06_gradcam.py
│   └── gradcam_utils.py
├── requirements.txt
├── .gitignore
└── README.md
```

Catatan: folder dataset dan model berukuran besar dapat dikelola terpisah dari GitHub. Pastikan berkas dataset dan model tersedia secara lokal sebelum menjalankan aplikasi.

## Instalasi dan Menjalankan Aplikasi

1. Clone repositori:

   ```bash
   git clone https://github.com/kenirgi-data/flowerinsight-ai.git
   cd flowerinsight-ai
   ```

2. Buat virtual environment:

   ```bash
   python -m venv .venv
   ```

3. Aktifkan environment pada Windows PowerShell:

   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```

   Jika PowerShell memblokir aktivasi, jalankan Python dan pip melalui interpreter environment secara langsung.

4. Pasang dependensi:

   ```bash
   python -m pip install -r requirements.txt
   ```

5. Siapkan dataset Oxford Flowers 102 dan letakkan model terlatih pada folder `models/` dengan nama:
   - `resnet50.keras`
   - `mobilenetv2.keras`

6. Jalankan aplikasi Flask dari direktori utama proyek:

   ```bash
   python app/app.py
   ```

7. Buka alamat lokal yang ditampilkan Flask pada terminal, biasanya:

   ```text
   http://127.0.0.1:5000
   ```

Pastikan perintah dijalankan menggunakan environment Python yang telah memiliki TensorFlow dan seluruh dependensi pada `requirements.txt`.

## Model dan Hasil Evaluasi

Dua model dilatih dan dievaluasi pada pembagian data proyek yang sama. Berikut hasil evaluasi pada data test yang tercatat dari eksperimen:

| Metrik | ResNet50 | MobileNetV2 |
|---|---:|---:|
| Accuracy | **73,95%** | 63,44% |
| Macro Precision | **72,11%** | 62,39% |
| Macro Recall | **75,60%** | 64,76% |
| Macro F1-score | **72,19%** | 61,09% |

### Analisis hasil

Pada eksperimen ini, ResNet50 memperoleh nilai lebih tinggi daripada MobileNetV2 pada keempat metrik evaluasi. Selisih accuracy kedua model sekitar 10,51 poin persentase, sedangkan selisih macro F1-score sekitar 11,10 poin persentase.

Hasil tersebut menunjukkan bahwa ResNet50 memberikan performa klasifikasi yang lebih baik pada pengujian ini. Macro F1-score turut digunakan agar performa rata-rata pada seluruh kelas diperhatikan, bukan hanya kelas dengan jumlah sampel lebih banyak.

Angka di atas merupakan hasil eksperimen pada data test proyek ini, bukan jaminan bahwa performa akan sama pada semua gambar baru.

## Aplikasi Web

Aplikasi Flask menyediakan alur penggunaan berikut:

1. Pengguna mengunggah gambar bunga.
2. Aplikasi memproses gambar untuk inferensi.
3. ResNet50 dan MobileNetV2 menghasilkan prediksi kategori.
4. Dashboard menampilkan tiga prediksi teratas beserta confidence masing-masing model.
5. Dashboard menampilkan visualisasi Grad-CAM dari ResNet50.

Aplikasi telah diuji secara lokal menggunakan lebih dari satu gambar masukan. Kedua model menampilkan hasil prediksi dan visualisasi Grad-CAM berhasil dihasilkan pada pengujian yang dilakukan. Pengujian lokal ini tidak sama dengan deployment publik; tautan demo online akan dicantumkan setelah deployment selesai.

## Explainable AI: Grad-CAM

Grad-CAM (*Gradient-weighted Class Activation Mapping*) digunakan untuk memvisualisasikan area citra yang berkontribusi terhadap prediksi kelas oleh ResNet50. Area dengan aktivasi lebih tinggi ditampilkan dengan warna hangat seperti merah dan kuning, sedangkan aktivasi lebih rendah ditampilkan dengan warna dingin seperti biru.

Visualisasi ini membantu analisis perilaku model, tetapi tidak dapat dianggap sebagai bukti bahwa model memahami objek seperti manusia. Pada implementasi proyek ini, Grad-CAM diterapkan pada ResNet50.

## Teknologi

- Python
- TensorFlow / Keras
- NumPy, Pandas, SciPy
- scikit-learn
- Matplotlib dan OpenCV
- Flask
- HTML, CSS, dan JavaScript

## Status Proyek

- [x] Eksplorasi dan pemeriksaan dataset
- [x] Persiapan pembagian data
- [x] Pelatihan ResNet50
- [x] Pelatihan MobileNetV2
- [x] Evaluasi dan perbandingan model
- [x] Pembuatan Grad-CAM
- [x] Integrasi prediksi dua model pada aplikasi Flask
- [x] Pengujian lokal menggunakan gambar masukan
- [ ] Finalisasi dokumentasi dan bukti hasil
- [ ] Deployment aplikasi ke layanan hosting
- [ ] Menambahkan tautan demo publik

## Referensi Dataset

Nilsback, M.-E., & Zisserman, A. (2008). *Automated flower classification over a large number of classes*. Visual Geometry Group, University of Oxford. Dataset: Oxford Flowers 102. https://www.robots.ox.ac.uk/~vgg/data/flowers/102/

---

Proyek ini dikembangkan untuk keperluan pembelajaran dan Ujian Akhir Praktikum.
