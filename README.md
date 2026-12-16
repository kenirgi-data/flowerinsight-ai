# FlowerInsight AI

**Klasifikasi Bunga Cerdas Menggunakan ResNet50, MobileNetV2, dan Grad-CAM**

FlowerInsight AI adalah proyek klasifikasi gambar berbasis web untuk mengenali kategori bunga menggunakan dataset **Oxford Flowers 102**. Proyek ini dikembangkan untuk memenuhi tugas Ujian Akhir Praktikum/Machine Learning.

## Gambaran Umum Proyek

| Komponen | Keterangan |
|---|---|
| Nama proyek | FlowerInsight AI |
| Tema | Alam — Flora dan Keanekaragaman Hayati |
| Jenis data | Citra/Gambar |
| Dataset | Oxford Flowers 102 |
| Kelas target | 102 kategori bunga |
| Model deep learning | ResNet50 dan MobileNetV2 |
| Metode penjelasan model | Grad-CAM |
| Kerangka kerja aplikasi web | Flask |

## Tujuan Proyek

- Membangun model klasifikasi gambar untuk mengenali 102 kategori bunga.
- Melatih dan mengevaluasi ResNet50 serta MobileNetV2 dengan pengaturan eksperimen yang konsisten.
- Membandingkan kinerja kedua model menggunakan metrik klasifikasi yang relevan.
- Menampilkan penjelasan visual prediksi menggunakan Grad-CAM.
- Mengembangkan aplikasi web responsif untuk mengunggah gambar dan memperoleh prediksi.

## Dataset

Proyek ini menggunakan dataset Oxford Flowers 102 yang disediakan oleh Visual Geometry Group (VGG), University of Oxford.

- Halaman resmi dataset: https://www.robots.ox.ac.uk/~vgg/data/flowers/102/
- Arsip gambar: https://www.robots.ox.ac.uk/~vgg/data/flowers/102/102flowers.tgz
- Label gambar: https://www.robots.ox.ac.uk/~vgg/data/flowers/102/imagelabels.mat
- Pembagian data resmi: https://www.robots.ox.ac.uk/~vgg/data/flowers/102/setid.mat

Dataset ini memiliki 102 kategori bunga dan 8.189 gambar. Arsip gambar tidak disertakan di repositori. Unduh data dari sumber resmi dan ikuti petunjuk pada [dataset/README.md](dataset/README.md).

## Struktur Repositori

```text
flowerinsight-ai/
├── app/                  # Aplikasi Flask
├── dataset/              # Petunjuk dan dokumentasi dataset
├── models/               # Berkas model hasil pelatihan
├── notebooks/            # Eksplorasi, prapemrosesan, dan eksperimen
├── results/              # Hasil evaluasi dan visualisasi
├── docs/                 # Dokumentasi proyek
├── requirements.txt      # Daftar pustaka Python
├── .gitignore            # Daftar berkas yang diabaikan Git
└── README.md             # Dokumentasi utama proyek
```

## Instalasi

Disarankan menggunakan Python versi 3.10 atau lebih baru.

1. Salin repositori ini ke komputer:
   ```bash
   git clone https://github.com/kenirgi-data/flowerinsight-ai.git
   cd flowerinsight-ai
   ```

2. Buat dan aktifkan lingkungan virtual:
   ```bash
   python -m venv .venv
   ```

   Windows:
   ```powershell
   .venv\\Scripts\\Activate.ps1
   ```

   macOS/Linux:
   ```bash
   source .venv/bin/activate
   ```

3. Pasang pustaka yang dibutuhkan:
   ```bash
   pip install -r requirements.txt
   ```

4. Unduh dan siapkan dataset sesuai petunjuk pada [dataset/README.md](dataset/README.md).

Notebook pelatihan dan aplikasi Flask akan ditambahkan seiring proses pengembangan.

## Model dan Evaluasi

Model yang direncanakan untuk dibandingkan:

- **ResNet50** — jaringan saraf konvolusional dalam yang menggunakan koneksi residual.
- **MobileNetV2** — jaringan saraf konvolusional yang dirancang agar lebih ringan dan efisien saat melakukan prediksi.

Kedua model akan dievaluasi menggunakan pembagian data dan prosedur evaluasi yang sama. Metrik yang direncanakan meliputi akurasi, presisi, recall, macro F1-score, confusion matrix, dan waktu inferensi. Nilai hasil eksperimen sebenarnya akan dicantumkan setelah pelatihan selesai. Pada tahap awal ini belum ada klaim hasil kinerja model.

## Kecerdasan Buatan yang Dapat Dijelaskan (XAI)

Grad-CAM direncanakan untuk menampilkan bagian gambar yang berkontribusi terhadap prediksi model. Visualisasi akan ditambahkan setelah model selesai dilatih dan terintegrasi dengan aplikasi.

## Aplikasi Web

Aplikasi berbasis Flask direncanakan memiliki fitur:

- Unggah gambar dan prediksi kategori bunga.
- Menampilkan tiga prediksi teratas beserta nilai keyakinannya.
- Membandingkan hasil ResNet50 dan MobileNetV2.
- Menampilkan visualisasi Grad-CAM.
- Menyediakan riwayat prediksi dan visualisasi evaluasi model.

## Hasil Eksperimen

Grafik pelatihan, tabel metrik, confusion matrix, dan contoh visualisasi Grad-CAM akan ditambahkan ke folder `results/` setelah eksperimen benar-benar dijalankan.

## Tautan Demo

**Belum tersedia.** Tautan aplikasi dapat dicantumkan di bagian ini setelah proses penerapan aplikasi (deployment) selesai.

## Status Pengembangan

Repositori ini masih dalam tahap persiapan awal. Pemeriksaan dataset, prapemrosesan, pelatihan model, evaluasi, Grad-CAM, dan penerapan aplikasi Flask masih perlu dikerjakan.

## Sumber Dataset

Dataset Oxford Flowers 102 disediakan oleh Visual Geometry Group (VGG), University of Oxford. Silakan merujuk halaman resmi dataset dan dokumentasi yang menyertainya untuk informasi serta ketentuan penggunaan.
