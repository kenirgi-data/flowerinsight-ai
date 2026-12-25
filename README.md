# FlowerInsight AI

**FlowerInsight AI: Klasifikasi 102 Kategori Bunga Menggunakan ResNet50, MobileNetV2, dan Grad-CAM**

FlowerInsight AI adalah aplikasi web berbasis *deep learning* untuk mengklasifikasikan gambar bunga ke dalam 102 kategori menggunakan dataset **Oxford Flowers 102**. Proyek ini membandingkan dua arsitektur, yaitu ResNet50 dan MobileNetV2, serta menyediakan visualisasi *Explainable AI* (XAI) menggunakan Grad-CAM pada ResNet50.

## Live Demo

**Aplikasi online:** https://flowerinsight-ai.streamlit.app

Aplikasi dipublikasikan menggunakan Streamlit Community Cloud.

## Gambaran Umum

| Komponen | Keterangan |
|---|---|
| Nama proyek | FlowerInsight AI |
| Jenis data | Citra/gambar |
| Dataset | Oxford Flowers 102 |
| Jumlah gambar | 8.189 |
| Jumlah kelas | 102 kategori bunga |
| Model | ResNet50 dan MobileNetV2 |
| Explainable AI | Grad-CAM pada ResNet50 |
| Framework aplikasi utama | Streamlit |
| Hosting | Streamlit Community Cloud |
| Penyimpanan model | Hugging Face |

## Tujuan

- Mengembangkan aplikasi klasifikasi citra untuk 102 kategori bunga.
- Mengimplementasikan dan membandingkan model ResNet50 dan MobileNetV2.
- Mengevaluasi performa model menggunakan accuracy, macro precision, macro recall, dan macro F1-score.
- Menampilkan tiga prediksi teratas dari masing-masing model.
- Menyediakan visualisasi Grad-CAM untuk membantu melihat area citra yang berkontribusi terhadap prediksi ResNet50.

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

Dataset digunakan dalam proses eksperimen dan pelatihan model. Dataset tidak perlu diunggah ke repositori GitHub untuk menjalankan aplikasi inferensi.

## Model

### ResNet50

ResNet50 merupakan arsitektur CNN dengan *residual connections* yang membantu proses pembelajaran jaringan yang dalam. Dalam proyek ini, ResNet50 digunakan untuk klasifikasi gambar bunga dan sebagai model yang divisualisasikan menggunakan Grad-CAM.

### MobileNetV2

MobileNetV2 merupakan arsitektur CNN yang dirancang agar lebih efisien dari sisi komputasi dan ukuran model. Model ini digunakan sebagai pembanding ResNet50 pada tugas klasifikasi yang sama.

### Penyimpanan model

File model terlatih disimpan di Hugging Face:

https://huggingface.co/Kenirgi/flowerinsight-models

Aplikasi Streamlit mengunduh model yang dibutuhkan dari repositori tersebut menggunakan `huggingface_hub`. Dengan demikian, file model tidak harus disimpan langsung di repository GitHub aplikasi.

## Hasil Evaluasi dan Analisis

Berikut hasil evaluasi model pada eksperimen proyek:

| Metrik | ResNet50 | MobileNetV2 |
|---|---:|---:|
| Accuracy | **73,95%** | 63,44% |
| Macro Precision | **72,11%** | 62,39% |
| Macro Recall | **75,60%** | 64,76% |
| Macro F1-score | **72,19%** | 61,09% |

Berdasarkan hasil tersebut, ResNet50 memperoleh nilai lebih tinggi dibandingkan MobileNetV2 pada keempat metrik evaluasi. Selisih accuracy kedua model sekitar 10,51 poin persentase, sedangkan selisih macro F1-score sekitar 11,10 poin persentase.

Hasil ini menunjukkan bahwa ResNet50 memberikan performa klasifikasi yang lebih baik pada eksperimen ini. Macro F1-score digunakan untuk memperhatikan performa rata-rata antar kelas, sehingga evaluasi tidak hanya berfokus pada kelas dengan jumlah sampel lebih banyak. Nilai tersebut merupakan hasil eksperimen pada dataset proyek dan bukan jaminan performa untuk semua gambar baru.

## Fitur Aplikasi Web

1. Pengguna mengunggah gambar bunga dalam format JPG, JPEG, atau PNG.
2. Aplikasi memproses gambar sebelum inferensi.
3. ResNet50 dan MobileNetV2 menghasilkan prediksi.
4. Aplikasi menampilkan tiga prediksi teratas beserta nilai confidence dari masing-masing model.
5. Aplikasi menampilkan visualisasi Grad-CAM dari ResNet50.

Model menghasilkan prediksi berdasarkan 102 kelas pada dataset. Grad-CAM membantu memperlihatkan area gambar yang berkontribusi terhadap prediksi, tetapi visualisasi tersebut bukan bukti bahwa model memahami objek seperti manusia.

## Teknologi yang Digunakan

- Python
- Streamlit
- TensorFlow / Keras
- NumPy
- Matplotlib
- Pillow
- OpenCV
- Hugging Face Hub
- Git dan GitHub

## Instalasi dan Menjalankan Aplikasi Secara Lokal

### 1. Clone repository

```bash
git clone https://github.com/kenirgi-data/flowerinsight-ai.git
cd flowerinsight-ai
```

### 2. Buat virtual environment (opsional, tetapi disarankan)

```bash
python -m venv .venv
```

Aktifkan pada Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 3. Instal dependensi

```bash
python -m pip install -r requirements.txt
```

### 4. Jalankan aplikasi Streamlit

```bash
python -m streamlit run streamlit_app.py
```

### 5. Buka aplikasi

Setelah server berjalan, buka alamat lokal yang ditampilkan di terminal, biasanya:

```text
http://localhost:8501
```

Pada proses pertama, aplikasi memerlukan koneksi internet untuk mengunduh model dari Hugging Face. Pastikan dependensi telah terpasang dan koneksi internet tersedia.

## Deployment

Aplikasi dipublikasikan melalui **Streamlit Community Cloud** dan menggunakan file utama `streamlit_app.py pada branch `main`.

- Live demo: https://flowerinsight-ai.streamlit.app
- GitHub: https://github.com/kenirgi-data/flowerinsight-ai
- Model: https://huggingface.co/Kenirgi/flowerinsight-models

## Struktur Proyek

```text
flowerinsight-ai/
├── app/
│   ├── app.py
│   ├── templates/
│   └── static/
├── models/
├── notebooks/
├── results/
├── src/
├── streamlit_app.py
├── requirements.txt
├── .gitignore
└── README.md
```

Catatan: struktur di atas merupakan gambaran direktori utama. File model diunduh dari Hugging Face saat aplikasi dijalankan, sedangkan dataset digunakan untuk eksperimen dan tidak perlu disertakan untuk inferensi aplikasi.

## Status Proyek

- [x] Menentukan topik dan dataset Oxford Flowers 102
- [x] Menyiapkan dataset dan pembagian data eksperimen
- [x] Melatih model ResNet50
- [x] Melatih model MobileNetV2
- [x] Mengevaluasi dan membandingkan kedua model
- [x] Mengimplementasikan Grad-CAM pada ResNet50
- [x] Mengembangkan aplikasi web Streamlit
- [x] Menyimpan model di Hugging Face
- [x] Mempublikasikan aplikasi di Streamlit Community Cloud
- [ ] Pengujian akhir seluruh fitur pada live demo
- [ ] Finalisasi bukti hasil dan demonstrasi kepada asisten

## Referensi Dataset

Nilsback, M.-E., & Zisserman, A. (2008). *Automated flower classification over a large number of classes*. Visual Geometry Group, University of Oxford. Dataset Oxford Flowers 102. https://www.robots.ox.ac.uk/~vgg/data/flowers/102/

---

Proyek ini dikembangkan untuk keperluan pembelajaran dan Ujian Akhir Praktikum.
