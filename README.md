# FlowerInsight AI

**Klasifikasi 102 Kategori Bunga Menggunakan ResNet50, MobileNetV2, dan Grad-CAM**

Paket ini adalah kerangka proyek berisi kode Python yang disusun bertahap. Jalankan dari folder utama `flowerinsight-ai`.

## 1. Penempatan dataset

Salin isi dataset yang sudah diunduh ke:

```text
dataset/OxfordFlowers102/
├── jpg/
├── imagelabels.mat
└── setid.mat
```

Pastikan `jpg` berisi `image_00001.jpg` sampai `image_08189.jpg`.

## 2. Persiapan lingkungan

Gunakan lingkungan Python yang kompatibel dengan versi TensorFlow yang tersedia pada komputer. Buat lingkungan virtual:

```powershell
py -3.11 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Jika komputer hanya memiliki Python 3.14, periksa dahulu ketersediaan wheel TensorFlow untuk Windows dan versi Python tersebut. Bila instalasi gagal, gunakan Python 3.11 atau lingkungan Linux/WSL yang didukung. Jangan memasang paket secara acak ke instalasi Python utama.

## 3. Urutan menjalankan

Dari terminal VS Code pada folder utama:

```powershell
python src/01_eda.py
python src/02_persiapan_data.py
python src/03_latih_resnet50.py
python src/04_latih_mobilenetv2.py
python src/05_evaluasi.py
```

Pelatihan deep learning dapat memerlukan waktu dan memori besar. Mulai dengan `EPOCHS=2` untuk uji alur, lalu tingkatkan setelah pipeline berhasil. Jangan mengklaim hasil uji singkat sebagai hasil final.

## 4. Aplikasi web

Setelah kedua model tersimpan di `models/`, jalankan:

```powershell
python app/app.py
```

Buka alamat lokal yang ditampilkan Flask. Aplikasi memerlukan model ResNet50 dan MobileNetV2 hasil pelatihan.

## 5. Struktur proyek

- `src/01_eda.py`: pemeriksaan gambar, label, pembagian resmi, distribusi kelas, dan contoh gambar.
- `src/02_persiapan_data.py`: membuat berkas manifest pembagian data yang dapat digunakan ulang.
- `src/03_latih_resnet50.py`: pelatihan ResNet50.
- `src/04_latih_mobilenetv2.py`: pelatihan MobileNetV2.
- `src/05_evaluasi.py`: evaluasi kedua model.
- `src/06_gradcam.py`: menghasilkan visualisasi Grad-CAM untuk ResNet50.
- `app/app.py`: aplikasi prediksi Flask.

## 6. Catatan metodologi

- Pembagian resmi Oxford Flowers 102 digunakan: train 1.020, validation 1.020, test 6.149.
- Label pada `imagelabels.mat` bernilai 1–102; kode mengubahnya menjadi indeks 0–101 untuk model.
- Augmentasi hanya diterapkan pada data pelatihan.
- Validation digunakan untuk pemantauan pelatihan; test hanya digunakan untuk evaluasi akhir.
- Hasil metrik harus berasal dari eksekusi aktual. Tidak ada angka performa yang disediakan atau direkayasa dalam paket ini.
- Nama kelas yang ditampilkan aplikasi menggunakan `Kategori 1` sampai `Kategori 102` agar tidak ada pemetaan nama bunga yang keliru. Nama resmi kelas dapat ditambahkan setelah diverifikasi dari sumber dataset.
