# Dataset — Oxford Flowers 102

## Sumber Resmi

Oxford Flowers 102 disediakan oleh Visual Geometry Group (VGG), University of Oxford.

Halaman resmi: https://www.robots.ox.ac.uk/~vgg/data/flowers/102/

## Berkas yang Dibutuhkan

Unduh berkas berikut dari halaman resmi:

1. `102flowers.tgz` — arsip kumpulan gambar bunga.
2. `imagelabels.mat` — label kategori untuk setiap gambar.
3. `setid.mat` — identitas pembagian data pelatihan, validasi, dan pengujian resmi.

Tautan unduhan:

- https://www.robots.ox.ac.uk/~vgg/data/flowers/102/102flowers.tgz
- https://www.robots.ox.ac.uk/~vgg/data/flowers/102/imagelabels.mat
- https://www.robots.ox.ac.uk/~vgg/data/flowers/102/setid.mat

## Informasi Dataset

- Jumlah kategori: 102.
- Jumlah seluruh gambar: 8.189.
- Halaman resmi menyebutkan terdapat 40 sampai 258 gambar pada setiap kategori.
- Label dan identitas pembagian data disediakan secara terpisah dalam berkas MATLAB berekstensi `.mat`.

## Rekomendasi Susunan Folder Lokal

Simpan data yang diunduh di komputer dan jangan memasukkan arsip dataset mentah ke dalam commit Git.

Contoh susunan folder lokal:

```text
dataset/
├── README.md
└── OxfordFlowers102/
    ├── jpg/
    ├── imagelabels.mat
    └── setid.mat
```

Susunan folder hasil ekstraksi dapat berbeda. Periksa isi arsip sebelum menentukan lokasi data pada notebook.

## Catatan Penting untuk Eksperimen

- Periksa jumlah gambar, jumlah label, distribusi kategori, dan keterbacaan gambar sebelum pelatihan.
- Pastikan identitas pembagian data yang disediakan sesuai dengan gambar yang digunakan.
- Jangan menganggap pembagian data resmi memiliki rasio 70/15/15.
- Jika membuat pembagian data baru, dokumentasikan metodenya dan gunakan pembagian yang sama untuk kedua model.
- Terapkan augmentasi gambar secara acak hanya pada data pelatihan, bukan pada data validasi atau pengujian.
- Hindari gambar duplikat atau gambar yang sangat mirip tersebar pada data pelatihan, validasi, dan pengujian.

## Sitasi dan Penggunaan

Cantumkan kredit dataset Oxford Flowers 102 dan tautan halaman resminya dalam laporan serta dokumentasi proyek. Periksa berkas petunjuk dan ketentuan penggunaan pada situs resmi sebelum mendistribusikan atau memublikasikan data.
