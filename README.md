# Ship Type Classification

Klasifikasi jenis kapal berbasis citra menggunakan MobileNetV2 dan ResNet50, dilengkapi Grad-CAM, dalam aplikasi web Flask.

Proyek Ujian Akhir Praktikum Machine Learning, Laboratorium Informatika, Universitas Muhammadiyah Malang.

## Live Demo

_Belum tersedia. Link ditambahkan setelah deploy._

## 1. Deskripsi Proyek

### Latar Belakang

Jenis kapal merupakan informasi dasar dalam pemantauan pelabuhan dan lalu lintas laut. Mengenali jenis kapal dari foto secara manual memakan waktu jika jumlah gambarnya banyak. Deep learning dapat membantu mengenalinya secara otomatis.

### Tujuan

- Mengklasifikasikan foto kapal ke dalam lima jenis: Cargo, Military, Carrier, Cruise, dan Tankers.
- Membandingkan dua model, MobileNetV2 dan ResNet50, dari sisi akurasi, ukuran, dan kecepatan.
- Menyediakan aplikasi web yang menampilkan prediksi beserta area gambar yang memengaruhinya.

### Fitur

- **Classify:** upload foto, pilih satu model atau keduanya, lihat probabilitas tiap kelas dan heatmap Grad-CAM.
- **Performance:** metrik, kurva training, hasil eksperimen, dan efisiensi model.
- **Error analysis:** confusion matrix interaktif, daftar gambar yang salah, dan ekspor CSV.

## 2. Instalasi dan Menjalankan

Kebutuhan: Python 3.13 dan [PDM](https://pdm-project.org).

```bash
git clone https://github.com/diibul/UAP-SEMESTER-7.git
cd UAP-SEMESTER-7
pdm install
pdm run flask --app app.main run
```

Buka `http://127.0.0.1:5000`. File model sudah ada di folder `models/`.

Tanpa PDM:

```bash
pip install -r requirements.txt
flask --app app.main run
```

Menjalankan test:

```bash
pdm run python -m unittest
```

## 3. Dataset

Sumber: [Game of Deep Learning: Ship datasets (Kaggle)](https://www.kaggle.com/datasets/arpitjain007/game-of-deep-learning-ship-datasets)

Dataset berisi 8.932 gambar, 6.252 di antaranya berlabel. Hanya gambar berlabel yang dipakai. Tidak ditemukan gambar rusak, dan 2 duplikat persis dihapus sehingga tersisa 6.250 gambar.

| Kelas | Train | Validation | Test |
|---|---:|---:|---:|
| Cargo | 1.484 | 318 | 318 |
| Military | 816 | 174 | 175 |
| Carrier | 641 | 138 | 137 |
| Cruise | 582 | 125 | 125 |
| Tankers | 852 | 182 | 183 |
| **Total** | **4.375** | **937** | **938** |

Pembagian 70/15/15 dilakukan secara stratified dengan seed 42. "Carrier" pada dataset ini berarti kapal pengangkut kendaraan, bukan kapal induk.

![Distribusi kelas](docs/class_distribution.png)

### Preprocessing

- Semua gambar dibaca sebagai 3 channel dan diubah ukurannya menjadi 224×224.
- MobileNetV2: piksel diskalakan ke rentang -1 sampai 1.
- ResNet50: RGB diubah ke BGR, lalu dikurangi rata-rata ImageNet.
- Augmentation hanya pada data train: flip horizontal, rotasi (0,05), zoom (0,1), dan kontras (0,1).
- Class weight untuk menangani ketidakseimbangan: 0,590 / 1,072 / 1,365 / 1,503 / 1,027 (urutan sesuai tabel).

## 4. Model

Kedua model memakai transfer learning dengan bobot ImageNet:

```text
Base model -> GlobalAveragePooling2D -> Dropout -> Dense(5, softmax)
```

- **MobileNetV2:** arsitektur ringan, sekitar 2,3 juta parameter.
- **ResNet50:** arsitektur lebih dalam dengan residual connection, sekitar 23,6 juta parameter.

### Training

1. **Base dibekukan:** hanya lapisan klasifikasi yang dilatih (Adam, learning rate 1e-3, maksimal 8 epoch).
2. **Fine-tuning:** 30 atau 60 layer terakhir dibuka (maksimal 12 epoch). BatchNormalization tetap dibekukan.

Batch size 32, loss sparse categorical crossentropy, EarlyStopping pada `val_loss` dengan bobot terbaik dikembalikan, dan ReduceLROnPlateau. Training dilakukan di Google Colab (GPU T4).

### Eksperimen (dipilih berdasarkan validation macro F1)

| Model | Eksperimen | Dropout | Layer dibuka | Learning rate | Val. accuracy | Val. macro F1 |
|---|---|---:|---:|---:|---:|---:|
| MobileNetV2 | **Higher learning rate (dipilih)** | 0,2 | 30 | 1e-4 | 0,9029 | **0,9142** |
| MobileNetV2 | Deeper unfreeze | 0,2 | 60 | 1e-5 | 0,8997 | 0,9106 |
| MobileNetV2 | Higher dropout | 0,4 | 30 | 1e-5 | 0,8879 | 0,9005 |
| MobileNetV2 | Baseline | 0,2 | 30 | 1e-5 | 0,8858 | 0,8981 |
| MobileNetV2 | Frozen base | 0,2 | 0 | 1e-3 | 0,8517 | 0,8672 |
| MobileNetV2 | Frozen base | 0,4 | 0 | 1e-3 | 0,8474 | 0,8636 |
| ResNet50 | **Higher dropout (dipilih)** | 0,4 | 30 | 1e-5 | 0,9093 | **0,9189** |
| ResNet50 | Baseline | 0,2 | 30 | 1e-5 | 0,9061 | 0,9156 |
| ResNet50 | Deeper unfreeze | 0,2 | 60 | 1e-5 | 0,8997 | 0,9102 |
| ResNet50 | Higher learning rate | 0,2 | 30 | 1e-4 | 0,8890 | 0,9014 |
| ResNet50 | Frozen base | 0,2 | 0 | 1e-3 | 0,8538 | 0,8660 |
| ResNet50 | Frozen base | 0,4 | 0 | 1e-3 | 0,8442 | 0,8566 |

![Kurva training](docs/training_curves.png)

## 5. Hasil dan Analisis

### Metrik pada Test Set (938 gambar)

| Metrik | MobileNetV2 | ResNet50 |
|---|---:|---:|
| Accuracy | **0,9158** | 0,9041 |
| Precision (macro) | **0,9235** | 0,9093 |
| Recall (macro) | **0,9254** | 0,9165 |
| F1-score (macro) | **0,9239** | 0,9121 |
| F1-score (weighted) | **0,9162** | 0,9045 |

### F1-score per Kelas

| Kelas | MobileNetV2 | ResNet50 |
|---|---:|---:|
| Cargo | 0,8974 | 0,8874 |
| Military | 0,9718 | 0,9609 |
| Carrier | 0,9585 | 0,9552 |
| Cruise | 0,9528 | 0,9370 |
| Tankers | 0,8391 | 0,8198 |

![F1 per kelas](docs/per_class_f1.png)

![Confusion matrix](docs/confusion_matrices.png)

### Efisiensi (TensorFlow Lite, CPU Google Colab)

| Model dan varian | Ukuran | Waktu prediksi | Dipakai di aplikasi |
|---|---:|---:|:---:|
| MobileNetV2 float32 | 8,9 MB | 11,6 ms | Ya |
| MobileNetV2 dynamic | 2,5 MB | 12,7 ms | |
| ResNet50 float32 | 94,0 MB | 164,5 ms | |
| ResNet50 dynamic | 24,0 MB | 193,9 ms | Ya |

Prediksi versi float32 identik dengan model Keras pada test set. ResNet50 dynamic sama pada 99,36% gambar, dengan accuracy dan macro F1 yang tidak berubah.

### Analisis

- Fine-tuning menaikkan validation macro F1 dari sekitar 0,86 menjadi 0,91 pada kedua model.
- Di test set, MobileNetV2 benar pada 859 gambar dan ResNet50 pada 848 gambar. Selisihnya kecil, dan di validation justru ResNet50 yang sedikit lebih tinggi, sehingga akurasi keduanya dapat dianggap berdekatan.
- MobileNetV2 jauh lebih ringan dan cepat, sehingga menjadi model default di aplikasi.
- Tankers adalah kelas terlemah. Kesalahan terbanyak adalah Cargo diprediksi Tankers (33 pada MobileNetV2, 38 pada ResNet50) dan sebaliknya (22 dan 18).

### Explainability

Heatmap dihitung dari feature map terakhir dan bobot lapisan Dense. Pada arsitektur GlobalAveragePooling + Dense, hasilnya setara dengan Grad-CAM terhadap logit. Pada 20 gambar uji per model, selisih maksimumnya sekitar 3×10⁻⁷.

![Contoh Grad-CAM](app/static/img/gradcam_examples.png)

## Keterbatasan

- Model hanya mengenal lima kelas. Gambar lain tetap dimasukkan ke salah satunya.
- Akurasi training mencapai sekitar 98% sementara validation sekitar 91%, sehingga masih ada overfitting.
- Hanya duplikat yang persis sama yang dihapus. Gambar yang sekadar mirip tidak diperiksa.
- Gambar diubah ke 224×224 tanpa mempertahankan rasio aspek.
- Sebagian prediksi dipengaruhi latar belakang, terlihat dari heatmap.

## Struktur Proyek

```text
app/         aplikasi Flask (inference, diagnostics, templates, static)
models/      model TensorFlow Lite dan bobot lapisan klasifikasi
notebooks/   preprocessing, training, evaluasi, dan ekspor aset
tests/       unit test
docs/        grafik untuk dokumentasi
```
