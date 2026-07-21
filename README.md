# 🌱 Sistem Cerdas Deteksi Penyakit Daun Kacang (Beans Leaf Disease Detector)

Web app lokal sederhana untuk mendeteksi penyakit daun kacang, dibuat berdasarkan paper:

> Singh, V., Chug, A., & Singh, A. P. (2023). *Classification of Beans Leaf Diseases using Fine Tuned CNN Model.* Procedia Computer Science, 218, 348–356.

Model mengklasifikasikan gambar daun kacang ke dalam 3 kelas:
- **Angular Leaf Spot** (penyakit bercak sudut, disebabkan bakteri *Pseudomonas syringae*)
- **Bean Rust** (penyakit karat, disebabkan jamur *Uromyces appendiculatus*)
- **Healthy** (sehat)

## Struktur Project

```
beans-disease-detector/
├── app.py                 # Flask web app (server lokal)
├── train_model.py         # Script training model (transfer learning MobileNetV2)
├── requirements.txt       # Daftar dependency Python
├── model/                 # Tempat model hasil training disimpan (.keras)
├── templates/
│   └── index.html         # Halaman utama web app
└── static/
    ├── style.css
    └── uploads/            # Folder penyimpanan gambar yang diunggah user
```

## Cara Menjalankan

### 1. Install dependency
```bash
cd beans-disease-detector
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # Mac/Linux

pip install -r requirements.txt
```

### 2. Training model (dijalankan sekali saja)
```bash
python train_model.py
```
Script ini akan:
- Otomatis mengunduh dataset **"beans"** (1295 gambar, split 1034/133/128 — persis sama dengan pembagian 80:10:10 di paper) dari **Hugging Face Hub** (`AI-Lab-Makerere/beans`)
- Melakukan transfer learning dengan **MobileNetV2** (pretrained ImageNet, base model di-*freeze*)
- Training dengan hyperparameter sesuai paper: learning rate 0.001, batch size 32, epochs 25, dropout 0.3, optimizer **Adam** (kombinasi MobileNetV2+Adam meraih val-accuracy tertinggi pada eksperimen kami, 92.72% — lihat notebook eksperimen & laporan Bab IV)
- Menyimpan model terbaik ke `model/model_beans_mobilenetv2.keras`
- Menyimpan grafik akurasi & loss ke `model/training_history.png`

Training pertama kali butuh koneksi internet (untuk unduh dataset & bobot ImageNet). Kalau ada GPU, training akan jauh lebih cepat; kalau tidak ada, tetap bisa jalan di CPU tapi lebih lama.

> **Catatan:** dataset ini awalnya diakses lewat `tensorflow_datasets`, tapi sumber aslinya di Google Cloud Storage (`storage.googleapis.com/ibeans`) sudah lama tidak bisa diakses publik (error 403, karena akun billing project Google-nya dinonaktifkan — ini masalah yang dilaporkan banyak pengguna lain, bukan masalah di komputer kamu). Karena itu, script ini memakai mirror dataset yang sama persis dari Hugging Face Hub.

### 3. Jalankan web app
```bash
python app.py
```
Lalu buka browser ke:
```
http://127.0.0.1:5000
```

Upload foto daun kacang (format PNG/JPG/JPEG), klik **"Deteksi Sekarang"**, dan sistem akan menampilkan:
- Kelas yang terdeteksi (Angular Leaf Spot / Bean Rust / Healthy)
- Tingkat keyakinan (confidence) dalam persen
- Probabilitas untuk masing-masing kelas (bar chart)
- Deskripsi penyakit dan saran penanganan

## Catatan Teknis

- Ukuran input gambar di-*resize* ke **224×224×3** (sama seperti paper)
- Base model MobileNetV2 dibekukan (*frozen*) — hanya classification head (GlobalAveragePooling2D → Dense(256, relu) → Dropout(0.3) → Dense(3, softmax)) yang dilatih, sesuai pendekatan transfer learning di paper dan notebook eksperimen
- Bisa dikembangkan lebih lanjut dengan *fine-tuning* (unfreeze beberapa layer terakhir MobileNetV2) untuk akurasi lebih tinggi, atau ganti base model ke EfficientNetB6 (akurasi tertinggi di paper: 91.74%) jika tersedia resource komputasi lebih besar

## Referensi Dataset

Dataset "beans" dikumpulkan oleh Makerere AI Lab, dilabeli oleh pakar dari Uganda's National Crops Resources Research Institute (NaCRRI). Diambil melalui Hugging Face Hub: `AI-Lab-Makerere/beans` (https://huggingface.co/datasets/AI-Lab-Makerere/beans). Repo GitHub resmi (deskripsi & lisensi): `AI-Lab-Makerere/ibean`.
