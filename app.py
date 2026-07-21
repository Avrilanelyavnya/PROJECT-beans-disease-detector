"""
=====================================================================
 WEB APP LOKAL - SISTEM CERDAS DETEKSI PENYAKIT DAUN KACANG
=====================================================================
Berdasarkan paper:
Singh, V., Chug, A., & Singh, A. P. (2023).
"Classification of Beans Leaf Diseases using Fine Tuned CNN Model."
Procedia Computer Science, 218, 348-356.

Fungsi: menerima upload foto daun kacang, lalu memprediksi kelasnya
menggunakan model MobileNetV2 hasil transfer learning (train_model.py).

Cara jalanin:
    1. pip install -r requirements.txt
    2. python train_model.py      (sekali saja, untuk hasilkan model)
    3. python app.py
    4. Buka browser -> http://127.0.0.1:5000
=====================================================================
"""

import os
import numpy as np
from flask import Flask, render_template, request, redirect, url_for, flash
from werkzeug.utils import secure_filename
import tensorflow as tf
from tensorflow.keras.preprocessing import image as keras_image

# ---------------------------------------------------------------
# KONFIGURASI APLIKASI
# ---------------------------------------------------------------
APP_ROOT = os.path.dirname(os.path.abspath(__file__))
UPLOAD_FOLDER = os.path.join(APP_ROOT, "static", "uploads")
MODEL_PATH = os.path.join(APP_ROOT, "model", "model_beans_mobilenetv2.keras")
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg"}
IMG_SIZE = 224

CLASS_NAMES = ["Angular Leaf Spot", "Bean Rust", "Healthy (Sehat)"]

# Informasi tambahan tiap kelas (biar hasilnya informatif, bukan cuma label)
CLASS_INFO = {
    "Angular Leaf Spot": {
        "deskripsi": (
            "Infeksi bakteri yang disebabkan oleh Pseudomonas syringae pv. "
            "Lochrymans. Ciri khas: bercak/lesi basah (water-soaked) yang "
            "dibatasi oleh urat daun."
        ),
        "saran": (
            "Buang dan musnahkan daun yang terinfeksi, hindari penyiraman dari "
            "atas (overhead irrigation), gunakan benih bebas patogen, dan "
            "rotasi tanaman."
        ),
        "level": "warning",
    },
    "Bean Rust": {
        "deskripsi": (
            "Disebabkan oleh jamur Uromyces appendiculatus, dapat menyerang "
            "seluruh bagian tanaman di atas tanah, ditandai bintik-bintik "
            "coklat kemerahan (pustul karat) pada permukaan daun."
        ),
        "saran": (
            "Aplikasikan fungisida yang sesuai, jaga jarak tanam agar sirkulasi "
            "udara baik, dan hindari kelembapan berlebih pada daun."
        ),
        "level": "danger",
    },
    "Healthy (Sehat)": {
        "deskripsi": "Daun dalam kondisi sehat, tidak menunjukkan gejala penyakit.",
        "saran": "Tetap lakukan monitoring rutin untuk deteksi dini.",
        "level": "success",
    },
}

app = Flask(__name__)
app.secret_key = "beans-disease-detector-secret"
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# ---------------------------------------------------------------
# MUAT MODEL SEKALI SAAT SERVER START
# ---------------------------------------------------------------
model = None
if os.path.exists(MODEL_PATH):
    print(">> Memuat model dari:", MODEL_PATH)
    model = tf.keras.models.load_model(MODEL_PATH)
    print(">> Model berhasil dimuat.")
else:
    print(">> PERINGATAN: model belum ditemukan.")
    print(">> Jalankan 'python train_model.py' terlebih dahulu.")


def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def predict_image(filepath):
    """Preprocessing gambar lalu menjalankan prediksi model."""
    img = keras_image.load_img(filepath, target_size=(IMG_SIZE, IMG_SIZE))
    img_array = keras_image.img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    predictions = model.predict(img_array)[0]
    predicted_idx = int(np.argmax(predictions))
    predicted_class = CLASS_NAMES[predicted_idx]
    confidence = float(predictions[predicted_idx]) * 100

    # Semua probabilitas kelas, buat ditampilkan sebagai bar chart di UI
    all_probs = {
        CLASS_NAMES[i]: round(float(predictions[i]) * 100, 2)
        for i in range(len(CLASS_NAMES))
    }

    return predicted_class, confidence, all_probs


# ---------------------------------------------------------------
# ROUTES
# ---------------------------------------------------------------
@app.route("/", methods=["GET"])
def index():
    return render_template("index.html", model_ready=(model is not None))


@app.route("/predict", methods=["POST"])
def predict():
    if model is None:
        flash("Model belum tersedia. Jalankan train_model.py terlebih dahulu.")
        return redirect(url_for("index"))

    if "file" not in request.files:
        flash("Tidak ada file yang diunggah.")
        return redirect(url_for("index"))

    file = request.files["file"]
    if file.filename == "":
        flash("Silakan pilih gambar daun kacang terlebih dahulu.")
        return redirect(url_for("index"))

    if file and allowed_file(file.filename):
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)
        file.save(filepath)

        predicted_class, confidence, all_probs = predict_image(filepath)
        info = CLASS_INFO[predicted_class]

        return render_template(
            "index.html",
            model_ready=True,
            image_path=url_for("static", filename=f"uploads/{filename}"),
            predicted_class=predicted_class,
            confidence=round(confidence, 2),
            all_probs=all_probs,
            deskripsi=info["deskripsi"],
            saran=info["saran"],
            level=info["level"],
        )
    else:
        flash("Format file tidak didukung. Gunakan PNG, JPG, atau JPEG.")
        return redirect(url_for("index"))


if __name__ == "__main__":
    app.run(debug=True, host="127.0.0.1", port=5000)
