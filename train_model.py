"""
=====================================================================
 TRAINING MODEL - DETEKSI PENYAKIT DAUN KACANG (BEANS LEAF DISEASE)
=====================================================================
Berdasarkan paper:
Singh, V., Chug, A., & Singh, A. P. (2023).
"Classification of Beans Leaf Diseases using Fine Tuned CNN Model."
Procedia Computer Science, 218, 348-356.

Metodologi yang direplikasi dari paper:
- Dataset: Beans Leaf Image Dataset (1295 gambar, 3 kelas)
  -> Angular Leaf Spot (432), Bean Rust (436), Healthy (427)
- Split dataset: 80:10:10 (train:test:validation)
- Ukuran gambar di-downscale ke 224x224x3
- Model: MobileNetV2 (pretrained ImageNet) - transfer learning
- Hyperparameter: learning rate 0.001, batch size 32, epochs 25, dropout 0.3
- Optimizer: Adam (kombinasi MobileNetV2+Adam yang meraih val-accuracy
  tertinggi pada eksperimen replikasi kami, 92.72% - lihat notebook
  beans_leaf_cnn_experiment_colab.ipynb & laporan Bab IV)

Catatan: Dataset "beans" ini sama persis dengan yang dipakai paper
(dikumpulkan oleh Makerere AI Lab, dilabeli oleh NaCRRI Uganda).
Diambil dari Hugging Face Hub (AI-Lab-Makerere/beans) karena sumber
aslinya di Google Cloud Storage (via tensorflow_datasets) sudah lama
tidak bisa diakses (error 403 akibat billing account nonaktif).
=====================================================================
"""

import os
import numpy as np
import tensorflow as tf
from datasets import load_dataset as hf_load_dataset
from tensorflow.keras import layers, models, optimizers
from tensorflow.keras.applications import MobileNetV2
import matplotlib.pyplot as plt

# ---------------------------------------------------------------
# 1. KONFIGURASI SESUAI PAPER
# ---------------------------------------------------------------
IMG_SIZE = 224              # gambar di-downscale ke 224x224x3
BATCH_SIZE = 32
EPOCHS = 25
LEARNING_RATE = 0.001
DROPOUT_RATE = 0.3
NUM_CLASSES = 3             # angular_leaf_spot, bean_rust, healthy
OPTIMIZER_NAME = "adam"     # kombinasi MobileNetV2+Adam = val-acc tertinggi (92.72%)

MODEL_SAVE_PATH = "model/model_beans_mobilenetv2.keras"
CLASS_NAMES = ["angular_leaf_spot", "bean_rust", "healthy"]

os.makedirs("model", exist_ok=True)


# ---------------------------------------------------------------
# 2. MEMUAT DATASET "beans"
# ---------------------------------------------------------------
# CATATAN PENTING:
# Dataset 'beans' versi tensorflow_datasets (tfds) sumbernya di
# storage.googleapis.com/ibeans sudah TIDAK BISA DIAKSES lagi
# (error 403 - akun billing Google project-nya nonaktif/delinquent,
# ini masalah yang sudah lama dilaporkan banyak orang di GitHub
# issue tensorflow/datasets, bukan masalah di komputer kamu).
#
# Solusinya: dataset yang SAMA PERSIS (1295 gambar, 3 kelas,
# dikumpulkan oleh Makerere AI Lab & dilabeli NaCRRI Uganda) masih
# di-mirror dan aktif di Hugging Face Hub, jadi kita ambil dari sana.


def load_dataset():
    """
    Memuat dataset 'beans' dari Hugging Face Hub (AI-Lab-Makerere/beans).
    Split yang tersedia: train (1034), validation (133), test (128)
    -- persis sama dengan pembagian 80:10:10 di paper.
    """
    print(">> Mengunduh/memuat dataset 'beans' dari Hugging Face Hub...")
    hf_ds = hf_load_dataset("AI-Lab-Makerere/beans")
    print(">> Dataset berhasil dimuat.")
    print(">> Nama kelas:", CLASS_NAMES)
    print(
        f">> Jumlah data -> train: {len(hf_ds['train'])}, "
        f"validation: {len(hf_ds['validation'])}, test: {len(hf_ds['test'])}"
    )
    return hf_ds["train"], hf_ds["validation"], hf_ds["test"]


def hf_split_to_arrays(hf_split):
    """
    Mengubah split dataset Hugging Face (berisi objek PIL.Image)
    menjadi array numpy (gambar sudah di-resize ke 224x224 dan
    dinormalisasi ke rentang [0,1]) beserta label-nya.
    """
    images = []
    labels = []
    for row in hf_split:
        img = row["image"].convert("RGB").resize((IMG_SIZE, IMG_SIZE))
        img_array = np.asarray(img, dtype=np.float32) / 255.0
        images.append(img_array)
        labels.append(row["labels"])
    return np.stack(images), np.array(labels, dtype=np.int64)


def augment(image, label):
    """Augmentasi data sederhana khusus untuk training set."""
    image = tf.image.random_flip_left_right(image)
    image = tf.image.random_flip_up_down(image)
    image = tf.image.random_brightness(image, max_delta=0.15)
    image = tf.image.random_contrast(image, lower=0.85, upper=1.15)
    return image, label


def prepare_pipeline(hf_train, hf_val, hf_test):
    print(">> Mengonversi split train ke array (bisa beberapa saat)...")
    x_train, y_train = hf_split_to_arrays(hf_train)
    print(">> Mengonversi split validation ke array...")
    x_val, y_val = hf_split_to_arrays(hf_val)
    print(">> Mengonversi split test ke array...")
    x_test, y_test = hf_split_to_arrays(hf_test)

    train_ds = (
        tf.data.Dataset.from_tensor_slices((x_train, y_train))
        .map(augment, num_parallel_calls=tf.data.AUTOTUNE)
        .shuffle(1000)
        .batch(BATCH_SIZE)
        .prefetch(tf.data.AUTOTUNE)
    )
    val_ds = (
        tf.data.Dataset.from_tensor_slices((x_val, y_val))
        .batch(BATCH_SIZE)
        .prefetch(tf.data.AUTOTUNE)
    )
    test_ds = (
        tf.data.Dataset.from_tensor_slices((x_test, y_test))
        .batch(BATCH_SIZE)
        .prefetch(tf.data.AUTOTUNE)
    )
    return train_ds, val_ds, test_ds


# ---------------------------------------------------------------
# 3. MEMBANGUN MODEL (TRANSFER LEARNING MobileNetV2)
# ---------------------------------------------------------------
def build_model():
    """
    Arsitektur mengikuti deskripsi paper section 3.2:
    MobileNetV2 pretrained ImageNet sebagai base model (frozen),
    ditambah custom classification head dengan dropout 0.3.
    """
    base_model = MobileNetV2(
        input_shape=(IMG_SIZE, IMG_SIZE, 3),
        include_top=False,
        weights="imagenet",
    )
    base_model.trainable = False  # freeze base model (feature extractor)

    inputs = layers.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
    x = base_model(inputs, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(256, activation="relu")(x)  # samakan dgn notebook eksperimen
    x = layers.Dropout(DROPOUT_RATE)(x)
    outputs = layers.Dense(NUM_CLASSES, activation="softmax")(x)

    model = models.Model(inputs, outputs)

    if OPTIMIZER_NAME == "adam":
        opt = optimizers.Adam(learning_rate=LEARNING_RATE)
    elif OPTIMIZER_NAME == "rmsprop":
        opt = optimizers.RMSprop(learning_rate=LEARNING_RATE)
    else:
        opt = optimizers.Nadam(learning_rate=LEARNING_RATE)

    model.compile(
        optimizer=opt,
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


# ---------------------------------------------------------------
# 4. VISUALISASI HASIL TRAINING
# ---------------------------------------------------------------
def plot_history(history):
    acc = history.history["accuracy"]
    val_acc = history.history["val_accuracy"]
    loss = history.history["loss"]
    val_loss = history.history["val_loss"]
    epochs_range = range(len(acc))

    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    plt.plot(epochs_range, acc, label="Training Accuracy")
    plt.plot(epochs_range, val_acc, label="Validation Accuracy")
    plt.legend(loc="lower right")
    plt.title("Training dan Validation Accuracy")

    plt.subplot(1, 2, 2)
    plt.plot(epochs_range, loss, label="Training Loss")
    plt.plot(epochs_range, val_loss, label="Validation Loss")
    plt.legend(loc="upper right")
    plt.title("Training dan Validation Loss")

    plt.tight_layout()
    plt.savefig("model/training_history.png", dpi=150)
    print(">> Grafik training disimpan di model/training_history.png")


# ---------------------------------------------------------------
# 5. MAIN
# ---------------------------------------------------------------
def main():
    hf_train, hf_val, hf_test = load_dataset()
    train_ds, val_ds, test_ds = prepare_pipeline(hf_train, hf_val, hf_test)

    print(">> Membangun model MobileNetV2...")
    model = build_model()
    model.summary()

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            MODEL_SAVE_PATH, save_best_only=True, monitor="val_accuracy", mode="max"
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy", patience=6, restore_best_weights=True
        ),
    ]

    print(">> Mulai training...")
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS,
        callbacks=callbacks,
    )

    plot_history(history)

    print(">> Evaluasi pada test set...")
    test_loss, test_acc = model.evaluate(test_ds)
    print(f">> Test Accuracy : {test_acc*100:.2f}%")
    print(f">> Test Loss     : {test_loss:.4f}")

    model.save(MODEL_SAVE_PATH)
    print(f">> Model final tersimpan di: {MODEL_SAVE_PATH}")


if __name__ == "__main__":
    main()
