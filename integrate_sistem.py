import os
import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt

from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import confusion_matrix, classification_report

from tensorflow.keras.preprocessing import image

# ==============================
# KONFIGURASI PATH
# ==============================

CNN_MODEL_PATH = "models/cnn_plant_disease_model.h5"
LSTM_MODEL_PATH = "models/lstm_plant_growth_model.h5"
SENSOR_CSV_PATH = "Greenhouse Plant Growth Metrics.csv"
TEST_IMAGE_PATH = "sample_images/contoh_daun.jpg"

OUTPUT_FOLDER = "output"
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

IMAGE_SIZE = (224, 224)
TIME_STEPS = 10

# ==============================
# LOAD MODEL
# ==============================

print("🔄 Loading models...")
cnn_model = tf.keras.models.load_model(CNN_MODEL_PATH)
lstm_model = tf.keras.models.load_model(LSTM_MODEL_PATH)
print("✅ Model berhasil dimuat")

# ==============================
# LOAD CSV SENSOR
# ==============================

print("\n📂 Membaca dataset sensor...")
sensor_df = pd.read_csv(SENSOR_CSV_PATH)

print(sensor_df.head())
print("\nKolom:", sensor_df.columns)

# Otomatis ambil 3 kolom pertama sebagai fitur
FEATURE_COLUMNS = sensor_df.columns[:3]
print("📌 Fitur digunakan:", list(FEATURE_COLUMNS))

X_sensor = sensor_df[FEATURE_COLUMNS].values

# Normalisasi
scaler = MinMaxScaler()
X_scaled = scaler.fit_transform(X_sensor)

# ==============================
# BUAT SEQUENCE LSTM
# ==============================

def create_sequences(X, time_steps):
    Xs = []
    for i in range(len(X) - time_steps):
        Xs.append(X[i:i+time_steps])
    return np.array(Xs)

X_seq = create_sequences(X_scaled, TIME_STEPS)
print("Shape input LSTM:", X_seq.shape)

# ==============================
# PREDIKSI LSTM
# ==============================

print("\n📈 Melakukan prediksi pertumbuhan...")
lstm_predictions = lstm_model.predict(X_seq).flatten()

# Simpan ke CSV
pred_csv_path = f"{OUTPUT_FOLDER}/prediksi_sensor.csv"
pd.DataFrame({
    "Predicted_Growth": lstm_predictions
}).to_csv(pred_csv_path, index=False)

print("✅ Hasil prediksi LSTM disimpan:", pred_csv_path)

# ==============================
# VISUALISASI LSTM
# ==============================

plt.figure(figsize=(10,5))
plt.plot(lstm_predictions)
plt.title("Prediksi Pertumbuhan Tanaman (LSTM)")
plt.xlabel("Waktu")
plt.ylabel("Prediksi Growth")
plt.grid(True)

plot_path = f"{OUTPUT_FOLDER}/grafik_prediksi_lstm.png"
plt.savefig(plot_path)
plt.show()

print("📊 Grafik disimpan:", plot_path)

# ==============================
# FUNGSI PREDIKSI CNN
# ==============================

def predict_leaf(image_path):
    img = image.load_img(image_path, target_size=IMAGE_SIZE)
    img_array = image.img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    predictions = cnn_model.predict(img_array)
    class_index = np.argmax(predictions)
    confidence = np.max(predictions)

    return class_index, confidence

# ==============================
# PREDIKSI CNN
# ==============================

print("\n🌿 Melakukan prediksi daun...")

if not os.path.exists(TEST_IMAGE_PATH):
    print("❌ File gambar tidak ditemukan:", TEST_IMAGE_PATH)
else:
    class_index, confidence = predict_leaf(TEST_IMAGE_PATH)

    print("🧪 Hasil CNN:")
    print("   - Class Index :", class_index)
    print("   - Confidence  :", round(confidence * 100, 2), "%")

# ==============================
# CONFUSION MATRIX CNN
# ==============================

print("\n📊 Membuat Confusion Matrix CNN...")

y_true = []
y_pred = []

# Ambil data validasi langsung dari model
for batch in cnn_model.predict:
    pass
# ==============================
# LOAD DATASET UNTUK CONFUSION MATRIX
# ==============================

import kagglehub

print("\n📂 Loading dataset untuk evaluasi CNN...")
dataset_path = kagglehub.dataset_download("emmarex/plantdisease")

val_ds = tf.keras.preprocessing.image_dataset_from_directory(
    dataset_path,
    validation_split=0.2,
    subset="validation",
    seed=123,
    image_size=IMAGE_SIZE,
    batch_size=32
)

y_true = []
y_pred = []

for images, labels in val_ds:
    preds = cnn_model.predict(images)
    preds = np.argmax(preds, axis=1)

    y_true.extend(labels.numpy())
    y_pred.extend(preds)

cm = confusion_matrix(y_true, y_pred)

plt.figure(figsize=(8,6))
plt.imshow(cm)
plt.title("Confusion Matrix CNN")
plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.colorbar()
plt.savefig(f"{OUTPUT_FOLDER}/confusion_matrix_cnn.png")
plt.show()

print("✅ Confusion matrix disimpan.")

# ==============================
# SISTEM REKOMENDASI
# ==============================

def generate_recommendation(conf, growth_value):
    if conf < 0.6:
        return "⚠️ Gambar kurang jelas, silakan ambil ulang foto."

    if growth_value < 0.3:
        return "🚿 Tanaman membutuhkan air dan nutrisi tambahan."
    elif growth_value < 0.6:
        return "🌤️ Kondisi tanaman cukup baik, tetap pantau kelembapan."
    else:
        return "✅ Tanaman sehat dan pertumbuhan optimal."

latest_growth = lstm_predictions[-1]
recommendation = generate_recommendation(confidence, latest_growth)

print("\n💡 REKOMENDASI SISTEM:")
print(recommendation)

print("\n🎉 Integrasi sistem selesai!")
