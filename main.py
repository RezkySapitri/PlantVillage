import os
import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.preprocessing import image
from datetime import datetime

# ==============================
# KONFIGURASI PATH
# ==============================

CNN_MODEL_PATH = "models/cnn_plant_disease_model.h5"
LSTM_MODEL_PATH = "models/lstm_plant_growth_model.h5"
SENSOR_CSV_PATH = "Greenhouse Plant Growth Metrics.csv"
SAMPLE_IMAGE_PATH = "sample_images/contoh_daun.jpg"

OUTPUT_FOLDER = "output"
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

TIME_STEPS = 10
IMAGE_SIZE = (224, 224)

# ==============================
# LOAD MODEL
# ==============================

print("🔄 Loading models...")
cnn_model = tf.keras.models.load_model(CNN_MODEL_PATH)
lstm_model = tf.keras.models.load_model(LSTM_MODEL_PATH)
print("✅ Model berhasil dimuat")

# ==============================
# LOAD DATA SENSOR
# ==============================

print("\n📂 Membaca data sensor...")
sensor_df = pd.read_csv(SENSOR_CSV_PATH)
print(sensor_df.head())

# ⚠️ SESUAIKAN NAMA KOLOM CSV KAMU
FEATURE_COLUMNS = sensor_df.columns[:3]   # otomatis ambil 3 kolom pertama
print("📌 Fitur digunakan:", list(FEATURE_COLUMNS))

X_sensor = sensor_df[FEATURE_COLUMNS].values

# Normalisasi
scaler = MinMaxScaler()
X_scaled = scaler.fit_transform(X_sensor)

# ==============================
# BUAT SEQUENCE UNTUK LSTM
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

print("\n📈 Melakukan prediksi pertumbuhan (LSTM)...")
lstm_predictions = lstm_model.predict(X_seq)
lstm_predictions = lstm_predictions.flatten()

# Simpan ke CSV
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
lstm_csv_path = f"{OUTPUT_FOLDER}/prediksi_lstm_{timestamp}.csv"

pd.DataFrame({
    "Predicted_Growth": lstm_predictions
}).to_csv(lstm_csv_path, index=False)

print("✅ Prediksi LSTM disimpan:", lstm_csv_path)

# ==============================
# VISUALISASI LSTM
# ==============================

plt.figure(figsize=(10,5))
plt.plot(lstm_predictions)
plt.title("Prediksi Pertumbuhan Tanaman (LSTM)")
plt.xlabel("Waktu")
plt.ylabel("Prediksi Growth")
plt.grid(True)

plot_path = f"{OUTPUT_FOLDER}/grafik_lstm_{timestamp}.png"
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

print("\n🌿 Melakukan analisis daun (CNN)...")

if not os.path.exists(SAMPLE_IMAGE_PATH):
    print("❌ Gambar tidak ditemukan:", SAMPLE_IMAGE_PATH)
else:
    class_index, confidence = predict_leaf(SAMPLE_IMAGE_PATH)

    print("🧪 Hasil CNN:")
    print("   - Class Index :", class_index)
    print("   - Confidence  :", round(confidence * 100, 2), "%")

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

print("\n🎉 Sistem PlantCare AI selesai dijalankan!")