import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense

# ==============================
# KONFIGURASI
# ==============================

CSV_PATH = "Greenhouse Plant Growth Metrics.csv"
MODEL_FOLDER = "models"
os.makedirs(MODEL_FOLDER, exist_ok=True)

TIME_STEPS = 10
EPOCHS = 30
BATCH_SIZE = 16

# ==============================
# LOAD DATA CSV
# ==============================

print("📂 Membaca dataset CSV...")
df = pd.read_csv(CSV_PATH)

print("\nPreview data:")
print(df.head())

print("\nKolom dataset:")
print(df.columns)

# ==============================
# PILIH FITUR & TARGET
# ==============================

# ⚠️ SESUAIKAN DENGAN KOLOM CSV KAMU
FEATURE_COLUMNS = df.columns[:3]     # otomatis ambil 3 kolom pertama
TARGET_COLUMN = df.columns[-1]       # otomatis ambil kolom terakhir

print("\n📌 Fitur digunakan :", list(FEATURE_COLUMNS))
print("🎯 Target prediksi  :", TARGET_COLUMN)

X = df[FEATURE_COLUMNS].values
y = df[TARGET_COLUMN].values.reshape(-1, 1)

# ==============================
# NORMALISASI DATA
# ==============================

scaler_X = MinMaxScaler()
scaler_y = MinMaxScaler()

X_scaled = scaler_X.fit_transform(X)
y_scaled = scaler_y.fit_transform(y)

# ==============================
# BUAT SEQUENCE TIME SERIES
# ==============================

def create_sequences(X, y, time_steps):
    Xs, ys = [], []
    for i in range(len(X) - time_steps):
        Xs.append(X[i:i+time_steps])
        ys.append(y[i+time_steps])
    return np.array(Xs), np.array(ys)

X_seq, y_seq = create_sequences(X_scaled, y_scaled, TIME_STEPS)

print("\nShape X sequence:", X_seq.shape)
print("Shape y sequence:", y_seq.shape)

# ==============================
# SPLIT DATA
# ==============================

X_train, X_test, y_train, y_test = train_test_split(
    X_seq, y_seq, test_size=0.2, random_state=42
)

print("\nData training :", X_train.shape)
print("Data testing  :", X_test.shape)

# ==============================
# BUILD MODEL LSTM
# ==============================

print("\n🧠 Membangun model LSTM...")

model = Sequential([
    LSTM(64, return_sequences=True, input_shape=(TIME_STEPS, X_train.shape[2])),
    LSTM(32),
    Dense(1)
])

model.compile(
    optimizer="adam",
    loss="mse"
)

model.summary()

# ==============================
# TRAINING MODEL
# ==============================

print("\n🚀 Training model LSTM...")

history = model.fit(
    X_train, y_train,
    validation_data=(X_test, y_test),
    epochs=EPOCHS,
    batch_size=BATCH_SIZE
)

# ==============================
# SIMPAN MODEL
# ==============================

model_path = f"{MODEL_FOLDER}/lstm_plant_growth_model.h5"
model.save(model_path)

print("\n✅ Model LSTM berhasil disimpan:", model_path)

# ==============================
# VISUALISASI LOSS TRAINING
# ==============================

print("\n📊 Menampilkan grafik loss...")

plt.figure(figsize=(10,4))
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Val Loss')
plt.title("LSTM Training Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.grid(True)
plt.show()

print("\n🎉 Training LSTM selesai!")
