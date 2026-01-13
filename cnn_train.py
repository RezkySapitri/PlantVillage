import os
import kagglehub
import tensorflow as tf
import matplotlib.pyplot as plt

# ==============================
# KONFIGURASI
# ==============================

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 5
SEED = 123

DATASET_FOLDER = "data/plant_disease_dataset"
MODEL_FOLDER = "models"
os.makedirs(DATASET_FOLDER, exist_ok=True)
os.makedirs(MODEL_FOLDER, exist_ok=True)

# ==============================
# DOWNLOAD DATASET DARI KAGGLE
# ==============================

print("🔄 Downloading dataset from Kaggle...")
dataset_path = kagglehub.dataset_download("emmarex/plantdisease")
print("✅ Dataset path awal:", dataset_path)

# =========================
# AUTO DETEKSI FOLDER KELAS
# =========================
import os

def find_image_root_folder(path):
    """
    Mencari folder yang langsung berisi banyak subfolder kelas.
    """
    current_path = path

    for _ in range(5):   # maksimal turun 5 level folder
        subfolders = [
            f for f in os.listdir(current_path)
            if os.path.isdir(os.path.join(current_path, f))
        ]

        print("📂 Cek folder:", current_path)
        print("   Subfolder:", subfolders[:5])

        # Jika jumlah subfolder banyak → ini kemungkinan folder kelas
        if len(subfolders) > 5:
            print("✅ Folder dataset ditemukan:", current_path)
            return current_path

        # Kalau hanya 1 subfolder → masuk ke dalamnya
        if len(subfolders) == 1:
            current_path = os.path.join(current_path, subfolders[0])
        else:
            break

    return current_path

dataset_path = find_image_root_folder(dataset_path)
print("🎯 Final dataset path:", dataset_path)


# ==============================
# LOAD DATASET IMAGE
# ==============================

print("\n📂 Loading image dataset...")

train_ds = tf.keras.preprocessing.image_dataset_from_directory(
    dataset_path,
    validation_split=0.2,
    subset="training",
    seed=SEED,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE
)

val_ds = tf.keras.preprocessing.image_dataset_from_directory(
    dataset_path,
    validation_split=0.2,
    subset="validation",
    seed=SEED,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE
)

class_names = train_ds.class_names
num_classes = len(class_names)

print("📌 Jumlah kelas:", num_classes)
print("📌 Label kelas:", class_names)

# ==============================
# OPTIMASI PIPELINE DATA
# ==============================

AUTOTUNE = tf.data.AUTOTUNE

train_ds = train_ds.cache().shuffle(1000).prefetch(buffer_size=AUTOTUNE)
val_ds   = val_ds.cache().prefetch(buffer_size=AUTOTUNE)

normalization_layer = tf.keras.layers.Rescaling(1./255)

# ==============================
# BUILD MODEL CNN
# ==============================

print("\n🧠 Membangun model CNN...")

model = tf.keras.Sequential([
    normalization_layer,
    tf.keras.layers.Conv2D(32, 3, activation='relu'),
    tf.keras.layers.MaxPooling2D(),

    tf.keras.layers.Conv2D(64, 3, activation='relu'),
    tf.keras.layers.MaxPooling2D(),

    tf.keras.layers.Conv2D(128, 3, activation='relu'),
    tf.keras.layers.MaxPooling2D(),

    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(128, activation='relu'),
    tf.keras.layers.Dense(num_classes, activation='softmax')
])

model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()

# ==============================
# TRAINING MODEL
# ==============================

print("\n🚀 Training model...")
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS
)

# ==============================
# SIMPAN MODEL
# ==============================

model_path = f"{MODEL_FOLDER}/cnn_plant_disease_model.h5"
model.save(model_path)

print("\n✅ Model CNN berhasil disimpan:", model_path)

# ==============================
# VISUALISASI TRAINING
# ==============================

print("\n📊 Menampilkan grafik training...")

# Accuracy
plt.figure(figsize=(10,4))
plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Val Accuracy')
plt.title("CNN Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.grid(True)
plt.show()

# Loss
plt.figure(figsize=(10,4))
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Val Loss')
plt.title("CNN Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.grid(True)
plt.show()

print("\n🎉 Training CNN selesai!")
