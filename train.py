import os
import shutil
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models

try:
    from PIL import Image
    HAS_PIL = True
except ImportError:
    HAS_PIL = False

# ================= CẤU HÌNH HUẤN LUYỆN =================
DATASET_DIR = "dataset"
EXTERNAL_NOT_LEAF_DIR = os.path.join("..", "not_leaf_raw")
ARDUINO_PROJECT_DIR = os.path.join("..", "ESP32_HoaHong_AI")

IMG_SIZE = 96              # Kích thước ảnh đầu vào chuẩn cho ESP32-S3
BATCH_SIZE = 32
EPOCHS_HEAD = 15           # Số vòng train lớp phân loại mới
EPOCHS_FINE = 10           # Số vòng tinh chỉnh sâu (Fine-tuning)
TFLITE_MODEL_PATH = "rose_model_int8.tflite"
HEADER_FILE_PATH = "model_data.h"

EXPECTED_CLASSES = [
    "Black spot",
    "Downy mildew",
    "Insects Infected",
    "Pure",
    "mosaic",
    "not_leaf_raw",
]

# 0. TỰ ĐỘNG ĐỒNG BỘ THƯ MỤC not_leaf_raw VÀ LÀM SẠCH ẢNH LỖI
def prepare_dataset():
    os.makedirs(DATASET_DIR, exist_ok=True)
    target_not_leaf = os.path.join(DATASET_DIR, "not_leaf_raw")

    if not os.path.exists(target_not_leaf) and os.path.exists(EXTERNAL_NOT_LEAF_DIR):
        print(f"[INFO] Đang sao chép '{EXTERNAL_NOT_LEAF_DIR}' vào '{target_not_leaf}'...")
        shutil.copytree(EXTERNAL_NOT_LEAF_DIR, target_not_leaf)

    # Kiểm tra và chuẩn hóa ảnh hỏng / sai định dạng để không bị lỗi giữa chừng khi train
    if HAS_PIL:
        valid_exts = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".jfif")
        fixed_count, removed_count = 0, 0
        for root, _, files in os.walk(DATASET_DIR):
            for fname in files:
                fpath = os.path.join(root, fname)
                if not fname.lower().endswith(valid_exts):
                    os.remove(fpath)
                    removed_count += 1
                    continue
                try:
                    with Image.open(fpath) as img:
                        img.verify()
                    # Chuyển WebP/RGBA sang JPG RGB chuẩn cho TensorFlow
                    if fname.lower().endswith((".webp", ".jfif")):
                        with Image.open(fpath) as img:
                            rgb_img = img.convert("RGB")
                            new_path = os.path.splitext(fpath)[0] + ".jpg"
                            rgb_img.save(new_path, "JPEG", quality=92)
                        os.remove(fpath)
                        fixed_count += 1
                except Exception:
                    os.remove(fpath)
                    removed_count += 1
        if fixed_count > 0 or removed_count > 0:
            print(f"[INFO] Đã chuẩn hóa {fixed_count} ảnh và loại bỏ {removed_count} file lỗi.")

prepare_dataset()

# 1. ĐỌC DỮ LIỆU TỰ ĐỘNG (80% Train - 20% Validation)
train_ds = tf.keras.utils.image_dataset_from_directory(
    DATASET_DIR,
    validation_split=0.2,
    subset="training",
    seed=123,
    image_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE
)

val_ds = tf.keras.utils.image_dataset_from_directory(
    DATASET_DIR,
    validation_split=0.2,
    subset="validation",
    seed=123,
    image_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE
)

class_names = train_ds.class_names
num_classes = len(class_names)

print("\n==============================================")
print(f"TỔNG SỐ LỚP MÔ HÌNH ĐÃ NHẬN: {num_classes}")
for i, name in enumerate(class_names):
    print(f"  ID {i}: {name}")
print("==============================================")

if class_names != EXPECTED_CLASSES:
    print("[CẢNH BÁO] Thứ tự hoặc tên thư mục trong 'dataset' chưa khớp hoàn toàn với ESP32!")
    print("  Thứ tự chuẩn cần có:", EXPECTED_CLASSES)
else:
    print("[OK] Thứ tự 6 lớp khớp 100% với code nạp trên ESP32-S3!\n")

# Tính trọng số cân bằng giữa các lớp (tránh lệch nếu not_leaf_raw có quá nhiều/ít ảnh)
counts = []
for name in class_names:
    folder = os.path.join(DATASET_DIR, name)
    n_files = sum(
        1 for r, _, fs in os.walk(folder)
        for fn in fs if fn.lower().endswith((".jpg", ".jpeg", ".png", ".bmp"))
    )
    counts.append(max(n_files, 1))

total_samples = sum(counts)
raw_weights = [total_samples / (num_classes * c) for c in counts]
clipped_weights = np.clip(raw_weights, 0.4, 2.5)
class_weights = {i: float(w) for i, w in enumerate(clipped_weights)}

AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.cache().shuffle(1000).prefetch(buffer_size=AUTOTUNE)
val_ds = val_ds.cache().prefetch(buffer_size=AUTOTUNE)

# 2. TĂNG CƯỜNG DỮ LIỆU (Giả lập ánh sáng & góc quay thực tế của camera OV3660)
data_augmentation = tf.keras.Sequential([
    layers.RandomFlip("horizontal_and_vertical"),
    layers.RandomRotation(0.25),
    layers.RandomZoom(0.2),
    layers.RandomContrast(0.2),
    layers.RandomBrightness(0.2),
])

# 3. KIẾN TRÚC TRANSFER LEARNING: MobileNetV2 thu gọn cho vi điều khiển
base_model = tf.keras.applications.MobileNetV2(
    input_shape=(IMG_SIZE, IMG_SIZE, 3),
    include_top=False,
    weights="imagenet",
    alpha=0.35
)
base_model.trainable = False

inputs = tf.keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
x = data_augmentation(inputs)
x = layers.Rescaling(1.0 / 127.5, offset=-1.0)(x)
x = base_model(x, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.3)(x)
outputs = layers.Dense(num_classes, activation="softmax")(x)

model = models.Model(inputs, outputs)

# 4. GIAI ĐOẠN 1: HUẤN LUYỆN LỚP PHÂN LOẠI
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)
print("--- GIAI ĐOẠN 1: TRAIN LỚP PHÂN LOẠI (6 LỚP) ---")
model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS_HEAD, class_weight=class_weights)

# 5. GIAI ĐOẠN 2: FINE-TUNING (Mở băng 30 lớp cuối để nhận diện rõ vết bệnh hoa hồng)
base_model.trainable = True
for layer in base_model.layers[:-30]:
    layer.trainable = False

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)
print("--- GIAI ĐOẠN 2: TINH CHỈNH MÔ HÌNH (FINE-TUNING) ---")
model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS_FINE, class_weight=class_weights)

# 6. LƯỢNG TỬ HÓA INT8 ĐỂ CHẠY MƯỢT TRÊN ESP32-S3
def representative_dataset():
    for img, _ in train_ds.unbatch().take(150):
        yield [tf.expand_dims(tf.cast(img, tf.float32), axis=0)]

converter = tf.lite.TFLiteConverter.from_keras_model(model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]
converter.representative_dataset = representative_dataset
converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
converter.inference_input_type = tf.int8
converter.inference_output_type = tf.int8

tflite_quant_model = converter.convert()
with open(TFLITE_MODEL_PATH, "wb") as f:
    f.write(tflite_quant_model)

# 7. XUẤT FILE MẢNG C (model_data.h) VÀ TỰ ĐỘNG CHÉP SANG THƯ MỤC ARDUINO
with open(HEADER_FILE_PATH, "w", encoding="utf-8") as f:
    f.write("#ifndef MODEL_DATA_H\n#define MODEL_DATA_H\n\n")
    for i, name in enumerate(class_names):
        f.write(f"// ID {i}: {name}\n")
    f.write(f"\nconst unsigned int g_model_data_len = {len(tflite_quant_model)};\n")
    f.write("alignas(16) const unsigned char g_model_data[] = {\n  ")
    hex_array = [f"0x{b:02x}" for b in tflite_quant_model]
    for i, hex_val in enumerate(hex_array):
        f.write(hex_val)
        if i < len(hex_array) - 1:
            f.write(", ")
        if (i + 1) % 16 == 0:
            f.write("\n  ")
    f.write("\n};\n\n#endif // MODEL_DATA_H\n")

print(f"\n[THÀNH CÔNG] Đã tạo file '{HEADER_FILE_PATH}' ({len(tflite_quant_model)/1024:.1f} KB).")

if os.path.exists(ARDUINO_PROJECT_DIR):
    arduino_header_path = os.path.join(ARDUINO_PROJECT_DIR, HEADER_FILE_PATH)
    shutil.copy2(HEADER_FILE_PATH, arduino_header_path)
    print(f"[TỰ ĐỘNG ĐỒNG BỘ] Đã chép đè '{HEADER_FILE_PATH}' sang '{arduino_header_path}'!")
    print("Bạn chỉ cần mở Arduino IDE và bấm Upload lên ESP32-S3.")