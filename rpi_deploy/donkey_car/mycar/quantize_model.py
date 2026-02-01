#!/usr/bin/env python3
"""
TFLite モデルを INT8 量子化して Edge TPU 用に変換するスクリプト
"""
import numpy as np
import tensorflow as tf
import os
import glob

MODEL_PATH = "/home/team07pi/mycar/models/mypilot.tflite"
OUTPUT_PATH = "/home/team07pi/mycar/models/mypilot_int8.tflite"
DATA_DIR = "/home/team07pi/mycar/data"

print("=== TFLite INT8 Quantization for Edge TPU ===\n")

# 1. 元のTFLiteモデルを読み込む
print("1. Loading original TFLite model...")
with open(MODEL_PATH, 'rb') as f:
    tflite_model = f.read()

# TFLiteモデルからSavedModelに変換するのは難しいので、
# 代わりに学習済みのKerasモデルを探す
keras_model_path = "/home/team07pi/mycar/models/mypilot.h5"
savedmodel_path = "/home/team07pi/mycar/models/mypilot"

if os.path.exists(keras_model_path):
    print(f"   Found Keras model: {keras_model_path}")
    model = tf.keras.models.load_model(keras_model_path, compile=False)
    source = "keras"
elif os.path.exists(savedmodel_path) and os.path.isdir(savedmodel_path):
    print(f"   Found SavedModel: {savedmodel_path}")
    source = "savedmodel"
else:
    # TFLiteから直接量子化（代表データセットなしの動的量子化）
    print("   No Keras/SavedModel found. Using dynamic quantization on TFLite...")
    source = "tflite_dynamic"

# 2. 代表データセットを準備（catalogファイルから画像を読み込む）
print("\n2. Preparing representative dataset...")

def load_images_from_catalog(data_dir, num_samples=100):
    """Donkeycar data catalogから画像を読み込む"""
    import json
    images = []
    
    catalog_files = sorted(glob.glob(os.path.join(data_dir, "catalog_*.catalog")))
    if not catalog_files:
        print("   No catalog files found, using random data")
        return None
    
    for catalog_file in catalog_files[-2:]:  # 最新の2つのcatalogを使用
        try:
            with open(catalog_file, 'r') as f:
                for line in f:
                    if len(images) >= num_samples:
                        break
                    record = json.loads(line)
                    img_path = os.path.join(data_dir, record.get('cam/image_array', ''))
                    if os.path.exists(img_path):
                        img = tf.io.read_file(img_path)
                        img = tf.image.decode_jpeg(img, channels=3)
                        img = tf.image.resize(img, [120, 160])
                        img = tf.cast(img, tf.float32) / 255.0
                        images.append(img.numpy())
        except Exception as e:
            print(f"   Error reading {catalog_file}: {e}")
            continue
        
        if len(images) >= num_samples:
            break
    
    if images:
        print(f"   Loaded {len(images)} images from catalogs")
        return np.array(images)
    return None

representative_data = load_images_from_catalog(DATA_DIR)

if representative_data is None:
    # ランダムデータを使用
    print("   Using random representative data")
    representative_data = np.random.rand(100, 120, 160, 3).astype(np.float32)

def representative_dataset():
    for i in range(min(100, len(representative_data))):
        yield [representative_data[i:i+1].astype(np.float32)]

# 3. 量子化
print("\n3. Quantizing model to INT8...")

if source == "keras":
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
elif source == "savedmodel":
    converter = tf.lite.TFLiteConverter.from_saved_model(savedmodel_path)
else:
    # TFLiteモデルを再読み込みしてinterpreterから情報を取得
    # 動的量子化のみ可能
    print("   Applying dynamic range quantization...")
    interpreter = tf.lite.Interpreter(model_content=tflite_model)
    interpreter.allocate_tensors()
    
    # 動的量子化されたモデルを保存（Edge TPUには使えないが、サイズは小さくなる）
    # Edge TPU用には完全INT8が必要
    
    # Kerasモデルがない場合は、元のモデルをそのまま使う必要がある
    print("\n   WARNING: Full INT8 quantization requires the original Keras model.")
    print("   Checking for .h5 or SavedModel format...")
    
    # 追加のパスをチェック
    alt_paths = [
        "/home/team07pi/mycar/models/mypilot.keras",
        "/home/team07pi/mycar/models/mypilot_model",
        "/home/team07pi/mycar/models/pilot.h5",
    ]
    
    for p in alt_paths:
        if os.path.exists(p):
            print(f"   Found: {p}")
    
    print("\n   Creating converter from TFLite for dynamic quantization only...")
    # この場合は動的量子化のみ
    # Edge TPU用には別途Kerasモデルから変換が必要
    
    # 代替: tflite_modelをそのまま動的量子化
    with open(OUTPUT_PATH.replace('_int8', '_dynamic'), 'wb') as f:
        f.write(tflite_model)
    print(f"   Note: Dynamic quantization doesn't help for Edge TPU.")
    print(f"   Edge TPU requires full INT8 quantization from Keras/SavedModel.")
    exit(1)

# Full INT8 quantization settings
converter.optimizations = [tf.lite.Optimize.DEFAULT]
converter.representative_dataset = representative_dataset
converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
converter.inference_input_type = tf.uint8  # or tf.int8
converter.inference_output_type = tf.uint8  # or tf.int8

try:
    quantized_model = converter.convert()
    
    # 4. 保存
    print("\n4. Saving quantized model...")
    with open(OUTPUT_PATH, 'wb') as f:
        f.write(quantized_model)
    
    orig_size = os.path.getsize(MODEL_PATH)
    new_size = os.path.getsize(OUTPUT_PATH)
    
    print(f"\n=== Done ===")
    print(f"Original model size: {orig_size / 1024:.1f} KB")
    print(f"Quantized model size: {new_size / 1024:.1f} KB")
    print(f"Size reduction: {(1 - new_size/orig_size) * 100:.1f}%")
    print(f"\nOutput saved to: {OUTPUT_PATH}")
    print(f"\nNext step: Compile for Edge TPU using edgetpu_compiler on x86_64 Linux")
    
except Exception as e:
    print(f"\nError during quantization: {e}")
    raise
