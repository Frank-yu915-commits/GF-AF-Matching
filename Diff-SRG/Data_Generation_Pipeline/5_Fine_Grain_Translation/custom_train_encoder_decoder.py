import numpy as np
import os
import sys
import re

# Prefer GPU 0 by default (unless user explicitly sets CUDA_VISIBLE_DEVICES).
if "CUDA_VISIBLE_DEVICES" not in os.environ:
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"

import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.optimizers import Adam
from helper import root_mean_squared_error 



# --- 1. 参数配置 ---

BASE_DIR = "/ExtraLargeDrive/tianyi/RT-Pose"
MODEL_INIT_PATH = "models_2/autoencoder_weights.hdf5"
SUBJECTS = ['subject1', 'subject2', 'subject3', 'subject4', 'subject5', 'subject7', 'subject9']
INPUT_FEATURES = 32
GT_FEATURES = 64
GT_TIME = 298
TRAIN_FEATURES = 32
TRAIN_TIME = 72


def init_tf_device():
    gpus = tf.config.list_physical_devices("GPU")
    if gpus:
        for gpu in gpus:
            try:
                tf.config.experimental.set_memory_growth(gpu, True)
            except Exception as e:
                print(f"[Warning] GPU memory_growth setting failed: {e}")
        print(f"[Device] Using GPU: {[g.name for g in gpus]}")
    else:
        print("[Device] No available GPU detected, using CPU")

def orient_to_feature_axis(data, accepted_feature_sizes):
    data = np.squeeze(data)
    if data.ndim != 2:
        return None

    if data.shape[0] in accepted_feature_sizes:
        return data
    if data.shape[1] in accepted_feature_sizes:
        return data.T
    return None


def resize_2d(data, out_h, out_w):
    tensor = tf.convert_to_tensor(data[np.newaxis, ..., np.newaxis], dtype=tf.float32)
    resized = tf.image.resize(tensor, size=(out_h, out_w), method="bilinear")
    return resized.numpy()[0, :, :, 0].astype("float32")


def resize_batch_4d(batch, out_h, out_w):
    # batch: (N, H, W, C)
    tensor = tf.convert_to_tensor(batch, dtype=tf.float32)
    resized = tf.image.resize(tensor, size=(out_h, out_w), method="bilinear")
    return resized.numpy().astype("float32")


def align_pair_to_gt_shape(synth_raw, gt_raw):
    synth_2d = orient_to_feature_axis(synth_raw, accepted_feature_sizes={INPUT_FEATURES, GT_FEATURES})
    gt_2d = orient_to_feature_axis(gt_raw, accepted_feature_sizes={GT_FEATURES})

    if synth_2d is None or gt_2d is None:
        return None, None

    synth_fixed = resize_2d(synth_2d, GT_FEATURES, GT_TIME)
    gt_fixed = resize_2d(gt_2d, GT_FEATURES, GT_TIME)
    return synth_fixed, gt_fixed


def extract_seq_id(text):
    if text is None:
        return None

    patterns = [
        r"(\d+)_seq_output",
        r"seq[_-]?(\d+)",
        r"(?:^|_|-)(\d+)(?:_|-|\.|$)",
    ]

    for p in patterns:
        m = re.search(p, text, flags=re.IGNORECASE)
        if m:
            return str(int(m.group(1)))
    return None


def build_gt_index(subject_root):
    index = {}
    for root, _, files in os.walk(subject_root):
        for f in files:
            if not f.lower().endswith(".npy"):
                continue

            # 严格模式: 仅接受 "编号.npy" 作为 GT，例如 177.npy
            m = re.fullmatch(r"(\d+)\.npy", f, flags=re.IGNORECASE)
            if not m:
                continue

            seq_id = str(int(m.group(1)))

            full_path = os.path.join(root, f)
            index.setdefault(seq_id, []).append(full_path)
    return index


def pick_gt_candidate(candidates, seq_id):
    if not candidates:
        return None

    expected_name = f"{seq_id}.npy"

    lower_map = {os.path.basename(p).lower(): p for p in candidates}
    return lower_map.get(expected_name.lower())

def get_data_from_subject(sub_id):

    s_list, g_list = [], []
    sub_path = os.path.join(BASE_DIR, sub_id)
    
    if not os.path.exists(sub_path):
        print(f"  [警告] 找不到路径: {sub_path}")
        return [], []

    print(f"  [调试] 扫描 {sub_id}...")
    
    gt_index = build_gt_index(sub_path)

    # 递归搜索所有子目录
    for root, dirs, files in os.walk(sub_path):
        # 仅扫描 synth 文件，GT 通过 sequence 编号到全 subject 索引里查
        synth_files = [f for f in files if 'synth' in f.lower() and f.endswith('.npy')]

        if not synth_files:
            continue
        
        # 尝试配对
        for s_file in synth_files:
            s_path = os.path.join(root, s_file)

            seq_id = extract_seq_id(s_path) or extract_seq_id(s_file)
            if seq_id is None:
                print(f"    ✗ 无法从 synth 文件提取 sequence 编号: {s_file}")
                continue

            g_path = pick_gt_candidate(gt_index.get(seq_id, []), seq_id)
            
            if not g_path:
                print(f"    ✗ 未找到 sequence={seq_id} 对应的 GT 文件")
                continue
            
            try:
                s_raw = np.load(s_path, allow_pickle=True).astype("float32")
                g_raw = np.load(g_path, allow_pickle=True).astype("float32")
                
                print(f"    找到配对: {os.path.basename(s_path)} <-> {os.path.basename(g_path)}")
                print(f"    形状: synth={s_raw.shape}, gt={g_raw.shape}")

                s_fixed, g_fixed = align_pair_to_gt_shape(s_raw, g_raw)
                if s_fixed is not None and g_fixed is not None:
                    norm = lambda d: (d - np.min(d)) / (np.max(d) - np.min(d) + 1e-8)
                    s_list.append(np.expand_dims(norm(s_fixed), axis=-1))
                    g_list.append(np.expand_dims(norm(g_fixed), axis=-1))
                    print(f"    ✓ 对齐后形状: synth={s_fixed.shape}, gt={g_fixed.shape}")
                else:
                    print("    ✗ 无法识别特征轴，跳过该样本")
            except Exception as e:
                print(f"    ✗ 加载失败: {e}")
                continue
                
    return s_list, g_list


init_tf_device()

print("正在预加载所有受试者数据...")
data_cache = {}
for sub in SUBJECTS:
    s_data, g_data = get_data_from_subject(sub)
    data_cache[sub] = (s_data, g_data)
    print(f"  {sub}: 已加载 {len(s_data)} 个片段")

for test_sub in SUBJECTS:
    print(f"\n{'='*50}\n>>> LOSO 轮次: 测试集 = {test_sub}")
    train_s, train_g = [], []
    test_s, test_g = data_cache[test_sub] 
    

    for sub in SUBJECTS:
        if sub != test_sub:
            s_data, g_data = data_cache[sub]
            train_s.extend(s_data)
            train_g.extend(g_data)

    if len(train_s) == 0:
        print(f"!!! 跳过 {test_sub}: 训练集为空")
        continue

    X_train = np.stack(train_s, axis=0); Y_train = np.stack(train_g, axis=0)
    val_data = (np.stack(test_s, axis=0), np.stack(test_g, axis=0)) if test_s else None

    # Downsample to model input size
    X_train = resize_batch_4d(X_train, TRAIN_FEATURES, TRAIN_TIME)
    Y_train = resize_batch_4d(Y_train, TRAIN_FEATURES, TRAIN_TIME)
    if val_data is not None:
        val_x, val_y = val_data
        val_data = (
            resize_batch_4d(val_x, TRAIN_FEATURES, TRAIN_TIME),
            resize_batch_4d(val_y, TRAIN_FEATURES, TRAIN_TIME),
        )
    
    print(f"训练集大小: {X_train.shape}, 验证集大小: {len(test_s) if test_s else 0}")

    # 重置模型
    tf.keras.backend.clear_session()
    autoencoder = load_model(MODEL_INIT_PATH, custom_objects={'root_mean_squared_error': root_mean_squared_error})
    autoencoder.compile(optimizer=Adam(0.001), loss=root_mean_squared_error, metrics=['mae'])
    
    init_tf_device()
    device = "GPU" if tf.config.list_physical_devices("GPU") else "CPU"
    print("We use device:", device)


    autoencoder.fit(X_train, Y_train, validation_data=val_data, batch_size=16, epochs=5000, shuffle=True)
    
    os.makedirs("save_weights_CORRECTED_DIMENSION", exist_ok=True)
    autoencoder.save(f"save_weights_CORRECTED_DIMENSION/autoencoder_LOSO_{test_sub}_9subs_CORRECTED_DIMENSION.hdf5")