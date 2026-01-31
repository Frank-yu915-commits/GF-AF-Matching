import numpy as np
import os
import sys
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.optimizers import Adam
from helper import root_mean_squared_error 

# --- 1. 参数配置 ---
BASE_DIR = "/ExtraLargeDrive/tianyi/RT-Pose"
MODEL_INIT_PATH = "models_2/autoencoder_weights.hdf5"
SUBJECTS = ['subject1', 'subject2', 'subject3', 'subject4', 'subject5', 'subject6', 'subject7']
TARGET_LEN = 72

def split_to_segments_final(data, target_len=TARGET_LEN):
    """
    自动识别 32 所在的特征轴，并切分为 72 长度的小段
    """
    data = np.squeeze(data)
    if data.ndim != 2: return []
    
    # 自动识别特征轴 (32)
    if data.shape[0] == 32:
        pass 
    elif data.shape[1] == 32:
        data = data.T 
    else:
        return []

    segments = []
    curr_time_len = data.shape[1]
    
    # 切分逻辑
    for i in range(0, curr_time_len - target_len + 1, target_len):
        chunk = data[:, i : i + target_len]
        segments.append(chunk)
    return segments

def get_data_from_subject(sub_id):
    """
    仅加载指定 subject 的数据，逻辑更清晰
    """
    s_list, g_list = [], []
    sub_path = os.path.join(BASE_DIR, sub_id)
    
    if not os.path.exists(sub_path):
        print(f"  [警告] 找不到路径: {sub_path}")
        return [], []

    print(f"  [调试] 扫描 {sub_id}...")
    
    # 递归搜索所有子目录
    for root, dirs, files in os.walk(sub_path):
        # 在当前目录查找配对的 synth 和 gt 文件
        synth_files = [f for f in files if 'synth' in f.lower() and f.endswith('.npy')]
        gt_files = [f for f in files if ('gt' in f.lower() or 'reconstructed' in f.lower()) and f.endswith('.npy')]
        
        if not synth_files or not gt_files:
            continue
        
        # 尝试配对
        for s_file in synth_files:
            s_path = os.path.join(root, s_file)
            
            # 寻找匹配的 GT 文件
            g_path = None
            for g_file in gt_files:
                g_path = os.path.join(root, g_file)
                break  # 使用第一个找到的 GT 文件
            
            if not g_path:
                continue
            
            try:
                s_raw = np.load(s_path, allow_pickle=True).astype("float32")
                g_raw = np.load(g_path, allow_pickle=True).astype("float32")
                
                print(f"    找到配对: {os.path.basename(s_path)} <-> {os.path.basename(g_path)}")
                print(f"    形状: synth={s_raw.shape}, gt={g_raw.shape}")
                
                s_chunks = split_to_segments_final(s_raw)
                g_chunks = split_to_segments_final(g_raw)
                
                if len(s_chunks) > 0 and len(s_chunks) == len(g_chunks):
                    norm = lambda d: (d - np.min(d)) / (np.max(d) - np.min(d) + 1e-8)
                    for sc, gc in zip(s_chunks, g_chunks):
                        s_list.append(np.expand_dims(norm(sc), axis=-1))
                        g_list.append(np.expand_dims(norm(gc), axis=-1))
                    print(f"    ✓ 成功加载 {len(s_chunks)} 个片段")
                else:
                    print(f"    ✗ 片段数量不匹配: synth={len(s_chunks)}, gt={len(g_chunks)}")
            except Exception as e:
                print(f"    ✗ 加载失败: {e}")
                continue
                
    return s_list, g_list

# --- 2. LOSO 主循环 ---
# 先预加载所有受试者的数据到内存字典，避免在循环中重复扫描磁盘
print("正在预加载所有受试者数据...")
data_cache = {}
for sub in SUBJECTS:
    s_data, g_data = get_data_from_subject(sub)
    data_cache[sub] = (s_data, g_data)
    print(f"  {sub}: 已加载 {len(s_data)} 个片段")

for test_sub in SUBJECTS:
    print(f"\n{'='*50}\n>>> LOSO 轮次: 测试集 = {test_sub}")
    train_s, train_g = [], []
    test_s, test_g = data_cache[test_sub] # 直接从缓存取
    
    # 合并除了当前测试受试者之外的所有数据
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
    
    print(f"训练集大小: {X_train.shape}, 验证集大小: {len(test_s) if test_s else 0}")

    # 重置模型
    tf.keras.backend.clear_session()
    autoencoder = load_model(MODEL_INIT_PATH, custom_objects={'root_mean_squared_error': root_mean_squared_error})
    autoencoder.compile(optimizer=Adam(0.001), loss=root_mean_squared_error, metrics=['mae'])
    
    autoencoder.fit(X_train, Y_train, validation_data=val_data, batch_size=16, epochs=5000, shuffle=True)
    
    os.makedirs("save_weights", exist_ok=True)
    autoencoder.save(f"save_weights/autoencoder_LOSO_{test_sub}.hdf5")