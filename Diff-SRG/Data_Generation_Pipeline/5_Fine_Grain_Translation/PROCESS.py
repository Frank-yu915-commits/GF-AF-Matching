import numpy as np
import os
import re
from tqdm import tqdm, trange
import warnings

# =======================================================
# 1. 维度定义 (情况A - T=32, F=250)
# =======================================================
SEQ_LEN = 32      # 32 帧 (Time)
INPUT_DIM = 250   # 250 Bins (Range/Chirp)
GT_INDEX_OFFSET = 66 # ★★★ 假设 0000.npy 匹配 000066.npy ★★★
EPSILON = 1e-9

# =======================================================
# 2. 数据处理函数
# =======================================================
def _process_gt_file(gt_path, person_index):
    """ (v13) 加载 GT (Num_P, D, E, A, R), 提取 (R,) 向量 (Range) """
    try:
        gt_data = np.load(gt_path) 
        real_data = None 
        if gt_data.ndim == 5:
            if person_index >= gt_data.shape[0]: return None 
            real_data = gt_data[person_index] # (D, E, A, R)
        elif gt_data.ndim == 4:
            if person_index != 0: return None
            real_data = gt_data # (D, E, A, R)
        else: return None 
            
        # ★★★ 核心: 在 D(0), E(1), A(2) 上求和，保留 R(3) ★★★
        range_vector_complex = np.sum(real_data, axis=(0, 1, 2)) # (R,)
        range_vector_mag = np.abs(range_vector_complex)
        range_vector_db = 20 * np.log10(range_vector_mag + EPSILON)
        
        # ★★★ 插值/裁剪 *R* 轴到 250 ★★★
        if range_vector_db.shape[0] < INPUT_DIM:
            x_old = np.linspace(0, range_vector_db.shape[0]-1, range_vector_db.shape[0])
            x_new = np.linspace(0, range_vector_db.shape[0]-1, INPUT_DIM)
            range_vector_db = np.interp(x_new, x_old, range_vector_db)
        elif range_vector_db.shape[0] > INPUT_DIM:
            range_vector_db = range_vector_db[:INPUT_DIM]
            
        return range_vector_db.astype(np.float32)
    except Exception: return None

def _process_synth_file(synth_path):
    """ (v13) 加载 Synth, 确保它是 (250,) 向量 """
    try:
        synth_data = np.load(synth_path).astype(np.float32)
        synth_data = np.squeeze(synth_data) # (250,)
        if synth_data.ndim != 1: return None

        # (v5 逻辑: 不做 log10)
        
        if synth_data.shape[0] < INPUT_DIM:
            x_old = np.linspace(0, synth_data.shape[0]-1, synth_data.shape[0])
            x_new = np.linspace(0, synth_data.shape[0]-1, INPUT_DIM)
            synth_data = np.interp(x_new, x_old, synth_data)
        elif synth_data.shape[0] > INPUT_DIM:
            synth_data = synth_data[:INPUT_DIM]
            
        return synth_data
    except Exception: return None

# =======================================================
# 3. 主预处理函数 (v13 - T=32, D=250)
# =======================================================
def run_preprocessing():
    # ★★★ 这是您 *错误* 的 synth 路径 (但它匹配 F=250) ★★★
    synth_dir = "/home/tianyi/phd/output_rtpose_FINAL_doppler_heatmaps"
    gt_dir = "/data/tianyi/RT-Pose/sequences/101/radar/npy_DZYX_complex"
    person_list = ['01', '02']
    
    # ★★★ 匹配您 *错误* synth 数据的模式 ★★★
    synth_file_pattern = re.compile(r'(\d{2})_(\d{4})_doppler\.npy')

    gt_list_of_windows = []    # (N, 32, 250)
    synth_list_of_windows = [] # (N, 32, 250)

    print(f"开始预处理 (v13 - T=32, F=250)...")
    for p_id in person_list:
        person_index = int(p_id) - 1
        synth_person_dir = os.path.join(synth_dir, p_id)
        if not os.path.isdir(synth_person_dir): continue
        synth_files = sorted([f for f in os.listdir(synth_person_dir) if synth_file_pattern.match(f)])
        
        # ★★★ 核心: 滑动窗口 (SEQ_LEN = 32) ★★★
        for i in trange(len(synth_files) - SEQ_LEN + 1, desc=f"Processing Person {p_id}"):
            gt_sequence_data = []    # (32, 250)
            synth_sequence_data = [] # (32, 250)
            valid_window = True

            for j in range(SEQ_LEN): # 循环 32 次
                synth_filename = synth_files[i+j]
                match = synth_file_pattern.match(synth_filename)
                synth_index = int(match.group(2))
                gt_index = synth_index + GT_INDEX_OFFSET
                gt_filename = f"{gt_index:06d}.npy"
                synth_path = os.path.join(synth_person_dir, synth_filename)
                gt_path = os.path.join(gt_dir, gt_filename)
                if not os.path.exists(gt_path): valid_window = False; break
                
                gt_vec_db = _process_gt_file(gt_path, person_index) # (250,)
                synth_vec = _process_synth_file(synth_path)         # (250,)

                if gt_vec_db is None or synth_vec is None: valid_window = False; break
                gt_sequence_data.append(gt_vec_db)
                synth_sequence_data.append(synth_vec)
            
            if valid_window:
                gt_list_of_windows.append(np.stack(gt_sequence_data))     # (32, 250)
                synth_list_of_windows.append(np.stack(synth_sequence_data)) # (32, 250)

    print(f"\n处理完成! 总共 {len(gt_list_of_windows)} 个序列 (N={len(gt_list_of_windows)}, T=32, D=250)。")
    if not gt_list_of_windows: print("未找到数据。"); return

    gt_array = np.stack(gt_list_of_windows)
    synth_array = np.stack(synth_list_of_windows)

    # --- 归一化 (v5 逻辑) ---
    gt_db_min = np.min(gt_array)
    gt_db_max = np.max(gt_array)
    gt_array_norm = (gt_array - gt_db_min) / (gt_db_max - gt_db_min + 1e-8)
    gt_array_norm = np.clip(gt_array_norm, 0, 1)
    print(f"GT (dB) 归一化: Min={gt_db_min:.2f}, Max={gt_db_max:.2f}")

    synth_min = np.min(synth_array)
    synth_max = np.max(synth_array)
    synth_array_norm = (synth_array - synth_min) / (synth_max - synth_min + 1e-8)
    synth_array_norm = np.clip(synth_array_norm, 0, 1)
    print(f"Synth (Linear) 归一化: Min={synth_min:.2f}, Max={synth_max:.2f}")

    # --- 保存到磁盘 ---
    np.save("doppler_gt.npy", gt_array_norm)
    np.save("synth_data_preprocessed_v13_A.npy", synth_array_norm)
    
    norm_params = {
        "gt_db_min": gt_db_min,
        "gt_db_max": gt_db_max,
        "synth_min": synth_min,
        "synth_max": synth_max
    }
    np.save("norm_params_v13_A.npy", norm_params)
    
    print("预处理数据已保存到 ..._v13_A.npy")
    print("现在您可以运行 train_v13_dkk_style.py 脚本了。")

if __name__ == "__main__":
    warnings.filterwarnings("ignore", message="Casting complex values to real discards the imaginary part") 
    warnings.filterwarnings("ignore", category=UserWarning)
    run_preprocessing()