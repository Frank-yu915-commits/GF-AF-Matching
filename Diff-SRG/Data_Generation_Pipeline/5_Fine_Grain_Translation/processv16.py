import numpy as np
import os
import re
from tqdm import tqdm, trange
import warnings


INPUT_DIM = 32    # 32 Bins (Velocity)
GT_INDEX_OFFSET = 2
EPSILON = 1e-9

def _process_gt_file(gt_path, person_index):
    # (v13 中已修复的函数)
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
        doppler_vector_complex = np.sum(real_data, axis=(1, 2, 3)) # (D=64,)
        doppler_vector_mag = np.abs(doppler_vector_complex)
        doppler_vector_db = 20 * np.log10(doppler_vector_mag + EPSILON)
        
        # ★★★ 核心: 插值/裁剪 *D* 轴到 32 ★★★
        if doppler_vector_db.shape[0] < INPUT_DIM:
            x_old = np.linspace(0, doppler_vector_db.shape[0]-1, doppler_vector_db.shape[0])
            x_new = np.linspace(0, doppler_vector_db.shape[0]-1, INPUT_DIM)
            doppler_vector_db = np.interp(x_new, x_old, doppler_vector_db)
        elif doppler_vector_db.shape[0] > INPUT_DIM:
            doppler_vector_db = doppler_vector_db[:INPUT_DIM]
        return doppler_vector_db.astype(np.float32)
    except Exception: return None



# =======================================================
def _process_synth_file(synth_path):
    """ (v13) 加载 Synth, 确保它是 (250,) 向量 """
    try:
        synth_data = np.load(synth_path).astype(np.float32)
        synth_data = np.squeeze(synth_data) # (250,)
        if synth_data.ndim != 1: return None
        # ★★★ 核心: 不再进行 20*log10 转换 ★★★
        
        if synth_data.shape[0] < INPUT_DIM:
            x_old = np.linspace(0, synth_data.shape[0]-1, synth_data.shape[0])
            x_new = np.linspace(0, synth_data.shape[0]-1, INPUT_DIM)
            synth_data = np.interp(x_new, x_old, synth_data)
        elif synth_data.shape[0] > INPUT_DIM:
            synth_data = synth_data[:INPUT_DIM]
            
        return synth_data
    except Exception:
        return None



def run_preprocessing():
    synth_dir = "/home/tianyi/phd/Diff-SRG/Data_Generation_Pipeline/5_Fine_Grain_Translation/visualisations_mesh_doppler_frame_by_frame_smooth"
    gt_dir = "/data/tianyi/RT-Pose/sequences/101/radar/npy_DZYX_complex"
    person_list = ['01', '02']
    synth_file_pattern = re.compile(r'(\d{2})_(\d{4})_doppler\.npy')

    gt_list = []    # (N, 32)
    synth_list = [] # (N, 32)

    print(f"开始预处理 (v16 - 逐帧 F2F)...")
    for p_id in person_list:
        person_index = int(p_id) - 1
        synth_person_dir = os.path.join(synth_dir, p_id)
        if not os.path.isdir(synth_person_dir): continue

        synth_files = sorted([f for f in os.listdir(synth_person_dir) if synth_file_pattern.match(f)])
        
        for synth_filename in tqdm(synth_files, desc=f"Processing Person {p_id}"):
            match = synth_file_pattern.match(synth_filename)
            if not match: continue

            synth_index = int(match.group(2))
            gt_index = synth_index + GT_INDEX_OFFSET
            gt_filename = f"{gt_index:06d}.npy"
            synth_path = os.path.join(synth_person_dir, synth_filename)
            gt_path = os.path.join(gt_dir, gt_filename)

            if not os.path.exists(gt_path): continue
            
            gt_vec_db = _process_gt_file(gt_path, person_index) # (32,)
            synth_vec = _process_synth_file(synth_path)         # (32,)

            if gt_vec_db is None or synth_vec is None: continue
            
            gt_list.append(gt_vec_db)
            synth_list.append(synth_vec)

    print(f"\n处理完成! 总共 {len(gt_list)} 个有效帧。")
    if not gt_list: print("未找到数据。"); return

    gt_array = np.stack(gt_list)
    synth_array = np.stack(synth_list)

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
    np.save("gt_data_preprocessed_v16_F2F.npy", gt_array_norm)
    np.save("synth_data_preprocessed_v16_F2F.npy", synth_array_norm)
    
    norm_params = {
        "gt_db_min": gt_db_min,
        "gt_db_max": gt_db_max,
        "synth_min": synth_min,
        "synth_max": synth_max
    }
    np.save("norm_params_v16_F2F.npy", norm_params)
    
    print("预处理数据已保存到 ..._v16_F2F.npy")

if __name__ == "__main__":
    warnings.filterwarnings("ignore", message="Casting complex values to real discards the imaginary part") 
    warnings.filterwarnings("ignore", category=UserWarning)
    run_preprocessing()