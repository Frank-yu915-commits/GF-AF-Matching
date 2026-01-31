import numpy as np
import os
import re
from tqdm import tqdm, trange
import warnings

# =======================================================
# 1. 维度定义 (v14 - T=32, F_in=250, F_out=32)
# =======================================================
SEQ_LEN = 32      # 32 帧 (Time)
SYNTH_DIM = 250   # 250 Bins (Synth Input - Range)
GT_DIM = 32       # 32 Bins (GT Output - Doppler)
GT_INDEX_OFFSET = 2
EPSILON = 1e-9

# =======================================================
# 2. 数据处理函数
# =======================================================
def _process_gt_file(gt_path, person_index):
    """ (v14) 加载 GT (D=64), 提取 (D,) 向量, 插值为 (32,) """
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
        
        if doppler_vector_db.shape[0] < GT_DIM:
            x_old = np.linspace(0, doppler_vector_db.shape[0]-1, doppler_vector_db.shape[0])
            x_new = np.linspace(0, doppler_vector_db.shape[0]-1, GT_DIM)
            doppler_vector_db = np.interp(x_new, x_old, doppler_vector_db)
        elif doppler_vector_db.shape[0] > GT_DIM:
            doppler_vector_db = doppler_vector_db[:GT_DIM]
        return doppler_vector_db.astype(np.float32)
    except Exception: return None

def _process_synth_file(synth_path):
    """ (v14) 加载 Synth, 确保它是 (250,) 向量 """
    try:
        synth_data = np.load(synth_path).astype(np.float32)
        synth_data = np.squeeze(synth_data) # (250,)
        if synth_data.ndim != 1: return None
        if synth_data.shape[0] < SYNTH_DIM:
            x_old = np.linspace(0, synth_data.shape[0]-1, synth_data.shape[0])
            x_new = np.linspace(0, synth_data.shape[0]-1, SYNTH_DIM)
            synth_data = np.interp(x_new, x_old, synth_data)
        elif synth_data.shape[0] > SYNTH_DIM:
            synth_data = synth_data[:SYNTH_DIM]
        return synth_data
    except Exception: return None

# =======================================================
# 3. 主预处理函数 (v14)
# =======================================================
def run_preprocessing():
    synth_dir = "/home/tianyi/phd/Diff-SRG/Data_Generation_Pipeline/5_Fine_Grain_Translation/visualisations_mesh_doppler_frame_by_frame_smooth"
    gt_dir = "/data/tianyi/RT-Pose/sequences/101/radar/npy_DZYX_complex"
    person_list = ['01', '02']
    synth_file_pattern = re.compile(r'(\d{2})_(\d{4})_doppler\.npy')

    #每个视频生成13个序列 因为有滑框 
    gt_list_of_arrays = []    # (N, 32, 32)
    synth_list_of_arrays = [] # (N, 32, 250)

    print(f"开始预处理 (v14 - T=32, D_in=250, D_out=32)...")
    for p_id in person_list:
        person_index = int(p_id) - 1
        synth_person_dir = os.path.join(synth_dir, p_id)
        if not os.path.isdir(synth_person_dir): continue
        synth_files = sorted([f for f in os.listdir(synth_person_dir) if synth_file_pattern.match(f)])
        
        for i in trange(len(synth_files) - SEQ_LEN + 1, desc=f"Processing Person {p_id}"):
            gt_sequence_data = []    # (32, 32)
            synth_sequence_data = [] # (32, 250)
            valid_window = True
            for j in range(SEQ_LEN):
                synth_filename = synth_files[i+j]
                match = synth_file_pattern.match(synth_filename)
                synth_index = int(match.group(2))
                gt_index = synth_index + GT_INDEX_OFFSET
                gt_filename = f"{gt_index:06d}.npy"
                synth_path = os.path.join(synth_person_dir, synth_filename)
                gt_path = os.path.join(gt_dir, gt_filename)
                if not os.path.exists(gt_path): valid_window = False; break
                
                gt_vec_db = _process_gt_file(gt_path, person_index) # (32,)
                synth_vec = _process_synth_file(synth_path)         # (250,)

                if gt_vec_db is None or synth_vec is None: valid_window = False; break
                gt_sequence_data.append(gt_vec_db)
                synth_sequence_data.append(synth_vec)
            
            if valid_window:
                gt_list_of_arrays.append(np.stack(gt_sequence_data))
                synth_list_of_arrays.append(np.stack(synth_sequence_data))

    print(f"\n处理完成! 总共 {len(gt_list_of_arrays)} 个序列。")
    if not gt_list_of_arrays: print("未找到数据。"); return

    gt_array = np.stack(gt_list_of_arrays)
    synth_array = np.stack(synth_list_of_arrays)

    # --- 归一化 (v5 逻辑) ---
    gt_db_min = np.min(gt_array)
    gt_db_max = np.max(gt_array)
    gt_array_norm = (gt_array - gt_db_min) / (gt_db_max - gt_db_min + 1e-8)
    gt_array_norm = np.clip(gt_array_norm, 0, 1)
    print(f"GT (dB, 32) 归一化: Min={gt_db_min:.2f}, Max={gt_db_max:.2f}")

    synth_min = np.min(synth_array)
    synth_max = np.max(synth_array)
    synth_array_norm = (synth_array - synth_min) / (synth_max - synth_min + 1e-8)
    synth_array_norm = np.clip(synth_array_norm, 0, 1)
    print(f"Synth (Linear, 250) 归一化: Min={synth_min:.2f}, Max={synth_max:.2f}")

    # --- 保存到磁盘 ---
    np.save("gt_data_preprocessed_v14_D32.npy", gt_array_norm)
    np.save("synth_data_preprocessed_v14_D250.npy", synth_array_norm)
    
    norm_params = {
        "gt_db_min": gt_db_min,
        "gt_db_max": gt_db_max,
        "synth_min": synth_min,
        "synth_max": synth_max
    }
    np.save("norm_params_v14.npy", norm_params)
    
    print("预处理数据已保存到 ..._v14.npy")

if __name__ == "__main__":
    warnings.filterwarnings("ignore", message="Casting complex values to real discards the imaginary part") 
    warnings.filterwarnings("ignore", category=UserWarning)
    run_preprocessing()