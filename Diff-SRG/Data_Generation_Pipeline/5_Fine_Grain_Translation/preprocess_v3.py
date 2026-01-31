import numpy as np
import os
import re
from tqdm import tqdm, trange
import warnings

# =======================================================
# 1. 维度定义 (情况B)
# =======================================================
SEQ_LEN = 250
INPUT_DIM = 32
GT_INDEX_OFFSET = 2
EPSILON = 1e-9

# =======================================================
# 2. 数据处理函数 (v5 - 最终版)
# =======================================================
def _process_gt_file(gt_path, person_index):
    """ (v5) 加载 GT, 计算模, 并 *转换为 dB* """
    try:
        gt_data = np.load(gt_path) 
        real_data = None 
        if gt_data.ndim == 5:
            if person_index >= gt_data.shape[0]: return None 
            real_data = gt_data[person_index]
        elif gt_data.ndim == 4:
            if person_index != 0: return None
            real_data = gt_data
        else: return None 
        
        doppler_vector_complex = np.sum(real_data, axis=(1, 2, 3))
        doppler_vector_mag = np.abs(doppler_vector_complex)
        
        # ★★★ GT: 转换为对数尺度 (dB) ★★★
        #使用对数将幅值转换为dB尺度
        doppler_vector_db = 20 * np.log10(doppler_vector_mag + EPSILON)
        
        if doppler_vector_db.shape[0] < INPUT_DIM:
            x_old = np.linspace(0, doppler_vector_db.shape[0]-1, doppler_vector_db.shape[0])
            x_new = np.linspace(0, doppler_vector_db.shape[0]-1, INPUT_DIM)
            doppler_vector_db = np.interp(x_new, x_old, doppler_vector_db)
        elif doppler_vector_db.shape[0] > INPUT_DIM:
            doppler_vector_db = doppler_vector_db[:INPUT_DIM]
            
        return doppler_vector_db.astype(np.float32)
    except Exception: return None

def _process_synth_file(synth_path):
    """ (v5) 加载 Synth, *不* 转换为 dB """
    try:
        synth_data = np.load(synth_path).astype(np.float32)
        synth_data = np.squeeze(synth_data)
        if synth_data.ndim != 1: return None

        # ★★★ 核心修复: 不再进行 20*log10 转换 ★★★
        # synth_data_db = 20 * np.log10(synth_data + EPSILON) # <-- 错误!
        # 我们使用原始的 [0, 1] 直方图
        
        if synth_data.shape[0] < INPUT_DIM:
            x_old = np.linspace(0, synth_data.shape[0]-1, synth_data.shape[0])
            x_new = np.linspace(0, synth_data.shape[0]-1, INPUT_DIM)
            synth_data = np.interp(x_new, x_old, synth_data)
        elif synth_data.shape[0] > INPUT_DIM:
            synth_data = synth_data[:INPUT_DIM]
        return synth_data
    except Exception: return None

# =======================================================
# 3. 主预处理函数 (v5)
# =======================================================
def run_preprocessing():
    synth_dir = "/home/tianyi/phd/Diff-SRG/Data_Generation_Pipeline/5_Fine_Grain_Translation/visualisations_mesh_doppler_frame_by_frame_smooth"
    gt_dir = "/data/tianyi/RT-Pose/sequences/101/radar/npy_DZYX_complex"
    person_list = ['01', '02']
    synth_file_pattern = re.compile(r'(\d{2})_(\d{4})_doppler\.npy')

    gt_list_of_arrays = []    
    synth_list_of_arrays = []

    print(f"开始预处理 (v5 - Synth[Linear] -> GT[dB])...")
    for p_id in person_list:
        # ... (与上一版完全相同的扫描逻辑) ...
        person_index = int(p_id) - 1
        synth_person_dir = os.path.join(synth_dir, p_id)
        if not os.path.isdir(synth_person_dir): continue
        synth_files = sorted([f for f in os.listdir(synth_person_dir) if synth_file_pattern.match(f)])
        for i in trange(len(synth_files) - SEQ_LEN + 1, desc=f"Processing Person {p_id}"):
            gt_sequence_data = []    
            synth_sequence_data = [] 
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
                
                gt_vec_db = _process_gt_file(gt_path, person_index) # (dB)
                synth_vec = _process_synth_file(synth_path)         # (Linear)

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

    # ★★★ 核心修复: 只归一化 GT, Synth 已经是 [0, 1] ★★★
    
    # 1. 归一化 GT (dB)
    gt_db_min = np.min(gt_array)
    gt_db_max = np.max(gt_array)
    gt_array_norm = (gt_array - gt_db_min) / (gt_db_max - gt_db_min + 1e-8)
    gt_array_norm = np.clip(gt_array_norm, 0, 1)
    print(f"GT (dB) 归一化: Min={gt_db_min:.2f}, Max={gt_db_max:.2f}")

    # 2. Synth (Linear) - 它已经是 [0, 1] 了，不需要归一化
    synth_array_norm = synth_array
    print(f"Synth (Linear) 归一化: Min={np.min(synth_array_norm):.2f}, Max={np.max(synth_array_norm):.2f}")

    # --- 保存到磁盘 ---
    np.save("gt_data_preprocessed_v5_db.npy", gt_array_norm)
    np.save("synth_data_preprocessed_v5_linear.npy", synth_array_norm)
    
    # ★★★ 保存归一化参数，以便推理时使用 ★★★
    # (现在我们只需要 GT 的参数)
    norm_params = {
        "gt_db_min": gt_db_min,
        "gt_db_max": gt_db_max
    }
    np.save("norm_params_v5.npy", norm_params)
    
    print("预处理数据已保存到 ..._v5.npy")
    print("归一化参数已保存到 norm_params_v5.npy")

if __name__ == "__main__":
    warnings.filterwarnings("ignore", message="Casting complex values to real discards the imaginary part") 
    warnings.filterwarnings("ignore", category=UserWarning)
    run_preprocessing()