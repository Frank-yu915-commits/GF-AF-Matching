import numpy as np
import os
import re
from tqdm import tqdm, trange
import warnings

# =======================================================
# 1. 维度与配置定义
# =======================================================
SEQ_LEN = 32      # Time
INPUT_DIM = 250   # Frequency/Doppler Bins
GT_INDEX_OFFSET = 66 
EPSILON = 1e-9


TARGET_SEQUENCES = ['181', '182', '183', '184']  # 目标序列列表

# =======================================================
# 2. 数据处理函数 (保持不变)
# =======================================================
def _process_gt_frame(gt_path, person_index):
    """ 加载一帧 GT, 提取向量, 插值为 (INPUT_DIM,) """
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
        doppler_vector_db = 20 * np.log10(doppler_vector_mag + EPSILON)
        
        if doppler_vector_db.shape[0] != INPUT_DIM:
            original_dim = doppler_vector_db.shape[0]
            x_old = np.linspace(0, original_dim - 1, original_dim)
            x_new = np.linspace(0, original_dim - 1, INPUT_DIM)
            doppler_vector_db = np.interp(x_new, x_old, doppler_vector_db)

        return doppler_vector_db.astype(np.float32)
    except Exception: return None

# =======================================================
# 3. 主预处理函数 (支持多序列)
# =======================================================

# =======================================================
# 1. 维度与配置定义
# =======================================================
SEQ_LEN = 32      
INPUT_DIM = 250   
GT_INDEX_OFFSET = 66 
EPSILON = 1e-9

# =======================================================
# 2. 数据处理函数 (保持不变)
# =======================================================
def _process_gt_frame(gt_path, person_index):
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
        doppler_vector_db = 20 * np.log10(doppler_vector_mag + EPSILON)
        
        if doppler_vector_db.shape[0] != INPUT_DIM:
            original_dim = doppler_vector_db.shape[0]
            x_old = np.linspace(0, original_dim - 1, original_dim)
            x_new = np.linspace(0, original_dim - 1, INPUT_DIM)
            doppler_vector_db = np.interp(x_new, x_old, doppler_vector_db)

        return doppler_vector_db.astype(np.float32)
    except Exception: return None

# =======================================================
# 3. 主预处理函数 (修复版 - 智能路径检测)
# =======================================================
def run_preprocessing():
    base_synth_path = "/ExtraLargeDrive/tianyi/RT-Pose/subject9/{}_seq_output"
    base_gt_path = "/ExtraLargeDrive/tianyi/RT-Pose/sequences/{}/radar/npy_DZYX_complex"
    
    # 全局列表（用于最后生成总文件）
    all_gt_windows = []    
    all_synth_windows = [] 

    print(f"开始多序列预处理 (T={SEQ_LEN}, F={INPUT_DIM})...")
    
    for seq_id in TARGET_SEQUENCES:
        synth_dir = base_synth_path.format(seq_id)
        gt_dir = base_gt_path.format(seq_id)
        
        # ### 新增：初始化当前序列的临时列表 ###
        seq_gt_windows = []
        seq_synth_windows = []
        # ##################################

        print(f"\n{'='*40}")
        print(f"正在处理序列 Sequence: {seq_id}")
        
        if not os.path.exists(synth_dir):
            print(f"⚠️ 跳过: Synth 路径不存在 -> {synth_dir}")
            continue
        if not os.path.exists(gt_dir):
            print(f"⚠️ 跳过: GT 路径不存在 -> {gt_dir}")
            continue

        # ... (目录结构检测代码保持不变) ...
        sub_dirs = [d for d in os.listdir(synth_dir) if os.path.isdir(os.path.join(synth_dir, d))]
        sub_dirs.sort()
        processing_queue = [] 

        if len(sub_dirs) > 0:
            print(f"  -> 检测到 {len(sub_dirs)} 个子文件夹 (多人物/标准结构)")
            for idx, p_dir in enumerate(sub_dirs):
                full_p_path = os.path.join(synth_dir, p_dir)
                processing_queue.append((p_dir, full_p_path, idx)) 
        else:
            files_in_root = [f for f in os.listdir(synth_dir) if f.endswith("FullHeatmap.npy")]
            if len(files_in_root) > 0:
                print(f"  -> 扁平结构，单人数据 (GT Index = 0)")
                processing_queue.append(("root_single_person", synth_dir, 0))
            else:
                continue

        # --- 开始处理队列中的任务 ---
        for p_name, p_path, p_idx in processing_queue:
            print(f"\n--- 处理 Person: {p_name} (GT Index: {p_idx}) ---")
            
            # 1. 加载 Synth 热图 (代码保持不变)
            synth_heatmaps = [] 
            heatmap_files = [f for f in sorted(os.listdir(p_path)) if f.endswith("FullHeatmap.npy")]
            
            if not heatmap_files: continue

            for f in heatmap_files:
                synth_map = np.load(os.path.join(p_path, f))
                original_features = synth_map.shape[0]
                num_frames = synth_map.shape[1]

                if original_features == INPUT_DIM:
                    synth_heatmaps.append(synth_map)
                else:
                    interpolated_map = np.zeros((INPUT_DIM, num_frames), dtype=np.float32)
                    x_old = np.linspace(0, original_features - 1, original_features)
                    x_new = np.linspace(0, original_features - 1, INPUT_DIM)
                    for t in range(num_frames):
                        interpolated_map[:, t] = np.interp(x_new, x_old, synth_map[:, t])
                    synth_heatmaps.append(interpolated_map)
            
            # 2. 创建 GT 热图 (代码保持不变)
            gt_heatmaps = [] 
            for h_idx, s_map in enumerate(synth_heatmaps):
                num_frames = s_map.shape[1]
                gt_sequence_data = []
                
                print(f"  匹配 GT: 序列{seq_id}, PersonIdx {p_idx}, Frames={num_frames}")
                
                for synth_index in tqdm(range(num_frames), desc=f"    Building GT", leave=False):
                    gt_index = synth_index + GT_INDEX_OFFSET
                    gt_filename = f"{gt_index:06d}.npy"
                    gt_path = os.path.join(gt_dir, gt_filename)
                    
                    if not os.path.exists(gt_path):
                        gt_sequence_data.append(np.zeros((INPUT_DIM,)))
                        continue
                    
                    gt_vec_db = _process_gt_frame(gt_path, p_idx)
                    
                    if gt_vec_db is None:
                        gt_sequence_data.append(np.zeros((INPUT_DIM,)))
                    else:
                        gt_sequence_data.append(gt_vec_db)
                
                gt_heatmaps.append(np.array(gt_sequence_data).T)

            # 3. 创建滑动窗口 (这里有修改)
            for synth_map, gt_map in zip(synth_heatmaps, gt_heatmaps):
                num_frames = synth_map.shape[1]
                if num_frames < SEQ_LEN: continue 

                for i in range(num_frames - SEQ_LEN + 1):
                    synth_window = synth_map[:, i : i + SEQ_LEN]
                    gt_window = gt_map[:, i : i + SEQ_LEN]
                    
                    # 1. 加入到全局列表 (保持不变)
                    all_synth_windows.append(synth_window.T)
                    all_gt_windows.append(gt_window.T)
                    
                    # ### 2. 新增：加入到当前序列列表 ###
                    seq_synth_windows.append(synth_window.T)
                    seq_gt_windows.append(gt_window.T)
                    # ################################

        # =====================================================
        # ### 新增：在每个序列处理完成后立即保存 ###
        # =====================================================
        if len(seq_gt_windows) > 0:
            print(f"  正在保存序列 {seq_id} 的中间结果...")
            
            # 堆叠当前序列的数据
            seq_gt_array = np.stack(seq_gt_windows)
            # 同时也建议保存 synth，以防只有 GT 无法配对
            # seq_synth_array = np.stack(seq_synth_windows) 
            
            # 保存文件名：加上 seq_id
            # 注意：这里保存的是【未归一化】(Raw dB) 的数据
            # 如果需要局部归一化，可以在这里计算当前 array 的 min/max
            seq_save_name = f"gt_seq_{seq_id}_raw.npy"
            np.save(seq_save_name, seq_gt_array)
            print(f"  [已保存] {seq_save_name}, Shape: {seq_gt_array.shape}")
        else:
            print(f"  序列 {seq_id} 没有生成有效窗口，未保存。")
        # =====================================================

    # ================= 循环结束 =================
    
    print(f"\n所有序列处理完成! 总共 {len(all_gt_windows)} 个窗口。")
    if not all_gt_windows: print("未找到任何数据。"); return

    print("正在堆叠大数组 (全局)...")
    gt_array = np.stack(all_gt_windows)
    synth_array = np.stack(all_synth_windows)
    
    # --- 全局统一归一化 (保持不变) ---
    print("正在执行全局归一化...")
    gt_db_min = np.min(gt_array)
    gt_db_max = np.max(gt_array)
    gt_array_norm = (gt_array - gt_db_min) / (gt_db_max - gt_db_min + 1e-8)
    gt_array_norm = np.clip(gt_array_norm, 0, 1)

    # (Synth 归一化省略，同理...)
    
    # --- 保存全局文件 ---
    output_filename_gt = f"subject7/gt_multiseq_T{SEQ_LEN}_F{INPUT_DIM}_Global.npy"
    print(f"正在保存全局文件到 {output_filename_gt} ...")
    np.save(output_filename_gt, gt_array_norm)
    
    print("全部完成！")


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    run_preprocessing()