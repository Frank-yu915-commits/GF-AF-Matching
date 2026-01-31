import numpy as np
import os
import re
from tqdm import tqdm
import random

# =======================================================
# 1. 维度定义 (情况B)
# (这必须与您的训练脚本完全一致)
# =======================================================
SEQ_LEN = 250     # 250 帧 (Time)
INPUT_DIM = 32    # 32 Bins (Velocity)
GT_INDEX_OFFSET = 2
SAMPLE_SIZE = 100 # 抽样50,000帧来估算 (您可以增加或减少)

# =======================================================
# 2. 复制您的 _process_gt_file 函数
# (这是最关键的部分，处理逻辑必须完全一致)
# =======================================================
def _process_gt_file(gt_path, person_index):
    """
    加载一个 4D GT 文件并将其处理为 (32,) 维的 Doppler 向量
    """
    try:
        gt_data_all_persons = np.load(gt_path) 
        print(gt_data_all_persons.shape)
        real_data = gt_data_all_persons[person_index] # (E, A, R)
        print(real_data.shape)
        
        # ★★★ 核心处理 ★★★
        # (D, E, A, R) -> (D,)
        doppler_vector = np.sum(real_data, axis=(0, 1, 2)) 
        
        # 插值/裁剪到 32 Bins
        if doppler_vector.shape[0] < INPUT_DIM:
            x_old = np.linspace(0, doppler_vector.shape[0]-1, doppler_vector.shape[0])
            x_new = np.linspace(0, doppler_vector.shape[0]-1, INPUT_DIM)
            doppler_vector = np.interp(x_new, x_old, doppler_vector)
        elif doppler_vector.shape[0] > INPUT_DIM:
            doppler_vector = doppler_vector[:INPUT_DIM]
        
        return doppler_vector.astype(np.float32)
    except Exception as e:
        print(f"处理 {gt_path} 出错: {e}")
        return None # 加载失败

# =======================================================
# 3. 主分析函数
# =======================================================
def find_normalization_values():
    synth_dir = "/home/tianyi/phd/Diff-SRG/Data_Generation_Pipeline/5_Fine_Grain_Translation/visualisations_mesh_doppler_frame_by_frame_smooth"
    gt_dir = "/data/tianyi/RT-Pose/sequences/101/radar/npy_DZYX_complex"
    person_list = ['01', '02']
    synth_file_pattern = re.compile(r'(\d{2})_(\d{4})_doppler\.npy')

    # valid_gt_files 是一个 (gt_path, person_index) 的元组列表
    valid_gt_files = [] 

    print(f"开始扫描所有有效的 GT 文件...")
    for p_id in person_list:
        person_index = int(p_id) - 1
        synth_person_dir = os.path.join(synth_dir, p_id)
        if not os.path.isdir(synth_person_dir):
            continue
        
        synth_files = sorted([f for f in os.listdir(synth_person_dir) if synth_file_pattern.match(f)])
        
        # 这里我们不再创建 (250) 的窗口，我们只收集所有 *有效* 的 gt 帧
        for synth_filename in tqdm(synth_files, desc=f"Scanning Person {p_id}"):
            match = synth_file_pattern.match(synth_filename)
            if not match: continue
                
            synth_index = int(match.group(2))
            gt_index = synth_index + GT_INDEX_OFFSET
            gt_filename = f"{gt_index:06d}.npy"
            gt_path = os.path.join(gt_dir, gt_filename)
            
            if os.path.exists(gt_path):
                valid_gt_files.append( (gt_path, person_index) )
    
    if not valid_gt_files:
        print("未找到任何有效的 GT 文件。")
        return

    print(f"\n扫描完成! 找到 {len(valid_gt_files)} 个有效的 GT 帧。")
    print(f"将从中随机抽样 {min(SAMPLE_SIZE, len(valid_gt_files))} 帧来估算范围...")

    # 随机抽样
    if len(valid_gt_files) > SAMPLE_SIZE:
        files_to_check = random.sample(valid_gt_files, SAMPLE_SIZE)
    else:
        files_to_check = valid_gt_files

    global_max = -np.inf
    global_min = np.inf

    for gt_path, person_index in tqdm(files_to_check, desc="正在分析..."):
        doppler_vector = _process_gt_file(gt_path, person_index)
        
        if doppler_vector is not None:
            current_max = np.max(doppler_vector)
            current_min = np.min(doppler_vector)
            
            if current_max > global_max:
                global_max = current_max
            if current_min < global_min:
                global_min = current_min

    print("\n========================================================")
    print(f"分析完成！")
    print(f"全局最小值 (Global Min): {global_min}")
    print(f"全局最大值 (Global Max): {global_max}")
    print("========================================================")
    print("\n请将 'Global Max' 的值复制到您的 *训练脚本* 的：")
    print(f"self.data_max = {global_max}")
    print(f"self.data_min = {global_min}")

# =======================================================
# 4. 运行
# =======================================================
if __name__ == "__main__":
    find_normalization_values()