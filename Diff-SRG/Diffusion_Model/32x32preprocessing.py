import os
import numpy as np
import glob

# ================= 配置路径 =================
input_root_dir = "/ExtraLargeDrive/tianyi/RT-Pose/"
output_dir = "/home/tianyi/phd/Diff-SRG/Diffusion_Model/Processed_32x32_RollingWindow_RTPOSE/"

subjects = ['subject8']

overlap = 16 
window_size = 32 
# ===========================================

def get_spatial_rolling_window(data, window_size, overlap):
    # 输入必须是 (32, Width)
    if data.ndim != 2 or data.shape[0] != 32:
        return None

    height, width = data.shape
    
    # 如果宽度小于窗口，没法切，直接放弃
    if width < window_size:
        return None

    step_size = window_size - overlap
    if step_size <= 0: step_size = 1

    num_windows = (width - window_size) // step_size + 1
    
    if num_windows <= 0:
        return None

    rolling_windows = []
    for i in range(num_windows):
        start_idx = i * step_size
        end_idx = start_idx + window_size
        
        # [双重保险] 强制检查切片宽度
        window = data[:, start_idx:end_idx] 
        if window.shape[1] == window_size: # 只有宽度严格等于 32 才要
            rolling_windows.append(window)

    if len(rolling_windows) == 0:
        return None
        
    return np.array(rolling_windows) # (N, 32, 32)

# 主循环
for subj in subjects:
    subj_path = os.path.join(input_root_dir, subj)
    if not os.path.exists(subj_path): continue

    # 创建目录
    os.makedirs(os.path.join(output_dir, subj, 'real'), exist_ok=True)
    os.makedirs(os.path.join(output_dir, subj, 'synth'), exist_ok=True)

    print(f"Processing {subj}...")
    
    gt_files = [f for f in os.listdir(subj_path) if f.startswith('gt_seq_') and f.endswith('.npy')]

    for gt_file in gt_files:
        try:
            parts = gt_file.split('_')
            if len(parts) < 3: continue
            seq_id = parts[2]
            
            # 路径匹配
            synth_folder = os.path.join(subj_path, f"{seq_id}_seq_output")
            if not os.path.exists(synth_folder): continue
            
            search = os.path.join(synth_folder, "*synthDopplerData_FullHeatmap.npy")
            found = glob.glob(search)
            if not found: continue
            
            # 加载
            real_data = np.load(os.path.join(subj_path, gt_file), allow_pickle=True)
            synth_data = np.load(found[0], allow_pickle=True)

            # 维度修复
            if real_data.ndim == 3: real_data = np.mean(real_data, axis=0)
            if synth_data.ndim == 3: synth_data = np.squeeze(synth_data)

            # 再次检查
            if real_data.ndim != 2 or synth_data.ndim != 2: continue

            # 切片
            r_wins = get_spatial_rolling_window(real_data, window_size, overlap)
            s_wins = get_spatial_rolling_window(synth_data, window_size, overlap)

            if r_wins is not None and s_wins is not None:
                # 数量对齐
                min_len = min(len(r_wins), len(s_wins))
                if min_len > 0:
                    r_wins = r_wins[:min_len]
                    s_wins = s_wins[:min_len]

                    # 保存
                    np.save(os.path.join(output_dir, subj, 'real', f"{subj}_{seq_id}_real.npy"), r_wins)
                    np.save(os.path.join(output_dir, subj, 'synth', f"{subj}_{seq_id}_synth.npy"), s_wins)
                    
        except Exception as e:
            print(f"Error {gt_file}: {e}")

print("Done.")