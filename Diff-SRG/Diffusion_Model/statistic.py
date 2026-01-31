import os
import numpy as np
import glob

# 改成你的训练集路径 (包含 subject1, subject2... 的那个大文件夹)
TRAIN_ROOT = "/home/tianyi/phd/Diff-SRG/Diffusion_Model/Processed_32x32_RollingWindow_RTPOSE1"
# 训练用的 subject 列表 (必须和训练代码里的一样)
TRAIN_SUBJECTS = ['subject1', 'subject2', 'subject3', 'subject4', 'subject5', 'subject6', 'subject8'] # 确认一下 subject8 是否也在训练集里？如果是测试集应该排除

def get_max_val(subjects, sub_folder):
    max_val = -float('inf')
    min_val = float('inf')
    count = 0
    
    for subj in subjects:
        folder = os.path.join(TRAIN_ROOT, subj, sub_folder)
        if not os.path.exists(folder): continue
        
        files = glob.glob(os.path.join(folder, "*.npy"))
        for f in files:
            data = np.load(f)
            curr_max = np.max(data)
            curr_min = np.min(data)
            if curr_max > max_val: max_val = curr_max
            if curr_min < min_val: min_val = curr_min
            count += 1
            
    return min_val, max_val, count

print("正在计算训练集统计值 (这可能需要几分钟)...")

# 1. 计算 Synth (Input) 的最大值
synth_min, synth_max, n_s = get_max_val(TRAIN_SUBJECTS, 'synth')
print(f"✅ Synth (Input) - Min: {synth_min}, Max: {synth_max} (Scanned {n_s} files)")

# 2. 计算 Real (GT) 的最大值
real_min, real_max, n_r = get_max_val(TRAIN_SUBJECTS, 'real')
print(f"✅ Real (Target) - Min: {real_min}, Max: {real_max} (Scanned {n_r} files)")