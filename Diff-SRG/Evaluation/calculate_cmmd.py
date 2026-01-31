import numpy as np
import os
import torch
from sklearn.metrics.pairwise import rbf_kernel
from alive_progress import alive_bar

def calculate_cmmd(x, y, gamma=None):
    """
    计算两个分布之间的 MMD (Maximum Mean Discrepancy)
    x, y: (Batch, Features)
    """
    # 将 (N, 32, 250) 展平为 (N, 8000) 以对比每一帧的分布
    x = x.reshape(x.shape[0], -1)
    y = y.reshape(y.shape[0], -1)
    
    xx = rbf_kernel(x, x, gamma)
    yy = rbf_kernel(y, y, gamma)
    xy = rbf_kernel(x, y, gamma)
    
    return np.mean(xx) + np.mean(yy) - 2 * np.mean(xy)

# ==========================================
# 评估逻辑
# ==========================================
ROOT_DIR = "/ExtraLargeDrive/tianyi/RT-Pose/subject8"
PRED_FILE = "reconstructed_loso_s8_val1.npy" # 使用刚才跑通的文件

all_cmmds = []
sequence_dirs = [os.path.join(ROOT_DIR, d) for d in os.listdir(ROOT_DIR) if os.path.isdir(os.path.join(ROOT_DIR, d))]

print(f"Starting CMMD evaluation for {len(sequence_dirs)} sequences...")

with alive_bar(len(sequence_dirs), title="CMMD Evaluation") as bar:
    for seq_path in sequence_dirs:
        pred_path = os.path.join(seq_path, PRED_FILE)
        # 自动匹配文件夹内的 GT
        gt_files = [f for f in os.listdir(seq_path) if f.startswith('gt_seq_') and f.endswith('_raw.npy')]
        
        if not os.path.exists(pred_path) or not gt_files:
            bar()
            continue
            
        try:
            # 这里的 y_true 需要经过你之前的 preprocess_gt 函数对齐到 (N, 32, 250)
            y_pred = np.load(pred_path)
            # 假设你已经定义了之前的 preprocess_gt 函数
            y_true = preprocess_gt(np.load(os.path.join(seq_path, gt_files[0])))
            
            # 对齐帧数
            L = min(y_pred.shape[0], y_true.shape[0])
            cmmd_val = calculate_cmmd(y_true[:L], y_pred[:L])
            all_cmmds.append(cmmd_val)
        except Exception as e:
            print(f"Error: {e}")
        bar()

if all_cmmds:
    print(f"\nFinal Average CMMD for Subject 8: {np.mean(all_cmmds):.6f}")