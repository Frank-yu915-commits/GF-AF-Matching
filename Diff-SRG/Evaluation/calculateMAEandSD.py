import numpy as np
import os
import re
import pandas as pd
from alive_progress import alive_bar

# ==========================================
# 1. 配置路径与参数
# ==========================================
ROOT_DIR = "/ExtraLargeDrive/tianyi/RT-Pose/subject8"
# 指定你要评估哪一个模型的结果文件名
PRED_FILE_NAME = "reconstructed_loso_s8_val7.npy" 

def preprocess_gt(gt_data, target_features=250, target_seq_len=32):
    """保持与训练一致的预处理"""
    if gt_data.ndim == 4:
        gt_data = np.sqrt(gt_data[..., 0]**2 + gt_data[..., 1]**2) if gt_data.shape[-1] == 2 else gt_data.squeeze(-1)
    if gt_data.ndim == 2:
        gt_data = np.expand_dims(gt_data, axis=1)
    
    # 空间/特征维度对齐
    if gt_data.shape[1] > target_seq_len: gt_data = gt_data[:, :target_seq_len, :]
    else: gt_data = np.pad(gt_data, ((0,0), (0, target_seq_len-gt_data.shape[1]), (0,0)), mode='constant')
    
    if gt_data.shape[2] > target_features: gt_data = gt_data[:, :, :target_features]
    else: gt_data = np.pad(gt_data, ((0,0), (0, 0), (0, target_features-gt_data.shape[2])), mode='constant')
    return gt_data

# ==========================================
# 2. 核心评估逻辑
# ==========================================
results = []
# 扫描所有子文件夹
sequence_dirs = [os.path.join(ROOT_DIR, d) for d in os.listdir(ROOT_DIR) if os.path.isdir(os.path.join(ROOT_DIR, d))]

print(f"Scanning {len(sequence_dirs)} sequences in Subject 8...")

with alive_bar(len(sequence_dirs), title="Calculating Metrics") as bar:
    for seq_path in sequence_dirs:
        # 1. 查找预测文件
        pred_path = os.path.join(seq_path, PRED_FILE_NAME)
        
        # 2. 查找文件夹内的 GT 文件 (根据截图格式: gt_seq_XXX_raw.npy)
        gt_files = [f for f in os.listdir(seq_path) if f.startswith('gt_seq_') and f.endswith('_raw.npy')]
        
        if not os.path.exists(pred_path) or not gt_files:
            bar()
            continue
            
        gt_path = os.path.join(seq_path, gt_files[0])
        
        try:
            # 加载并处理
            y_pred = np.load(pred_path) # (N, 32, 250)
            y_true = preprocess_gt(np.load(gt_path))
            
            # 时间对齐
            length = min(y_pred.shape[0], y_true.shape[0])
            y_pred, y_true = y_pred[:length], y_true[:length]
            
            # 归一化到0-1范围（因为pred可能是归一化的）
            y_pred_norm = (y_pred - np.min(y_pred)) / (np.max(y_pred) - np.min(y_pred) + 1e-8)
            y_true_norm = (y_true - np.min(y_true)) / (np.max(y_true) - np.min(y_true) + 1e-8)
            
            # 计算指标 (在归一化空间中)
            mae = np.mean(np.abs(y_true_norm - y_pred_norm))
            rmse = np.sqrt(np.mean((y_true_norm - y_pred_norm)**2))
            standard_deviation = np.std(np.abs(y_true_norm - y_pred_norm))  
            
            # 这里的 Correlation 非常关键，代表波形节奏的一致性
            correlation = np.corrcoef(y_true_norm.flatten(), y_pred_norm.flatten())[0, 1]
            
            results.append({
                'Sequence': os.path.basename(seq_path),
                'Frames': length,
                'MAE': mae,
                'RMSE': rmse,
                'SD': standard_deviation,
                'Corr': correlation
            })
        except Exception as e:
            print(f"\n[Error] {os.path.basename(seq_path)}: {e}")
        
        bar()

# ==========================================
# 3. 结果汇总
# ==========================================
if results:
    df = pd.DataFrame(results)
    print("\n" + "="*60)
    print(f"REPORT FOR {PRED_FILE_NAME}")
    print("="*60)
    print(df.to_string(index=False))
    print("-" * 60)
    print(f"Average MAE:  {df['MAE'].mean():.6f}")
    print(f"Average RMSE: {df['RMSE'].mean():.6f}")
    print(f"Average SD:   {df['SD'].mean():.6f}")
    print(f"Average Corr: {df['Corr'].mean():.6f}")
    
    # 保存结果
    output_csv = f"metrics_report_{PRED_FILE_NAME.replace('.npy', '')}.csv"
    df.to_csv(output_csv, index=False)
    print(f"\nStats saved to {output_csv}")
else:
    print("\n[Failure] No valid Pred/GT pairs found. Please check filenames.")