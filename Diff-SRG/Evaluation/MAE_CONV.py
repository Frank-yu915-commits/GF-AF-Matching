import numpy as np
import os
import pandas as pd
from alive_progress import alive_bar

# ==========================================
# 配置路径与参数
# ==========================================
ROOT_DIR = "/ExtraLargeDrive/tianyi/RT-Pose/subject8"
# 指定要评估的重建文件名
PRED_FILE_NAME = "reconstructed_convolutions_val7.npy"

# ==========================================
# 核心评估逻辑
# ==========================================
results = []
# 扫描所有子文件夹
sequence_dirs = [os.path.join(ROOT_DIR, d) for d in os.listdir(ROOT_DIR) if os.path.isdir(os.path.join(ROOT_DIR, d))]

print(f"Scanning {len(sequence_dirs)} sequences in Subject 8...")
print(f"Looking for: {PRED_FILE_NAME}\n")

with alive_bar(len(sequence_dirs), title="Calculating Metrics") as bar:
    for seq_path in sequence_dirs:
        # 1. 查找预测文件
        pred_path = os.path.join(seq_path, PRED_FILE_NAME)
        
        # 2. 查找 GT 文件 (gt_seq_XXX_raw.npy)
        gt_files = [f for f in os.listdir(seq_path) if f.startswith('gt_seq_') and f.endswith('_raw.npy')]
        
        if not os.path.exists(pred_path):
            bar()
            continue
            
        if not gt_files:
            bar()
            continue
            
        gt_path = os.path.join(seq_path, gt_files[0])
        
        try:
            # 加载数据
            y_pred = np.load(pred_path)  # 应该是 (32, 250)
            y_true = np.load(gt_path)    # 应该是 (N, 32, 250)
            
            print(f"{os.path.basename(seq_path)}: pred={y_pred.shape}, gt={y_true.shape}")
            
            # 如果pred是2D (32, 250)，需要与GT的每一帧比较
            if y_pred.ndim == 2 and y_true.ndim == 3:
                # 对GT的所有帧取平均，得到 (32, 250)
                y_true_avg = np.mean(y_true, axis=0)
                
                # 归一化GT到0-1范围（因为pred是归一化的）
                y_true_norm = (y_true_avg - np.min(y_true_avg)) / (np.max(y_true_avg) - np.min(y_true_avg))
                
                # 计算指标（在归一化空间中）
                mae = np.mean(np.abs(y_true_norm - y_pred))
                standard_deviation = np.std(np.abs(y_true_norm - y_pred))
                rmse = np.sqrt(np.mean((y_true_norm - y_pred)**2))
                correlation = np.corrcoef(y_true_norm.flatten(), y_pred.flatten())[0, 1]
                
                results.append({
                    'Sequence': os.path.basename(seq_path),
                    'GT_Frames': y_true.shape[0],
                    'SD': standard_deviation,
                    'MAE': mae,
                    'RMSE': rmse,
                    'Corr': correlation
                })
            elif y_pred.ndim == 3 and y_true.ndim == 3:
                # 如果都是3D，进行时间对齐
                length = min(y_pred.shape[0], y_true.shape[0])
                y_pred_aligned = y_pred[:length]
                y_true_aligned = y_true[:length]
                
                mae = np.mean(np.abs(y_true_aligned - y_pred_aligned))
                standard_deviation = np.std(np.abs(y_true_aligned - y_pred_aligned))
                rmse = np.sqrt(np.mean((y_true_aligned - y_pred_aligned)**2))   
                correlation = np.corrcoef(y_true_aligned.flatten(), y_pred_aligned.flatten())[0, 1]
                
                results.append({
                    'Sequence': os.path.basename(seq_path),
                    'GT_Frames': y_true.shape[0],
                    'SD': standard_deviation,
                    'MAE': mae,
                    'RMSE': rmse,
                    'Corr': correlation
                })
            else:
                print(f"  [Skip] Dimension mismatch: pred={y_pred.shape}, gt={y_true.shape}")
                
        except Exception as e:
            print(f"  [Error] {os.path.basename(seq_path)}: {e}")
        
        bar()

# ==========================================
# 结果汇总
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
