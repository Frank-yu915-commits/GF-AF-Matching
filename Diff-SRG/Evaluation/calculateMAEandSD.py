import numpy as np
import os
import re
import pandas as pd
from alive_progress import alive_bar
import torch

# ==========================================
# 1. 配置路径与参数
# ==========================================
ROOT_DIR = "/ExtraLargeDrive/tianyi/Midas_dkk_sweep/dkk_seq_output/"
# 指定你要评估哪一个模型的结果文件名
PRED_FILE_NAME = "TRANSFORMER_RECONSTRUCTION_MIDAS_DKK_SWEEP_7.npy" 



def get_cosine_similarity(a, b):
    """
    Calculate Cosine Similarity between two arrays.
    Formula: CS = (a · b) / (||a|| * ||b||)
    """
    a_flat = a.flatten()
    b_flat = b.flatten()
    norm_a = np.linalg.norm(a_flat)
    norm_b = np.linalg.norm(b_flat)
    
    if norm_a == 0 or norm_b == 0: 
        return 0.0
    
    return np.dot(a_flat, b_flat) / (norm_a * norm_b + 1e-8)






def torch_calculate_fid(act1, act2):

    act1, act2 = act1.double(), act2.double()
    mu1, mu2 = act1.mean(dim=0), act2.mean(dim=0)
    
    def torch_cov(m):
        n = m.size(0)
        if n < 2:
            d = m.size(1)
            return torch.zeros((d, d), device=m.device, dtype=m.dtype)
        fact = 1.0 / (n - 1)
        m_centered = m - m.mean(dim=0, keepdim=True)
        return fact * m_centered.t().matmul(m_centered) 
    sigma1, sigma2 = torch_cov(act1), torch_cov(act2)
    diff = mu1 - mu2
    ssdiff = diff.dot(diff).item()

    # 添加更强的正则化，防止奇异矩阵
    eps = 1e-6
    eye = torch.eye(sigma1.size(0), device=sigma1.device, dtype=torch.float64)
    sigma1, sigma2 = sigma1 + eye * eps, sigma2 + eye * eps

    cov_prod = sigma1.mm(sigma2)

    eigvals = torch.linalg.eigvals(cov_prod)
    # 取实部的平方根 (特征值理论上应为非负实数)
    trace_covmean = torch.sum(torch.sqrt(eigvals.real.clamp(min=0))).item()
    
    fid = ssdiff + torch.trace(sigma1).item() + torch.trace(sigma2).item() - 2.0 * trace_covmean
    return max(0.0, fid)

def robust_norm(x, low_pct=0.01, high_pct=0.98, eps=1e-8):
    """
    通用版：支持 2D/3D/4D
    - 2D: 视为 batch=1
    - 3D: 默认第0维为 batch（如时间帧）
    """
    squeeze_back = False
    if x.ndim == 2:
        x = x.unsqueeze(0)   # [1, H, W]
        squeeze_back = True

    flat_x = x.reshape(x.size(0), -1)  # [B, D]
    n = flat_x.size(1)

    low_idx = max(1, int(n * low_pct))
    high_idx = max(1, int(n * high_pct))

    lower_bound, _ = torch.kthvalue(flat_x, low_idx, dim=1)
    upper_bound, _ = torch.kthvalue(flat_x, high_idx, dim=1)

    view_shape = [-1] + [1] * (x.ndim - 1)
    lower_bound = lower_bound.view(*view_shape)
    upper_bound = upper_bound.view(*view_shape)

    x_clipped = torch.clamp(x, min=lower_bound, max=upper_bound)
    x_norm = (x_clipped - lower_bound) / (upper_bound - lower_bound + eps)

    if squeeze_back:
        x_norm = x_norm.squeeze(0)
    return x_norm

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


def align_pred_gt_shapes(y_pred, y_true):
    """
    将 Pred/GT 对齐到完全相同形状，避免 NumPy 广播导致的隐式错误。
    返回: (pred_aligned, gt_aligned, frames)
    """
    if y_pred.ndim == 3 and y_true.ndim == 3:
        length = min(y_pred.shape[0], y_true.shape[0])
        return y_pred[:length], y_true[:length], length

    if y_pred.ndim == 2 and y_true.ndim == 2:
        if y_pred.shape != y_true.shape:
            raise ValueError(f"2D shape mismatch: pred {y_pred.shape} vs gt {y_true.shape}")
        return y_pred, y_true, 1

    if y_pred.ndim == 2 and y_true.ndim == 3:
        if y_pred.shape != y_true.shape[1:]:
            raise ValueError(f"2D/3D shape mismatch: pred {y_pred.shape} vs gt {y_true.shape}")
        y_true_avg = y_true.mean(axis=0)
        return y_pred, y_true_avg, 1

    if y_pred.ndim == 3 and y_true.ndim == 2:
        if y_pred.shape[1:] != y_true.shape:
            raise ValueError(f"3D/2D shape mismatch: pred {y_pred.shape} vs gt {y_true.shape}")
        y_pred_avg = y_pred.mean(axis=0)
        return y_pred_avg, y_true, 1

    raise ValueError(f"Unsupported ndim pair: pred {y_pred.ndim}D vs gt {y_true.ndim}D")


def extract_seq_id_from_pred_name(pred_name):
    """Parse sequence id from names like subject001_235_pred.npy."""
    m = re.search(r'_(\d+)_pred\.npy$', pred_name)
    return m.group(1) if m else None


def collect_eval_pairs(root_dir, pred_file_name):
    """
    Support both layouts:
    1) Nested: root/seq_xxx/{pred, gt_seq_*_raw.npy}
    2) Flat:   root/{*_pred.npy, gt_seq_*_raw.npy}
    """
    pairs = []

    if not os.path.isdir(root_dir):
        return pairs

    sequence_dirs = [
        os.path.join(root_dir, d)
        for d in os.listdir(root_dir)
        if os.path.isdir(os.path.join(root_dir, d))
    ]

    # Mode A: nested folders
    if sequence_dirs:
        for seq_path in sequence_dirs:
            pred_path = os.path.join(seq_path, pred_file_name)
            gt_files = [
                f for f in os.listdir(seq_path)
                if f.startswith('gt_seq_') and f.endswith('_raw.npy')
            ]
            if os.path.exists(pred_path) and gt_files:
                pairs.append((seq_path, pred_path, os.path.join(seq_path, gt_files[0])))
        print(f"Found {len(pairs)} valid Pred/GT pairs in nested folders.")
        return pairs

    # Mode B: flat folder
    files = os.listdir(root_dir)
    gt_files = [f for f in files if f.startswith('gt_seq_') and f.endswith('_raw.npy')]
    print(gt_files)
    pred_files = [f for f in files if f.endswith('_pred.npy') or f.startswith('RECONSTRUCTION_') or f.startswith('TRANSFORMER_RECONSTRUCTION_')]

    print(f"Found {len(pred_files)} candidate Pred files and {len(gt_files)} GT files in flat folder.")

    # Prefer exact prediction name when provided.
    if pred_file_name in files:
        pred_files = [pred_file_name]

    gt_map = {}
    for g in gt_files:
        m = re.search(r'^gt_seq_(\d+)_raw\.npy$', g)
        if m:
            gt_map[m.group(1)] = g

    for p in pred_files:
        seq_id = extract_seq_id_from_pred_name(p)
        gt_name = gt_map.get(seq_id) if seq_id else None

        # Fallback: one GT file in directory pairs with requested pred.
        if gt_name is None and len(gt_files) == 1:
            gt_name = gt_files[0]

        if gt_name is not None:
            pairs.append((root_dir, os.path.join(root_dir, p), os.path.join(root_dir, gt_name)))

    return pairs

# ==========================================
# 2. 核心评估逻辑
# ==========================================
results = []
eval_pairs = collect_eval_pairs(ROOT_DIR, PRED_FILE_NAME)

print(f"Scanning {len(eval_pairs)} candidate Pred/GT pairs...")

with alive_bar(len(eval_pairs), title="Calculating Metrics") as bar:
    for seq_path, pred_path, gt_path in eval_pairs:
        
        try:
            # 加载并处理
            y_pred = np.load(pred_path) # (N, 32, 250)
            y_true = preprocess_gt(np.load(gt_path))
            
            # 形状/时间对齐（显式禁止广播）
            y_pred, y_true, frames = align_pred_gt_shapes(y_pred, y_true)
            
            # 归一化到0-1范围（因为pred可能是归一化的）
            #y_pred_norm = (y_pred - np.min(y_pred)) / (np.max(y_pred) - np.min(y_pred) + 1e-8)
            #y_true_norm = (y_true - np.min(y_true)) / (np.max(y_true) - np.min(y_true) + 1e-8)
            
            y_pred_norm = robust_norm(torch.from_numpy(y_pred)).numpy()
            y_true_norm = robust_norm(torch.from_numpy(y_true)).numpy()

            if y_pred_norm.shape != y_true_norm.shape:
                raise ValueError(f"Aligned shape mismatch after norm: pred {y_pred_norm.shape} vs gt {y_true_norm.shape}")

            # 计算指标 (在归一化空间中)
            mae = np.mean(np.abs(y_true_norm - y_pred_norm))
            rmse = np.sqrt(np.mean((y_true_norm - y_pred_norm)**2))
            standard_deviation = np.std(np.abs(y_true_norm - y_pred_norm))  
            
            cs = get_cosine_similarity(y_true_norm, y_pred_norm)

            if y_true_norm.ndim == 3:
                fid_real = torch.from_numpy(y_true_norm).float().reshape(frames, -1)
                fid_pred = torch.from_numpy(y_pred_norm).float().reshape(frames, -1)
            else:
                fid_real = torch.from_numpy(y_true_norm).float().reshape(1, -1)
                fid_pred = torch.from_numpy(y_pred_norm).float().reshape(1, -1)

            fid = torch_calculate_fid(
                fid_real,
                fid_pred
            )

            # 这里的 Correlation 非常关键，代表波形节奏的一致性
            correlation = np.corrcoef(y_true_norm.flatten(), y_pred_norm.flatten())[0, 1]
            
            results.append({
                'Sequence': os.path.basename(pred_path),
                'Frames': frames,
                'MAE': mae,
                'RMSE': rmse,
                'SD': standard_deviation,
                'Corr': correlation,
                'FID': fid,
                "CS": cs
            })
        except Exception as e:
            print(f"\n[Error] {os.path.basename(pred_path)}: {e}")
        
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
    print(f"Average FID:  {df['FID'].mean():.6f}"),
    print(f"Average CS:   {df['CS'].mean():.6f}")
    
    # 保存结果
    output_csv = f"metrics_report_{PRED_FILE_NAME.replace('.npy', '')}.csv"
    df.to_csv(output_csv, index=False)
    print(f"\nStats saved to {output_csv}")
else:
    print("\n[Failure] No valid Pred/GT pairs found. Please check filenames.")