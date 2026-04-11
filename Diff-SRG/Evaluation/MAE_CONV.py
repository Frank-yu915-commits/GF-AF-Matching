
import numpy as np
import os
import pandas as pd
from alive_progress import alive_bar
import torch
import re


ROOT_DIR = "/ExtraLargeDrive/tianyi/Midas_dkk_sweep"
PRED_FILE_NAME = "RECONSTRUCTION_MIDAS_DKK_SWEEP_9.npy"


def get_cosine_similarity(a, b):
    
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

# ==========================================
# 核心评估逻辑
# ==========================================
def extract_seq_id_from_pred_name(pred_name):
    """Try to parse sequence id from names like subject001_235_pred.npy."""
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
        print(gt_files)
        return pairs

    # Mode B: flat folder
    files = os.listdir(root_dir)
    gt_files = [f for f in files if f.startswith('gt_seq_') and f.endswith('_raw.npy')]
    pred_files = [f for f in files if f.endswith('_pred.npy')]

    print(f"Found {len(pred_files)} Pred files and {len(gt_files)} GT files in flat folder.")
    print(gt_files)

    # Keep backward compatibility: if user specifies an exact pred name and it exists, prioritize it.
    if pred_file_name in pred_files:
        pred_files = [pred_file_name]

    gt_map = {}
    for g in gt_files:
        m = re.search(r'^gt_seq_(\d+)_raw\.npy$', g)
        if m:
            gt_map[m.group(1)] = g

    for p in pred_files:
        seq_id = extract_seq_id_from_pred_name(p)
        gt_name = gt_map.get(seq_id) if seq_id else None

        # Fallback: if pred has no seq id but there is only one GT file, pair with it.
        if gt_name is None and len(gt_files) == 1:
            gt_name = gt_files[0]

        if gt_name is not None:
            pairs.append((root_dir, os.path.join(root_dir, p), os.path.join(root_dir, gt_name)))

    return pairs


results = []
eval_pairs = collect_eval_pairs(ROOT_DIR, PRED_FILE_NAME)

print(f"Scanning {len(eval_pairs)} candidate Pred/GT pairs in Subject dkk...")
print(f"Looking for: {PRED_FILE_NAME}\n")

with alive_bar(len(eval_pairs), title="Calculating Metrics") as bar:
    for seq_path, pred_path, gt_path in eval_pairs:
        
        try:
            # 加载数据
            y_pred = np.load(pred_path)  # 预期形状: (32, 250) 或 (N, 32, 250)
            y_true = np.load(gt_path)    # 预期形状: (N, 32, 250)
            eps = 1e-8
            
            if y_pred.ndim == 2 and y_true.ndim == 3:
                # 对 GT 的所有时间帧取平均，得到 (32, 250) 的平均图
                y_true_avg = np.mean(y_true, axis=0)

                scale = np.mean(y_true_avg) / (np.mean(y_pred) + eps)
                y_pred_aligned = y_pred * scale

                y_true_avg_t = torch.from_numpy(y_true_avg).float()
                y_pred_t = torch.from_numpy(y_pred_aligned).float()

                y_true_norm = robust_norm(y_true_avg_t).numpy()
                y_pred_norm = robust_norm(y_pred_t).numpy()



                cs = get_cosine_similarity(y_pred_norm, y_true_norm)
                mae = np.mean(np.abs(y_true_norm - y_pred_norm))

                
                sd = np.std(np.abs(y_true_norm - y_pred_norm))
                rmse = np.sqrt(np.mean((y_true_norm - y_pred_norm) ** 2))
                corr = np.corrcoef(y_true_norm.flatten(), y_pred_norm.flatten())[0, 1]
                fid = torch_calculate_fid(
                    robust_norm(y_true_avg_t).reshape(1, -1),
                    robust_norm(y_pred_t).reshape(1, -1)
                )
                
                results.append({
                    'Sequence': os.path.basename(pred_path),
                    'GT_Frames': y_true.shape[0],
                    'CS': cs,
                    'MAE': mae,
                    'SD': sd,
                    'RMSE': rmse,
                    'Corr': corr,
                    'FID': fid
                })

            # 情况 B: 预测结果和 GT 都是 3D 序列 (N, 32, 250)
            elif y_pred.ndim == 3 and y_true.ndim == 3:
                length = min(y_pred.shape[0], y_true.shape[0])
                y_pred_aligned = y_pred[:length]
                y_true_aligned = y_true[:length]

                scale = np.mean(y_true_aligned) / (np.mean(y_pred_aligned) + eps)
                y_pred_aligned = y_pred_aligned * scale
                
                # 直接计算整个序列的余弦相似度
                cs = get_cosine_similarity(y_pred_aligned, y_true_aligned)
                
                mae = np.mean(np.abs(y_true_aligned - y_pred_aligned))
                
                sd = np.std(np.abs(y_true_aligned - y_pred_aligned))
                rmse = np.sqrt(np.mean((y_true_aligned - y_pred_aligned)**2))   
                corr = np.corrcoef(y_true_aligned.flatten(), y_pred_aligned.flatten())[0, 1]
                fid = torch_calculate_fid(
                    robust_norm(torch.from_numpy(y_true_aligned).float()).reshape(length, -1),
                    robust_norm(torch.from_numpy(y_pred_aligned).float()).reshape(length, -1)
                )
                results.append({
                    'Sequence': os.path.basename(pred_path),
                    'GT_Frames': y_true.shape[0],
                    'CS': cs,
                    'MAE': mae,
                    'SD': sd,
                    'RMSE': rmse,
                    'Corr': corr,
                    'FID': fid
                })

                print(results)

            # 情况 C: 预测结果和 GT 都是 2D (32, 250)
            elif y_pred.ndim == 2 and y_true.ndim == 2:
                if y_pred.shape != y_true.shape:
                    print(f"  [Skip] Shape mismatch at {os.path.basename(pred_path)}: {y_pred.shape} vs {y_true.shape}")
                else:
                    scale = np.mean(y_true) / (np.mean(y_pred) + eps)
                    y_pred_aligned = y_pred * scale

                    y_true_t = torch.from_numpy(y_true).float()
                    y_pred_t = torch.from_numpy(y_pred_aligned).float()

                    y_true_norm = robust_norm(y_true_t).numpy()
                    y_pred_norm = robust_norm(y_pred_t).numpy()

                    cs = get_cosine_similarity(y_pred_norm, y_true_norm)
                    mae = np.mean(np.abs(y_true_norm - y_pred_norm))

                    sd = np.std(np.abs(y_true_norm - y_pred_norm))
                    rmse = np.sqrt(np.mean((y_true_norm - y_pred_norm) ** 2))
                    corr = np.corrcoef(y_true_norm.flatten(), y_pred_norm.flatten())[0, 1]
                    fid = torch_calculate_fid(
                        robust_norm(y_true_t).reshape(1, -1),
                        robust_norm(y_pred_t).reshape(1, -1)
                    )

                    results.append({
                        'Sequence': os.path.basename(pred_path),
                        'GT_Frames': 1,
                        'CS': cs,
                        'MAE': mae,
                        'SD': sd,
                        'RMSE': rmse,
                        'Corr': corr,
                        'FID': fid
                    })

            else:
                print(f"  [Skip] Dimension mismatch at {os.path.basename(pred_path)}")
                
        except Exception as e:
            print(f"  [Error] {os.path.basename(pred_path)}: {e}")
        
        bar()

# ==========================================
# 结果汇总与保存
# ==========================================
if results:
    df = pd.DataFrame(results)
    print("\n" + "="*70)
    print(f" FINAL EVALUATION REPORT: {PRED_FILE_NAME} ")
    print("="*70)   
    print(df.to_string(index=False))
    print("-" * 70)
    print(f"Average Cosine Similarity (CS): {df['CS'].mean():.6f} (Higher Better)")
    print(f"Average Mean Absolute Error (MAE): {df['MAE'].mean():.6f} (Lower Better)")
    print(f"Average RMSE:                  {df['RMSE'].mean():.6f}")
    print(f"Average SD:                    {df['SD'].mean():.6f}")
    print(f"Average Correlation:           {df['Corr'].mean():.6f}")
    print(f"Average FID:                   {df['FID'].mean():.6f} (Lower Better)")
    
    # 保存结果到 CSV
    output_csv = f"metrics_report_{PRED_FILE_NAME.replace('.npy', '')}.csv"
    df.to_csv(output_csv, index=False)
    print(f"\nResults saved to: {output_csv}")
else:
    print("\n[Failure] No valid Pred/GT pairs found.")