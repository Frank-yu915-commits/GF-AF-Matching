
import numpy as np
import os
import pandas as pd
from alive_progress import alive_bar
import torch
import torch.nn.functional as F
import re
from sklearn.metrics.pairwise import rbf_kernel


ROOT_DIR = os.environ.get("EVAL_ROOT_DIR", "/ExtraLargeDrive/tianyi/subject30/dkk_seq_output")
PRED_FILE_NAME = os.environ.get("EVAL_PRED_FILE_NAME", "Subject9_DKK_RECON_UNET_CORRECT_DIMENSION_SUbj9_USING_DKK.npy")


def calculate_cmmd(x, y,  gamma=None):
    """MMD via RBF kernel. x, y: (N, ...) -> flattened to (N, D)."""
    x = np.asarray(x, dtype=np.float64).reshape(x.shape[0], -1)
    y = np.asarray(y, dtype=np.float64).reshape(y.shape[0], -1)
    xx = rbf_kernel(x, x, gamma)
    yy = rbf_kernel(y, y, gamma)
    xy = rbf_kernel(x, y, gamma)
    return float(np.mean(xx) + np.mean(yy) - 2 * np.mean(xy)) * 1000.0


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


def resize_spatial_np(x, target_hw):
    """Resize 2D/3D numpy arrays on spatial dims to target (H, W)."""
    target_h, target_w = target_hw

    if x.ndim == 2:
        t = torch.from_numpy(x).float().unsqueeze(0).unsqueeze(0)  # [1,1,H,W]
        out = F.interpolate(t, size=(target_h, target_w), mode='bilinear', align_corners=False)
        return out.squeeze(0).squeeze(0).numpy()

    if x.ndim == 3:
        t = torch.from_numpy(x).float().unsqueeze(1)  # [N,1,H,W]
        out = F.interpolate(t, size=(target_h, target_w), mode='bilinear', align_corners=False)
        return out.squeeze(1).numpy()

    return x

# ==========================================
# 核心评估逻辑
# ==========================================
def extract_seq_id_from_pred_name(pred_name):
    """Try to parse sequence id from names like _SUbjx.npy."""
    m = re.search(r'_(\d+)_SUbj\d\.npy$', pred_name)
    return m.group(1) if m else None


def extract_seq_id_from_text(text):
    """Extract a likely sequence id from text by using the last number group."""
    matches = re.findall(r'(\d+)', text)
    return matches[-1] if matches else None


def pick_gt_for_pred(pred_name, gt_files, seq_id=None):
    """Pick GT file for a prediction using common naming conventions."""
   

    if seq_id:
        gt_name = f"{seq_id}.npy"
        if gt_name in gt_files:
            return gt_name

        

    if len(gt_files) == 1:
        return gt_files[0]

    print(f"  [Warning] Multiple GT files found for {pred_name} with seq_id={seq_id}. Cannot disambiguate.")

    return None


def _collect_gt_paths(search_dir):
    """Collect GT candidates from one directory and return full paths."""
    if not os.path.isdir(search_dir):
        return []

    gt_paths = []
    for f in os.listdir(search_dir):
        f_lower = f.lower()
        if re.fullmatch(r'\d+\.npy', f):
            gt_paths.append(os.path.join(search_dir, f))
            continue
        if re.fullmatch(r'gt_seq_\d+_raw\.npy', f):
            gt_paths.append(os.path.join(search_dir, f))
            continue
        if f.endswith('_real.npy'):
            gt_paths.append(os.path.join(search_dir, f))
            continue
        if f_lower == 'dkk.npy':
            gt_paths.append(os.path.join(search_dir, f))

    return gt_paths


def _pick_gt_path_for_pred(pred_name, gt_paths, seq_id=None):
    """Pick a GT full path from possibly mixed directories (root + parent)."""
    if not gt_paths:
        return None

    by_name = {os.path.basename(p).lower(): p for p in gt_paths}

    if seq_id is not None:
        seq_key = f"{seq_id}.npy".lower()
        if seq_key in by_name:
            return by_name[seq_key]

        seq_raw_key = f"gt_seq_{seq_id}_raw.npy".lower()
        if seq_raw_key in by_name:
            return by_name[seq_raw_key]

    # Common user layout: parent directory contains one generic dkk.npy GT.
    if 'dkk.npy' in by_name:
        return by_name['dkk.npy']

    if len(gt_paths) == 1:
        return gt_paths[0]

    print(f"  [Warning] Multiple GT candidates found for {pred_name} with seq_id={seq_id}. Cannot disambiguate.")
    return None


def collect_eval_pairs(root_dir, pred_file_name):
    """
    Support both layouts:
    1) Nested: root/seq_xxx/{pred, <sequence_id>.npy}
    2) Flat:   root/{*_pred.npy, <sequence_id>.npy}
    """
    pairs = []

    if not os.path.isdir(root_dir):
        print(f"[Error] ROOT_DIR does not exist: {root_dir}")
        print("Hint: set EVAL_ROOT_DIR to a valid folder before running.")
        return pairs

    sequence_dirs = [
        os.path.join(root_dir, d)
        for d in os.listdir(root_dir)
        if os.path.isdir(os.path.join(root_dir, d))
    ]

    # Mode A: nested folders
    if sequence_dirs:
        for seq_path in sequence_dirs:
            entries = os.listdir(seq_path)
            pred_paths = []

            explicit_pred_path = os.path.join(seq_path, pred_file_name)
            if os.path.exists(explicit_pred_path):
                pred_paths = [explicit_pred_path]
            else:
                pred_paths = [
                    os.path.join(seq_path, f)
                    for f in entries
                    if f.endswith('_pred.npy')
                ]

            gt_files = [
                f for f in entries
                if re.fullmatch(r'\d+\.npy', f)
            ]

            if not pred_paths or not gt_files:
                continue

            for pred_path in pred_paths:
                pred_name = os.path.basename(pred_path)
                seq_id = extract_seq_id_from_pred_name(pred_name)
                if seq_id is None:
                    seq_id = extract_seq_id_from_text(os.path.basename(seq_path))

                gt_name = pick_gt_for_pred(pred_name, gt_files, seq_id)
                print(f"  [Pairing] Pred: {pred_name}, SeqID: {seq_id}, GT: {gt_name}")
                if gt_name is not None:
                    pairs.append((seq_path, pred_path, os.path.join(seq_path, gt_name)))

        print(f"Found {len(pairs)} valid Pred/GT pairs in nested folders.")
        if pairs:
            return pairs

    # Mode B: flat folder
    files = os.listdir(root_dir)
    parent_dir = os.path.dirname(root_dir)

    gt_paths_root = _collect_gt_paths(root_dir)
    gt_paths_parent = _collect_gt_paths(parent_dir)
    gt_paths = gt_paths_root + [p for p in gt_paths_parent if p not in gt_paths_root]

    gt_files = [os.path.basename(p) for p in gt_paths]
    pred_files = [f for f in files if f.endswith('_pred.npy')]

    print(f"Found {len(pred_files)} Pred files and {len(gt_files)} GT files in flat/parent folders.")
    print(gt_files)

    # Keep backward compatibility: if user specifies an exact pred name and it exists, prioritize it.
    if pred_file_name in files:
        pred_files = [pred_file_name]
    elif not pred_files:
        # Fallback: treat all non-GT .npy files as candidate predictions.
        pred_files = [f for f in files if f.endswith('.npy') and f not in gt_files]

    for p in pred_files:
        seq_id = extract_seq_id_from_pred_name(p)
        gt_path = _pick_gt_path_for_pred(p, gt_paths, seq_id)

        if gt_path is not None:
            pairs.append((root_dir, os.path.join(root_dir, p), gt_path))

    return pairs


results = []
eval_pairs = collect_eval_pairs(ROOT_DIR, PRED_FILE_NAME)

print(f"Scanning {len(eval_pairs)} candidate Pred/GT pairs in ROOT_DIR: {ROOT_DIR}")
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
                if y_true_avg.shape != y_pred.shape:
                    print(f"  [Align] Resize GT avg from {y_true_avg.shape} to {y_pred.shape} at {os.path.basename(pred_path)}")
                    y_true_avg = resize_spatial_np(y_true_avg, y_pred.shape)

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
                
                cmmd = calculate_cmmd(
                    robust_norm(y_true_avg_t).numpy()[np.newaxis, ...],
                    robust_norm(y_pred_t).numpy()[np.newaxis, ...]
                )
                results.append({
                    'Sequence': os.path.basename(pred_path),
                    'GT_Frames': y_true.shape[0],
                    'CS': cs,
                    'MAE': mae,
                    'SD': sd,
                    'RMSE': rmse,
                    'Corr': corr,
                    'FID': fid,
                    'CMMD': cmmd,
                })

            # 情况 B: 预测结果和 GT 都是 3D 序列 (N, 32, 250)
            elif y_pred.ndim == 3 and y_true.ndim == 3:
                length = min(y_pred.shape[0], y_true.shape[0])
                y_pred_aligned = y_pred[:length]
                y_true_aligned = y_true[:length]

                if y_true_aligned.shape[1:] != y_pred_aligned.shape[1:]:
                    print(f"  [Align] Resize GT seq from {y_true_aligned.shape[1:]} to {y_pred_aligned.shape[1:]} at {os.path.basename(pred_path)}")
                    y_true_aligned = resize_spatial_np(y_true_aligned, y_pred_aligned.shape[1:])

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
                cmmd = calculate_cmmd(
                    robust_norm(torch.from_numpy(y_true_aligned).float()).numpy(),
                    robust_norm(torch.from_numpy(y_pred_aligned).float()).numpy()
                )
                results.append({
                    'Sequence': os.path.basename(pred_path),
                    'GT_Frames': y_true.shape[0],
                    'CS': cs,
                    'MAE': mae,
                    'SD': sd,
                    'RMSE': rmse,
                    'Corr': corr,
                    'FID': fid,
                    'CMMD': cmmd,
                })

                print(results)

            # 情况 C: 预测结果和 GT 都是 2D (32, 250)
            elif y_pred.ndim == 2 and y_true.ndim == 2:
                if y_pred.shape != y_true.shape:
                    print(f"  [Align] Resize GT from {y_true.shape} to {y_pred.shape} at {os.path.basename(pred_path)}")
                    y_true = resize_spatial_np(y_true, y_pred.shape)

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

                cmmd = calculate_cmmd(
                    robust_norm(y_true_t).numpy()[np.newaxis, ...],
                    robust_norm(y_pred_t).numpy()[np.newaxis, ...]
                )
                results.append({
                    'Sequence': os.path.basename(pred_path),
                    'GT_Frames': 1,
                    'CS': cs,
                    'MAE': mae,
                    'SD': sd,
                    'RMSE': rmse,
                    'Corr': corr,
                    'FID': fid,
                    'CMMD': cmmd,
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
    print(f"Average CMMD:                  {df['CMMD'].mean():.6f} (Lower Better)")
    
    # 保存结果到 CSV
    output_csv = f"metrics_report_{PRED_FILE_NAME.replace('.npy', '')}.csv"
    df.to_csv(output_csv, index=False)
    print(f"\nResults saved to: {output_csv}")
else:
    print("\n[Failure] No valid Pred/GT pairs found.")
    if os.path.isdir(ROOT_DIR):
        sample_entries = sorted(os.listdir(ROOT_DIR))[:30]
        print(f"[Hint] Sample entries under ROOT_DIR ({len(sample_entries)} shown):")
        for e in sample_entries:
            print(f"  - {e}")
    else:
        print("[Hint] ROOT_DIR does not exist on this machine.")
        print("[Hint] Set EVAL_ROOT_DIR to an existing sequence folder, e.g. /ExtraLargeDrive/tianyi/RT-Pose/subject10/236_seq_output")