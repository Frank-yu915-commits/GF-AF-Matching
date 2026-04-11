import torch
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications import VGG16
from tensorflow.keras.models import Model
from tensorflow.keras import layers
import os
import h5py
from scipy import linalg

# ==========================================
# 1. 核心评估工具函数
# ==========================================

def cosine_similarity_np(a, b, eps=1e-8):
    """计算余弦相似度"""
    a_norm = a / (np.linalg.norm(a, axis=1, keepdims=True) + eps)
    b_norm = b / (np.linalg.norm(b, axis=1, keepdims=True) + eps)
    return np.sum(a_norm * b_norm, axis=1, keepdims=True)

def robust_norm(x, eps=1e-8):
    """雷达数据 98% 分位数归一化"""
    flat_x = x.view(x.size(0), -1)
    k = int(flat_x.size(1) * 0.98)
    upper_bound, _ = torch.kthvalue(flat_x, k, dim=1)
    upper_bound = upper_bound.view(-1, 1, 1, 1)
    return torch.clamp(x / (upper_bound + eps), 0, 1)

def force_load_weights_keras3(model, weight_path):
    """暴力注入权重，解决 Keras 3 兼容性问题"""
    try:
        with h5py.File(weight_path, 'r') as f:
            all_weights = []
            def find_weights(name, obj):
                if isinstance(obj, h5py.Dataset) and obj.shape != ():
                    all_weights.append(obj[:])
            f.visititems(find_weights)
            model_weights = model.weights
            count = 0
            file_idx = 0
            for m_idx in range(len(model_weights)):
                target_shape = model_weights[m_idx].shape
                while file_idx < len(all_weights):
                    if all_weights[file_idx].shape == target_shape:
                        model_weights[m_idx].assign(all_weights[file_idx])
                        count += 1
                        file_idx += 1
                        break
                    file_idx += 1
            print(f"[*] Successfully injected {count} tensors.")
            return count > 0
    except Exception as e:
        print(f"[!] Weight injection failed: {e}")
        return False

# ==========================================
# 2. 指标计算核心 (含 FID & Numpy 修复)
# ==========================================

def calculate_metrics(gen_samples, gt_samples, weight_path):
    try:
        # 1. 确保输入是 Tensor 且在 CPU 上
        if not torch.is_tensor(gen_samples): gen_samples = torch.tensor(gen_samples)
        if not torch.is_tensor(gt_samples): gt_samples = torch.tensor(gt_samples)
        
        gen_samples = gen_samples.detach().cpu().to(torch.float64)
        gt_samples = gt_samples.detach().cpu().to(torch.float64)

        # 2. 【核心修复】强制对齐样本数量
        # 取两者中较小的数量，防止 240 vs 30 的报错
        min_n = min(gen_samples.size(0), gt_samples.size(0))
        gen_samples = gen_samples[:min_n]
        gt_samples = gt_samples[:min_n]
        
        print(f"[*] Evaluation alignment: Using {min_n} samples for metrics.")


        t_gen = gen_samples.reshape(min_n, -1)
        t_gt = gt_samples.reshape(min_n, -1)


        m_gen = t_gen.mean(dim=0, keepdim=True)
        m_gt = t_gt.mean(dim=0, keepdim=True)
        sim = torch.nn.functional.cosine_similarity(m_gen, m_gt).item()

        
        def torch_calculate_fid(act1, act2):
            mu1, mu2 = act1.mean(dim=0), act2.mean(dim=0)
            
            def torch_cov(m):
                n = m.size(0)
                fact = 1.0 / (n - 1)
                m_centered = m - m.mean(dim=0, keepdim=True)
                return fact * m_centered.t().matmul(m_centered)

            sigma1 = torch_cov(act1)
            sigma2 = torch_cov(act2)

            diff = mu1 - mu2
            ssdiff = diff.dot(diff).item()


            eps = 1e-6
            sigma1 += torch.eye(sigma1.size(0)) * eps
            sigma2 += torch.eye(sigma2.size(0)) * eps


            cov_prod = sigma1.mm(sigma2)
            eigvals, _ = torch.linalg.eig(cov_prod)
            trace_covmean = torch.sum(torch.sqrt(eigvals.real.clamp(min=0))).item()
            
            fid = ssdiff + torch.trace(sigma1 + sigma2).item() - 2.0 * trace_covmean
            return max(0.0, fid)

        fid_score = torch_calculate_fid(t_gen, t_gt)

        # 6. 计算 MAE
        mae = torch.abs(gen_samples - gt_samples).mean().item()

        return sim, fid_score, mae

    except Exception as e:
        print(f"[Final Metric Error] {e}")
        return 0.0, 999.0, 0.0


def run_sampling():
   
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    checkpoint_dir = "/home/tianyi/phd/Diff-SRG/flow_matching_frank/examples/LIANDAN_WITHOUT_DANN_FOLD_1_CROSS"
    step_size = 0.1 
    batch_size = 8
    target_subject = 8 
    
    
    vf = GaitFlowVelocityModel(hidden_dim=128, num_subjects=10, num_domains=3).to(device)
    wrapped_vf = WrappedModel(vf)
    
    # --- 3. 加载最新的 Checkpoint ---
    latest_ckpt = get_latest_checkpoint(checkpoint_dir)
    if latest_ckpt:
        print(f"[*] Loading weight from {latest_ckpt}")
        checkpoint = torch.load(latest_ckpt, map_location=device)
        vf.load_state_dict(checkpoint['model_state']) 
        print(f"[*] Successfully loaded iteration {checkpoint.get('iteration', 'unknown')}")
    else:
        print("[!] Warning: No checkpoint found!")

    ACTION_WEIGHT_PATH = "VGG_EXPERT_FINAL.weights.h5" # 指向你训练好的 20 轮后的权重
    TARGET_ACTION_ID = 1  # Sequence 177 对应的 ID
    
    vf.eval()
    all_gen_list = []
    all_gt_list = []

    # 为了获得更稳健的指标，建议循环采样多次（例如 30 次，匹配你之前的规模）
    num_eval_batches = 30 
    print(f"[*] Start evaluating (Steps: {int(1/step_size)})...")

    with torch.no_grad():
        for i in range(num_eval_batches):
            vx_1_gt, radar_F_sample, s_labels = inf_test_gen_4Dradar_cross(
                batch_size=batch_size, 
                device=device, 
                target_subject=target_subject
            )
            
            # 数据标准化
            radar_F_sample = robust_norm(radar_F_sample)
            vx_1_gt_norm = robust_norm(vx_1_gt) # 真值用于相似度对比

            # 初始噪声
            x_init = torch.randn_like(vx_1_gt)

            # 运行 ODE 求解器 (t=0 -> t=1)
            T = torch.linspace(0, 1, 41).to(device)
            solver = ODESolver(velocity_model=wrapped_vf)
            
            sol = solver.sample(
                time_grid=T, 
                x_init=x_init, 
                method='midpoint', 
                step_size=None, 
                return_intermediates=True, # 如果设为 True，sol 形如 [Steps, B, C, H, W]
                cond=radar_F_sample,
                subject_id=s_labels
            )

            # 提取最终生成结果 (最后一步 t=1)
            gen_final = sol[-1] if sol.ndim == 5 else sol
            
            all_gen_list.append(gen_final.cpu())
            all_gt_list.append(vx_1_gt_norm.cpu())

    # 合并所有生成的样本
    all_gen_tensor = torch.cat(all_gen_list, dim=0) # [Total_Samples, 1, 32, 32]
    all_gt_tensor = torch.cat(all_gt_list, dim=0)

    # --- 核心：调用 VGG 评估 ---
    print("\n[*] Starting VGG expert evaluation...")
    cosine_sim, f1_val, y_preds = calculate_metrics(
        all_gen_tensor, 
        all_gt_tensor, 
        ACTION_WEIGHT_PATH, 
        target_action_id=TARGET_ACTION_ID
    )

    # --- 输出对比结果 ---
    print("\n" + "="*45)
    print(f"Flow-Matching Evaluation (Subject {target_subject}):")
    print(f" - Sampling Steps:    {int(1/step_size)}")
    print(f" - Cosine Similarity: {cosine_sim:.4f} (Diffusion: 0.9046)")
    print(f" - Action F1-Score:   {f1_val:.4f} (Diffusion: 1.0000)")
    print("="*45)
    
    return cosine_sim, f1_val
        

    