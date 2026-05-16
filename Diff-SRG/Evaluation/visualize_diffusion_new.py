import torch
import torch.nn.functional as F
import torch.nn as nn
import numpy as np

import os
import sys
import argparse
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.colors import ListedColormap
from pathlib import Path
from alive_progress import alive_bar

# Add parent directory to path so we can import 'cm' package
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import scipy as fft
from scipy.fftpack import ifft

# ==========================================
# 1. Path & Parameter Configuration
# ==========================================
def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--target_subject', type=int, default=30)
    parser.add_argument('--target_seq', type=str, default="dkk")
    parser.add_argument('--stride', type=int, default=16, help='Overlap stride for stitching')
    parser.add_argument('--window_size', type=int, default=32)
    parser.add_argument('--target_frames', type=int, default=250, help='Resample final stitched timeline to this frame count')
    parser.add_argument('--vis_folder', type=str, default='/home/tianyi/phd/VIS_PAPER/DKK_DIFFUSION_REFINED', help='Folder to save final visualizations')
    parser.add_argument('--ckpt', type=str, default=None)
    parser.add_argument('--run_diffusion', action='store_true', help='Run diffusion sampling after input inspection')
    parser.add_argument('--batch_size', type=int, default=1, help='Sampling batch size when --run_diffusion is enabled')
    parser.add_argument('--steps', type=int, default=30, help='Sampling steps when --run_diffusion is enabled')
    parser.add_argument('--inspect_input_only', action='store_true', help='Only inspect and visualize input feature, then exit')
    parser.add_argument('--input_plot_path', type=str, default=None, help='Optional save path for input feature plot')
    return parser.parse_args()


def load_input_feature_2d(target_subject, target_seq):
    """Load raw synth input feature and convert to [Time, Doppler_Bins]."""
    sub_dir = f"/ExtraLargeDrive/tianyi/subject{target_subject}"
    sim_path = os.path.join(sub_dir, f"{target_seq}_seq_output", "Midas_dkk_sweep_synthDopplerData_FullHeatmap.npy")
    if not os.path.exists(sim_path):
        raise FileNotFoundError(f"Input feature not found: {sim_path}")

    raw = np.load(sim_path)
    x = np.squeeze(raw)
    if x.ndim != 2:
        raise ValueError(f"Expected 2D input feature after squeeze, got shape={x.shape}")

    # Most files are [bins, time]. Convert to [time, bins] for consistent plotting.
    time_bins = x.T if x.shape[0] <= x.shape[1] else x
    return raw.shape, x.shape, time_bins


def plot_input_feature(time_bins, save_path):
    """Plot input feature matrix where data shape is [Time, Doppler_Bins]."""
    plot_matrix = time_bins.T  # [Doppler_Bins, Time]
    v_min = np.percentile(plot_matrix, 10)
    v_max = np.percentile(plot_matrix, 90)

    plt.figure(figsize=(10, 6), dpi=300)
    im = plt.imshow(
        plot_matrix,
        aspect='auto',
        cmap='magma',
        origin='lower',
        extent=[0, plot_matrix.shape[1], -2.0, 2.0],
        vmin=v_min,
        vmax=v_max,
        interpolation='bilinear',
    )
    plt.axhline(y=0, color='white', linestyle='--', alpha=0.3, linewidth=1)
    plt.colorbar(im, fraction=0.015, pad=0.04)
    plt.title("Input Micro-Doppler Feature")
    plt.xlabel('Temporal Evolution (Frames)')
    plt.ylabel('Radial Velocity (m/s)')
    plt.savefig(save_path, bbox_inches='tight', pad_inches=0.1)
    plt.close()

# ==========================================
# 2. Sequential Data Loading (Non-Shuffled)
# ==========================================
def load_sequential_radar_data(target_subject, target_seq, device):
    """
    Loads radar frames in chronological order for full-sequence reconstruction.
    """
    sub_dir = f"/ExtraLargeDrive/tianyi/subject{target_subject}"
    gt_path = os.path.join(sub_dir, f"{target_seq}.npy")
    sim_path = os.path.join(sub_dir, f"{target_seq}_seq_output", "Midas_dkk_sweep_synthDopplerData_FullHeatmap.npy")

    if not (os.path.exists(gt_path) and os.path.exists(sim_path)):
        raise FileNotFoundError(f"Missing data at {sub_dir}")

    # Load GT and Synthetic/Simulation condition
    x1_all = np.load(gt_path) 
    f_all = np.load(sim_path).T # Transpose to [Frames, Doppler_Bins]
    
    min_f = min(x1_all.shape[0], f_all.shape[0])
    
    # Preprocess and move to device
    # Shape: [Total_Frames, 1, H, W]
    gt_tensor = torch.as_tensor(x1_all[:min_f], dtype=torch.float32).unsqueeze(1)
    
    # Expand condition to match Diffusion input [Frames, 1, 32, 250] 
    # then resize later to 32x32
    cond_tensor = torch.as_tensor(f_all[:min_f], dtype=torch.float32).unsqueeze(-1).expand(-1, -1, 250).unsqueeze(1)
    
    return normalize_radar_log(gt_tensor).to(device), \
           normalize_radar_log(cond_tensor).to(device)

def apply_physical_ifft_refinement(spectrogram_matrix):
    """
    对生成的谱图进行时频一致性精修。
    spectrogram_matrix: [Doppler_Bins, Time_Frames]
    """
    H, W = spectrogram_matrix.shape
    
    # 1. 构造合成相位 (Synthetic Phase)
    # 模拟相干雷达回波：相位随时间窗口线性演化
    t = np.linspace(0, 2 * np.pi, W)
    phase_matrix = np.exp(1j * t).reshape(1, W)
    
    # 2. 构造复数信号
    complex_spec = spectrogram_matrix * phase_matrix
    
    # 3. IFFT 回到时域 (Doppler 维度)
    # 这将谱图投影回“快时间-慢时间”的等效采样空间
    time_domain = ifft(complex_spec, axis=0)
    
    # 4. 物理约束：时域软阈值去噪
    # 能量低于背景噪声阈值的点被认为是生成器的数值扰动
    threshold = np.mean(np.abs(time_domain)) * 0.5
    time_domain[np.abs(time_domain) < threshold] = 0
    
    # 5. 返回多普勒域
    refined_spec = np.abs(fft(time_domain, axis=0))
    
    # 6. 能量补偿：确保精修前后全局能量一致
    refined_spec *= (np.sum(spectrogram_matrix) / (np.sum(refined_spec) + 1e-8))
    
    return refined_spec

def normalize_radar_log(tensor):
    """
    雷达信号必须先做 Log 压缩，再做归一化。
    这样 [0, 1] 空间里才会有动作细节。
    """
    # 假设输入已经是幅值数据
    eps = 1e-6
    log_tensor = torch.log10(tensor + eps)
    
    # 全局或按样本归一化到 [0, 1]
    t_min = log_tensor.reshape(log_tensor.size(0), -1).min(dim=1)[0].view(-1, 1, 1, 1)
    t_max = log_tensor.reshape(log_tensor.size(0), -1).max(dim=1)[0].view(-1, 1, 1, 1)
    return (log_tensor - t_min) / (t_max - t_min + eps)

# ==========================================
# 3. Visualization & Stitching Logic
# ==========================================

def create_blue_yellow_colormap():
    """Create custom colormap: Deep Blue (background) → Yellow (foreground)"""
    colors = [
        (0.0, 0.0, 0.4),   # Deep Blue
        (0.0, 0.0, 0.6),   # Dark Blue
        (0.0, 0.2, 0.8),   # Medium Blue
        (0.2, 0.4, 0.8),   # Light Blue
        (0.6, 0.6, 0.2),   # Olive
        (1.0, 1.0, 0.0),   # Yellow
        (1.0, 1.0, 0.2),   # Bright Yellow
    ]
    return ListedColormap(colors)

def enhance_contrast(data, gamma=0.3):
    """
    Enhance contrast using gamma correction and percentile clipping.
    Lower gamma values increase contrast (highlights bright areas).
    """
    # Percentile clipping for dynamic range enhancement
    p2, p98 = np.percentile(data, (2, 98))
    data_clipped = np.clip(data, p2, p98)
    data_norm = (data_clipped - p2) / (p98 - p2 + 1e-8)
    
    # Gamma correction to enhance contrast
    data_enhanced = np.power(data_norm, gamma)
    return data_enhanced

from scipy.ndimage import gaussian_filter

def plot_stitched_spectrogram(data, save_path):
    """Refined spectrogram plotting with Gaussian smoothing and clutter suppression."""
    # Transpose to [Doppler_Bins, Time_Frames]
    plot_matrix = data.T 
    
    # 1. Zero-Doppler Clutter Suppression (Center Line Mitigation)
    mid = plot_matrix.shape[0] // 2
    clutter_ref = (plot_matrix[mid-2, :] + plot_matrix[mid+2, :]) / 2
    plot_matrix[mid-1:mid+2, :] = clutter_ref
    
    # 2. Gaussian Smoothing to mitigate blocking artifacts and sampling noise
    # Adjust sigma for balance between detail and smoothness
    plot_matrix_smooth = gaussian_filter(plot_matrix, sigma=(0.6, 1.2))
    
    # 3. Contrast Enhancement via Percentile Clipping
    v_min = np.percentile(plot_matrix_smooth, 10) 
    v_max = np.percentile(plot_matrix_smooth, 90) 
    
    plt.figure(figsize=(10, 6), dpi=300)
    im = plt.imshow(plot_matrix_smooth, aspect='auto', cmap='magma', origin='lower',
                    extent=[0, plot_matrix.shape[1], -2.0, 2.0],
                    vmin=v_min, vmax=v_max, interpolation='bilinear')
    
    # Reference zero-velocity indicator
    plt.axhline(y=0, color='white', linestyle='--', alpha=0.3, linewidth=1)
    
    plt.colorbar(im, fraction=0.015, pad=0.04)
    plt.title("Reconstructed Micro-Doppler via Diffusion (Heun Sampler)", fontsize=14)
    plt.xlabel('Temporal Evolution (Frames)')
    plt.ylabel('Radial Velocity (m/s)')
    
    plt.savefig(save_path, bbox_inches='tight', pad_inches=0.1)
    plt.close()

def overlap_add_stitching(chunks, stride, window_size=None):
    """
    Stitch [N, T, F] chunks into one [T_all, F] timeline using overlap-add.
    If window_size is None, use T from chunk shape.
    """
    if chunks.ndim != 3:
        raise ValueError(f"Expected chunks with shape [N, T, F], got {tuple(chunks.shape)}")

    num_chunks, chunk_len, num_bins = chunks.shape
    win_len = int(window_size) if window_size is not None else int(chunk_len)
    if win_len != int(chunk_len):
        raise ValueError(
            f"window_size ({win_len}) must match chunk temporal length ({chunk_len}) for overlap-add"
        )

    total_len = (num_chunks - 1) * int(stride) + win_len
    canvas = np.zeros((total_len, num_bins), dtype=np.float32)
    weights = np.zeros((total_len, num_bins), dtype=np.float32)

    hamming = np.hamming(win_len).astype(np.float32).reshape(-1, 1)

    for i in range(num_chunks):
        start = i * int(stride)
        end = start + win_len
        chunk_data = chunks[i].detach().cpu().numpy().astype(np.float32)
        canvas[start:end, :] += chunk_data * hamming
        weights[start:end, :] += hamming

    stitched = np.divide(canvas, weights, out=np.zeros_like(canvas), where=weights != 0)
    return stitched


def resample_time_axis(data, target_frames):
    """
    Resample [time, bins] to fixed time length for consistent x-axis across methods.
    """
    if data.shape[0] == target_frames:
        return data
    x_old = np.linspace(0.0, 1.0, data.shape[0], dtype=np.float32)
    x_new = np.linspace(0.0, 1.0, target_frames, dtype=np.float32)
    out = np.empty((target_frames, data.shape[1]), dtype=data.dtype)
    for b in range(data.shape[1]):
        out[:, b] = np.interp(x_new, x_old, data[:, b])
    return out


def pad_to_multiple_hw(tensor, multiple=16):
    """Pad [N, C, H, W] so H/W are divisible by `multiple`; return padded and original size."""
    if tensor.ndim != 4:
        raise ValueError(f"Expected 4D tensor [N,C,H,W], got {tensor.shape}")
    h, w = tensor.shape[-2], tensor.shape[-1]
    ph = (multiple - h % multiple) % multiple
    pw = (multiple - w % multiple) % multiple
    if ph == 0 and pw == 0:
        return tensor, h, w
    padded = F.pad(tensor, (0, pw, 0, ph))
    return padded, h, w

# ==========================================
# 4. Main Execution
# ==========================================
def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    os.makedirs(args.vis_folder, exist_ok=True)

    raw_shape, squeezed_shape, input_time_bins = load_input_feature_2d(args.target_subject, args.target_seq)
    print(f"[*] Input feature raw shape: {raw_shape}")
    print(f"[*] Input feature 2D shape: {squeezed_shape}")
    print(f"[*] Input feature [Time, Bins] shape for plotting: {input_time_bins.shape}")

    input_plot_path = args.input_plot_path or os.path.join(
        args.vis_folder,
        f"S{args.target_subject}_SEQ{args.target_seq}_input_feature.png",
    )
    plot_input_feature(input_time_bins, input_plot_path)
    print(f"[*] Input feature visualization saved to: {input_plot_path}")

    if args.inspect_input_only or (not args.run_diffusion):
        print("[*] Stop after input inspection. Use --run_diffusion to continue sampling.")
        return

    if not args.ckpt:
        raise ValueError("--ckpt is required when --run_diffusion is enabled")

    from cm.script_util_cond import create_model_and_diffusion, model_and_diffusion_defaults
    from cm.karras_diffusion import karras_sample

    # --- Setup Diffusion Model ---
    model_opts = dict(in_ch=2, out_ch=1, image_size=32, num_channels=64, 
                      num_res_blocks=3, attention_resolutions="32,16,8")
    config = model_and_diffusion_defaults()
    config.update(model_opts)
    model, diffusion = create_model_and_diffusion(**config)
    
    
    # Load Weights
    state_dict = torch.load(args.ckpt, map_location=device)
    model.load_state_dict({(k[7:] if k.startswith('module.') else k): v 
                           for k, v in state_dict.items()}, strict=False)
    model.to(device).eval()

    # --- Load Sequential Data ---
    print(f"[*] Loading sequence: Sub{args.target_subject} Seq{args.target_seq}")
    gt_seq, cond_seq = load_sequential_radar_data(args.target_subject, args.target_seq, device)
    
    indices = list(range(0, gt_seq.shape[0] - args.window_size + 1, args.stride))
    
    all_gen_chunks = []
    batch_size = max(1, int(args.batch_size))

    #Choose which fold's model to visualize based on target subject for consistent naming
    args.val_fold = 9  # For consistent naming in visualization


    print(f"[*] Total Windows to Sample: {len(indices)}")
    with torch.no_grad():
        with alive_bar(len(indices) // batch_size + 1, title="Diffusion Sampling") as bar:
            for i in range(0, len(indices), batch_size):
                batch_indices = indices[i : i + batch_size]
                
                # 构造当前 Batch 的 Condition
                batch_conds = []
                for idx in batch_indices:
                    # 截取窗口 [window_size, 1, H, W]
                    window = cond_seq[idx : idx + args.window_size]

                    window = window.squeeze(1) # [window_size, H, W]

                    window_2d = window[:, :, 0] # [window_size, H]

                    window_2d = window_2d.unsqueeze(0).unsqueeze(0) # [1, 1, window_size, H]
                    
                    patch_cond = F.interpolate(
                        window_2d,
                        size=(32, 250),
                        mode="bilinear",
                        align_corners=False,
                    )
                    batch_conds.append(patch_cond)
                
                y_batch = torch.cat(batch_conds, dim=0) # [B, 1, 32, 250]
                y_batch, orig_h, orig_w = pad_to_multiple_hw(y_batch, multiple=16)

                # 采样过程
                samples = karras_sample(
                    diffusion=diffusion,
                    model=model,
                    shape=y_batch.shape,
                    steps=int(args.steps), 
                    model_kwargs={"y": y_batch},
                    device=device,
                    sampler="heun"
                )
                samples = samples[..., :orig_h, :orig_w]
                all_gen_chunks.append(samples.cpu())
                bar()

    # --- Final Reconstruction & Plotting ---
    # Concatenate all generated chunks into one large tensor [Total_Frames, 64, 298]
    full_gen_patches = torch.cat(all_gen_chunks, dim=0).squeeze(1)
    
    print("[*] Overlap-Add Stitching...")
    # 这里的 overlap_add_stitching 会根据 stride 正确重叠
    final_stitched = overlap_add_stitching(full_gen_patches, stride=args.stride)
    final_stitched = resample_time_axis(final_stitched, args.target_frames)
    print(f"[*] Resampled stitched timeline to {args.target_frames} frames")
    
    # 【修改重点 4】：可视化对比度拉伸
    save_path = os.path.join(args.vis_folder, f"MIDAS_DKK_S{args.target_subject}_CORRECT_DIMENSION_val{args.val_fold}.png")
    plot_stitched_spectrogram(final_stitched, save_path)
    print(f"Visualization saved to: {save_path}")

if __name__ == "__main__":
    main()