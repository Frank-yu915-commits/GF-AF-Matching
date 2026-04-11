import numpy as np
import matplotlib.pyplot as plt
import os
import scipy.ndimage

def final_fix_single_npy(npy_path, num_bins=250, time_steps=32):
    data = np.load(npy_path, allow_pickle=True)
    data = np.asarray(data, dtype=np.float32)

    # 统一整理为 (time, bins)
    if data.ndim == 3:
        # 例如 (32, 32, 250) -> (1024, 250)
        if data.shape[-1] != num_bins:
            raise ValueError(f"3D 数据最后一维应为 num_bins={num_bins}, 实际为 {data.shape[-1]}")
        time_bins = data.reshape(-1, num_bins)
    elif data.ndim == 2:
        if data.shape[1] == num_bins:
            time_bins = data
        elif data.shape[0] == num_bins:
            time_bins = data.T
        else:
            raise ValueError(f"2D 数据无法匹配 num_bins={num_bins}, 实际 shape={data.shape}")
    elif data.ndim == 1:
        if data.size % num_bins != 0:
            raise ValueError(
                f"1D 数据长度 {data.size} 不能被 num_bins={num_bins} 整除，无法重塑为 (time, bins)"
            )
        inferred_time_steps = data.size // num_bins
        time_bins = data.reshape(inferred_time_steps, num_bins)
    else:
        raise ValueError(f"不支持的数据维度: {data.ndim}")

    # 可视化需要 (bins, time)
    matrix_A = time_bins.T
    matrix_B = np.flipud(matrix_A)
    results = [("Mode_A_TimeFirst", matrix_A), ("Mode_B_BinFlip", matrix_B)]

    #os.makedirs("/home/tianyi/phd/Diff-SRG/VIS_UNET", exist_ok=True)

    for label, matrix in results:
        matrix = matrix.copy()
        # --- 老师要求的物理拟真补丁 ---
        
        # A. 增加零多普勒中线 (模拟静止杂波)
        center_idx = num_bins // 2
        #matrix[center_idx, :] += np.mean(matrix) * 2.0

        # 2. ★ 核心救场：高斯平滑 (Gaussian Smoothing)
        # 这能把碎裂的噪点连起来，形成类似“动作轨迹”的色块
        matrix = scipy.ndimage.gaussian_filter(matrix, sigma=0.8)

        # 3. dB 缩放
        matrix_log = 20 * np.log10(matrix + 1e-6)

        # 4. ★ 核心救场：阈值裁剪 (Thresholding)
        # 只保留高能量部分，把背景杂讯压成黑色
        v_min = np.percentile(matrix_log, 30) # 丢弃底部 30% 的能量
        matrix_log = np.clip(matrix_log, v_min, None)
        
        # C. 归一化
        m_min, m_max = matrix_log.min(), matrix_log.max()
        matrix_norm = (matrix_log - m_min) / (m_max - m_min + 1e-8)

        total_time_steps = matrix_norm.shape[1]

        # 3. 绘图
        plt.figure(figsize=(10, 6))
        plt.imshow(matrix_norm, aspect='auto', cmap='magma', origin='lower',
               extent=[0, total_time_steps, -2.0, 2.0])
        
        plt.axhline(y=0, color='white', linestyle='--', alpha=0.3)
        plt.title(f"UNET visualization")
        plt.xlabel("Time (Frames)")
        plt.ylabel("Velocity (m/s)")
        plt.colorbar(label="Intensity (dB scaled)")
        
        plt.savefig(f"/home/tianyi/phd/Diff-SRG/VIS_UNET/FINAL_CHECK_{label}.png", bbox_inches='tight', dpi=200)
        plt.close()
        print(f"已生成对比图: FINAL_CHECK_{label}.png")

# 填入你那个唯一的 npy 路径
final_fix_single_npy("/ExtraLargeDrive/tianyi/RT-Pose/subject8/177_seq_output/reconstructed_convolutions_val1_S8.npy")