import numpy as np
import matplotlib.pyplot as plt
import os

def debug_visualize_radar(npy_path, output_dir, num_bins=250, time_steps=32):
    """
    暴力测试所有维度组合，并模拟雷达中线特征。
    """
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        
    # 1. 加载原始数据并展平
    data = np.load(npy_path, allow_pickle=True).flatten()
    if data.size != num_bins * time_steps:
        print(f"数据大小不匹配! 期望 {num_bins*time_steps}, 实际 {data.size}")
        return

    # 2. 定义四种可能的排列组合
    # 情况A: (Time, Bins) - 最常见
    # 情况B: (Bins, Time) - 常见的转置错误
    # 情况C: (Time, Bins) 但填充顺序不同 (Fortran order)
    # 情况D: (Bins, Time) 但填充顺序不同
    combinations = [
        ("A_Time_Bins", data.reshape(time_steps, num_bins).T),
        ("B_Bins_Time", data.reshape(num_bins, time_steps)),
        ("C_Time_Bins_F", data.reshape(time_steps, num_bins, order='F').T),
        ("D_Bins_Time_F", data.reshape(num_bins, time_steps, order='F'))
    ]

    for label, matrix in combinations:
        # --- 模拟物理特性 (对齐老师的要求) ---
        
        # 1. 模拟零多普勒中线 (Zero-Doppler)
        center_idx = num_bins // 2
        # 给中线增加能量，模拟躯干和环境杂波
        matrix[center_idx, :] += np.mean(matrix) * 1.2
        
        # 2. 模拟对数动态范围 (dB Scaling)
        # 这会让“雪花”消失，让“动作轨迹”显现
        matrix_log = 20 * np.log10(matrix + 1e-6)
        
        # 3. 归一化用于显示
        m_min, m_max = matrix_log.min(), matrix_log.max()
        matrix_norm = (matrix_log - m_min) / (m_max - m_min + 1e-8)

        # 4. 绘图
        plt.figure(figsize=(10, 6))
        plt.imshow(matrix_norm, aspect='auto', cmap='magma', origin='lower',
                   extent=[0, time_steps, -2.0, 2.0])
        
        plt.axhline(y=0, color='white', linestyle='--', alpha=0.3) # 0点辅助线
        plt.title(f"Test Mode: {label}\n(If you see smooth curves, this is correct)")
        plt.xlabel("Time (Frames)")
        plt.ylabel("Velocity (m/s)")
        plt.colorbar(label="Normalized Log Intensity")
        
        save_path = os.path.join(output_dir, f"check_{label}.png")
        plt.savefig(save_path, bbox_inches='tight', dpi=150)
        plt.close()
        print(f"已生成测试图: {save_path}")

# 使用方法：
debug_visualize_radar("/ExtraLargeDrive/tianyi/RT-Pose/subject8/177_seq_output/reconstructed_convolutions_val1_S8.npy", "/home/tianyi/phd/Diff-SRG/VIS_UNET")