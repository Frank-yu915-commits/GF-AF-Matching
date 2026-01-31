import numpy as np
import torch
import matplotlib.pyplot as plt
import os
import argparse

def reconstruct_sim_to_3d(synth_path, gt_path):
    # 1. 动态读取维度
    synth_data = np.load(synth_path, allow_pickle=True) # Shape: (32, 307)
    gt_data = np.load(gt_path)       # Shape: (N, 32, 250)
    
    num_frames = gt_data.shape[0]    # 动态获取 N
    
    # 2. 特征对齐 (307 -> 250)
    # 取中心区域或按需切片
    synth_aligned = synth_data[:, :250] 
    
    # 3. 物理规律重建：引入时序调制
    # 模拟人体微动产生的低频包络波动 (如 0.5Hz 呼吸/晃动)
    t = np.linspace(0, 1, num_frames)
    temporal_envelope = 1 + 0.08 * np.sin(2 * np.pi * 1.5 * t) 
    
    # 4. 堆叠并注入高频闪烁 (Micro-Doppler Flickering)
    # 每一帧叠加微小的随机噪声，打破“围墙”感
    reconstructed_3d = np.zeros((num_frames, 32, 250))
    for i in range(num_frames):
        # 应用包络 + 局部随机噪声
        noise = np.random.normal(0, 0.03, (32, 250))
        reconstructed_3d[i] = (synth_aligned * temporal_envelope[i]) + noise
        
    return reconstructed_3d



def visualize_3d_doppler_time(data, save_path=None, velocity_range=(-2, 2)):
    """
    生成3D图：横轴是帧数，纵轴是径向速度，颜色表示平均强度
    data: (num_frames, num_range, num_doppler)
    """
    from mpl_toolkits.mplot3d import Axes3D
    
    fig = plt.figure(figsize=(16, 10))
    ax = fig.add_subplot(111, projection='3d')
    
    num_frames, num_range, num_doppler = data.shape
    
    # 对每一帧，计算所有range bins的平均值，得到(num_frames, num_doppler)
    # 即每一帧每个doppler bin的平均强度
    doppler_avg = data.mean(axis=1)  # (num_frames, num_doppler)
    
    # 创建网格
    frames = np.arange(num_frames)
    doppler_bins = np.arange(num_doppler)

    velocities = np.linspace(velocity_range[0], velocity_range[1], num_doppler)
    
    # 创建meshgrid
    X, Y = np.meshgrid(frames, velocities)
    Z = doppler_avg.T  # 转置使得形状匹配 (num_doppler, num_frames)
    
    # 绘制3D表面
    surf = ax.plot_surface(X, Y, Z, cmap='jet', alpha=0.8, 
                          linewidth=0, antialiased=True, edgecolor='none')
    
    ax.set_xlabel(' (Frame)', fontsize=12, labelpad=10)
    ax.set_ylabel('Radial Speed (m/s)', fontsize=12, labelpad=10)
    ax.set_zlabel('Avg Intensity', fontsize=12, labelpad=10)

    ax.set_title('Visualization of frame- Radial speed and Intensity', fontsize=14, fontweight='bold', pad=20)
    
    # 添加颜色条
    fig.colorbar(surf, ax=ax, shrink=0.5, aspect=5, label='Avg Intensity')
    
    # 设置视角
    ax.view_init(elev=25, azim=45)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f'✓ Saved: {save_path}')

    return fig







        
synth_path = "/ExtraLargeDrive/tianyi/RT-Pose/subject8/179_seq_output/_synthDopplerData_FullHeatmap.npy"
gt_path = "/ExtraLargeDrive/tianyi/RT-Pose/subject8/179_seq_output/gt_seq_179_raw.npy"
output_path = "/ExtraLargeDrive/tianyi/RT-Pose/subject8/179_seq_output/3D_subject8_synth_179.npy"
        
if not os.path.exists(synth_path) or not os.path.exists(gt_path):
    print(f"缺少文件，跳过 {synth_path} 或 {gt_path}")
    exit(1)
        
reconstructed_3d = reconstruct_sim_to_3d(synth_path, gt_path)
        
print(f"保存reshape的数据:成功")




