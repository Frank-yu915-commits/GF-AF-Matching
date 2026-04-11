import numpy as np
import matplotlib.pyplot as plt
import os
import torch 

# ==========================================
# 1. 配置与加载
# ==========================================
file_path = "/home/tianyi/phd/Diff-SRG/Data_Generation_Pipeline/5_Fine_Grain_Translation/reconstruction_results_NEW/sampling_result_177_FINAL_val1.npy"

if not os.path.exists(file_path):
    print(f"Error: 找不到文件 {file_path}")
else:
    # 维度: (Time, Batch, 1, 32, 250)
    sol = np.load(file_path)
    print(f"成功加载数据，Shape: {sol.shape}")

    num_steps = sol.shape[0]
    T = np.linspace(0, 1, num_steps)

    # 物理坐标定义
    vmin_phys, vmax_phys = -2.0, 2.0  
    rmin, rmax = 0, 250     

    # --- 关键：计算全局颜色基准，展示“显影”过程 ---
    # 取最后一帧的 98% 分位数作为上限，防止噪点干扰
    final_frame_mean = sol[-1, :, 0, :, :].mean(axis=0)
    global_vmax = np.percentile(final_frame_mean, 98) 
    global_vmin = final_frame_mean.min()

    # ==========================================
    # 2. 绘图逻辑
    # ==========================================
    fig, axs = plt.subplots(2, 5, figsize=(22, 10))
    axs = axs.flatten()

    for i in range(num_steps):
        # 降噪处理
        doppler_map = sol[i, :, 0, :, :].mean(axis=0)

        im = axs[i].imshow(
            doppler_map, 
            aspect='auto', 
            cmap='jet', # 建议观察时尝试 'magma' 更有利于看清细线特征
            origin='lower', 
            extent=[rmin, rmax, vmin_phys, vmax_phys],
            vmin=global_vmin, # 统一量级
            vmax=global_vmax
        )
        
        axs[i].set_title(f'Flow Step t={T[i]:.2f}', fontsize=12, fontweight='bold')
        if i >= 5: axs[i].set_xlabel('Range (Bins)')
        if i % 5 == 0: axs[i].set_ylabel('Doppler Velocity (m/s)')
        
        plt.colorbar(im, ax=axs[i], fraction=0.046, pad=0.04)

    plt.suptitle(f"Subject 8 - SMI Calibrated Reconstruction (Sequence 177)\n"
                 f"Evolution of Velocity Field from Noise to Structured Gait", fontsize=16)

    plt.tight_layout()
    
    os.makedirs("./RECON_results_NEW/", exist_ok=True)
    save_fig_path = "./RECON_results_NEW/reconstruction_comparison_S8_val1.png"
    plt.savefig(save_fig_path, dpi=300, bbox_inches='tight')
    print(f"[*] Saved visualization to: {save_fig_path}")
    
    plt.show()