import numpy as np
import matplotlib.pyplot as plt
import os

# ==========================================
# 1. 配置与加载
# ==========================================
# 加载你刚才生成的结果文件
file_path = "/home/tianyi/phd/Diff-SRG/Data_Generation_Pipeline/5_Fine_Grain_Translation/reconstruction_results/sampling_result_177_SMI_CALIBRATED_val1.npy"

if not os.path.exists(file_path):
    print(f"Error: 找不到文件 {file_path}")
else:
    # 预期形状: (Time, Batch, 1, 32, 250)
    sol = np.load(file_path)
    print(f"成功加载数据，Shape: {sol.shape}")

    # 时间轴定义 (需与采样时一致)
    T = torch.linspace(0, 1, sol.shape[0]).numpy() if 'torch' in globals() else np.linspace(0, 1, sol.shape[0])

    # 物理坐标范围定义
    vmin, vmax = -2.0, 2.0  # Doppler 速度范围
    rmin, rmax = 0, 250     # Range 距离范围

    # ==========================================
    # 2. 绘图逻辑：展示从噪声到清晰人体的过程
    # ==========================================
    # 创建 2x5 的画布展示 10 个时间步
    fig, axs = plt.subplots(2, 5, figsize=(22, 10))
    axs = axs.flatten()

    for i in range(len(T)):
        # 核心逻辑：对 Batch 维度取平均以减少生成方差
        # sol[i] 对应特定时间步，维度为 [Batch, 1, 32, 250]
        doppler_map = sol[i, :, 0, :, :].mean(axis=0)

        # 绘制热图
        im = axs[i].imshow(
            doppler_map, 
            aspect='auto', 
            cmap='viridis', 
            origin='lower', 
            extent=[rmin, rmax, vmin, vmax]
        )
        
        # 细节优化
        axs[i].set_title(f'Flow Step t={T[i]:.2f}', fontsize=12)
        if i >= 5: axs[i].set_xlabel('Range (Bins)')
        if i % 5 == 0: axs[i].set_ylabel('Doppler Velocity (m/s)')
        
        # 为每一张小图添加 Colorbar
        plt.colorbar(im, ax=axs[i], fraction=0.046, pad=0.04)

    # 整体标题，突出 SMI 校准效果
    plt.suptitle(f"Subject 8 - SMI Calibrated Reconstruction (Sequence 177)\n"
                 f"MAE Improvement: 0.99 -> Stable Regime", fontsize=16)

    plt.tight_layout()
    
    # 保存结果，方便对比
    os.makedirs("./RECON_results/", exist_ok=True)
    save_fig_path = "./RECON_results/reconstruction_comparison_S8_val1.png"
    plt.savefig(save_fig_path, dpi=300)
    print(f"[*] 可视化结果已保存至: {save_fig_path}")
    
    plt.show()