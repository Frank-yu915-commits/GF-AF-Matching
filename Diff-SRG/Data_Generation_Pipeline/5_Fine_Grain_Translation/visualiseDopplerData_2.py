import numpy as np
import os
import sys
import argparse
from alive_progress import alive_bar
import matplotlib.pyplot as plt

from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input_folder', type=str, default='/ExtraLargeDrive/tianyi/RT-Pose/subject9/181_seq_output', help='存放recon和synth文件的路径')
    parser.add_argument('--visualisationFolder', type=str, default='')
    parser.add_argument('--realDataFolder', type=str, default=None)
    return parser.parse_args()

def plot_data(name, data, path, visPath):
    """
    针对 Baseline 输入 (32, 250) 的可视化：
    横轴：32 帧 (Time Index)
    纵轴：250 维特征映射到 -2.0 到 2.0 m/s (Radial Velocity)
    """
    # ---- 数据预处理 ----
    data = np.asarray(data)
    if data.ndim > 2:
        data = np.squeeze(data)
        
    # 如果模型输出是 (32, 250)，直接 imshow(data.T) 
    # 会让 32 变成横轴，250 变成纵轴
    plot_matrix = data.T 

    # ---- 绘图设置 ----
    plt.figure(figsize=(12, 7), dpi=200)
    
    # extent: [xmin, xmax, ymin, ymax] 
    # 对应横轴 0-32，纵轴 -2.0 到 2.0 m/s
    # origin='lower' 确保速度轴从底部的 -2.0 开始
    im = plt.imshow(plot_matrix, aspect='auto', cmap='magma', origin='lower',
                    extent=[0, data.shape[0], -2.0, 2.0], vmin=0, vmax=1)
    
    # ---- 颜色条 ----
    cbar = plt.colorbar(im)
    cbar.set_label('Normalized Intensity', rotation=270, labelpad=15)
    
    # ---- 标签与标题 ----
    plt.title(name, fontsize=14)
    plt.xlabel('Time (Frame Index N)', fontsize=12)
    plt.ylabel('Radial Velocity (m/s)', fontsize=12)
    
    # 辅助线：0速度参考线，方便观察特征塌陷
    plt.axhline(y=0, color='white', linestyle='--', alpha=0.3)

    # ---- 保存与关闭 ----
    vis_path = Path(visPath)
    vis_path.parent.mkdir(parents=True, exist_ok=True)
    
    plt.tight_layout()
    plt.savefig(vis_path, bbox_inches='tight')
    plt.savefig(path, bbox_inches='tight')
    plt.close()
    print(f"[Saved] {vis_path}")



args = parse_args()
input_folder = args.input_folder
visualisationFolder = args.visualisationFolder
realDataFolder = args.realDataFolder
with alive_bar(132, title="") as bar:
    for root, dirs, files in os.walk(input_folder):
        for file in files:
            if file.lower().startswith('reconstructed.npy'):
                fineDataPath = os.path.join(root, file)
                directory_path = os.path.dirname(fineDataPath)
                fineData = np.load(fineDataPath)
                outputPath = os.path.join(directory_path, "vis_reconstructed_Trans.png")
                splitPath = fineDataPath.split('/')[-4:-1]
                visualisationPath = os.path.join(visualisationFolder,f"vis_reconstructed_{splitPath[0]}_{splitPath[1]}_{splitPath[2]}.png")
                plot_data("Doppler Intensity Map (Fine)",fineData,outputPath,visualisationPath)
                bar()
            elif file.lower().startswith('synth'):
                coarseDataPath = os.path.join(root, file)
                directory_path = os.path.dirname(coarseDataPath)
                coarseData = np.load(coarseDataPath)
                outputPath = os.path.join(directory_path, "vis_coarse.png")
                splitPath = coarseDataPath.split('/')[-4:-1]
                visualisationPath = os.path.join(visualisationFolder,f"vis_coarse_{splitPath[0]}_{splitPath[1]}_{splitPath[2]}.png")
                plot_data("Doppler Intensity Map (Coarse)",coarseData,outputPath,visualisationPath)
                bar()