import numpy as np
import os
import sys
import argparse
from alive_progress import alive_bar
import matplotlib.pyplot as plt
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input_folder', type=str, default='/home/tianyi/phd/Diff-SRG/Diffusion_Model/INFERENCE_VAL1_DIFFUSION')
    parser.add_argument('--visualisationFolder', type=str, default='visualized_results_diffusion_s8_val1')
    parser.add_argument('--realDataFolder', type=str, default=None)
    return parser.parse_args()

def normalize_db(data):

    d_min = np.min(data)
    d_max = np.max(data)

    if d_max == d_min:
        return np.zeros_like(data)
    
    normalized_data = (data - d_min) / (d_max - d_min)  # Scale to [0, 100]

    return normalized_data

def process_and_sticth(file_list):
    all_patches = []

    file_list.sort()

    for fpath in file_list:
        data = np.load(fpath)


def plot_data(name, data, path, visPath):
    # ---- 数据健壮性处理 ----
    data = np.asarray(data)
    if data.size == 0:
        raise ValueError(f"{name}: data is empty")

    if data.ndim == 1:
        data = data.reshape(1, -1)
    if data.ndim > 2:
        data = np.squeeze(data)

    # ---- 坐标轴参数设置 ----
    num_bins, num_frames = data.shape
    # 纵轴：速度范围 -2.0 到 2.0 m/s
    v_min, v_max = -2.0, 2.0 
    # 横轴：帧数 0 到 num_frames
    f_min, f_max = 0, num_frames

    # ---- 计算输出文件路径 ----
    vis_path = Path(visPath)
    vis_path.parent.mkdir(parents=True, exist_ok=True)

    # ---- 绘图 ----
    plt.figure(figsize=(12, 7), dpi=200)
    
    # 使用 extent 设置坐标轴物理范围: [左, 右, 下, 上]
    # origin='lower' 确保速度 -2.0 在下方
    im = plt.imshow(data, aspect='auto', cmap='viridis', origin='lower',
                    extent=[f_min, f_max, v_min, v_max], vmin=0, vmax=1)

    # 设置坐标轴标签
    plt.xlabel('Time (Frame)', fontsize=12)
    plt.ylabel('Radial Velocity (m/s)', fontsize=12)
    plt.title(name, fontsize=14)

    # 添加颜色条，并注明单位为分贝 (dB)
    # 注意：如果数据已经归一化，Label可以写成 "Normalized Intensity (dB)"
    cbar = plt.colorbar(im)
    cbar.set_label('Doppler Intensity (dB)', rotation=270, labelpad=15)

    # 保存图片
    plt.savefig(vis_path, dpi=200, bbox_inches='tight')
    plt.close()

    if path:
        np.save(path, data)
    print(f"[saved with axes] {vis_path}")



args = parse_args()
input_folder = args.input_folder
visualisationFolder = args.visualisationFolder
realDataFolder = args.realDataFolder
with alive_bar(66, title="") as bar:
    for root, dirs, files in os.walk(input_folder):
        #print(files)
        for file in files:
            print(file)
            if file.lower().endswith('_pred.npy') and file.lower().startswith('subject8_subject8_179'):
                print("i 'm here")
                fineDataPath = os.path.join(root, file)
                print(f"fineDataPath: {fineDataPath}")
                
                
                directory_path = os.path.dirname(fineDataPath)
                fineData = np.load(fineDataPath)
                fineData = normalize_db(fineData)
                assert fineData is not None, "fineData is None"
                print(fineData)
                outputPath = os.path.join(directory_path, "vis_reconstructed.png")
                print(f"outputPath: {outputPath}")
                splitPath = fineDataPath.split('/')[-4:-1]
                visualisationPath = os.path.join(visualisationFolder,f"vis_reconstructed_diffusion_{splitPath[0]}_{splitPath[1]}_{splitPath[2]}_179.png")
                print(f"visualisationPath: {visualisationPath}")
                plot_data("Doppler Intensity Map (Fine)",fineData,outputPath,visualisationPath)
                print(visualisationPath)
                bar()
            elif file.lower().endswith('_real.npy'):
                print("i'm here too")
                print(file)
                coarseDataPath = os.path.join(root, file)
                directory_path = os.path.dirname(coarseDataPath)
                coarseData = np.load(coarseDataPath)
                coarseData = normalize_db(coarseData)
                outputPath = os.path.join(directory_path, "vis_coarse.png")
                splitPath = coarseDataPath.split('/')[-4:-1]
                visualisationPath = os.path.join(visualisationFolder,f"vis_coarse_{splitPath[0]}_{splitPath[1]}_{splitPath[2]}.png")
                plot_data("Doppler Intensity Map (Coarse)",coarseData,outputPath,visualisationPath)
                bar()



