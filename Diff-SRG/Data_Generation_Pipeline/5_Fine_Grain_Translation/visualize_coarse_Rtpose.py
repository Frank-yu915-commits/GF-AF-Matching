import numpy as np
import os
import matplotlib.pyplot as plt
from alive_progress import alive_bar

def visualize_coarse_rtpose(input_folder, output_folder):
    """
    遍历输入文件夹，找到 RT-Pose 的 coarse Doppler 文件（如 *_rd_aug*.npy 或 doppler.npy），并可视化保存为 .png。
    """
    os.makedirs(output_folder, exist_ok=True)
    npy_files = []
    
    npy_files = []
    for root, dirs, files in os.walk(input_folder):
        for file in files:
            if 'doppler_gt.npy' in file:
                npy_files.append(os.path.join(root, file))
    print(f"Found {len(npy_files)} .npy files to process.")


    #print(f"✅ Found {len(npy_files)} RT-Pose coarse Doppler files to visualize.")

    with alive_bar(len(npy_files), title="Visualizing Coarse Doppler Maps") as bar:
        for path in npy_files:
            try:
                data = np.load(path)

                # squeeze 掉多余维度
                if data.ndim == 3:
                    data = np.squeeze(data, axis=0)
                elif data.ndim > 2:
                    data = data[0]  # 如果是 (N, range, doppler)，取第一个样本

                # 归一化以便可视化
                data = data - np.min(data)
                data = data / (np.max(data) + 1e-8)

                # 绘图
                plt.figure(figsize=(8, 4))
                plt.imshow(data, aspect='auto', cmap='viridis', origin='lower')
                plt.colorbar(label='Intensity')
                plt.title(os.path.basename(path))
                plt.xlabel("Doppler bins")
                plt.ylabel("Range bins")
                plt.tight_layout()

                save_name = os.path.splitext(os.path.basename(path))[0] + "_vis.png"
                save_path = os.path.join(output_folder, save_name)
                plt.savefig(save_path, dpi=150)
                plt.close()
            except Exception as e:
                print(f"⚠️ Error visualizing {path}: {e}")
            bar()

    print("🎯 All coarse Doppler visualizations saved.")
    
    
if __name__ == "__main__":
    input_folder = "/home/tianyi/phd/enlarged_dataset/rtpose_converted"
    os.makedirs("/home/tianyi/phd/Diff-SRG/Data_Generation_Pipeline/5_Fine_Grain_Translation/visualisations_rtpose_coarse", exist_ok=True)
    output_folder = "/home/tianyi/phd/Diff-SRG/Data_Generation_Pipeline/5_Fine_Grain_Translation/visualisations_rtpose_coarse"
    visualize_coarse_rtpose(input_folder, output_folder)