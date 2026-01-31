import numpy as np
import matplotlib.pyplot as plt
import os
import glob
from tqdm import tqdm # 用于显示进度条
import warnings

# (可选) 尝试设置中文字体
try:
    plt.rcParams['font.sans-serif'] = ['SimHei']
    plt.rcParams['axes.unicode_minus'] = False
except Exception as e:
    print(f"注意: 未找到中文字体 'SimHei', 标题可能显示为方框。")

# --- 1. 用户配置 (您必须修改的部分) ---

# <<< 1. 修改这里: 包含您的 .npy 文件的文件夹路径
FOLDER_PATH = "/data/tianyi/RT-Pose/sequences/101/radar/npy_DZYX_complex/" # <--- 已根据您的错误信息填写

# <<< 2. 修改这里: 您想保存生成的 .png 图片的文件夹路径
OUTPUT_FOLDER_PATH_RE = "./visual_correct_RE" # <--- 替换为您的真实路径
OUTPUT_FOLDER_PATH_RA = "./visual_correct_RA" # <--- 替换为
OUTPUT_FOLDER_PATH_AE = "./visual_correct_AE" # <--- 替换为

# <<< 3. 修改这里: 定义物理范围 (请根据文档核实)
RANGE_MIN, RANGE_MAX = -5, 5           # 距离 (m)
DOPPLER_MIN, DOPPLER_MAX = -2, 2       # 多普勒 (m/s)
AZIMUTH_MIN, AZIMUTH_MAX = -60, 60     # 方位角 (度)
ELEVATION_MIN, ELEVATION_MAX = -30, 30 # 俯仰角 (度)

# <<< 4. 修改这里: 可视化选项
# 雷达数据动态范围通常很大, 使用对数尺度 (dB) 可视化效果更好
USE_LOG_SCALE = True 
# ---------------------------------------------




os.makedirs(OUTPUT_FOLDER_PATH_RE, exist_ok=True)
os.makedirs(OUTPUT_FOLDER_PATH_RA, exist_ok=True)
os.makedirs(OUTPUT_FOLDER_PATH_AE, exist_ok=True)


search_path = os.path.join(FOLDER_PATH, "*.npy")
npy_files = glob.glob(search_path)

if not npy_files:
    print(f"错误: 在 '{FOLDER_PATH}' 中未找到任何 .npy 文件。")
    exit()

print(f"--- 找到了 {len(npy_files)} 个 .npy 文件。开始批量处理... ---")

# --- 3. 循环处理所有文件 ---
first_file_checked = False
epsilon = 1e-10 # 防止 log(0)

for npy_file_path in tqdm(npy_files, desc="正在可视化文件"):
    try:
        # --- A. 加载和验证 ---
        radar_tensor = np.load(npy_file_path) # 这将加载 complex64 数据
        
        base_filename = os.path.basename(npy_file_path)
        root_filename = os.path.splitext(base_filename)[0]

        # --- B. 维度映射 (根据 DZYX) ---
        
        # 关键假设: DZYX -> (Doppler, Elevation, Azimuth, Range)
        # Axis 0 = 多普勒 (Doppler)
        # Axis 1 = 俯仰角 (Elevation / Z)
        # Axis 2 = 方位角 (Azimuth / Y)
        # Axis 3 = 距离 (Range / X)
        
        if not first_file_checked:
            print(f"\n--- 第一次检查 ---")
            print(f"文件 '{base_filename}' 的张量形状: {radar_tensor.shape}")
            if len(radar_tensor.shape) != 4:
                print(f"错误: 文件不是4D张量, 无法处理。跳过...")
                continue
            
            # 根据 DZYX 顺序解包
            D_doppler, D_elevation, D_azimuth, D_range = radar_tensor.shape
            
            print(f"假设 (DZYX): D={D_doppler}, E(Z)={D_elevation}, A(Y)={D_azimuth}, R(X)={D_range}")
            print(f"-----------------------\n")
            first_file_checked = True

        if len(radar_tensor.shape) != 4:
            print(f"跳过: {base_filename} 不是4D张量 (形状: {radar_tensor.shape})")
            continue

        D_doppler, D_elevation, D_azimuth, D_range = radar_tensor.shape
        
        # 创建坐标轴
        range_bins = np.linspace(RANGE_MIN, RANGE_MAX, D_range)
        doppler_bins = np.linspace(DOPPLER_MIN, DOPPLER_MAX, D_doppler)
        azimuth_bins_deg = np.linspace(AZIMUTH_MIN, AZIMUTH_MAX, D_azimuth)
        elevation_bins_deg = np.linspace(ELEVATION_MIN, ELEVATION_MAX, D_elevation)

        # --- C. 距离-多普勒图 (Range-Doppler Map) ---
        # 目标: 保留 距离 (Axis 3) 和 多普勒 (Axis 0)
        # 累加: 俯仰角 (Axis 1) 和 方位角 (Axis 2)
        

        # --- D. 距离-俯仰角图 (Range-Elevation) ---
        # 目标: 保留 距离 (Axis 3) 和 俯仰角 (Axis 1)
        # 累加: 多普勒 (Axis 0) 和 方位角 (Axis 2)
        re_map_complex = np.sum(radar_tensor, axis=(0, 2)) # 形状 (D_elevation, D_range)
        re_map = np.abs(re_map_complex)

        if USE_LOG_SCALE:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                re_map = 20 * np.log10(re_map + epsilon)
            colorbar_label = 'Signal intensity (dB)'
        else:
            colorbar_label = 'Signal magnitude (Magnitude)'


        plt.figure(figsize=(10, 6))
        # extent: [x_min, x_max, y_min, y_max] -> [Range, Elevation]
        extent_re = [range_bins[0], range_bins[-1], elevation_bins_deg[0], elevation_bins_deg[-1]]
        # imshow(data) data 形状应为 (Y, X) -> (Elevation, Range)
        plt.imshow(re_map, aspect='auto', origin='lower', extent=extent_re, cmap='jet')
        plt.title(f'R-E ]\n(file: {base_filename})', fontsize=14)
        plt.xlabel('Distance (m)', fontsize=12)
        plt.ylabel('Elevation (Deg)', fontsize=12)
        plt.colorbar(label=colorbar_label)
        plt.grid(color='white', linestyle='--', linewidth=0.5, alpha=0.3)
        output_re_path = os.path.join(OUTPUT_FOLDER_PATH_RE, f"{root_filename}_RE.png")
        plt.savefig(output_re_path, dpi=150, bbox_inches='tight')
        plt.close()



        # --- D. 距离-方位角图 (Range-Azimuth / 鸟瞰图 BEV) ---
        # 目标: 保留 距离 (Axis 3) 和 方位角 (Axis 2)
        # 累加: 多普勒 (Axis 0) 和 俯仰角 (Axis 1)
        ra_map_complex = np.sum(radar_tensor, axis=(0, 1)) # 形状 (D_azimuth, D_range)

        # !!! 修复: 计算模 (Magnitude) !!!
        ra_map = np.abs(ra_map_complex)

        if USE_LOG_SCALE:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                ra_map = 20 * np.log10(ra_map + epsilon)
            colorbar_label = 'Signal intensity (dB)'
        else:
            colorbar_label = 'Signal magnitude (Magnitude)'

        plt.figure(figsize=(10, 6))
        # extent: [x_min, x_max, y_min, y_max] -> [Range, Azimuth]
        extent_ra = [range_bins[0], range_bins[-1], azimuth_bins_deg[0], azimuth_bins_deg[-1]]
        # imshow(data) data 形状应为 (Y, X) -> (Azimuth, Range)
        plt.imshow(ra_map, aspect='auto', origin='lower', extent=extent_ra, cmap='jet')
        
        plt.title(f'RA (R-A)\n(file: {base_filename})', fontsize=14)
        plt.xlabel('Distance (m)', fontsize=12)
        plt.ylabel('Azimuth (Deg)', fontsize=12)
        plt.colorbar(label=colorbar_label)
        plt.grid(color='white', linestyle='--', linewidth=0.5, alpha=0.3)
        
        output_bev_path = os.path.join(OUTPUT_FOLDER_PATH_RA, f"{root_filename}_RA.png")
        plt.savefig(output_bev_path, dpi=150, bbox_inches='tight')
        plt.close()


        # --- E. 俯仰角-方位角图 (Elevation-Azimuth) ---
        # 目标: 保留 俯仰角 (Axis 1) 和
        # 累加: 多普勒 (Axis 0) 和 距离 (Axis 3)
        ae_map_complex = np.sum(radar_tensor, axis=(0, 3)) #
        ae_map = np.abs(ae_map_complex)
        if USE_LOG_SCALE:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                ae_map = 20 * np.log10(ae_map + epsilon)
            colorbar_label = 'Signal intensity (dB)'
        else:
            colorbar_label = 'Signal magnitude (Magnitude)'

        plt.figure(figsize=(10, 6))
        # extent: [x_min, x_max, y_min, y_max] -> [
        extent_ae = [elevation_bins_deg[0], elevation_bins_deg[-1], azimuth_bins_deg[0], azimuth_bins_deg[-1]]
        # imshow(data) data 形状应为 (Y, X) -> (
        plt.imshow(ae_map, aspect='auto', origin='lower', extent=extent_ae, cmap='jet')
        plt.title(f'A-E (A-E)\n(file: {base_filename})', fontsize=14)
        plt.xlabel('Elevation (Deg)', fontsize=12)
        plt.ylabel('Azimuth (Deg)', fontsize=12)
        plt.colorbar(label=colorbar_label)
        plt.grid(color='white', linestyle='--', linewidth=0.5, alpha=0.3)
        output_ae_path = os.path.join(OUTPUT_FOLDER_PATH_AE, f"{root_filename}_AE.png")
        plt.savefig(output_ae_path, dpi=150, bbox_inches='tight')
        plt.close()


    

    except Exception as e:
        print(f"处理文件 {npy_file_path} 时发生错误: {e}")
        plt.close('all') 

print("\n--- 批量处理完成! ---")
