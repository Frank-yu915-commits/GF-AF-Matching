import numpy as np
import matplotlib.pyplot as plt
import pathlib  # 现代化的路径管理库

# --- 1. 关键设置：请修改这些路径 ---

# ⚠️ 1. 输入文件夹：包含所有 .npy 文件的文件夹
#     (假设 'data' 文件夹与此脚本位于同一目录)
INPUT_FOLDER = '/ExtraLargeDrive/tianyi/RT-Pose/sequences/181/radar/npy_DZYX_complex' 

# ⚠️ 2. 输出文件夹：将在此处创建以保存 .png 图像
OUTPUT_FOLDER = 'DOPPLER_OUTPUT_S9181'

# --- 2. 数据和绘图的常量设置 ---

# 您的数据形状和维度顺序 (D, E, A, R)
EXPECTED_SHAPE = (64, 32, 128, 256)
DOPPLER_AXIS = 0
ELEVATION_AXIS = 1
AZIMUTH_AXIS = 2
RANGE_AXIS = 3

# 绘图颜色映射
CMAP = 'jet'

# --- 3. 坐标轴假设 (与之前相同) ---

# ⚠️ 如果您的范围不同，请在此处修改
num_elevation = EXPECTED_SHAPE[ELEVATION_AXIS]
num_azimuth = EXPECTED_SHAPE[AZIMUTH_AXIS]
num_range = EXPECTED_SHAPE[RANGE_AXIS]

elevation_bins = np.linspace(-30, 30, num_elevation)
azimuth_bins = np.linspace(-45, 45, num_azimuth)
range_bins = np.linspace(0, 100, num_range)

print("--- 批处理雷达热图生成器 ---")
print(f"坐标轴假设：")
print(f"  Elevation: {num_elevation} 点, 范围 [{elevation_bins.min()}, {elevation_bins.max()}] deg")
print(f"  Azimuth: {num_azimuth} 点, 范围 [{azimuth_bins.min()}, {azimuth_bins.max()}] deg")
print(f"  Range: {num_range} 点, 范围 [{range_bins.min()}, {range_bins.max()}] ft/m")

# --- 4. 批处理主函数 ---

def process_all_files():
    # 定义输入和输出路径
    input_path = pathlib.Path(INPUT_FOLDER)
    output_path = pathlib.Path(OUTPUT_FOLDER)

    # 创建输出文件夹（如果它不存在）
    output_path.mkdir(parents=True, exist_ok=True)

    # 查找所有 .npy 文件
    npy_files = list(input_path.glob('*.npy'))
    
    if not npy_files:
        print(f"\n[错误] 在 '{input_path}' 中未找到 .npy 文件。")
        print("请检查您的 INPUT_FOLDER 路径是否正确。")
        return

    print(f"\n在 '{input_path}' 中找到了 {len(npy_files)} 个 .npy 文件。")
    print(f"输出将保存到 '{output_path}' 文件夹。")

    # 遍历每个文件
    for i, file_path in enumerate(npy_files):
        print(f"\n正在处理文件 {i+1}/{len(npy_files)}: {file_path.name} ...")
        
        try:
            # 1. 加载数据
            feature_4d_data = np.load(file_path)

            # 2. 验证形状
            if feature_4d_data.shape != EXPECTED_SHAPE:
                print(f"  [警告] 文件 {file_path.name} 的形状为 {feature_4d_data.shape}, "
                      f"与预期的 {EXPECTED_SHAPE} 不符，已跳过。")
                continue # 跳过这个文件

            #
            # *************** 代码修正点 ***************
            #
            # 3. 检查数据类型并转换为幅度（如果需要）
            #
            if np.iscomplexobj(feature_4d_data):
                print(f"  [信息] 文件 {file_path.name} 是复数 (complex) 类型。正在计算幅度...")
                # 如果是复数，我们只关心它的幅度 (intensity)
                data_to_process = np.abs(feature_4d_data)
            else:
                # 如果已经是浮点数，直接使用
                data_to_process = feature_4d_data
            
            # *************** 修正结束 ***************
            

            # 4. 数据聚合（投影）
            #    注意：现在我们使用 data_to_process 而不是 feature_4d_data
            elev_azim_map = np.max(data_to_process, axis=(DOPPLER_AXIS, RANGE_AXIS))
            range_azimuth_map = np.max(data_to_process, axis=(DOPPLER_AXIS, ELEVATION_AXIS))
            range_elevation_map = np.max(data_to_process, axis=(DOPPLER_AXIS, AZIMUTH_AXIS))

            # 5. 设置此文件的颜色范围
            vmax = np.max(data_to_process) # 使用 data_to_process
            vmin = np.min(data_to_process) # 使用 data_to_process
            
            # 6. 创建绘图 (1x3 子图)
            fig = plt.figure(figsize=(22, 6))
            fig.suptitle(f'Radar Heatmaps for: {file_path.name}', fontsize=16)

            # --- 图 1: Elevation vs Azimuth (标准) ---
            ax1 = fig.add_subplot(1, 3, 1) 
            im1 = ax1.imshow(
                elev_azim_map.T, aspect='auto', origin='lower',
                cmap=CMAP, vmin=vmin, vmax=vmax,
                extent=[azimuth_bins.min(), azimuth_bins.max(), elevation_bins.min(), elevation_bins.max()]
            )
            ax1.set_xlabel("Azimuth (deg)")
            ax1.set_ylabel("Elevation (deg)")
            ax1.set_title("Elevation vs Azimuth")
            fig.colorbar(im1, ax=ax1, label="Max Intensity")

            # --- 图 2: Range vs Azimuth (极坐标) ---
            ax_polar = fig.add_subplot(1, 3, 2, projection='polar')
            theta = np.deg2rad(azimuth_bins)
            r = range_bins
            R, Theta = np.meshgrid(r, theta)
            c = ax_polar.pcolormesh(
                Theta, R, range_azimuth_map, 
                cmap=CMAP, vmin=vmin, vmax=vmax
            )
            ax_polar.set_title("Range vs Azimuth (Polar)")
            ax_polar.set_theta_zero_location("N")
            ax_polar.set_theta_direction(-1)
            fig.colorbar(c, ax=ax_polar, label="Max Intensity")

            # --- 图 3: Range vs Elevation (标准) ---
            ax3 = fig.add_subplot(1, 3, 3) 
            im3 = ax3.imshow(
                range_elevation_map.T, aspect='auto', origin='lower',
                cmap=CMAP, vmin=vmin, vmax=vmax,
                extent=[elevation_bins.min(), elevation_bins.max(), range_bins.min(), range_bins.max()]
            )
            ax3.set_xlabel("Elevation (deg)")
            ax3.set_ylabel("Range (ft or m)")
            ax3.set_title("Range vs Elevation")
            fig.colorbar(im3, ax=ax3, label="Max Intensity")
            
            # 7. 保存图像
            output_filename = output_path / f"{file_path.stem}.png"
            plt.tight_layout(rect=[0, 0.03, 1, 0.95])
            plt.savefig(output_filename)
            
            # 8. 关闭图像以释放内存！
            plt.close(fig)

            print(f"  [成功] 图像已保存到: {output_filename}")

        except Exception as e:
            import traceback
            print(f"  [错误] 处理文件 {file_path.name} 时发生错误: {e}")
            traceback.print_exc()

    print("\n--- 批处理完成 ---")

# --- 5. 运行主函数 ---
if __name__ == "__main__":
    process_all_files()