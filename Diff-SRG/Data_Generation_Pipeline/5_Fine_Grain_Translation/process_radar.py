import numpy as np
import matplotlib.pyplot as plt
import os
import sys
import glob

# 尝试导入 tqdm (进度条)
try:
    from tqdm import tqdm
except ImportError:
    print("警告: 缺少 'tqdm' 库。将没有进度条显示。")
    print("请运行: pip install tqdm")
    def tqdm(iterable, *args, **kwargs):
        return iterable

# ----------------------------------------------------------------------
# !!! TODO: 请在这里修改您的真实雷达参数
# !!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!

# 1. 您的 .bin 文件所在的文件夹
INPUT_FOLDER_RADAR = "/data/tianyi/RT-Pose/sequences/101/radar/npy_DZYX_complex"

# 2. 您希望保存 .png 图像的输出文件夹
OUTPUT_FOLDER_RADAR = "/home/tianyi/phd/Diff-SRG/Data_Generation_Pipeline/radar_frames_4D_tensor_vis"

# 3. 您的 4D 雷达张量的维度 (Shape)
#    (Range, Doppler, Elevation, Azimuth) - 这是一个示例！
RADAR_DIMS = (64, 32, 128, 256) 

# 4. 您的 .bin 文件的数据类型
RADAR_DTYPE = np.float32

# --- 5. 坐标轴的物理范围 (您必须替换这些示例值) ---
#    (这决定了您截图中的 "axis-X (m)" 等标签)

# (示例: 32 个距离单元，从 0m 到 11m)
RANGE_MIN_M, RANGE_MAX_M = 0.0, 11.0 

# (示例: 16 个高程单元，从 0m 到 8m - 这可能是Z轴，不是角度)
# 或者它可能是角度: np.deg2rad(np.linspace(-15, 15, RADAR_DIMS[2]))
ELEVATION_MIN_M, ELEVATION_MAX_M = 0.0, 8.0 

# (示例: 16 个方位角单元，从 -10m 到 +10m - 这可能是Y轴，不是角度)
AZIMUTH_MIN_M, AZIMUTH_MAX_M = -10.0, 10.0

# 6. 色条的范围 (用于归一化)
COLORBAR_MIN, COLORBAR_MAX = 0, 8.0 # (示例: 0 到 8)

# !!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
# ----------------------------------------------------------------------

def visualize_4d_tensor_projections(data_4d, output_path, filename=""):
    """
    可视化 4D 雷达张量 (R, D, E, A)
    创建 3 个 2D 投影图并保存，模仿您的截图。
    """
    
    # 假设轴的顺序是:
    AXIS_RANGE = 1
    AXIS_DOPPLER = 0
    AXIS_ELEVATION = 2
    AXIS_AZIMUTH = 3
    
    # --- 1. 计算 2D 投影 (通过在其他维度上求和) ---
    # 我们使用 np.log1p 来压缩动态范围 (log(1+x))
    data_abs_log = np.log1p(np.abs(data_4d))
    
    # 鸟瞰图 (BEV): Range-Azimuth, 形状 (R, A)
    # 压缩 Doppler (1) 和 Elevation (2)
    bev_map = np.sum(data_abs_log, axis=(AXIS_DOPPLER, AXIS_ELEVATION))
    
    # 前视图 (Perspective): Elevation-Azimuth, 形状 (E, A)
    # 压缩 Range (0) 和 Doppler (1)
    front_map = np.sum(data_abs_log, axis=(AXIS_RANGE, AXIS_DOPPLER))

    # 侧视图 (Side View): Range-Elevation, 形状 (R, E)
    # 压缩 Doppler (1) 和 Azimuth (3)
    side_map = np.sum(data_abs_log, axis=(AXIS_DOPPLER, AXIS_AZIMUTH))

    # --- 2. 绘图 (3 行, 1 列) ---
    fig, (ax1, ax2, ax3) = plt.subplots(
        3, 1, 
        figsize=(8, 15), 
        gridspec_kw={'height_ratios': [1, 1, 1]} # 三张图等高
    )
    fig.suptitle(f'4D Radar Tensor - {filename}', fontsize=16, y=0.99)
    
    # --- 绘图 1: 鸟瞰图 (BEV) ---
    # 您的参考图 X 轴是 Azimuth (Y), Y 轴是 Range (X)
    im1 = ax1.imshow(bev_map, cmap='viridis', aspect='auto', origin='lower',
                     extent=[AZIMUTH_MIN_M, AZIMUTH_MAX_M, RANGE_MIN_M, RANGE_MAX_M],
                     vmin=COLORBAR_MIN, vmax=COLORBAR_MAX)
    ax1.set_title(f'Bird\'s-Eye View')
    ax1.set_ylabel(f'axis-X (m)')
    ax1.set_xlabel(f'axis-Y (m)')
    fig.colorbar(im1, ax=ax1, label='Log(Intensity Sum)')
    # 设置蓝色背景
    ax1.set_facecolor('blue') 

    # --- 绘图 2: 前视图 (Perspective) ---
    # 您的参考图 X 轴是 Azimuth (Y), Y 轴是 Elevation (Z)
    im2 = ax2.imshow(front_map, cmap='viridis', aspect='auto', origin='lower',
                     extent=[AZIMUTH_MIN_M, AZIMUTH_MAX_M, ELEVATION_MIN_M, ELEVATION_MAX_M],
                     vmin=COLORBAR_MIN, vmax=COLORBAR_MAX)
    ax2.set_title(f'Perspective View')
    ax2.set_ylabel(f'axis-Z (m)')
    ax2.set_xlabel(f'axis-Y (m)')
    fig.colorbar(im2, ax=ax2, label='Log(Intensity Sum)')

    # --- 绘图 3: 侧视图 (Side View) ---
    # 您的参考图 X 轴是 Range (X), Y 轴是 Elevation (Z)
    im3 = ax3.imshow(side_map, cmap='viridis', aspect='auto', origin='lower',
                     extent=[RANGE_MIN_M, RANGE_MAX_M, ELEVATION_MIN_M, ELEVATION_MAX_M],
                     vmin=COLORBAR_MIN, vmax=COLORBAR_MAX)
    ax3.set_title(f'Side View')
    ax3.set_ylabel(f'axis-Z (m)')
    ax3.set_xlabel(f'axis-X (m)')
    fig.colorbar(im3, ax=ax3, label='Log(Intensity Sum)')

    plt.tight_layout(rect=[0, 0.03, 1, 0.97]) # 调整布局
    
    # --- 3. 保存并关闭 ---
    plt.savefig(output_path, dpi=100)
    plt.close(fig)

# ----------------------------------------------------------------------
# 主程序
# ----------------------------------------------------------------------
def main():
    
    if not os.path.isdir(INPUT_FOLDER_RADAR):
        print(f"错误: 雷达输入文件夹不存在: {INPUT_FOLDER_RADAR}")
        sys.exit(1)
        
    os.makedirs(OUTPUT_FOLDER_RADAR, exist_ok=True)
    print(f"雷达输入文件夹: {INPUT_FOLDER_RADAR}")
    print(f"雷达帧输出文件夹: {OUTPUT_FOLDER_RADAR}")
    print(f"将使用 Shape: {RADAR_DIMS} 和 Dtype: {RADAR_DTYPE}")

    # 找到所有 .bin 文件并排序
    file_list = sorted(glob.glob(os.path.join(INPUT_FOLDER_RADAR, '*.npy')))
    
    if not file_list:
        print(f"错误: 在 {INPUT_FOLDER_RADAR} 中未找到任何 .bin 文件。")
        sys.exit(1)
        
    print(f"找到了 {len(file_list)} 个 .npy 文件。")

    # --- 循环处理每个文件 ---
    for i, file_path in enumerate(tqdm(file_list, desc="正在处理 Radar .bin 文件")):
        
        file_name = os.path.basename(file_path)
        base_name = os.path.splitext(file_name)[0] # e.g., "000011"
        
        # 确保输出文件名与 LiDAR 帧的命名匹配
        output_image_path = os.path.join(OUTPUT_FOLDER_RADAR, f"radar_frame_{base_name}.png")
        
        if os.path.exists(output_image_path):
            continue
            
        try:
            # --- 1. 加载并重塑 .bin 文件 ---
            data_flat = np.fromfile(file_path, dtype=RADAR_DTYPE)
            print(f"处理文件 {file_name}, 数据大小: {data_flat.shape}")
            
            expected_size = np.prod(RADAR_DIMS)
            if data_flat.size != expected_size:
                tqdm.write(f"!!! 警告: {file_name} 的大小 ({data_flat.size}) 与期望的 {expected_size} 不符。跳过。")
                continue

            data_4d_tensor = data_flat.reshape(RADAR_DIMS)
            
            # --- 2. 可视化并保存 ---
            visualize_4d_tensor_projections(
                data_4d_tensor, 
                output_path=output_image_path,
                filename=file_name
            )
            
        except Exception as e:
            tqdm.write(f"!!! 处理 {file_name} 时发生错误: {e}")
            continue 

    print("\n雷达帧图像生成完成！")

if __name__ == "__main__":
    main()