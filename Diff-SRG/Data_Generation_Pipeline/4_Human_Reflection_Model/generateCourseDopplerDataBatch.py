import trimesh
import numpy as np
import matplotlib.pyplot as plt
import argparse
import glob
import os
from multiprocessing import Pool, cpu_count
from tqdm import tqdm # 使用 TQDM 替代 alive_bar
import re 
import warnings # 用于抑制警告

# ===========================================================
# 1️⃣ 参数解析
# ===========================================================
def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input_folder', type=str, default='/home/tianyi/phd/output_rtpose_final_MESH', help='输入 *包含* 01, 02 的根文件夹')
    parser.add_argument('--output_folder', type=str, default='/home/tianyi/phd/output_rtpose_FINAL_doppler_heatmaps_v17', help='输出 *包含* 01, 02 的根文件夹 (大的热图)')
    parser.add_argument('--depth_folder', type=str, default='/data/tianyi/RT-Pose/sequences/101/radar/npy_DZYX_complex', help='深度信息文件夹')
    args = parser.parse_args()
    return args

# ===========================================================
# 2️⃣ Doppler bin 函数 (32 Bins)
# ===========================================================
def bin_velocities(velocities, num_bins=32, vmin=-2, vmax=2):
    """
    将速度 (m/s) 放入 32 个 bins
    """
    bins = np.linspace(vmin, vmax, num_bins + 1)
    histogram, _ = np.histogram(velocities, bins=bins)
    
    # 归一化 (与 v17 预处理脚本的 synth_data 匹配)
    # 对于大的热图，可能不需要在这里归一化，我们会在整体上做
    if np.sum(histogram) > 0:
        histogram = histogram / np.sum(histogram)
    return histogram

# ===========================================================
# 3️⃣ ★★★ 单帧 Doppler 计算 (已修复物理错误) ★★★
# ===========================================================
def process_frame(pair):
    mesh1_path, mesh2_path, sensor_position, delta_t = pair

    try:
        mesh1 = trimesh.load(mesh1_path, process=False)
        mesh2 = trimesh.load(mesh2_path, process=False)

        # --- 移动到原点 ---
        target_coordinates = np.array([0, 0, 0])
        translation_vector1 = target_coordinates - mesh1.centroid
        translation_vector2 = target_coordinates - mesh2.centroid
        mesh1.apply_transform(trimesh.transformations.translation_matrix(translation_vector1))
        mesh2.apply_transform(trimesh.transformations.translation_matrix(translation_vector2))
        
        # --- 旋转 ---
        rotation_matrix = trimesh.transformations.rotation_matrix(np.radians(180), [1, 0, 0], [0, 0, 0])
        mesh1.apply_transform(rotation_matrix)
        mesh2.apply_transform(rotation_matrix)

        # --- ★★★ 核心物理修复 ★★★ ---
        
        # 1. 计算位移向量 (m)
        positional_differences = mesh2.vertices - mesh1.vertices # (N_verts, 3)
        
        # 2. 计算速度向量 (m/s)
        velocity_vectors = positional_differences / delta_t # (N_verts, 3)

        # 3. 检查可见性 (Ray Tracing)
        origins = mesh1.vertices + 1e-4 * (sensor_position - mesh1.vertices)
        directions = sensor_position - mesh1.vertices
        is_visible = ~mesh1.ray.intersects_any(origins, directions)

        visible_positions = mesh1.vertices[is_visible]
        visible_velocities = velocity_vectors[is_visible] # (N_visible_verts, 3)

        if len(visible_positions) == 0:
            return None # 没有可见顶点

        # 4. 计算视线 (LOS) 向量
        los_vectors = visible_positions - sensor_position # (N_visible, 3)
        norm_los = np.linalg.norm(los_vectors, axis=1)[:, None]
        los_vectors_normalized = los_vectors / norm_los # (N_visible, 3)

        # 5. 计算径向速度 (Doppler) (m/s)
        # (将速度向量投影到归一化的 LOS 向量上)
        doppler_velocities = np.einsum('ij,ij->i', visible_velocities, los_vectors_normalized) # (N_visible,)

        # 6. 将 (m/s) 速度放入 32 Bins
        doppler_histogram = bin_velocities(doppler_velocities) # (32,)
        
        return doppler_histogram.tolist() # 返回列表
        
    except Exception as e:
        # print(f"处理 {mesh1_path} 时出错: {e}") # 可以在调试时打开
        return None

# ===========================================================
# 4️⃣ ★★★ 主程序入口 (已修复文件扫描，并生成大热图) ★★★
# ===========================================================
if __name__ == "__main__":
    # 抑制 trimesh 的警告
    warnings.filterwarnings("ignore", message="Casting complex values to real discards the imaginary part") 
    
    args = parse_args()
    input_paths = []
    output_paths = []
    person_ids = [] # 存储 '01', '02'

    depthdata_list = []
    # --- 深度数据加载 (已修复 ComplexWarning) ---
    if os.path.exists(args.depth_folder):
        print(f"正在从 {args.depth_folder} 加载深度数据...")
        for filename in os.listdir(args.depth_folder):
            if filename.endswith('.npy'):
                print(f"加载深度文件: {filename}")
                try:
                    file_path = os.path.join(args.depth_folder, filename)
                    data = np.load(file_path)
                    height, width = data.shape[-2], data.shape[-1]
                    center_x, center_y = height // 2, width // 2
                    size = 50
                    center_region = data[0, 0, center_x - size//2:center_x + size//2, center_y - size//2:center_y + size//2]
                    
                    # ★★★ 修复: 使用 np.abs() ★★★
                    center_avg_distance = np.mean(np.abs(center_region))
                    
                    depthdata_list.append(center_avg_distance)
                except Exception as e:
                    pass 
    sensor_depth = np.mean(depthdata_list) if depthdata_list else 3.0
    print(f"传感器深度估计: {sensor_depth:.3f} m")
    # --- 深度数据加载结束 ---

    #
    # ★★★ 核心路径修复 ★★★
    #
    print(f"开始扫描输入文件夹: {args.input_folder}")
    for d in os.listdir(args.input_folder):
        dir_path = os.path.join(args.input_folder, d)
        if os.path.isdir(dir_path):
            if any(f.lower().endswith(".obj") for f in os.listdir(dir_path)):
                rel_path = os.path.relpath(dir_path, args.input_folder) 
                input_paths.append(dir_path) 
                output_paths.append(os.path.join(args.output_folder, rel_path)) 
                person_ids.append(d) 
                print(f"✅ 发现 mesh 文件夹: {dir_path}")

    numfolders = len(input_paths)
    print(f"总共找到 {numfolders} 个要处理的文件夹。")

    if numfolders == 0:
        print(f"⚠️ 未在 {args.input_folder} 的子目录中检测到任何 .obj 文件。")
        exit(0)

    fps = 30
    delta_t = 1 / fps
    sensor_position = np.array([0, 1, sensor_depth])
    
    # 使用 tqdm 替代 alive_bar
    for in_folder, out_folder, p_id in tqdm(zip(input_paths, output_paths, person_ids), total=numfolders, desc="Overall Progress"):
        
        obj_files = sorted(glob.glob(os.path.join(in_folder, "*.obj")))
        
        print(f"\n=========================================")
        print(f"🚀 正在处理 {in_folder}")
        print(f"    找到 {len(obj_files)} 个 .obj 文件。")

        if len(obj_files) < 2:
            print(f"    ⚠️ 仅检测到 1 帧，跳过。")
            continue

        # (mesh1, mesh2, sensor_pos, delta_t)
        frame_pairs = [(obj_files[i], obj_files[i+1], sensor_position, delta_t) 
                       for i in range(len(obj_files)-1)]

        doppler_time_data = [] # 收集所有帧的数据

        with Pool(processes=cpu_count()) as pool:
            # 使用 tqdm 来显示处理帧的进度
            for result in tqdm(pool.imap_unordered(process_frame, frame_pairs), total=len(frame_pairs), desc=f"  Processing frames for {p_id}"):
                if result is not None:
                    doppler_time_data.append(result)
            
        # ★★★ 核心输出修复: 生成大的热图 ★★★
        os.makedirs(out_folder, exist_ok=True) # 例如: .../out_folder_coarse/01/
        
        if doppler_time_data: # 确保不是空的
            doppler_data_heatmap = np.array(doppler_time_data).T # (32, N)
            output_filename = os.path.join(out_folder, f"{p_id}_synthDopplerData_FullHeatmap.npy")
            np.save(output_filename, doppler_data_heatmap)
            print(f"✅ {in_folder} → 生成了一个 (32, {doppler_data_heatmap.shape[1]}) 的热图到 {output_filename}")

            # (可选: 绘制并保存热图图像)
            plt.figure(figsize=(10, 6))
            plt.imshow(doppler_data_heatmap, aspect='auto', cmap='viridis', origin='lower')
            plt.colorbar(label='Normalized Intensity')
            plt.title(f'Synth Doppler Intensity Map for {p_id}')
            plt.xlabel('Frame Index')
            plt.ylabel('Radial Velocity (m/s)')
            num_channels = doppler_data_heatmap.shape[0] 
            y_ticks = np.linspace(0, num_channels - 1, 5)  
            y_labels = np.linspace(-2, 2, 5)  
            plt.yticks(y_ticks, [f"{label:.1f} m/s" for label in y_labels]) 
            plt.tight_layout()
            plt.savefig(os.path.join(out_folder, f"{p_id}_synthDopplerData_FullHeatmap.png"))
            plt.close() # 关闭图形，防止内存泄漏
            print(f"    和图像 {p_id}_synthDopplerData_FullHeatmap.png")
        else:
            print(f"⚠️ {in_folder} 未生成任何 Doppler 数据。")
            
    print("\n🎉 全部处理完成。")