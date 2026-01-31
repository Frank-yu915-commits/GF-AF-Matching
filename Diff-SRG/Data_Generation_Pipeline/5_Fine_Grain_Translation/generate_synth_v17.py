import trimesh
import numpy as np
import matplotlib.pyplot as plt
import argparse
import glob
import os
from multiprocessing import Pool, cpu_count
from tqdm import tqdm # 使用 TQDM
import re 
import warnings # 用于抑制警告

# ===========================================================
# 1️⃣ 参数解析
# ===========================================================
def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input_folder', type=str, default='/home/tianyi/phd/output_rtpose_final_MESH', help='输入 *包含* 01, 02 的根文件夹')
    parser.add_argument('--output_folder', type=str, default='/home/tianyi/phd/output_rtpose_FINAL_doppler_frames_v17_new', help='输出 *包含* 01, 02 的根文件夹')
    parser.add_argument('--depth_folder', type=str, default='/data/tianyi/RT-Pose/sequences/101/radar/npy_DZYX_complex', help='深度信息文件夹')
    args = parser.parse_args()
    return args

# ===========================================================
# 2️⃣ Doppler bin 函数 (32 Bins)
# ===========================================================
def bin_velocities(velocities, num_bins=32, vmin=-2, vmax=2):
    bins = np.linspace(vmin, vmax, num_bins + 1)
    histogram, _ = np.histogram(velocities, bins=bins)
    if np.sum(histogram) > 0:
        histogram = histogram / np.sum(histogram)
    return histogram

# ===========================================================
# 3️⃣ ★★★ 单帧 Doppler 计算 (已修复物理错误) ★★★
# ===========================================================
def process_frame(pair):
    mesh1_path, mesh2_path, sensor_position, delta_t, p_id, frame_idx = pair

    try:
        mesh1 = trimesh.load(mesh1_path, process=False)
        mesh2 = trimesh.load(mesh2_path, process=False)

        # --- 移动到原点 ---
        target_coordinates = np.array([0, 0, 0])
        translation_vector1 = target_coordinates - mesh1.centroid
        translation_vector2 = target_coordinates - mesh2.centroid
        mesh1.apply_transform(trimesh.transformations.translation_matrix(translation_vector1))
        mesh2.apply_transform(trimesh.transformations.translation_matrix(translation_vector2))
        rotation_matrix = trimesh.transformations.rotation_matrix(np.radians(180), [1, 0, 0], [0, 0, 0])
        mesh1.apply_transform(rotation_matrix)
        mesh2.apply_transform(rotation_matrix)

        # --- ★★★ 核心物理修复 ★★★ ---
        positional_differences = mesh2.vertices - mesh1.vertices
        velocity_vectors = positional_differences / delta_t 

        origins = mesh1.vertices + 1e-4 * (sensor_position - mesh1.vertices)
        directions = sensor_position - mesh1.vertices
        is_visible = ~mesh1.ray.intersects_any(origins, directions)

        visible_positions = mesh1.vertices[is_visible]
        visible_velocities = velocity_vectors[is_visible]

        if len(visible_positions) == 0:
            return None 

        los_vectors = visible_positions - sensor_position
        norm_los = np.linalg.norm(los_vectors, axis=1)[:, None]
        los_vectors_normalized = los_vectors / norm_los 

        # 5. ★★★ 计算径向速度 (Doppler) (m/s) ★★★
        doppler_velocities = np.einsum('ij,ij->i', visible_velocities, los_vectors_normalized) 

        # 6. 将 (m/s) 速度放入 32 Bins
        doppler_histogram = bin_velocities(doppler_velocities) # (32,)
        
        output_filename = f"{p_id}_{frame_idx:04d}_doppler.npy"
        
        return (doppler_histogram, output_filename)
        
    except Exception as e:
        return None

# ===========================================================
# 4️⃣ ★★★ 主程序入口 (已修复文件扫描和保存) ★★★
# ===========================================================
if __name__ == "__main__":
    warnings.filterwarnings("ignore", message="Casting complex values to real discards the imaginary part") 
    
    args = parse_args()
    input_paths = []
    output_paths = []
    person_ids = [] 

    depthdata_list = []
    # --- 深度数据加载 (已修复 ComplexWarning) ---
    if os.path.exists(args.depth_folder):
        print(f"正在从 {args.depth_folder} 加载深度数据...")
        for filename in os.listdir(args.depth_folder):
            if filename.endswith('.npy'):
                try:
                    file_path = os.path.join(args.depth_folder, filename)
                    data = np.load(file_path)
                    height, width = data.shape[-2], data.shape[-1]
                    center_x, center_y = height // 2, width // 2
                    size = 50
                    center_region = data[0, 0, center_x - size//2:center_x + size//2, center_y - size//2:center_y + size//2]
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
    
    for in_folder, out_folder, p_id in zip(input_paths, output_paths, person_ids):
        
        obj_files = sorted(glob.glob(os.path.join(in_folder, "*.obj")))
        
        print(f"\n=========================================")
        print(f"🚀 正在处理 {in_folder}")
        print(f"    找到 {len(obj_files)} 个 .obj 文件。")

        if len(obj_files) < 2:
            print(f"    ⚠️ 仅检测到 1 帧，跳过。")
            continue

        frame_pairs = [(obj_files[i], obj_files[i+1], sensor_position, delta_t, p_id, i) 
                       for i in range(len(obj_files)-1)]

        # ★★★ 核心输出修复: 逐帧保存 ★★★
        frame_output_dir = os.path.join(out_folder, "doppler_frames")
        os.makedirs(frame_output_dir, exist_ok=True)
        print(f"    输出将被保存到: {frame_output_dir}")

        processed_count = 0
        with Pool(processes=cpu_count()) as pool:
            for result in tqdm(pool.imap_unordered(process_frame, frame_pairs), total=len(frame_pairs), desc="  Processing frames"):
                if result is not None:
                    doppler_vector, output_filename = result
                    
                    frame_path = os.path.join(frame_output_dir, output_filename)
                    np.save(frame_path, doppler_vector) # 保存 (32,) 向量
                    processed_count += 1

        print(f"✅ {in_folder} → {processed_count} / {len(frame_pairs)} 帧已成功生成。")
            
    print("\n🎉 全部处理完成。")