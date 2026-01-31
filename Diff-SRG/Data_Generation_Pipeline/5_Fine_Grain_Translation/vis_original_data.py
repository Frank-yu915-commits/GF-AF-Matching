import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import matplotlib.lines as mlines # 用于创建自定义图例
import os
import sys

# 尝试导入 open3d
try:
    import open3d as o3d
except ImportError:
    print("错误: 缺少 'open3d' 库，无法加载 .pcd。", file=sys.stderr)
    print("请运行: pip install open3d", file=sys.stderr)
    sys.exit(1)
    
# 尝试导入 sklearn
try:
    from sklearn.linear_model import RANSACRegressor
    from sklearn.cluster import DBSCAN
except ImportError:
    print("错误: 缺少 'scikit-learn' 库。", file=sys.stderr)
    print("请运行: pip install scikit-learn", file=sys.stderr)
    sys.exit(1)

# 尝试导入 tqdm (进度条)
try:
    from tqdm import tqdm
except ImportError:
    print("警告: 缺少 'tqdm' 库。将没有进度条显示。")
    print("请运行: pip install tqdm")
    # 定义一个假的 tqdm
    def tqdm(iterable, *args, **kwargs):
        return iterable

# -------------------------------------------------------------
# 1. 自动分割函数 (您的代码，无改动)
# -------------------------------------------------------------
def segment_point_cloud(points, ground_thresh=0.15, cluster_eps=0.4, cluster_min_samples=20):
    """自动分割点云，分离出地面和“人”。"""
    
    print(f"  > 开始自动分割...")
    X_ground = points[:, :2] 
    Z_ground = points[:, 2] 
    low_points_mask = Z_ground < 0.2
    
    if np.sum(low_points_mask) < 50:
        print("  > 警告：地面点太少 (<50)，跳过 RANSAC。")
        object_mask = np.ones(points.shape[0], dtype=bool) 
    else:
        try:
            ransac = RANSACRegressor(residual_threshold=ground_thresh, max_trials=100)
            ransac.fit(X_ground[low_points_mask], Z_ground[low_points_mask])
            Z_pred = ransac.predict(X_ground)
            residuals = np.abs(Z_ground - Z_pred)
            object_mask = residuals > ground_thresh
            print(f"  > RANSAC 完成。找到 {np.sum(object_mask)} 个物体点。")
        except ValueError as e:
            print(f"  > RANSAC 失败: {e}。")
            object_mask = np.ones(points.shape[0], dtype=bool)

    object_points = points[object_mask, :3]
    if object_points.shape[0] < cluster_min_samples:
        print("  > 物体点太少，跳过 DBSCAN。")
        labels = np.zeros(points.shape[0], dtype=int)
        return points, labels

    print("  > 正在进行 DBSCAN 聚类...")
    dbscan = DBSCAN(eps=cluster_eps, min_samples=cluster_min_samples, n_jobs=-1) 
    cluster_labels = dbscan.fit_predict(object_points)
    
    unique_labels, counts = np.unique(cluster_labels, return_counts=True)
    human_cluster_label = -1
    max_count = 0
    for label, count in zip(unique_labels, counts):
        if label == -1: continue
        if count > max_count:
            max_count = count
            human_cluster_label = label
            
    if human_cluster_label != -1:
        print(f"  > 已将最大的簇 (ID: {human_cluster_label}, 大小: {max_count} 点) 识别为'人'。")
    else:
        print("  > 未找到显著的'人'簇。")

    final_labels = np.zeros(points.shape[0], dtype=int)
    human_indices_in_objects = np.where(cluster_labels == human_cluster_label)[0]
    object_indices = np.where(object_mask)[0]
    if len(human_indices_in_objects) > 0:
        final_human_indices = object_indices[human_indices_in_objects]
        final_labels[final_human_indices] = 1 
    
    print("  > 分割完成。")
    return points, final_labels

# -------------------------------------------------------------
# 2. 模拟数据函数 (作为备用)
# -------------------------------------------------------------
def generate_mock_lidar_data(num_points=120000):
    """(测试函数) Y 轴是“正前方”"""
    print(f"[测试模式] 正在生成 {num_points} 个模拟LiDAR点...")
    points_list, labels_list = [], []
    num_bg_points = int(num_points * 0.9)
    bg_x = np.random.uniform(-10, 10, num_bg_points) # X 轴: 左右
    bg_y = np.random.uniform(2, 40, num_bg_points)   # Y 轴: 前方
    bg_z = np.random.uniform(-1.5, 0.2, num_bg_points)
    bg_intensity = np.random.uniform(0, 0.5, num_bg_points)
    points_list.append(np.stack([bg_x, bg_y, bg_z, bg_intensity], axis=1))
    labels_list.append(np.zeros(num_bg_points, dtype=int))
    num_human_points = int(num_points * 0.1)
    human_x = np.random.normal(0, 0.3, num_human_points)   
    human_y = np.random.normal(12, 0.5, num_human_points)  
    human_z = np.random.uniform(0, 1.8, num_human_points) 
    human_intensity = np.random.uniform(0.7, 1.0, num_human_points)
    points_list.append(np.stack([human_x, human_y, human_z, human_intensity], axis=1))
    labels_list.append(np.ones(num_human_points, dtype=int))
    points = np.concatenate(points_list, axis=0)
    labels = np.concatenate(labels_list, axis=0)
    print(f"[测试模式] 模拟数据生成完毕, shape: {points.shape}")
    return points, labels

# -------------------------------------------------------------
# 3. 3D 可视化函数 (已修正)
# -------------------------------------------------------------
def visualize_3d_camera_view(points, labels, title="LiDAR 3D Visualization", output_path=None): # <-- 修正1: 添加 output_path
    """
    可视化分割后的点云，并保存到文件。
    Y 轴是“正前方”。
    """
    
    if points is None or points.shape[0] == 0:
        print("  > 没有点可供绘制。")
        return

    # --- 降采样 ---
    max_plot_points = 60000 
    print("点的数量是:", points.shape[0])
    print("点云的结构是:", points.shape)
    if points.shape[0] > max_plot_points:
        print(f"  > 点云数量过多 ({points.shape[0]}), 降采样至 {max_plot_points} 点...")
        indices = np.random.choice(points.shape[0], max_plot_points, replace=False)
        points = points[indices]
        labels = labels[indices]
    
    background_points = points[labels == 0]
    human_points = points[labels == 1]
    
    fig = plt.figure(figsize=(14, 9)) 
    ax = fig.add_subplot(111, projection='3d')

    # --- 1. 绘制背景和人 ---
    vmin, vmax = -1.0, 1.0 
    if len(background_points) > 0:
        ax.scatter(background_points[:, 0], background_points[:, 1], background_points[:, 2], 
                   c=background_points[:, 2], cmap='viridis', s=1, 
                   vmin=vmin, vmax=vmax, alpha=0.2) 
    if len(human_points) > 0:
        ax.scatter(human_points[:, 0], human_points[:, 1], human_points[:, 2], 
                   c=human_points[:, 2], cmap='viridis', s=4, 
                   vmin=vmin, vmax=vmax, alpha=1.0)
    
    # --- 2. 添加色条 ---
    sm = plt.cm.ScalarMappable(cmap='viridis', norm=plt.Normalize(vmin=vmin, vmax=vmax))
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, pad=0.1, shrink=0.7)
    cbar.set_label('Height (m)')

    # --- 3. 创建图例 ---
    bg_proxy = mlines.Line2D([], [], color='grey', marker='.', markersize=8, 
                             linestyle='None', label='Background')
    human_proxy = mlines.Line2D([], [], color='red', marker='.', markersize=8, 
                                linestyle='None', label='Human Region')
    ax.legend(handles=[bg_proxy, human_proxy], loc='upper left', frameon=False)

    # --- 4. 设置坐标轴和“正视角” (Y 轴朝前) ---
    ax.set_xlabel('X (m) [左右]')
    ax.set_ylabel('Y (m) [前方]')
    ax.set_zlabel('Z (m) [高度]')
    
    # --- 修正2: 恢复合理的坐标轴范围 ---
    ax.set_xlim(-15, 15)   # X轴: 左右各 15 米
    ax.set_ylim(-4, 4)     # Y轴: 距离传感器 0 到 40 米 (向前方)
    ax.set_zlim(0, 3)     # Z轴: 地下 2 米到地上 6 米
    
    # --- 修正3: 恢复合理的视角 (Y轴正前方) ---
    ax.view_init(elev=10, azim=180) # azim=0: 正对 Y 轴
    
    ax.set_proj_type('persp', focal_length=0.2) 
    
    ax.set_title(title)
    plt.tight_layout()
    
    # --- 修正4: 保存并关闭图像 ---
    if output_path:
        # 使用 bbox_inches='tight' 来减少白边
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
    else:
        plt.show() # 仅在不保存时显示
        
    plt.close(fig) # <-- 必须关闭，防止内存泄漏
    # --- 修正结束 ---

# ----------------------------------------------------------------------
# 主程序: (已修正)
# ----------------------------------------------------------------------
if __name__ == "__main__":
    
    # !!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
    # !!! TODO: 请修改这两个路径
    # !!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
    INPUT_FOLDER = "/data/tianyi/RT-Pose/sequences/100/lidar"
    OUTPUT_FOLDER = "/home/tianyi/phd/Diff-SRG/Data_Generation_Pipeline/lidar_100" # 输出图像将保存在这里
    
    # (可选) 调整分割参数
    GROUND_THRESHOLD = 0.15  
    CLUSTER_EPSILON = 0.4    
    CLUSTER_MIN_POINTS = 20  
    
    # --- 1. 检查路径并创建输出文件夹 ---
    if not os.path.isdir(INPUT_FOLDER):
        print(f"错误: 输入文件夹不存在: {INPUT_FOLDER}")
        print("将使用模拟数据进行测试...")
        points, labels = generate_mock_lidar_data()
        visualize_3d_camera_view(points, labels=labels, title="LiDAR 3D View - 模拟数据")
        sys.exit(0) # 退出
        
    os.makedirs(OUTPUT_FOLDER, exist_ok=True)
    print(f"输入文件夹: {INPUT_FOLDER}")
    print(f"输出文件夹: {OUTPUT_FOLDER}")

    # --- 2. 获取所有 .pcd 文件 ---
    try:
        file_list = [f for f in os.listdir(INPUT_FOLDER) if f.endswith('.pcd')]
        if not file_list:
            print(f"错误: 在 {INPUT_FOLDER} 中未找到任何 .pcd 文件。")
            sys.exit(1)
        print(f"找到了 {len(file_list)} 个 .pcd 文件。")
    except Exception as e:
        print(f"读取输入文件夹时出错: {e}")
        sys.exit(1)

    # --- 3. 循环处理每个文件 ---
    # 使用 tqdm 创建进度条
    for file_name in tqdm(sorted(file_list), desc="正在处理PCD文件"):
        
        file_path = os.path.join(INPUT_FOLDER, file_name)
        
        # 定义输出图像路径
        base_name = os.path.splitext(file_name)[0]
        output_image_path = os.path.join(OUTPUT_FOLDER, f"{base_name}_view.png")
        
        # (可选) 跳过已处理的文件
        if os.path.exists(output_image_path):
            continue

        print(f"\n正在处理: {file_name}")
        
        points = None
        labels = None

        try:
            # --- 3a. 加载 .pcd 文件 ---
            # (我们已经检查过 open3d 的导入)
            pcd = o3d.io.read_point_cloud(file_path)
            points_xyz = np.asarray(pcd.points) # (N, 3) [x, y, z]
        
            if points_xyz.shape[0] == 0:
                print("  > 警告: PCD 文件为空，跳过。")
                continue

            if pcd.has_colors():
                intensity = np.asarray(pcd.colors)[:, 0:1] 
                points = np.hstack((points_xyz, intensity))
            else:
                intensity = np.zeros((points_xyz.shape[0], 1))
                points = np.hstack((points_xyz, intensity))
            
            print(f"  > 成功加载 {points.shape[0]} 个点。")

            # --- 3b. 自动分割 (因为 .pcd 通常没有标签) ---
            if points is not None and labels is None: 
                points, labels = segment_point_cloud(
                    points, 
                    ground_thresh=GROUND_THRESHOLD,
                    cluster_eps=CLUSTER_EPSILON,
                    cluster_min_samples=CLUSTER_MIN_POINTS
                )

            # --- 3c. 可视化并保存 ---
            if points is not None:
                base_title = os.path.basename(file_path) 
                
                # --- 修正5: 将 output_path 传递给函数 ---
                visualize_3d_camera_view(points, labels=labels, 
                                         title=f"LiDAR 3D View - {base_title}",
                                         output_path=output_image_path) # <-- 传递路径
            
        except Exception as e:
            # 使用 tqdm.write 来安全地在进度条中打印
            tqdm.write(f"!!! 处理 {file_name} 时发生错误: {e}")
            continue # 跳到下一个文件

    print("\n批处理完成！")