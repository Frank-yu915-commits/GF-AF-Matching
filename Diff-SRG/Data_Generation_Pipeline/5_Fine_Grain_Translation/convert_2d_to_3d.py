import numpy as np
import matplotlib.pyplot as plt
import os
import argparse
from mpl_toolkits.mplot3d import Axes3D

def reconstruct_2d_to_3d(synth_path, num_frames=50):
    """
    将2D多普勒数据转换为3D时序数据
    
    参数:
        synth_path: 2D数据路径, shape可以是(32, T)或(T, 32)
        num_frames: 目标生成的帧数，默认50
    
    返回:
        reconstructed_3d: shape (num_frames, 32, 250)
    """
    # 1. 加载2D数据
    synth_data = np.load(synth_path, allow_pickle=True)
    print(f"  输入数据形状: {synth_data.shape}")
    
    # 2. 自动识别并转换为标准格式 (32, T)
    if synth_data.ndim == 2:
        if synth_data.shape[0] == 32:
            # 格式正确: (32, T)
            pass
        elif synth_data.shape[1] == 32:
            # 需要转置: (T, 32) -> (32, T)
            synth_data = synth_data.T
            print(f"  ✓ 自动转置为: {synth_data.shape}")
        else:
            raise ValueError(f"无法识别输入形状 {synth_data.shape}，期望包含32个速度通道")
    elif synth_data.ndim == 3:
        print(f"  ⚠ 输入已是3D数据 {synth_data.shape}，直接返回")
        return synth_data
    else:
        raise ValueError(f"输入必须是2D或3D数组，当前维度: {synth_data.ndim}")
    
    # 3. 时间维度对齐到250
    current_time_steps = synth_data.shape[1]
    if current_time_steps >= 250:
        # 截取中心区域
        start_idx = (current_time_steps - 250) // 2
        synth_aligned = synth_data[:, start_idx:start_idx+250]
        print(f"  ✓ 时间维度截取: {current_time_steps} -> 250")
    else:
        # 填充到250
        pad_width = ((0, 0), (0, 250 - current_time_steps))
        synth_aligned = np.pad(synth_data, pad_width, mode='edge')
        print(f"  ✓ 时间维度填充: {current_time_steps} -> 250")
    
    # 4. 3D重建：引入时序变化模拟真实雷达信号
    print(f"  生成 {num_frames} 帧3D数据...")
    t = np.linspace(0, 1, num_frames)
    
    # 低频包络：模拟周期性运动（呼吸、微动等，频率1.5Hz）
    temporal_envelope = 1 + 0.08 * np.sin(2 * np.pi * 1.5 * t)
    
    # 趋势项：模拟信号强度缓慢变化
    trend = 1 + 0.05 * (t - 0.5)
    
    # 5. 逐帧生成3D数据
    reconstructed_3d = np.zeros((num_frames, 32, 250))
    
    for i in range(num_frames):
        # 基础信号 * 包络 * 趋势
        base_signal = synth_aligned * temporal_envelope[i] * trend[i]
        
        # 添加高频闪烁（Micro-Doppler效应）
        noise = np.random.normal(0, 0.03, (32, 250))
        
        # 速度维度的微小抖动（模拟目标微动）
        velocity_shift = int(np.random.normal(0, 0.5))
        if velocity_shift != 0:
            base_signal = np.roll(base_signal, velocity_shift, axis=0)
        
        reconstructed_3d[i] = base_signal + noise
    
    print(f"  ✓ 3D重建完成: {reconstructed_3d.shape}")
    return reconstructed_3d


def visualize_3d_doppler_time(data, save_path=None, velocity_range=(-2, 2)):
    """
    生成3D图：横轴是帧数，纵轴是径向速度，颜色表示平均强度
    data: (num_frames, num_range, num_doppler)
    """
    fig = plt.figure(figsize=(16, 10))
    ax = fig.add_subplot(111, projection='3d')
    
    num_frames, num_range, num_doppler = data.shape
    
    # 对每一帧，计算所有range bins的平均值，得到(num_frames, num_doppler)
    # 即每一帧每个doppler bin的平均强度
    doppler_avg = data.mean(axis=1)  # (num_frames, num_doppler)
    
    # 创建网格
    frames = np.arange(num_frames)
    doppler_bins = np.arange(num_doppler)
    
    # 将doppler bins映射到速度
    velocities = np.linspace(velocity_range[0], velocity_range[1], num_doppler)
    
    # 创建meshgrid
    X, Y = np.meshgrid(frames, velocities)
    Z = doppler_avg.T  # 转置使得形状匹配 (num_doppler, num_frames)
    
    # 绘制3D表面
    surf = ax.plot_surface(X, Y, Z, cmap='jet', alpha=0.8, 
                          linewidth=0, antialiased=True, edgecolor='none')
    
    ax.set_xlabel('Frame', fontsize=12, labelpad=10)
    ax.set_ylabel('Radial Speed (m/s)', fontsize=12, labelpad=10)
    ax.set_zlabel('Avg Intensity', fontsize=12, labelpad=10)
    ax.set_title('Visualization of Frame - Radial Speed - Intensity', fontsize=14, fontweight='bold', pad=20)
    
    # 添加颜色条
    fig.colorbar(surf, ax=ax, shrink=0.5, aspect=5, label='Avg Intensity')
    
    # 设置视角
    ax.view_init(elev=25, azim=45)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f'✓ 已保存: {save_path}')
    
    return fig


def process_single_file(synth_path, output_dir, num_frames=50):
    """处理单个2D文件，转换为3D"""
    print(f"\n处理文件: {os.path.basename(synth_path)}")
    
    try:
        # 1. 2D转3D
        print("\n[步骤 1] 2D -> 3D 转换...")
        result = reconstruct_2d_to_3d(synth_path, num_frames=num_frames)
        
        # 2. 保存3D结果
        seq_name = os.path.basename(synth_path).replace('_synthDopplerData_FullHeatmap.npy', '').replace('.npy', '')
        reconstructed_path = os.path.join(output_dir, f"{seq_name}_3d.npy")
        np.save(reconstructed_path, result)
        print(f"  ✓ 已保存: {reconstructed_path}")
        
        # 3. 生成3D可视化
        print(f"\n[步骤 2] 生成3D可视化...")
        vis_path = os.path.join(output_dir, f"{seq_name}_3d_visualization.png")
        visualize_3d_doppler_time(result, save_path=vis_path)
        
        print(f"\n{'='*70}")
        print(f"处理完成！")
        print(f"  3D数据: {reconstructed_path}")
        print(f"  3D图像: {vis_path}")
        print(f"{'='*70}\n")
        
        return True
        
    except Exception as e:
        print(f"  ✗ 处理失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def process_all_files(root_dir, output_dir, num_frames=50):
    """批量处理目录下的所有2D文件，转换为3D"""
    print(f"\n[批量处理模式] 扫描 {root_dir}...\n")
    
    # 查找所有2D数据文件
    synth_files = []
    
    for root, dirs, files in os.walk(root_dir):
        for file in files:
            if '_synthDopplerData_FullHeatmap.npy' in file or (file.endswith('_raw.npy') and 'gt_seq' not in file):
                synth_files.append(os.path.join(root, file))
    
    print(f"找到 {len(synth_files)} 个2D数据文件\n")
    
    # 批量处理
    processed = 0
    for i, synth_path in enumerate(synth_files):
        print(f"\n{'='*70}")
        print(f"[{i + 1}/{len(synth_files)}] 处理: {os.path.basename(synth_path)}")
        print(f"{'='*70}")
        
        if process_single_file(synth_path, output_dir, num_frames):
            processed += 1
    
    print(f"\n{'='*70}")
    print(f"批量处理完成！成功处理 {processed}/{len(synth_files)} 个文件")
    print(f"{'='*70}\n")


def main():
    """主函数：2D -> 3D 转换和可视化"""
    parser = argparse.ArgumentParser(description='2D多普勒数据转3D时序数据')
    parser.add_argument('--input_file', type=str, 
                       default='/ExtraLargeDrive/tianyi/RT-Pose/subject8/179_seq_output/_synthDopplerData_FullHeatmap.npy',
                       help='输入2D数据文件')
    parser.add_argument('--output_dir', type=str, 
                       default='./visualization_output_3d_179',
                       help='输出目录')
    parser.add_argument('--num_frames', type=int, default=350,
                       help='生成的3D数据帧数')
    parser.add_argument('--process_all', action='store_true',
                       help='批量处理目录下的所有2D文件')
    parser.add_argument('--root_dir', type=str,
                       default='/ExtraLargeDrive/tianyi/RT-Pose/subject8/',
                       help='批量处理的根目录')
    
    args = parser.parse_args()
    
    # 创建输出目录
    os.makedirs(args.output_dir, exist_ok=True)
    
    print(f"{'='*70}")
    print(f"2D -> 3D 转换流程")
    print(f"{'='*70}")
    print(f"输出目录: {args.output_dir}")
    print(f"目标帧数: {args.num_frames}")
    print(f"{'='*70}\n")
    
    if args.process_all:
        # 批量处理模式
        process_all_files(args.root_dir, args.output_dir, args.num_frames)
    else:
        # 单文件模式
        if not os.path.exists(args.input_file):
            print(f"[错误] 找不到输入文件: {args.input_file}")
            return
        
        process_single_file(args.input_file, args.output_dir, args.num_frames)


if __name__ == "__main__":
    main()
