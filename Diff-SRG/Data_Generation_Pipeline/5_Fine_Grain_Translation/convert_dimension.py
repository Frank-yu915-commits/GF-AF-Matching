import numpy as np
import os
import re

def assemble_sequences(root_path, output_name="reconstructed_video_diffusion_subject8_pred.npy"):
    """
    将散落在各个文件夹中的 (32, 250) 结果堆叠成 (N, 32, 250)
    """
    # 用于存放读取到的所有帧
    all_frames = []
    
    # 1. 递归扫描目录
    # 寻找所有可能的重建结果文件
    file_info = []
    for root, dirs, files in os.walk(root_path):
        for file in files:
            # 匹配多种可能的文件名模式
            if (file.endswith("_pred.npy") or 
                file.startswith("reconstructed") and file.endswith("_raw.npy") or
                file.endswith("_loso.npy")):
                
                full_path = os.path.join(root, file)
                # 从文件名中提取数字作为排序依据
                seq_num = re.findall(r'\d+', file)
                sort_key = int(seq_num[0]) if seq_num else 0
                file_info.append((sort_key, full_path))

    # 2. 按时间顺序排序
    file_info.sort(key=lambda x: x[0])
    
    if not file_info:
        print(f"未找到任何重建结果文件 (*_raw.npy, reconstructed*.npy, *_loso.npy)")
        print(f"搜索路径: {root_path}")
        return

    print(f"检测到 {len(file_info)} 个文件，正在转换...")

    # 3. 加载并堆叠
    for sort_key, path in file_info:
        try:
            data = np.load(path)
            print(f"  [{sort_key}] {os.path.basename(path)}: {data.shape}")
            
            # 处理不同的维度情况
            if data.ndim == 2:
                # 如果是 (32, T) 或 (T, 32) 格式
                if data.shape[0] == 32:
                    # (32, T) -> 保持或补齐/截断到 (32, 250)
                    if data.shape[1] < 250:
                        data = np.pad(data, ((0, 0), (0, 250 - data.shape[1])), mode='constant')
                    elif data.shape[1] > 250:
                        data = data[:, :250]
                    all_frames.append(data)
                elif data.shape[1] == 32:
                    # (T, 32) -> 转置为 (32, T) 再处理
                    data = data.T
                    if data.shape[1] < 250:
                        data = np.pad(data, ((0, 0), (0, 250 - data.shape[1])), mode='constant')
                    elif data.shape[1] > 250:
                        data = data[:, :250]
                    all_frames.append(data)
                else:
                    print(f"    警告: 维度 {data.shape} 不符合预期，跳过")
            elif data.ndim == 3:
                print(f"    警告: 已经是 3D 数据 {data.shape}，跳过")
            else:
                print(f"    警告: 未知维度 {data.shape}，跳过")
                
        except Exception as e:
            print(f"  加载失败 {path}: {e}")

    if len(all_frames) == 0:
        print("错误: 没有成功加载任何有效数据")
        return

    # 4. 转换并保存
    # np.stack 会在第 0 维增加一维，变成 (N, 32, 250)
    video_sequence = np.stack(all_frames, axis=0)
    
    # 保存结果
    save_path = os.path.join(root_path, output_name)
    np.save(save_path, video_sequence)
    
    print("-" * 30)
    print(f"转换成功！")
    print(f"原始单帧维度: (32, 250)")
    print(f"转换后视频维度: {video_sequence.shape} (N, 32, 250)")
    print(f"保存路径: {save_path}")

# =================使用方法=================
if __name__ == "__main__":
    # 指向存放你所有推理结果的根目录
    your_root_dir = "/home/tianyi/phd/Diff-SRG/Diffusion_Model/inference_results_final_final_final_1" 
    assemble_sequences(your_root_dir)