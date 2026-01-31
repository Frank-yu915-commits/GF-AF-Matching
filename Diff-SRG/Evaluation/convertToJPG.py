import os
import sys
import numpy as np
import re
from PIL import Image

def _normalize_and_to_uint8(arr):
    """雷达信号强度归一化"""
    a = np.array(arr, dtype=np.float32)
    amin, amax = a.min(), a.max()
    if amax > 1.1 or amin < -0.1:
        a = (a - amin) / (amax - amin + 1e-8)
    a = np.clip(a * 255.0, 0, 255).astype(np.uint8)
    return a

def _array_to_pil(arr):
    """(32, 250) -> RGB Image"""
    img_data = _normalize_and_to_uint8(arr)
    return Image.fromarray(img_data).convert('RGB')

def _save_npy_array(src_path, dest_base):
    """处理 (N, 32, 250) 并保存为图片序列"""
    try:
        arr = np.load(src_path, allow_pickle=True)
    except Exception as e:
        print(f"Failed to load {src_path}: {e}")
        return 0

    saved = 0
    if arr.ndim == 3: # (N, 32, 250)
        for i in range(arr.shape[0]):
            img = _array_to_pil(arr[i])
            img.save(f"{dest_base}_frame_{i:04d}.jpg", 'JPEG')
            saved += 1
        return saved
    elif arr.ndim == 2:
        img = _array_to_pil(arr)
        img.save(dest_base + '.jpg', 'JPEG')
        return 1
    return 0

def convert_s8_checkpoints_with_real_fake(input_dir, output_root):
    if not os.path.exists(input_dir):
        print(f"Directory {input_dir} not found.")
        return

    # 定义我们要处理的所有 checkpoint 编号
    checkpoints = ["val1", "val2", "val3", "val4", "val5", "val6", "val7"]
    val_pattern = re.compile(r'val(\d+)', re.IGNORECASE)

    print(f"Processing Subject 8: Organizing Real and Fake for each Checkpoint...")

    for root, _, files in os.walk(input_dir):
        if 'zzh' in root: continue
        
        for filename in sorted(files):
            lower = filename.lower()
            src_path = os.path.join(root, filename)

            # 1. 识别文件类型
            is_gt = any(k in lower for k in ("_gt", "gt_", "real")) # 匹配真值
            is_recon = "_pred" in lower or "_val" in lower # 匹配重建结果
            print(f"Processing file: {src_path} | is_gt: {is_gt}, is_recon: {is_recon}")

            if not (is_gt or is_recon):
                continue

            # 2. 构建保存路径
            rel_path = os.path.relpath(src_path, input_dir)
            base_name = os.path.splitext(rel_path)[0].replace(os.sep, '_')

            # --- 核心逻辑修改 ---
            if is_gt:
                # 如果是真值，它需要被复制到每一个 checkpoint 的 real 目录下
                for cp in checkpoints:
                    dest_dir = os.path.join(output_root, "subject8", f"checkpoint_{cp}", "real")
                    os.makedirs(dest_dir, exist_ok=True)
                    dest_base = os.path.join(dest_dir, base_name)
                    if lower.endswith('.npy'):
                        _save_npy_array(src_path, dest_base)
            
            elif is_recon:
                # 如果是重建值，根据文件名中的 valX 放入对应 checkpoint 的 fake 目录下
                match = val_pattern.search(lower)
                if match:
                    cp_name = f"val{match.group(1)}"
                    dest_dir = os.path.join(output_root, "subject8", f"checkpoint_{cp_name}", "fake")
                    os.makedirs(dest_dir, exist_ok=True)
                    dest_base = os.path.join(dest_dir, base_name)
                    if lower.endswith('.npy'):
                        _save_npy_array(src_path, dest_base)

    print("-" * 30)
    print(f"Conversion Complete!")
    print(f"Check the structure in: {os.path.join(output_root, 'subject8')}")

if __name__ == "__main__":
    input_path = "/ExtraLargeDrive/tianyi/RT-Pose/subject8/"
    output_path = "/ExtraLargeDrive/tianyi/RT-Pose/subject8_per_checkpoint_eval_DIFF"
    convert_s8_checkpoints_with_real_fake(input_path, output_path)