import os
import sys
import numpy as np
import re
from PIL import Image

TARGET_FEATURE_BINS = 32
TARGET_TIME_STEPS = 250

def _normalize_and_to_uint8(arr):
    """雷达信号强度归一化"""
    a = np.array(arr, dtype=np.float32)
    amin, amax = a.min(), a.max()
    if amax > 1.1 or amin < -0.1:
        a = (a - amin) / (amax - amin + 1e-8)
    a = np.clip(a * 255.0, 0, 255).astype(np.uint8)
    return a

def _canonicalize_2d(arr):
    """将二维雷达图统一为 (32, 250)。"""
    a = np.asarray(arr)

    if a.ndim != 2:
        raise ValueError(f"Expected 2D array, got shape={a.shape}")

    if a.shape == (TARGET_FEATURE_BINS, TARGET_TIME_STEPS):
        return a
    if a.shape == (TARGET_TIME_STEPS, TARGET_FEATURE_BINS):
        return a.T
    if a.shape[0] == TARGET_FEATURE_BINS:
        return a
    if a.shape[1] == TARGET_FEATURE_BINS:
        return a.T

    raise ValueError(f"Unsupported 2D shape: {a.shape}")

def _canonicalize_3d(arr):
    """将三维雷达序列统一为 (N, 32, 250)。"""
    a = np.asarray(arr)

    if a.ndim != 3:
        raise ValueError(f"Expected 3D array, got shape={a.shape}")

    if a.shape[1:] == (TARGET_FEATURE_BINS, TARGET_TIME_STEPS):
        return a
    if a.shape[1:] == (TARGET_TIME_STEPS, TARGET_FEATURE_BINS):
        return np.transpose(a, (0, 2, 1))
    if a.shape[:2] == (TARGET_FEATURE_BINS, TARGET_TIME_STEPS):
        return np.transpose(a, (2, 0, 1))
    if a.shape[:2] == (TARGET_TIME_STEPS, TARGET_FEATURE_BINS):
        return np.transpose(a, (2, 1, 0))

    feature_axes = [idx for idx, size in enumerate(a.shape) if size == TARGET_FEATURE_BINS]
    time_axes = [idx for idx, size in enumerate(a.shape) if size == TARGET_TIME_STEPS]
    if len(feature_axes) == 1 and len(time_axes) == 1:
        feature_axis = feature_axes[0]
        time_axis = time_axes[0]
        if feature_axis != time_axis:
            frame_axis = next(idx for idx in range(3) if idx not in (feature_axis, time_axis))
            return np.transpose(a, (frame_axis, feature_axis, time_axis))

    raise ValueError(f"Unsupported 3D shape: {a.shape}")

def _inspect_and_prepare_array(arr, src_path):
    """先检查输入维度，再统一到可保存的标准形状。"""
    a = np.squeeze(np.asarray(arr))

    print(f"Inspecting {src_path}: ndim={a.ndim}, shape={a.shape}")

    if a.ndim == 2:
        prepared = _canonicalize_2d(a)
        print(f"Prepared {src_path}: 2D -> {prepared.shape}")
        return prepared

    if a.ndim == 3:
        feature_axes = [idx for idx, size in enumerate(a.shape) if size == TARGET_FEATURE_BINS]
        time_axes = [idx for idx, size in enumerate(a.shape) if size == TARGET_TIME_STEPS]

        if not feature_axes:
            raise ValueError(
                f"Cannot find feature axis of size {TARGET_FEATURE_BINS} in shape {a.shape}"
            )
        if not time_axes:
            raise ValueError(
                f"Cannot find time axis of size {TARGET_TIME_STEPS} in shape {a.shape}"
            )

        print(
            f"Detected axes for {src_path}: feature_axes={feature_axes}, time_axes={time_axes}"
        )
        prepared = _canonicalize_3d(a)
        print(f"Prepared {src_path}: 3D -> {prepared.shape}")
        return prepared

    raise ValueError(f"Unsupported ndim={a.ndim}, shape={a.shape}")

def _array_to_pil(arr):
    
    img_data = _normalize_and_to_uint8(_canonicalize_2d(arr))
    return Image.fromarray(img_data).convert('RGB')

def _save_npy_array(src_path, dest_base):
    
    try:
        raw_arr = np.load(src_path, allow_pickle=True)
    except Exception as e:
        print(f"Failed to load {src_path}: {e}")
        return 0

    saved = 0
    try:
        arr = _inspect_and_prepare_array(raw_arr, src_path)

        if arr.ndim == 3:
            for i in range(arr.shape[0]):
                img = _array_to_pil(arr[i])
                img.save(f"{dest_base}_frame_{i:04d}.jpg", 'JPEG')
                saved += 1
            return saved

        if arr.ndim == 2:
            img = _array_to_pil(arr)
            img.save(dest_base + '.jpg', 'JPEG')
            return 1
    except ValueError as e:
        print(f"Skip {src_path}: {e}")
        return 0

    print(f"Skip {src_path}: unsupported ndim={arr.ndim}, shape={arr.shape}")
    return 0

def convert_s8_checkpoints_with_real_fake(input_dir, output_root):
    if not os.path.exists(input_dir):
        print(f"Directory {input_dir} not found.")
        return

    # 定义我们要处理的所有 checkpoint 编号
    checkpoints = ["Folddd1", "Folddd2", "Folddd3", "Folddd4", "Folddd5", "Folddd6", "Folddd7"]
    val_pattern = re.compile(r'val(\d+)', re.IGNORECASE)

    print(f"Processing Subject 10: Organizing Real and Fake for each Checkpoint...")

    for root, _, files in os.walk(input_dir):
        if 'zzh' in root: continue
        
        for filename in sorted(files):
            lower = filename.lower()
            src_path = os.path.join(root, filename)

            
            is_gt = any(k in lower for k in ("*.npy", "real")) 
            is_recon = "_pred" in lower or "_val" in lower 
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
                    dest_dir = os.path.join(output_root, "subject10", f"checkpoint_{cp}", "real")
                    os.makedirs(dest_dir, exist_ok=True)
                    dest_base = os.path.join(dest_dir, base_name)
                    if lower.endswith('.npy'):
                        _save_npy_array(src_path, dest_base)
            
            elif is_recon:
                # 如果是重建值，根据文件名中的 valX 放入对应 checkpoint 的 fake 目录下
                match = val_pattern.search(lower)
                if match:
                    cp_name = f"val{match.group(1)}"
                    dest_dir = os.path.join(output_root, "subject10", f"checkpoint_{cp_name}", "fake")
                    os.makedirs(dest_dir, exist_ok=True)
                    dest_base = os.path.join(dest_dir, base_name)
                    if lower.endswith('.npy'):
                        _save_npy_array(src_path, dest_base)

    print("-" * 30)
    print(f"Conversion Complete!")
    print(f"Check the structure in: {os.path.join(output_root, 'subject10')}")

if __name__ == "__main__":
    input_path = "/ExtraLargeDrive/tianyi/RT-Pose/subject10/"
    output_path = "/ExtraLargeDrive/tianyi/RT-Pose/subject10_REAL_FAKE_STUFF/"
    convert_s8_checkpoints_with_real_fake(input_path, output_path)