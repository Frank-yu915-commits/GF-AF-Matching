import os
import numpy as np
import argparse

# 在导入 TensorFlow 前禁用 GPU，避免 CUDA_ERROR_INVALID_HANDLE
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import tensorflow as tf
from tensorflow.keras.applications import VGG16
from tensorflow.keras.models import Model
from sklearn.metrics.pairwise import cosine_similarity

# 进一步确保只使用 CPU
try:
    tf.config.set_visible_devices([], "GPU")
except Exception:
    pass

# 1. 加载预训练模型作为特征提取器 (去掉分类头)
def get_feature_extractor(input_shape=(32, 72, 3)):
    # 使用 ImageNet 预训练权重，虽然你的数据是雷达图，但 VGG 依然能提取纹理和几何特征
    base_model = VGG16(weights='imagenet', include_top=False, input_shape=input_shape)
    # 提取 Flatten 层后的特征
    x = tf.keras.layers.GlobalAveragePooling2D()(base_model.output)
    model = Model(inputs=base_model.input, outputs=x)
    return model

def _load_array(path: str) -> np.ndarray:
    _, ext = os.path.splitext(path)
    ext = ext.lower()
    if ext == ".npy":
        return np.load(path, allow_pickle=False)
    if ext == ".npz":
        npz = np.load(path, allow_pickle=False)
        if len(npz.files) == 0:
            raise ValueError(f".npz 文件为空: {path}")
        return npz[npz.files[0]]
    raise ValueError(f"不支持的文件格式: {path}")

def _ensure_vgg_input(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x)
    x = np.squeeze(x)

    # 处理序列/帧维度
    if x.ndim == 5:
        # (seq, frames, 32, 250, 3)
        x = x.reshape(-1, x.shape[-3], x.shape[-2], x.shape[-1])
    elif x.ndim == 4 and x.shape[-2] == 32 and x.shape[-1] == 250:
        # (seq, frames, 32, 250)
        x = x.reshape(-1, x.shape[-2], x.shape[-1])
    elif x.ndim == 6:
        # (seq, frames, 1, 32, 250, 3) -> squeeze 再展平
        x = np.squeeze(x)
        if x.ndim == 5:
            x = x.reshape(-1, x.shape[-3], x.shape[-2], x.shape[-1])

    if x.ndim == 2:
        x = x[None, ...]

    # RGB 输入
    if x.ndim == 4 and x.shape[-1] == 3:
        if x.shape[-3] != 32:
            raise ValueError(f"不支持的 RGB 形状: {x.shape}")
        x = x[:, :, :72, :]
        x_min = x.min(axis=(1, 2, 3), keepdims=True)
        x_max = x.max(axis=(1, 2, 3), keepdims=True)
        return (x - x_min) / (x_max - x_min + 1e-8)

    # 单通道输入 (N, 32, 250)
    if x.ndim == 3 and x.shape[1] == 32:
        x = x[:, :, :72]
        x_min = x.min(axis=(1, 2), keepdims=True)
        x_max = x.max(axis=(1, 2), keepdims=True)
        x = (x - x_min) / (x_max - x_min + 1e-8)
        return np.repeat(x[..., np.newaxis], 3, axis=-1)

    # 单通道输入 (N, 32, 250, 1)
    if x.ndim == 4 and x.shape[-1] == 1 and x.shape[-3] == 32:
        x = x[..., 0]
        x = x[:, :, :72]
        x_min = x.min(axis=(1, 2), keepdims=True)
        x_max = x.max(axis=(1, 2), keepdims=True)
        x = (x - x_min) / (x_max - x_min + 1e-8)
        return np.repeat(x[..., np.newaxis], 3, axis=-1)

    raise ValueError(f"不支持的输入形状: {x.shape}")

def main():
    parser = argparse.ArgumentParser(description="VGG16 特征相似度评估")
    parser.add_argument("--gt", required=True, help="GT 数据路径 (.npy/.npz)")
    parser.add_argument("--fm", required=True, help="FM 数据路径 (.npy/.npz)")
    args = parser.parse_args()

    X_val_gt = _ensure_vgg_input(_load_array(args.gt))
    X_val_fm = _ensure_vgg_input(_load_array(args.fm))

    extractor = get_feature_extractor()

    print("[*] 正在提取 Ground Truth (GT) 的特征...")
    features_gt = extractor.predict(X_val_gt, batch_size=32)

    print("[*] 正在提取 Flow-matching (FM) 生成图的特征...")
    features_fm = extractor.predict(X_val_fm, batch_size=32)

    # 3. 计算相似度
    # 计算所有帧特征的平均值，得到序列的“动作指纹”
    fingerprint_gt = np.mean(features_gt, axis=0).reshape(1, -1)
    fingerprint_fm = np.mean(features_fm, axis=0).reshape(1, -1)

    similarity = cosine_similarity(fingerprint_gt, fingerprint_fm)[0][0]
    distance = np.linalg.norm(fingerprint_gt - fingerprint_fm)

    print("\n--- 结果分析 ---")
    print(f"余弦相似度 (Cosine Similarity): {similarity:.4f}")
    print(f"欧氏距离 (Euclidean Distance): {distance:.4f}") 
    if similarity > 0.85:
        print("结论：FM 完美保留了人体动作特征，生成的语义信息极高。")
    elif similarity > 0.7:
        print("结论：FM 基本保留了动作特征，但可能在细节频率上有微小损失。")
    else:
        print("结论：特征差异较大，FM 模型可能未能捕捉到动作的核心动态。")


if __name__ == "__main__":
    main()