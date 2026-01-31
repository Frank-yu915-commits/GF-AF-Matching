import numpy as np
import os
import sys
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'  # 减少TensorFlow警告
os.environ['CUDA_VISIBLE_DEVICES'] = ''   # 强制使用CPU（避免GPU库缺失警告）

from tensorflow.keras.models import load_model
from tensorflow.keras.optimizers import Adam
import argparse
from helper import get_spectograms, root_mean_squared_error
from alive_progress import alive_bar


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--gpu', type=str, dest='gpu_ids', default='1')
    parser.add_argument('--input_folder', type=str, default='/ExtraLargeDrive/tianyi/RT-Pose/subject9/')
    parser.add_argument('--model_path', type=str, default='save_weights/autoencoder_LOSO_subject1.hdf5')
    return parser.parse_args()


def root_mean_squared_error(y_true, y_pred):
    return K.sqrt(K.mean(K.square((y_pred*255) - (y_true*255))))


# Function to generate spectrograms (assuming it's the same as used in training)
def preprocess_data(data):
    data = np.concatenate([data, np.zeros((32, 1))], axis=1)
    
    # Ensure data has at least 73 frames (72 + 1, required by get_spectograms)
    # The range in get_spectograms is: range(0, len(dop_dat) - frame_chunk, frame_overlap)
    # So we need len(dop_dat) > frame_chunk to generate at least one spectrogram
    min_frames = 73
    if data.shape[1] < min_frames:
        padding_needed = min_frames - data.shape[1]
        print(f"   ⚠ 数据过小 ({data.shape[1]} 帧)，填充 {padding_needed} 帧至 {min_frames} 帧")
        data = np.concatenate([data, np.zeros((32, padding_needed))], axis=1)
    
    doppler = get_spectograms(data.T, TIME_CHUNK, fps)
    doppler = np.expand_dims(doppler, axis=-1)  # Add channel dimension
    
    # Check if doppler is empty before normalization
    if doppler.size == 0:
        raise ValueError(f"Empty doppler array generated. Input data shape: {data.shape}, doppler shape: {doppler.shape}")
    
    # Normalize
    doppler_min = np.min(doppler)
    doppler_max = np.max(doppler)
    
    # Avoid division by zero
    if doppler_max - doppler_min > 0:
        doppler = (doppler - doppler_min) / (doppler_max - doppler_min)
    else:
        doppler = doppler - doppler_min  # All values are the same
    
    return doppler.astype("float32")

args = parse_args()
model_path = args.model_path
autoencoder = load_model(model_path, custom_objects={'root_mean_squared_error': root_mean_squared_error})
decoder = autoencoder.get_layer("decoder")
modelinput = autoencoder.get_layer("input_1")
ada = Adam(learning_rate=0.001)
autoencoder.compile(
    optimizer = ada,
    loss = root_mean_squared_error,
    metrics=['mae', 'acc'],
)
TIME_CHUNK = 3
fps = 24
input_folder = args.input_folder

# 首先收集所有需要处理的文件
synth_files = []
for root, dirs, files in os.walk(input_folder):
    for file in files:
        if 'synth' in file.lower() and file.endswith('.npy'):
            synth_files.append(os.path.join(root, file))

print(f"找到 {len(synth_files)} 个synth文件需要处理")

with alive_bar(len(synth_files), title="Processing videos") as bar:
    for coarseDataPath in synth_files:
        file = os.path.basename(coarseDataPath)
        directory_path = os.path.dirname(coarseDataPath)
        coarseData = np.load(coarseDataPath)
        print(f"\n[Fine] 加载: {file}, 形状: {coarseData.shape}")
        # Preprocess test data
        coarseData = preprocess_data(coarseData)

        # Reshape to match the model input shape (batch_size, 32, 72, 1)
        coarseData = coarseData.reshape((-1, 32, 72, 1))
        predicted_output = autoencoder.predict(coarseData)
        # If needed, rescale back to original values
        predicted_output = predicted_output * (np.max(coarseData) - np.min(coarseData)) + np.min(coarseData)
        predicted_output = np.squeeze(predicted_output, axis=-1)  # Remove channel dimension, keep batch: Shape (N, 32, 72)
        
        # Ensure predicted_output is 3D even if N=1
        if predicted_output.ndim == 2:
            predicted_output = np.expand_dims(predicted_output, axis=0)
        
        print(f"   预测输出形状: {predicted_output.shape}")

        # Initialize an empty array for reconstruction
        reconstructed = np.zeros((32, 250))  # (250, 32)
        frame_chunk = 72
        frame_overlap = 1

        # Reverse iteration: place back each extracted segment
        for idx, spec in enumerate(predicted_output):
            start = idx * frame_overlap
            end = min(start + frame_chunk, 250)  # 确保不超过边界
            actual_length = end - start
            reconstructed[:, start:end] = spec[:, :actual_length]  # 只使用实际需要的部分
        outputPath = os.path.join(directory_path, "reconstructed_convolutions_val1_S9.npy")
        np.save(outputPath, reconstructed)
        print(f"保存到: {outputPath}")
        bar()
