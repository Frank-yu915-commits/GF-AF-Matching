import numpy as np
import os
import sys
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'  # 减少TensorFlow警告

from tensorflow.keras.models import load_model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras import backend as K
import argparse
from helper import get_spectograms, root_mean_squared_error
from alive_progress import alive_bar


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--gpu', type=str, dest='gpu_ids', default='0')
    parser.add_argument('--input_folder', type=str, default='/ExtraLargeDrive/tianyi/RT-Pose/subject10/235_seq_output')
    parser.add_argument('--model_path', type=str, default='/home/tianyi/phd/Diff-SRG/Data_Generation_Pipeline/5_Fine_Grain_Translation/save_weights_CORRECTED_DIMENSION/autoencoder_LOSO_subject9_9subs_CORRECTED_DIMENSION.hdf5')
    return parser.parse_args()


def root_mean_squared_error(y_true, y_pred):
    return K.sqrt(K.mean(K.square((y_pred*255) - (y_true*255))))


# Function to generate spectrograms (assuming it's the same as used in training)
def preprocess_data(data):
    data = np.concatenate([data, np.zeros((32, 1))], axis=1)
    doppler = get_spectograms(data.T, TIME_CHUNK, fps)
    doppler = np.expand_dims(doppler, axis=-1)  # Add channel dimension
    doppler = (doppler - np.min(doppler)) / (np.max(doppler) - np.min(doppler))
    return doppler.astype("float32")

args = parse_args()
os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu_ids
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
        normalized_name = file.lower().lstrip('_')
        if normalized_name.startswith('synth') and file.endswith('.npy'):
            synth_files.append(os.path.join(root, file))

print(f"Found {len(synth_files)} synth files to process")

with alive_bar(len(synth_files), title="Processing videos") as bar:
    for coarseDataPath in synth_files:
        file = os.path.basename(coarseDataPath)
        directory_path = os.path.dirname(coarseDataPath)
        coarseData = np.load(coarseDataPath)
        print(f"\n[Fine] Loading: {file}, Shape: {coarseData.shape}")
        # Preprocess test data
        coarseData = preprocess_data(coarseData)

        # Reshape to match the model input shape (batch_size, 32, 72, 1)
        coarseData = coarseData.reshape((-1, 32, 72, 1))
        predicted_output = autoencoder.predict(coarseData)
        # If needed, rescale back to original values
        predicted_output = predicted_output * (np.max(coarseData) - np.min(coarseData)) + np.min(coarseData)
        predicted_output = np.squeeze(predicted_output, axis=-1)  # Shape (N, 32, 72)
        if predicted_output.ndim == 2:
            predicted_output = np.expand_dims(predicted_output, axis=0)

        # Initialize an empty array for reconstruction
        reconstructed = np.zeros((32, 250))  # (250, 32)
        frame_chunk = 72
        frame_overlap = 1

        # Reverse iteration: place back each extracted segment
        for idx, spec in enumerate(predicted_output):
            start = idx * frame_overlap
            end = min(start + frame_chunk, reconstructed.shape[1])
            valid_len = end - start
            if valid_len <= 0:
                break
            reconstructed[:, start:end] = spec[:, :valid_len]
        print(f"Reconstructed shape: {reconstructed.shape}")
        outputPath = os.path.join(directory_path, "RECON_UNET_CORRECT_DIMENSION_SUbj9.npy")
        np.save(outputPath,reconstructed)
        print(f"Saved to: {outputPath}")
        bar()
