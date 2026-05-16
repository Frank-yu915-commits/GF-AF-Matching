import numpy as np
import os
import sys
import argparse
from alive_progress import alive_bar
import matplotlib.pyplot as plt


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input_folder', type=str, default='/ExtraLargeDrive/tianyi/subject30/dkk_seq_output', help='Path to the folder containing recon and synth files')
    parser.add_argument('--visualisationFolder', type=str, default='/home/tianyi/phd/VIS_PAPER/DKK_TRANSFORMER_CORRECTED_DIMENSION', help='Path to the folder where visualizations will be saved')
    parser.add_argument('--realDataFolder', type=str, default="/ExtraLargeDrive/tianyi/subject30/dkk_seq_output", help='Path to the folder containing real data')
    parser.add_argument('--verbose_match', action='store_true', help='Print per-file matching diagnostics')
    return parser.parse_args()


def normalize_for_plot(data, target_frames=250, frame_chunk=72, frame_overlap=1):
    arr = np.squeeze(data)

    if arr.ndim == 2:
        if arr.shape[0] == 32:
            return arr
        if arr.shape[1] == 32:
            return arr.T
        return arr

    # 处理滑窗输出: (N, 32, 72) -> (32, target_frames)
    if arr.ndim == 3 and arr.shape[1] == 32 and arr.shape[2] == frame_chunk:
        reconstructed = np.zeros((32, target_frames), dtype=np.float32)
        counts = np.zeros((32, target_frames), dtype=np.float32)

        for idx, spec in enumerate(arr):
            start = idx * frame_overlap
            end = min(start + frame_chunk, target_frames)
            valid_len = end - start
            if valid_len <= 0:
                break
            reconstructed[:, start:end] += spec[:, :valid_len]
            counts[:, start:end] += 1.0

        counts[counts == 0] = 1.0
        return reconstructed / counts

    return arr


def plot_data(name, data, path, visPath):
    plot_matrix = normalize_for_plot(data)
    plt.figure(figsize=(20, 12))
    plt.imshow(plot_matrix, aspect='auto', cmap='magma', origin='lower') 
    plt.colorbar(label='Intensity')
    plt.title(name)
    plt.xlabel('Time (Frames)')
    plt.ylabel('Radial Velocity (m/s)')

    num_bins = plot_matrix.shape[0] 
    y_ticks = np.linspace(0, num_bins - 1, 5)
    y_labels = np.linspace(-2, 2, 5)
    plt.yticks(y_ticks, [f"{label:.1f} m/s" for label in y_labels])

    plt.tight_layout()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    os.makedirs(os.path.dirname(visPath), exist_ok=True)
    plt.savefig(path)
    plt.savefig(visPath)
    plt.close()


def build_visualisation_name(data_path, fallback_name):
    split_path = os.path.normpath(data_path).split(os.sep)[-4:-1]
    if len(split_path) == 3:
        return f"{split_path[0]}_{split_path[1]}_{split_path[2]}"
    return fallback_name



args = parse_args()
input_folder = args.input_folder
visualisationFolder = args.visualisationFolder
realDataFolder = args.realDataFolder

candidates = []
target_recon_name = 'midas_dkk_transformer_correct_dimension_val1_s10_30_235235.npy'
for root, dirs, files in os.walk(input_folder):
    for file in files:
        file_lower = file.lower()
        #normalized_name = file_lower.lstrip('_')
        is_recon = file_lower == target_recon_name
        if args.verbose_match:
            print(f"Checking file: {file}, is_recon: {is_recon}")
        elif is_recon:
            print(f"Matched target recon file: {file}")
        is_synth = (
            (file_lower.startswith('midas') or file_lower.startswith('_synth'))
            and file_lower.endswith('.npy')
            and not is_recon
        )
        if is_recon or is_synth:
            candidates.append((root, file, is_recon))

if not candidates:
    print(f"[Info] No target npy files found in {input_folder}")

with alive_bar(len(candidates), title="Processing Doppler Files") as bar:
    for root, file, is_recon in candidates:
        data_path = os.path.join(root, file)
        directory_path = os.path.dirname(data_path)
        data = np.load(data_path)
        prefix = build_visualisation_name(data_path, os.path.splitext(file)[0])

        if is_recon:
            outputPath = os.path.join(directory_path, "DKK_TRANSFORMER_RECON_CORRECTED_DIMENSION_FOLD1.png")
            visualisationPath = os.path.join(visualisationFolder, f"FOLD1_DKK_TRANSFORMER_CORRECTED_DIMENSION_vis_reconstructed_{prefix}_CORRECTED_DIMENSION_SUBJ1.png")
            plot_data("Doppler Intensity Map (Fine)", data, outputPath, visualisationPath)
        else:
            # Why we only use "ALL" here? Because the synth data is always the same. Just vcisualising one of them is enough
            outputPath = os.path.join(directory_path, "ALL_DKK_TRANSFORMER_CORRECTED_DIMENSION_vis_coarse_SUB1.png")
            visualisationPath = os.path.join(visualisationFolder, f"ALL_DKK_TRANSFORMER_CORRECTED_DIMENSION_vis_coarse_{prefix}_CORRECTED_DIMENSION.png")
            plot_data("Doppler Intensity Map (Coarse)", data, outputPath, visualisationPath)

        bar()