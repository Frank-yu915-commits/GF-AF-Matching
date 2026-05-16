import numpy as np
import os
import sys
import argparse
from alive_progress import alive_bar
import matplotlib.pyplot as plt


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input_folder', type=str, default='/ExtraLargeDrive/tianyi/RT-Pose/subject10/236_seq_output')
    parser.add_argument('--visualisationFolder', type=str, default='/home/tianyi/phd/VIS_PAPER/Normalized_S10-236-Transformer_NEW', help='Path to the folder where visualizations will be saved')
    parser.add_argument('--realDataFolder', type=str, default=None)
    return parser.parse_args()


def normalize_for_plot(data):
    """
    Ensure data is 2D (freq_bins, time_frames) for heatmap plotting.
    Expected: Ground truth shape (64, 298) or input shape (32, 250)
    """
    arr = np.squeeze(data)

    # Ensure 2D
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D array, got shape: {arr.shape}")
    
    # Ensure frequency dimension is first [freq_bins, time_frames]
    if arr.shape[1] in [32, 64]:
        # Shape is (time_frames, freq_bins) - transpose it
        arr = arr.T
    elif arr.shape[0] not in [32, 64]:
        print(f"  Warning: Freq dimension is {arr.shape[0]}, expected 32 or 64")
    
    return arr


def plot_data(name, data, output_path, vis_path):
    plot_matrix = normalize_for_plot(data)
    plt.figure(figsize=(20, 12))
    
    # Use percentile-based clipping instead of global min-max to handle extremely skewed distributions
    vmin = float(np.percentile(plot_matrix, 2))
    vmax = float(np.percentile(plot_matrix, 98))
    if vmax == vmin:
        vmax = vmin + 1e-6
    
    plt.imshow(plot_matrix, aspect='auto', cmap='magma', origin='lower', vmin=vmin, vmax=vmax)
    plt.colorbar(label='Intensity')
    plt.title(name)
    plt.xlabel('Time (Frames)')
    plt.ylabel('Radial Velocity (m/s)')

    # Y-axis labels adapt to frequency dimension (32 or 64)
    num_bins = plot_matrix.shape[0]
    y_ticks = np.linspace(0, num_bins - 1, 5)
    y_labels = np.linspace(-2, 2, 5)  # Velocity range in m/s
    plt.yticks(y_ticks, [f"{label:.1f} m/s" for label in y_labels])

    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    os.makedirs(os.path.dirname(vis_path), exist_ok=True)
    plt.savefig(output_path)
    plt.savefig(vis_path)
    plt.close()


def build_visualisation_name(data_path, fallback_name):
    split_path = os.path.normpath(data_path).split(os.sep)[-4:-1]
    file_stem = os.path.splitext(os.path.basename(data_path))[0]
    if len(split_path) == 3:
        return f"{split_path[0]}_{split_path[1]}_{split_path[2]}_{file_stem}"
    return f"{fallback_name}_{file_stem}"



args = parse_args()
input_folder = args.input_folder
visualisationFolder = args.visualisationFolder
realDataFolder = args.realDataFolder
os.makedirs(visualisationFolder, exist_ok=True)

if not os.path.isdir(input_folder):
    print(f"[Error] input folder does not exist: {input_folder}")
    sys.exit(1)

candidates = []
for root, dirs, files in os.walk(input_folder):
    for file in files:
        file_lower = file.lower()
        is_npy = file_lower.endswith('.npy')
        is_recon = is_npy and (
            file_lower.startswith('new_normalized_transformer_correct_dimension_val1_s10_236')
            #or file_lower.startswith('reconstructed')
            #or file_lower.startswith('recon')
        )
        is_synth = is_npy and file_lower.startswith('synth')
        if is_recon or is_synth:
            candidates.append((root, file, is_recon))

if not candidates:
    print(f"[Info] No target npy files found in {input_folder}")
    sys.exit(0)

with alive_bar(len(candidates), title="Processing Doppler Files") as bar:
    for root, file, is_recon in candidates:
        data_path = os.path.join(root, file)
        directory_path = os.path.dirname(data_path)
        file_stem = os.path.splitext(file)[0]
        data = np.load(data_path)
        prefix = build_visualisation_name(data_path, file_stem)

        if is_recon:
            output_path = os.path.join(directory_path, f"vis_reconstructed_val1_236_Transformer.png")
            vis_path = os.path.join(visualisationFolder, f"vis_reconstructed_val1_236_Transformer.png")
            plot_data("Doppler Intensity Map (Fine)", data, output_path, vis_path)
            print(f"Processed reconstructed file: {data_path}")
            print(f"  Output saved to: {output_path} and {vis_path}")
        else:
            output_path = os.path.join(directory_path, f"vis_coarse_{file_stem}.png")
            vis_path = os.path.join(visualisationFolder, f"vis_coarse_{prefix}.png")
            plot_data("Doppler Intensity Map (Coarse)", data, output_path, vis_path)
            print(f"Processed synth file: {data_path}")

        bar()
