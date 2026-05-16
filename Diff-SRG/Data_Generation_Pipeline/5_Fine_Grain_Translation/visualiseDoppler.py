import argparse
import os

import matplotlib.pyplot as plt
import numpy as np


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_folder", type=str, default="/ExtraLargeDrive/tianyi/subject30/dkk_seq_output")
    parser.add_argument("--visualisation_folder", type=str, default="./DKK_MIDAS_autoencoder_visualisations")
    parser.add_argument("--include_gt", action="store_true")
    parser.add_argument("--gt_root", type=str, default="/ExtraLargeDrive/tianyi/RT-Pose")
    return parser.parse_args()


def normalize_for_plot(data: np.ndarray) -> np.ndarray:
    arr = np.squeeze(data)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D array, got shape {arr.shape}")
    if arr.shape[1] in (32, 64):
        arr = arr.T
    return arr


def plot_heatmap(title: str, data: np.ndarray, save_path: str):
    matrix = normalize_for_plot(data)
    vmin = float(np.percentile(matrix, 2))
    vmax = float(np.percentile(matrix, 98))
    if vmax <= vmin:
        vmax = vmin + 1e-6

    plt.figure(figsize=(16, 8))
    plt.imshow(matrix, aspect="auto", cmap="magma", origin="lower", vmin=vmin, vmax=vmax)
    plt.colorbar(label="Intensity")
    plt.title(title)
    plt.xlabel("Time (Frames)")
    plt.ylabel("Frequency Bin")
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150)
    plt.close()


def try_find_gt(data_path: str, gt_root: str):
    parts = os.path.normpath(data_path).split(os.sep)
    if len(parts) < 3:
        return None
    for idx, value in enumerate(parts):
        if value.startswith("subject") and idx + 1 < len(parts):
            subject = value
            break
    else:
        return None

    parent = os.path.basename(os.path.dirname(data_path))
    seq_dir = parent if parent.endswith("_seq_output") else os.path.basename(data_path)
    seq_id = seq_dir.split("_")[0]
    gt_path = os.path.join(gt_root, subject, f"{seq_id}.npy")
    return gt_path if os.path.exists(gt_path) else None


def main():
    args = parse_args()
    os.makedirs(args.visualisation_folder, exist_ok=True)

    processed = 0
    for root, _, files in os.walk(args.input_folder):
        for file_name in sorted(files):
            if not file_name.lower().endswith(".npy"):
                continue
            file_lower = file_name.lower()
            if not (
                file_lower.startswith("reconstructed")
                or file_lower.startswith("synth")
                or file_lower.startswith("_synth")
                or file_lower.startswith("midas")
            ):
                continue

            data_path = os.path.join(root, file_name)
            data = np.load(data_path, allow_pickle=True)
            stem = os.path.splitext(file_name)[0]
            save_path = os.path.join(args.visualisation_folder, f"{stem}.png")
            title = "Doppler Intensity Map (Reconstructed)" if "reconstructed" in file_lower else "Doppler Intensity Map (Coarse)"
            plot_heatmap(title, data, save_path)
            processed += 1

            if args.include_gt and "reconstructed" in file_lower:
                gt_path = try_find_gt(data_path, args.gt_root)
                if gt_path:
                    gt = np.load(gt_path, allow_pickle=True)
                    gt_stem = os.path.splitext(os.path.basename(gt_path))[0]
                    gt_save = os.path.join(args.visualisation_folder, f"gt_{gt_stem}.png")
                    plot_heatmap("Doppler Intensity Map (GT)", gt, gt_save)

    print(f"Created {processed} visualisations in {args.visualisation_folder}")


if __name__ == "__main__":
    main()