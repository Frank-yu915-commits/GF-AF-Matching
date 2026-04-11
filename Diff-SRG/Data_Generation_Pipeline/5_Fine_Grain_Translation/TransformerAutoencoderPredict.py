import numpy as np
import os
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
from alive_progress import alive_bar


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-torch.log(torch.tensor(10000.0)) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):
        return x + self.pe[:, :x.size(1)]

class TransformerAutoencoder(nn.Module):
    def __init__(self, input_dim=32, output_dim=64, output_seq_len=298, d_model=256, nhead=8, num_layers=6, dim_feedforward=512):
        super().__init__()
        self.output_seq_len = output_seq_len
        self.embedding = nn.Linear(input_dim, d_model)
        self.pos_encoder = PositionalEncoding(d_model)
        encoder_layer = nn.TransformerEncoderLayer(d_model, nhead, dim_feedforward, batch_first=True)
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers)
        decoder_layer = nn.TransformerDecoderLayer(d_model, nhead, dim_feedforward, batch_first=True)
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers)
        self.output_layer = nn.Linear(d_model, output_dim)

    def forward(self, src):
        src_emb = self.embedding(src)
        src_emb = self.pos_encoder(src_emb)
        memory = self.encoder(src_emb)

        # Keep the training logic close to the original autoencoder style:
        # encode the 32-step input, upsample it to the 64-step target length,
        # then refine with the decoder before projecting to GT features.
        tgt = F.interpolate(
            memory.transpose(1, 2),
            size=self.output_seq_len,
            mode='linear',
            align_corners=False
        ).transpose(1, 2)
        tgt = self.pos_encoder(tgt)
        output = self.decoder(tgt, memory)
        return self.output_layer(output)


TARGET_FEATURES = 250


def align_features(arr, target_features=TARGET_FEATURES):
    if arr.shape[1] == target_features:
        return arr
    x_old = np.linspace(0.0, 1.0, arr.shape[1], dtype=np.float32)
    x_new = np.linspace(0.0, 1.0, target_features, dtype=np.float32)
    out = np.empty((arr.shape[0], target_features), dtype=arr.dtype)
    for f in range(arr.shape[0]):
        out[f] = np.interp(x_new, x_old, arr[f])
    arr = out
    return arr

input_folder = "/ExtraLargeDrive/tianyi/RT-Pose/subject10/236_seq_output"
fixed_synth_path = os.path.join(input_folder, "_synthDopplerData_FullHeatmap.npy")
print("loading model")

LEAVE_SUBJECT_ID = 9

ratio_model_path = f'/home/tianyi/phd/Diff-SRG/Data_Generation_Pipeline/5_Fine_Grain_Translation/TRANS_EXPAND_leave_{LEAVE_SUBJECT_ID}_RATIO_BEST.pth'
dynamic_model_path = f'/home/tianyi/phd/Diff-SRG/Data_Generation_Pipeline/5_Fine_Grain_Translation/TRANS_EXPAND_leave_{LEAVE_SUBJECT_ID}_DYNAMIC_BEST.pth'
legacy_model_path = f'/home/tianyi/phd/Diff-SRG/Data_Generation_Pipeline/5_Fine_Grain_Translation/TRANS_EXPAND_leave_{LEAVE_SUBJECT_ID}_DIMENSION_CORRECT.pth'
if os.path.exists(ratio_model_path):
    model_path = ratio_model_path
elif os.path.exists(dynamic_model_path):
    model_path = dynamic_model_path
else:
    model_path = legacy_model_path
norm_params_path = f'/home/tianyi/phd/Diff-SRG/Data_Generation_Pipeline/5_Fine_Grain_Translation/normalization_params_subject_{LEAVE_SUBJECT_ID}.npy'

if os.path.exists(norm_params_path):
    norm_params = np.load(norm_params_path, allow_pickle=True).item()
    train_synth_mean = float(norm_params['train_synth_mean'])
    train_synth_std = float(norm_params['train_synth_std'])
    train_gt_mean = float(norm_params['train_gt_mean'])
    train_gt_std = float(norm_params['train_gt_std'])
else:
    # Fallback values to keep script runnable if params file is missing.
    train_synth_mean = 0.0212
    train_synth_std = 0.0316
    train_gt_mean = 2.1015
    train_gt_std = 16.7365
    print(f"[Warning] Normalization file not found: {norm_params_path}")
    print("[Warning] Falling back to hardcoded normalization values.")

print("Using normalization params:")
print(f"  Input (synth): mean={train_synth_mean:.4f}, std={train_synth_std:.4f}")
print(f"  Output (gt): mean={train_gt_mean:.4f}, std={train_gt_std:.4f}")

# --- Load model ---
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = TransformerAutoencoder().to(device)
model.load_state_dict(torch.load(model_path, map_location=device))
model.eval()
print(f"model loaded from: {model_path}")

# --- Run prediction on a single fixed synth file (no recon_results traversal) ---
if not os.path.exists(fixed_synth_path):
    raise FileNotFoundError(
        f"Fixed synth file not found: {fixed_synth_path}\n"
        f"Please place _synthDopplerData_FullHeatmap.npy directly under {input_folder}."
    )

with alive_bar(1, title="Processing videos") as bar:
    coarseDataPath = fixed_synth_path
    directory_path = os.path.dirname(coarseDataPath)

    coarseData = np.load(coarseDataPath, allow_pickle=True)

    if coarseData.ndim != 2:
        raise ValueError(f"Synth file must be 2D, got shape: {coarseData.shape}")

    if coarseData.shape[0] != 32 and coarseData.shape[1] == 32:
        coarseData = coarseData.T
    elif coarseData.shape[0] != 32 and coarseData.shape[1] != 32:
        raise ValueError(f"One synth dimension must be 32, got shape: {coarseData.shape}")

    coarseData = align_features(coarseData, TARGET_FEATURES)

    # Transpose from (freq, time) to (time, freq): (32, 250) → (250, 32)
    coarseData = coarseData.T

    # --- 标准化输入 ---
    coarseData_normalized = (coarseData - train_synth_mean) / train_synth_std

    coarseData_tensor = torch.tensor(coarseData_normalized, dtype=torch.float32).unsqueeze(0).to(device)
    with torch.no_grad():
        reconstructed = model(coarseData_tensor)
        reconstructed = reconstructed.squeeze(0).cpu().numpy()

        # --- 反标准化输出 ---
        reconstructed = reconstructed * train_gt_std + train_gt_mean
        
        # Transpose back from (time, freq) to (freq, time): (298, 64) → (64, 298)
        reconstructed = reconstructed.T

        # Diagnostics for collapse: we expect non-trivial variation over time and frequency
        freq_std_over_time = float(np.std(reconstructed, axis=1).mean())
        time_std_over_freq = float(np.std(reconstructed, axis=0).mean())
        print(f"Reconstruction diagnostics: std_over_time(mean_per_freq)={freq_std_over_time:.4f}, std_over_freq(mean_per_time)={time_std_over_freq:.4f}")

        # 裁剪负值
        reconstructed = np.clip(reconstructed, 0, None)

    outputPath = os.path.join(directory_path, "NEW_Normalized_TRANSFORMER_CORRECT_DIMENSION_val9_S10_236.npy")
    np.save(outputPath, reconstructed)
    print(f"Saved output to: {outputPath}")
    bar()