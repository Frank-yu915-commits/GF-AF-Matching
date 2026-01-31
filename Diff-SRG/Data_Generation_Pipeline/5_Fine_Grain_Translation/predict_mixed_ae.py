import numpy as np
import os
import torch
import torch.nn as nn
from alive_progress import alive_bar
from matplotlib import pyplot as plt


# ========================
# Positional Encoding
# ========================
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


# ========================
# Transformer Autoencoder
# ========================
class TransformerAutoencoder(nn.Module):
    def __init__(self, input_dim=250, d_model=256, nhead=8, num_layers=6, dim_feedforward=512):
        super().__init__()
        self.embedding = nn.Linear(input_dim, d_model)
        self.pos_encoder = PositionalEncoding(d_model)
        encoder_layer = nn.TransformerEncoderLayer(d_model, nhead, dim_feedforward, batch_first=True)
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers)
        decoder_layer = nn.TransformerDecoderLayer(d_model, nhead, dim_feedforward, batch_first=True)
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers)
        self.output_layer = nn.Linear(d_model, input_dim)

    def forward(self, src):
        src_emb = self.embedding(src)
        src_emb = self.pos_encoder(src_emb)
        memory = self.encoder(src_emb)
        tgt = src_emb
        output = self.decoder(tgt, memory)
        return self.output_layer(output)


# ========================
# Utility functions
# ========================
def normalize(x):
    x = x - np.min(x)
    x = x / (np.max(x) + 1e-8)
    return x


def predict_recursive(input_folder, output_folder, model_path):
    print("🚀 Loading TransformerAutoencoder model...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = TransformerAutoencoder().to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    print(f"✅ Loaded model from {model_path}")

    # --- Collect all .npy recursively ---
    npy_files = []
    for root, _, files in os.walk(input_folder):
        for file in files:
            if file.endswith('.npy') and ('_rd_aug' in file or 'synthDopplerData' in file or "doppler_gt" in file):
                npy_files.append(os.path.join(root, file))
    print(f"🔍 Found {len(npy_files)} .npy files for prediction.")

    with alive_bar(len(npy_files), title="Reconstructing fine Doppler maps") as bar:
        for coarse_path in npy_files:
            try:
                coarse_data = np.load(coarse_path)

                # --- fix shape ---
                if coarse_data.ndim == 3:
                    coarse_data = np.squeeze(coarse_data, axis=0)
                if coarse_data.shape[1] < 250:
                    x_old = np.linspace(0, coarse_data.shape[1] - 1, coarse_data.shape[1])
                    x_new = np.linspace(0, coarse_data.shape[1] - 1, 250)
                    coarse_data = np.array([np.interp(x_new, x_old, row) for row in coarse_data])
                coarse_data = coarse_data[:32, :250]

                # --- inference ---
                tensor = torch.tensor(coarse_data, dtype=torch.float32).unsqueeze(0).to(device)
                with torch.no_grad():
                    reconstructed = model(tensor).squeeze(0).cpu().numpy()
                    reconstructed = normalize(reconstructed)

                # --- define save path (保持目录结构) ---
                rel_path = os.path.relpath(coarse_path, input_folder)
                save_dir = os.path.join(output_folder, os.path.dirname(rel_path))
                os.makedirs(save_dir, exist_ok=True)

                # --- 自动命名 ---
                if "synth" in coarse_path.lower():
                    save_name = os.path.basename(coarse_path).replace("synthDopplerData", "midas_fine_reconstructed")
                elif "_rd_aug" in coarse_path:
                    save_name = os.path.basename(coarse_path).replace("_rd_aug", "_rtpose_fine_reconstructed")
                else:
                    save_name = os.path.basename(coarse_path).replace(".npy", "_fine_reconstructed.npy")

                save_path = os.path.join(save_dir, save_name)
                np.save(save_path, reconstructed)

                # --- visualization ---
                #加载使用测试集进行推理得到的重建特征
                data = np.load("/home/tianyi/phd/enlarged_dataset_merged_reconstructed/val_reconstructed_speed_axis/05_rtpose_fine_reconstructed00.npy")
                num_bins = data.shape[0]


                v_max = 2.0
                vel_axis = np.linspace(-v_max, v_max, num_bins)
                
                
                plt.figure(figsize=(8, 5))
                plt.imshow(data, aspect='auto', origin='lower', cmap='viridis',
           extent=[0, data.shape[1], vel_axis[0], vel_axis[-1]])

                plt.colorbar(label='Intensity')
                plt.xlabel('Time / Frequency Bins')
                plt.ylabel('Radial Velocity (m/s)')
                plt.title('Doppler Intensity Map with Velocity Axis')
                plt.savefig("/home/tianyi/phd/enlarged_dataset_merged_reconstructed/val_reconstructed_speed_axis/doppler_gt_fine_reconstructed_velocity_axis_test.png", dpi=300)
                plt.tight_layout()
                plt.show()

            except Exception as e:
                print(f"⚠️ Error processing {coarse_path}: {e}")

            bar()

    print(f"🎯 All reconstructions completed and saved to → {output_folder}")


if __name__ == "__main__":
    input_folder = "/home/tianyi/phd/enlarged_dataset_merged/val"
    output_folder = "/home/tianyi/phd/enlarged_dataset_merged_reconstructed/val_reconstructed_speed_axis"
    model_path = "/home/tianyi/phd/Diff-SRG/Data_Generation_Pipeline/5_Fine_Grain_Translation/transformer_autoencoder_rtpose_mixed.pth"

    predict_recursive(input_folder, output_folder, model_path)