import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from matplotlib import pyplot as plt
import numpy as np
from glob import glob


# ======================== Dataset (复用你之前写的版本) ========================
class MergedRadarDataset(torch.utils.data.Dataset):
    def __init__(self, root_folder):
        self.samples = []
        print(f"🔍 Recursively scanning dataset in: {root_folder}")

        for dirpath, dirnames, filenames in os.walk(root_folder):
            npy_files = [f for f in filenames if f.endswith(".npy")]
            for file in npy_files:
                fpath = os.path.join(dirpath, file)
                fname = file.lower()

                if "synth" in fname:  # Midas 数据
                    fine_candidates = [os.path.join(dirpath, f) for f in filenames if "reconstructed" in f.lower()]
                    fine_path = fine_candidates[0] if fine_candidates else fpath
                    self.samples.append((fpath, fine_path))

                elif "_rd_aug" in fname:  # RT-Pose 数据
                    base = fpath.rsplit("_rd_aug", 1)[0]
                    fine_path = base + "_fine.npy"
                    if os.path.exists(fine_path):
                        self.samples.append((fpath, fine_path))
                    else:
                        self.samples.append((fpath, fpath))

        print(f"📦 Total {len(self.samples)} pairs loaded for fine-tuning.")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        coarse_path, fine_path = self.samples[idx]
        coarse = np.load(coarse_path)
        fine = np.load(fine_path)

        def fix_shape(x):
            x = np.squeeze(x)
            if x.ndim != 2:
                x = x.reshape(-1, x.shape[-1])
            pad_x = max(0, 32 - x.shape[0])
            pad_y = max(0, 250 - x.shape[1])
            if pad_x > 0 or pad_y > 0:
                x = np.pad(x, ((0, pad_x), (0, pad_y)), mode="edge")
            if x.shape[1] > 250:
                x = x[:, :250]
            return x[:32, :250]

        coarse = fix_shape(coarse)
        fine = fix_shape(fine)
        return torch.tensor(coarse, dtype=torch.float32), torch.tensor(fine, dtype=torch.float32)


# ======================== Model 定义（不变） ========================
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


# ======================== Fine-Tuning 部分 ========================
if __name__ == "__main__":
    # 1️⃣ Load pretrained model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TransformerAutoencoder().to(device)

    pretrained_path = "/home/tianyi/phd/Diff-SRG/Data_Generation_Pipeline/5_Fine_Grain_Translation/transformer_autoencoder_zzh_huber_verynew.pth"
    model.load_state_dict(torch.load(pretrained_path, map_location=device))
    print(f"✅ Loaded pretrained model from {pretrained_path}")

    # 2️⃣ Load Midas + RT-Pose mixed dataset
    input_folder = "/home/tianyi/phd/enlarged_dataset_merged"
    dataset = MergedRadarDataset(input_folder)
    dataloader = DataLoader(dataset, batch_size=8, shuffle=True, drop_last=False)
    print(f"📊 Dataloader ready: {len(dataloader)} batches")

    # 3️⃣ Define optimizer & loss
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-5)
    criterion = nn.SmoothL1Loss()

    # 4️⃣ Fine-tuning loop
    num_epochs = 7000
    loss_history = []

    for epoch in range(num_epochs):
        model.train()
        total_loss = 0.0
        for x, target in dataloader:
            x, target = x.to(device), target.to(device)
            output = model(x)
            loss = criterion(output, target)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        avg_loss = total_loss / max(1, len(dataloader))
        loss_history.append(avg_loss)
        if epoch % 10 == 0:
            print(f"Epoch [{epoch+1}/{num_epochs}] Loss: {avg_loss:.6f}")

    # 5️⃣ Save fine-tuned model
    torch.save(model.state_dict(), "transformer_autoencoder_rtpose_mixed.pth")
    print("✅ Fine-tuned model saved → transformer_autoencoder_rtpose_mixed.pth")

    # 6️⃣ Plot training loss
    plt.figure(figsize=(8,5))
    plt.plot(loss_history, label="Training Loss", color='tab:blue')
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Fine-tuning Loss Curve (Midas + RT-Pose)")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("loss_curve_rtpose_mixed_trainset.png")
    plt.show()