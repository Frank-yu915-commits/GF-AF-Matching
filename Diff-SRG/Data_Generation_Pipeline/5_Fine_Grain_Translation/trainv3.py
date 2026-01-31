import numpy as np
import os
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import re
import matplotlib.pyplot as plt
from tqdm import tqdm, trange
import warnings

# --- (在此处粘贴您的 TransformerAutoencoder 和 PositionalEncoding 类) ---
# ... (与上一版完全相同的模型代码) ...
SEQ_LEN = 250
INPUT_DIM = 32
D_MODEL = 256
N_HEAD = 8
NUM_LAYERS = 4
DIM_FF = 512
DROPOUT = 0.1
BATCH_SIZE = 8
EPOCHS = 10000
LR = 1e-5
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout=0.1, max_len=5000):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-np.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)
    def forward(self, x):
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)
class TransformerAutoencoder(nn.Module):
    def __init__(self, input_dim=INPUT_DIM, d_model=D_MODEL, nhead=N_HEAD, num_encoder_layers=NUM_LAYERS, num_decoder_layers=NUM_LAYERS, dim_feedforward=DIM_FF, dropout=DROPOUT, seq_len=SEQ_LEN):
        super(TransformerAutoencoder, self).__init__()
        self.d_model = d_model
        self.input_embed = nn.Linear(input_dim, d_model) # (32 -> 256)
        self.output_linear = nn.Linear(d_model, input_dim) # (256 -> 32)
        self.pos_encoder = PositionalEncoding(d_model, dropout, max_len=seq_len)
        encoder_layer = nn.TransformerEncoderLayer(d_model, nhead, dim_feedforward, dropout, batch_first=True)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_encoder_layers)
        decoder_layer = nn.TransformerDecoderLayer(d_model, nhead, dim_feedforward, dropout, batch_first=True)
        self.transformer_decoder = nn.TransformerDecoder(decoder_layer, num_layers=num_decoder_layers)
        self.sigmoid = nn.Sigmoid()
    def forward(self, src):
        src_embed = self.input_embed(src) * np.sqrt(self.d_model)
        src_pos = self.pos_encoder(src_embed)
        memory = self.transformer_encoder(src_pos)
        output = self.transformer_decoder(src_pos, memory)
        output = self.output_linear(output)
        output = self.sigmoid(output)
        return output

# =======================================================
# 3. 极简数据集定义
# =======================================================
class RadarDataset(Dataset):
    def __init__(self, coarse_data, fine_data):
        self.coarse_data = torch.tensor(coarse_data, dtype=torch.float32)
        self.fine_data = torch.tensor(fine_data, dtype=torch.float32)
    def __len__(self):
        return len(self.coarse_data)
    def __getitem__(self, idx):
        return self.coarse_data[idx], self.fine_data[idx]

# =======================================================
# 4. 极简数据加载 (加载 v4 dB 文件)
# =======================================================
def load_data():
    print("正在从磁盘加载预处理数据 (v4_db)...")
    try:
        gt_array_norm = np.load("gt_data_preprocessed_v4_db.npy")
        synth_array_norm = np.load("synth_data_preprocessed_v4_db.npy")
        print(f"加载完成! Shapes: GT={gt_array_norm.shape}, Synth={synth_array_norm.shape}")
        return synth_array_norm, gt_array_norm
    except FileNotFoundError:
        print("错误: 未找到 ..._v4_db.npy 文件。请先运行 preprocess_v4_FINAL.py 脚本。")
        return np.array([]), np.array([])
    except Exception as e:
        print(f"加载预处理文件时出错: {e}")
        return np.array([]), np.array([])

# =======================================================
# 5. 主训练循环
# =======================================================
def main_train(coarse_data, fine_data):
    
    if len(coarse_data) == 0: return
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    model = TransformerAutoencoder(
        input_dim=INPUT_DIM, d_model=D_MODEL, nhead=N_HEAD, 
        num_encoder_layers=NUM_LAYERS, num_decoder_layers=NUM_LAYERS, 
        dim_feedforward=DIM_FF, seq_len=SEQ_LEN
    ).to(device)
    
    dataset = RadarDataset(coarse_data, fine_data)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=4, pin_memory=True)
    
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    criterion = nn.SmoothL1Loss() # 或者 nn.MSELoss()

    loss_history = []
    print(f"🚀 Starting training (v4) for {EPOCHS} epochs...")
    
    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0.0
        
        for x, target in tqdm(dataloader, desc=f"Epoch {epoch+1}/{EPOCHS}", leave=False):
            if x.numel() == 0: continue
                
            x, target = x.to(device), target.to(device)
            output = model(x) 
            loss = criterion(output, target)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            
        avg_loss = total_loss / (len(dataloader) + 1e-8)
        loss_history.append(avg_loss)
        
        if (epoch+1) % 10 == 0:
            print(f"Epoch [{epoch+1}/{EPOCHS}] Loss: {avg_loss:.6f}")

    new_model_path = "SITUATION_B_p01_p02_v4_db_FINAL.pth"
    torch.save(model.state_dict(), new_model_path)
    print(f"🎉 Fine-tuned model (v4) saved to: {new_model_path}")

    plt.figure(figsize=(8,5))
    plt.plot(loss_history, label="Training Loss", color='tab:blue')
    plt.xlabel("Epoch")
    plt.ylabel("Loss (dB-normalized)")
    plt.title("Situation B (v4) - Training Loss Curve")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("situation_B_loss_curve_v4_db_FINAL.png")
    print("🎉 Loss curve saved.")

# =======================================================
# 6. 脚本执行入口
# =======================================================
if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=UserWarning)
    
    synth_array_norm, gt_array_norm = load_data()
    if synth_array_norm.size > 0:
        main_train(synth_array_norm, gt_array_norm)