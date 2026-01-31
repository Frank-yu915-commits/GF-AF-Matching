import os
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import Dataset, DataLoader

# ==========================================
# 1. 必须复制模型和Dataset定义 (保持完全一致)
# ==========================================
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
        output = self.decoder(src_emb, memory)
        return self.output_layer(output)

class RadarDataset(Dataset):
    def __init__(self, coarse, fine):
        self.coarse_data = coarse
        self.fine_data = fine
    def __len__(self):
        return len(self.coarse_data)
    def __getitem__(self, idx):
        return torch.tensor(self.coarse_data[idx], dtype=torch.float32), \
               torch.tensor(self.fine_data[idx], dtype=torch.float32)




TARGET_FEATURES = 250
TARGET_SEQ_LEN = 32
ROOT_DIR = "/ExtraLargeDrive/tianyi/RT-Pose/" 



def load_data_for_subjects(subject_ids, root_dir, target_features):
    all_gt_list = []
    all_synth_list = []
    
    print(f">>> Loading data for subjects: {subject_ids}")
    for subj_id in subject_ids:
        subj_name = f"subject{subj_id}" # 记得根据你的实际文件夹名调整
        subj_dir = os.path.join(root_dir, subj_name)
        if not os.path.exists(subj_dir): continue
            
        sequence_dirs = [d for d in os.listdir(subj_dir) if os.path.isdir(os.path.join(subj_dir, d))]
        sequence_dirs.sort()

        for seq_folder_name in sequence_dirs:
            seq_id_pure = seq_folder_name.split('_')[0]
            
            # 1. Find GT
            gt_full_path = None
            all_files = os.listdir(subj_dir)
            # 模糊匹配逻辑
            target_pattern = f"seq_{seq_id_pure}_"
            found_files = [f for f in all_files if target_pattern in f and f.endswith('.npy') and 'gt' in f]
            
            if len(found_files) > 0:
                best_match = found_files[0]
                for f in found_files:
                    if 'raw' in f: best_match = f; break
                gt_full_path = os.path.join(subj_dir, best_match)
            else:
                continue # Skip if no GT

            gt_data = np.load(gt_full_path)
            
            # GT Processing
            if gt_data.ndim == 4 and gt_data.shape[-1] == 2:
                gt_data = np.sqrt(gt_data[..., 0]**2 + gt_data[..., 1]**2)
            elif gt_data.ndim == 4 and gt_data.shape[-1] == 1:
                gt_data = gt_data.squeeze(-1)
            if gt_data.ndim == 2: gt_data = np.expand_dims(gt_data, axis=1)
            
            # 2. Find Synth
            seq_path = os.path.join(subj_dir, seq_folder_name)
            synth_files = [f for f in os.listdir(seq_path) if f.endswith('_FullHeatmap.npy')]
            if not synth_files: continue
            synth_data = np.load(os.path.join(seq_path, synth_files[0]))

            # 3. Align Time
            min_len = min(synth_data.shape[0], gt_data.shape[0])
            synth_data = synth_data[:min_len]
            gt_data = gt_data[:min_len]

            # 4. Align Seq Len (32)
            if gt_data.shape[1] > TARGET_SEQ_LEN: gt_data = gt_data[:, :TARGET_SEQ_LEN, :]
            elif gt_data.shape[1] < TARGET_SEQ_LEN:
                gt_data = np.pad(gt_data, ((0,0), (0, TARGET_SEQ_LEN - gt_data.shape[1]), (0,0)), mode='constant')

            if synth_data.ndim == 2: 
                synth_data = np.expand_dims(synth_data, axis=1)
                synth_data = np.repeat(synth_data, TARGET_SEQ_LEN, axis=1)
            elif synth_data.ndim == 3:
                 if synth_data.shape[1] > TARGET_SEQ_LEN: synth_data = synth_data[:, :TARGET_SEQ_LEN, :]
                 elif synth_data.shape[1] < TARGET_SEQ_LEN:
                    synth_data = np.pad(synth_data, ((0,0), (0, TARGET_SEQ_LEN - synth_data.shape[1]), (0,0)), mode='constant')

            # 5. Align Features (250)
            if gt_data.shape[2] > target_features: gt_data = gt_data[:, :, :target_features]
            elif gt_data.shape[2] < target_features: gt_data = np.pad(gt_data, ((0,0), (0,0), (0, target_features - gt_data.shape[2])), mode='constant')
            
            if synth_data.shape[2] > target_features: synth_data = synth_data[:, :, :target_features]
            elif synth_data.shape[2] < target_features: synth_data = np.pad(synth_data, ((0,0), (0,0), (0, target_features - synth_data.shape[2])), mode='constant')

            all_synth_list.append(synth_data)
            all_gt_list.append(gt_data)

    if not all_gt_list: return np.array([]), np.array([])
    return np.concatenate(all_synth_list, axis=0), np.concatenate(all_gt_list, axis=0)




def visualize_comparison_velocity(model, dataloader, device, index=0):
    model.eval()
    
    # 1. 获取数据
    iterator = iter(dataloader)
    try:
        coarse_batch, fine_batch = next(iterator)
    except StopIteration:
        print("Error: Dataloader is empty.")
        return

    if index >= coarse_batch.shape[0]: index = 0
        
    coarse_sample = coarse_batch[index].to(device)
    fine_sample = fine_batch[index].to(device)

    # 2. 推理
    with torch.no_grad():
        output_tensor = model(coarse_sample.unsqueeze(0)) 

    # 3. 转置 (Features, Time) -> (250, 32)
    synth_img = coarse_sample.cpu().numpy().T 
    gt_img = fine_sample.cpu().numpy().T
    pred_img = output_tensor.squeeze(0).cpu().numpy().T
    
    # 4. 绘图设置
    plt.figure(figsize=(18, 6))
    
    # 统一色标范围
    vmin_gt = np.min(gt_img)
    vmax_gt = np.max(gt_img)
    vmin_synth = np.min(synth_img)
    vmax_synth = np.max(synth_img)

    # --- 定义 Y 轴显示的物理范围 (模拟 -2m/s 到 2m/s) ---
    # extent = [x_min, x_max, y_min, y_max]
    # x: 0 到 32 (帧)
    # y: -2.0 到 2.0 (速度)
    extent_val = [0, 32, -2.0, 2.0] 

    # --- 1. Input ---
    plt.subplot(1, 3, 1)
    # origin='lower' 让 -2 在底部，+2 在顶部
    plt.imshow(synth_img, aspect='auto', cmap='jet', vmin=vmin_synth, vmax=vmax_synth, 
               extent=extent_val, origin='lower')
    plt.title(f"Input (Synth)\nRange: [{vmin_synth:.2f}, {vmax_synth:.2f}]")
    plt.xlabel("Frame Index")
    plt.ylabel("Radial Velocity (m/s)")
    plt.colorbar()

    # --- 2. Prediction ---
    plt.subplot(1, 3, 2)
    plt.imshow(pred_img, aspect='auto', cmap='jet', vmin=vmin_gt, vmax=vmax_gt, 
               extent=extent_val, origin='lower')
    plt.title(f"Model Prediction\nRange: [{np.min(pred_img):.2f}, {np.max(pred_img):.2f}]")
    plt.xlabel("Frame Index")
    # plt.ylabel("Radial Velocity (m/s)") # 中间图可以省略 Y 轴标签
    plt.colorbar()

    # --- 3. Ground Truth ---
    plt.subplot(1, 3, 3)
    plt.imshow(gt_img, aspect='auto', cmap='jet', vmin=vmin_gt, vmax=vmax_gt, 
               extent=extent_val, origin='lower')
    plt.title(f"Ground Truth\nRange: [{vmin_gt:.2f}, {vmax_gt:.2f}]")
    plt.xlabel("Frame Index")
    # plt.ylabel("Radial Velocity (m/s)")
    plt.colorbar()
    
    plt.tight_layout()
    plt.savefig(f'velocity_comparison_idx{index}.png', dpi=150)



# --- Main Execution ---
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# 1. 准备验证数据
val_subjects = ['8'] 
val_synth, val_gt = load_data_for_subjects(val_subjects, ROOT_DIR, TARGET_FEATURES)
if len(val_synth) == 0:
    print("Error: No validation data loaded.")
    exit()

val_dataset = RadarDataset(val_synth, val_gt)
val_dataloader = DataLoader(val_dataset, batch_size=32, shuffle=True) # Shuffle=True 让我们每次能看到不同的图

# 2. 实例化模型
model = TransformerAutoencoder().to(device)

# 3. 加载权重
model_path = "transformer_split_v2.pth"  # 确保这个文件在当前目录下
if os.path.exists(model_path):
    model.load_state_dict(torch.load(model_path, map_location=device))
    print(f"Loaded model weights from {model_path}")
else:
    print(f"Error: Model file {model_path} not found!")
    exit()

# 4. 运行可视化 (生成 3 张不同的图)
print("Generating visualizations...")
visualize_comparison_velocity(model, val_dataloader, device, index=0)
visualize_comparison_velocity(model, val_dataloader, device, index=5)
visualize_comparison_velocity(model, val_dataloader, device, index=10)