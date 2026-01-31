import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
import matplotlib.pyplot as plt
import os
import glob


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
        # coarse/fine shape: [N_sequences, Seq_Len, Features]
        assert len(coarse) == len(fine), f"Mismatch: Coarse ({len(coarse)}) vs Fine ({len(fine)})"
        self.coarse_data = coarse
        self.fine_data = fine

    def __len__(self):
        return len(self.coarse_data)

    def __getitem__(self, idx):
        coarse = torch.tensor(self.coarse_data[idx], dtype=torch.float32)
        fine = torch.tensor(self.fine_data[idx], dtype=torch.float32)
        return coarse, fine


ROOT_DIR = "/ExtraLargeDrive/tianyi/RT-Pose/"
TARGET_SEQ_LEN = 32  # 强制对齐的序列长度
TARGET_FEATURES = 250  # 目标特征维度



def load_data_for_subjects(subject_ids, root_dir, target_features):
    all_gt_list = []
    all_synth_list = []
    
    print(f"\n>>> Loading data for subjects: {subject_ids}")

    for subj_id in subject_ids:
        # --- 1. 更加灵活的 Subject 文件夹查找 ---
        subj_name = f"subject{subj_id}"
        subj_dir = os.path.join(root_dir, subj_name)
        
        # 兼容 subject1 和 subject01
        if not os.path.exists(subj_dir):
            subj_name_pad = f"subject{int(subj_id):02d}"
            subj_dir_pad = os.path.join(root_dir, subj_name_pad)
            if os.path.exists(subj_dir_pad):
                subj_dir = subj_dir_pad
            else:
                print(f"  [Warning] Folder missing: {subj_dir}")
                continue
            
        sequence_dirs = [d for d in os.listdir(subj_dir) if os.path.isdir(os.path.join(subj_dir, d))]
        sequence_dirs.sort()

        print(f"  > Processing {os.path.basename(subj_dir)}: found {len(sequence_dirs)} folders")

        for seq_folder_name in sequence_dirs:
            seq_path = os.path.join(subj_dir, seq_folder_name)
            
            # --- 2. 智能解析 Sequence ID ---
            # 你的文件夹可能是 "18_seq_output" 或 "18_output" 或 "18"
            # 我们统一取第一个部分作为 ID
            seq_id_pure = seq_folder_name.split('_')[0]
            
            # --- 3. 寻找 GT 文件 (兼容多种情况) ---
            gt_candidates = [
                f"gt_seq_{seq_id_pure}_raw.npy",       # 标准情况: gt_seq_18_raw.npy
                f"gt_seq_{seq_folder_name}_raw.npy",   # 复杂情况: gt_seq_18_seq_output_raw.npy
            ]
            
            gt_path = None
            for fname in gt_candidates:
                full_p = os.path.join(subj_dir, fname)
                if os.path.exists(full_p):
                    gt_path = full_p
                    break
            
            if gt_path is None:
                # 很多时候 _output 文件夹只是副产物，没有对应的 GT，跳过它是正常的
                # print(f"    [Skip] GT missing for {seq_folder_name}")
                continue

            # --- 4. 寻找 Synth 文件 (关键修复：递归查找 human_0) ---
            import glob
            # 策略 A: 直接在当前文件夹找
            search_pattern_1 = os.path.join(seq_path, "*_FullHeatmap.npy")
            # 策略 B: 在 human_0 子文件夹找 (针对 Subject 1-3)
            search_pattern_2 = os.path.join(seq_path, "human_0", "*_FullHeatmap.npy")
            
            synth_files = glob.glob(search_pattern_1)
            if not synth_files:
                synth_files = glob.glob(search_pattern_2) # 尝试进 human_0 找
            
            if not synth_files:
                # 如果还是找不到，说明这个文件夹可能不是数据文件夹 (比如是空的 18_output)
                continue

            # 找到了！
            synth_file_path = synth_files[0]

            # --- 5. 加载数据 ---
            try:
                gt_data = np.load(gt_path)
                synth_data = np.load(synth_file_path)
            except Exception as e:
                print(f"    [Error] File corrupted: {e}")
                continue

            # --- 6. 数据对齐与标准化 (保持原有逻辑) ---
            # 处理 GT 维度
            if gt_data.ndim == 4 and gt_data.shape[-1] == 2:
                gt_data = np.sqrt(gt_data[..., 0]**2 + gt_data[..., 1]**2)
            elif gt_data.ndim == 4 and gt_data.shape[-1] == 1:
                gt_data = gt_data.squeeze(-1)
            if gt_data.ndim == 2:
                gt_data = np.expand_dims(gt_data, axis=1)

            if gt_data.ndim != 3:
                continue

            # 时间对齐
            min_len = min(synth_data.shape[0], gt_data.shape[0])
            synth_data = synth_data[:min_len]
            gt_data = gt_data[:min_len]

            # 序列长度对齐 (32)
            TARGET_SEQ_LEN = 32
            if gt_data.shape[1] > TARGET_SEQ_LEN:
                gt_data = gt_data[:, :TARGET_SEQ_LEN, :]
            else:
                pad = TARGET_SEQ_LEN - gt_data.shape[1]
                gt_data = np.pad(gt_data, ((0,0), (0, pad), (0,0)), mode='constant')

            # Synth 广播与对齐
            if synth_data.ndim == 2:
                synth_data = np.expand_dims(synth_data, 1)
                synth_data = np.repeat(synth_data, TARGET_SEQ_LEN, axis=1)
            elif synth_data.ndim == 3:
                if synth_data.shape[1] > TARGET_SEQ_LEN:
                    synth_data = synth_data[:, :TARGET_SEQ_LEN, :]
                else:
                    pad = TARGET_SEQ_LEN - synth_data.shape[1]
                    synth_data = np.pad(synth_data, ((0,0), (0, pad), (0,0)), mode='constant')
            
            # 特征对齐 (250)
            if gt_data.shape[2] > target_features: gt_data = gt_data[:, :, :target_features]
            else: gt_data = np.pad(gt_data, ((0,0),(0,0),(0, target_features-gt_data.shape[2])), mode='constant')

            if synth_data.shape[2] > target_features: synth_data = synth_data[:, :, :target_features]
            else: synth_data = np.pad(synth_data, ((0,0),(0,0),(0, target_features-synth_data.shape[2])), mode='constant')

            all_synth_list.append(synth_data)
            all_gt_list.append(gt_data)

    if not all_gt_list:
        print("  [Error] No valid data found.")
        return np.array([]), np.array([])
    
    print(f"  > Success! Total sequences loaded: {len(all_gt_list)}")
    return np.concatenate(all_synth_list, axis=0), np.concatenate(all_gt_list, axis=0)





# ==========================================
# LOSO 配置
# ==========================================
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
ROOT_DIR = "/ExtraLargeDrive/tianyi/RT-Pose/"
TARGET_FEATURES = 250
BATCH_SIZE = 32
NUM_EPOCHS = 5500  # 每个 Fold 训练多少轮 (根据需要调整)

# 定义所有可用的受试者 ID
ALL_SUBJECTS = ['1', '2', '3', '4', '5', '6', '7'] 

# 用于存储每一折的结果
loso_results = {
    'subject_id': [],
    'best_val_loss': [],
    'train_loss_history': [],
    'val_loss_history': []
}

print(f"=== Starting LOSO Cross-Validation on {len(ALL_SUBJECTS)} subjects ===")

# ==========================================
# LOSO 主循环
# ==========================================
for fold_idx, val_sub_id in enumerate(ALL_SUBJECTS):
    print(f"\n" + "="*40)
    print(f"  FOLD {fold_idx+1}/{len(ALL_SUBJECTS)}: Leave Subject {val_sub_id} Out")
    print(f"  Validation Subject: {val_sub_id}")
    
    # --- 1. 动态划分数据集 ---
    # 列表推导式：除了当前的 val_sub_id，其他都作为训练集
    train_subs = [s for s in ALL_SUBJECTS if s != val_sub_id]
    val_subs = [val_sub_id]
    
    print(f"  Training Subjects: {train_subs}")
    
    # --- 2. 加载数据 ---
    # 注意：为了节省内存，建议在循环内加载，或者先加载所有数据再索引切片(如果你内存够大)
    # 这里沿用你现有的函数，每次循环重新加载
    train_synth, train_gt = load_data_for_subjects(train_subs, ROOT_DIR, TARGET_FEATURES)
    val_synth, val_gt = load_data_for_subjects(val_subs, ROOT_DIR, TARGET_FEATURES)
    
    # 检查数据是否为空
    if len(train_synth) == 0 or len(val_synth) == 0:
        print(f"  [Error] Data missing for fold {fold_idx+1}. Skipping...")
        continue

    # 创建 DataLoader
    train_dataset = RadarDataset(train_synth, train_gt)
    val_dataset = RadarDataset(val_synth, val_gt)
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
    
    # --- 3. 初始化全新的模型 (关键！) ---
    # 必须在每一折开始时重新初始化模型，否则上一个人的训练结果会泄露给这一个人
    model = TransformerAutoencoder().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    criterion = nn.SmoothL1Loss()
    # 如果每个 fold 训练轮数不多，可以不一定要 scheduler，或者重置 scheduler
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=NUM_EPOCHS)

    # 记录当前 Fold 的 Loss
    fold_train_losses = []
    fold_val_losses = []
    best_val_loss_this_fold = float('inf')
    
    # --- 4. 训练循环 (针对当前 Fold) ---
    for epoch in range(NUM_EPOCHS):
        # Train
        model.train()
        running_train_loss = 0.0
        for coarse, fine in train_loader:
            coarse, fine = coarse.to(device), fine.to(device)
            optimizer.zero_grad()
            output = model(coarse)
            loss = criterion(output, fine)
            loss.backward()
            optimizer.step()
            running_train_loss += loss.item()
        
        avg_train_loss = running_train_loss / len(train_loader)
        scheduler.step()
        
        # Val
        model.eval()
        running_val_loss = 0.0
        with torch.no_grad():
            for coarse, fine in val_loader:
                coarse, fine = coarse.to(device), fine.to(device)
                output = model(coarse)
                loss = criterion(output, fine)
                running_val_loss += loss.item()
        
        avg_val_loss = running_val_loss / len(val_loader)
        
        # 记录
        fold_train_losses.append(avg_train_loss)
        fold_val_losses.append(avg_val_loss)
        
        # 保存该 Fold 的最佳模型
        if avg_val_loss < best_val_loss_this_fold:
            best_val_loss_this_fold = avg_val_loss
            # 保存名字要区分 fold，例如: loso_model_leave_1.pth
            torch.save(model.state_dict(), f"loso_best_model_leave_{val_sub_id}_CORRECT.pth")
        
        if (epoch + 1) % 10 == 0:
            print(f"    Epoch {epoch+1}/{NUM_EPOCHS} | Train: {avg_train_loss:.4f} | Val: {avg_val_loss:.4f}")

    # --- 5. Fold 结束总结 ---
    print(f"  > Fold {fold_idx+1} Finished. Best Val Loss: {best_val_loss_this_fold:.4f}")
    
    # 存储结果以便最后画图
    loso_results['subject_id'].append(val_sub_id)
    loso_results['best_val_loss'].append(best_val_loss_this_fold)
    loso_results['train_loss_history'].append(fold_train_losses)
    loso_results['val_loss_history'].append(fold_val_losses)
    
    # 绘制该 Fold 的 Loss 曲线 (可选)
    plt.figure()
    plt.plot(fold_train_losses, label='Train')
    plt.plot(fold_val_losses, label='Val')
    plt.title(f"LOSO Fold: Test on Subject {val_sub_id}")
    plt.legend()
    plt.savefig(f"loso_loss_curve_sub_{val_sub_id}_correct_validation_setting.png")
    plt.close()

# ==========================================
# LOSO 最终报告
# ==========================================
print("\n" + "="*40)
print("LOSO SUMMARY REPORT")
print("="*40)

avg_loss = np.mean(loso_results['best_val_loss'])
std_loss = np.std(loso_results['best_val_loss'])

print(f"Average Val Loss across {len(ALL_SUBJECTS)} subjects: {avg_loss:.4f} ± {std_loss:.4f}")

for s_id, loss in zip(loso_results['subject_id'], loso_results['best_val_loss']):
    print(f"  Subject {s_id}: {loss:.4f}")

# 可以保存一个总的 numpy 字典，方便后续分析
np.save("loso_final_results.npy", loso_results)