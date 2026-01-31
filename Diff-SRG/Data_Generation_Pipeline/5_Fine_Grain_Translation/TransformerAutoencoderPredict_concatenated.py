import numpy as np
import os
import sys
import torch
import torch.nn as nn
import glob
import re
from collections import defaultdict
from alive_progress import alive_bar

# ==========================================
# 1. 模型定义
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

# ==========================================
# 2. 配置
# ==========================================
input_folder = "/ExtraLargeDrive/tianyi/RT-Pose/subject7"
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
TARGET_FEATURES = 250

MODEL_CHECKPOINTS = {
    #'S1': 'loso_best_model_leave_1_CORRECT.pth',
    'S2': 'loso_best_model_leave_2_CORRECT.pth',
    #'S3': 'loso_best_model_leave_3_CORRECT.pth',
    #'S4': 'loso_best_model_leave_4_CORRECT.pth',
    #'S5': 'loso_best_model_leave_5_CORRECT.pth',
    #'S6': 'loso_best_model_leave_6_CORRECT.pth',
    #'S7': 'loso_best_model_leave_7_CORRECT.pth'
}

def get_subject_id(path):
    """从路径中提取 Subject ID"""
    match = re.search(r'subject(\d+)', path, re.IGNORECASE)
    if match:
        return f"S{match.group(1)}"
    return None

def extract_sequence_info(filepath):
    """
    从文件路径提取序列信息
    例如: .../subject1/4_seq_output/human_0_synthDopplerData_FullHeatmap.npy
    返回: (subject1, 4_seq_output, human_0)
    """
    parts = filepath.split(os.sep)
    subject = None
    seq_folder = None
    frame_id = None
    
    for i, part in enumerate(parts):
        if part.startswith('subject'):
            subject = part
        if 'seq_output' in part or 'output' in part:
            seq_folder = part
        if 'human' in part.lower():
            # 提取 human_X 部分
            match = re.search(r'human_(\d+)', part)
            if match:
                frame_id = f"human_{match.group(1)}"
    
    return subject, seq_folder, frame_id

# ==========================================
# 3. 扫描并分组文件
# ==========================================
print(f"{'='*70}")
print(f"扫描目录: {input_folder}")
print(f"{'='*70}\n")

# 分组存储: {(subject, seq_folder): [(frame_id, filepath), ...]}
sequence_groups = defaultdict(list)

for root, dirs, files in os.walk(input_folder):
    if 'zzh' in root:
        continue
    
    for file in files:
        if file.lower().endswith('_fullheatmap.npy') or file.lower().startswith('synth'):
            full_path = os.path.join(root, file)
            sid = get_subject_id(full_path)
            
            if sid and sid in MODEL_CHECKPOINTS:
                subject, seq_folder, frame_id = extract_sequence_info(full_path)
                if subject and seq_folder:
                    key = (subject, seq_folder)
                    sequence_groups[key].append((frame_id, full_path))

# 对每组内的文件按帧号排序
for key in sequence_groups:
    sequence_groups[key].sort(key=lambda x: x[0] if x[0] else "")

print(f"[扫描完成] 找到 {len(sequence_groups)} 个视频序列\n")
for key, files in sequence_groups.items():
    print(f"  {key[0]}/{key[1]}: {len(files)} 个片段")

# ==========================================
# 4. 逐序列处理并拼接
# ==========================================
model = TransformerAutoencoder().to(device)
current_loaded_subject = None

print(f"\n{'='*70}")
print("开始处理...")
print(f"{'='*70}\n")

with alive_bar(len(sequence_groups), title="Processing") as bar:
    for (subject, seq_folder), file_list in sequence_groups.items():
        try:
            sid = get_subject_id(subject)
            
            # 加载对应的 LOSO 模型
            if current_loaded_subject != sid:
                model_path = MODEL_CHECKPOINTS[sid]
                if not os.path.exists(model_path):
                    print(f"[跳过] 找不到模型: {model_path}")
                    bar()
                    continue
                
                model.load_state_dict(torch.load(model_path, map_location=device))
                model.eval()
                current_loaded_subject = sid
                print(f"\n[模型加载] {sid} <- {model_path}")
            
            # 逐个处理并收集结果
            reconstructed_segments = []
            
            for frame_id, filepath in file_list:
                try:
                    # 加载数据
                    coarseData = np.load(filepath)
                    
                    # 处理维度
                    if coarseData.ndim == 2:
                        if coarseData.shape[0] != 32:
                            coarseData = coarseData.T
                        coarseData = coarseData.T  # 转为 (250, 32) 或 (T, 32)
                    
                    # 确保特征维度正确
                    if coarseData.shape[1] != TARGET_FEATURES:
                        if coarseData.shape[1] < TARGET_FEATURES:
                            pad_width = TARGET_FEATURES - coarseData.shape[1]
                            coarseData = np.pad(coarseData, ((0, 0), (0, pad_width)), mode='constant')
                        else:
                            coarseData = coarseData[:, :TARGET_FEATURES]
                    
                    # 推理
                    with torch.no_grad():
                        coarseData_tensor = torch.FloatTensor(coarseData).unsqueeze(0).to(device)
                        reconstructed = model(coarseData_tensor)
                        reconstructed = reconstructed.squeeze(0).cpu().numpy()  # (T, 250)
                    
                    # 保持 (T, 32) 格式，不转置
                    reconstructed = reconstructed[:, :32]  # 只取前32个速度通道
                    reconstructed_segments.append(reconstructed)
                    
                except Exception as e:
                    print(f"[错误] 处理 {filepath} 失败: {e}")
                    continue
            
            if len(reconstructed_segments) == 0:
                print(f"[跳过] {subject}/{seq_folder}: 没有有效片段")
                bar()
                continue
            
            # 拼接所有片段，保持 (N, 32, 250) 格式
            # 每个 segment 是 (T, 32)，堆叠成 (N, 32, 250)
            full_reconstruction = np.stack(reconstructed_segments, axis=0)  # (N, T, 32)
            
            # 如果需要补齐或截断到统一的 250
            if full_reconstruction.shape[1] != 250:
                if full_reconstruction.shape[1] < 250:
                    # 补齐到 250
                    pad_width = ((0, 0), (0, 250 - full_reconstruction.shape[1]), (0, 0))
                    full_reconstruction = np.pad(full_reconstruction, pad_width, mode='constant')
                else:
                    # 截断到 250
                    full_reconstruction = full_reconstruction[:, :250, :]
            
            # 保存完整序列: (N, 32, 250)
            output_dir = os.path.dirname(file_list[0][1])
            output_path = os.path.join(output_dir, "reconstructed_loso_full.npy")
            np.save(output_path, full_reconstruction)
            
            print(f"[完成] {subject}/{seq_folder}: {len(reconstructed_segments)} 个片段 -> {full_reconstruction.shape}")
            print(f"  保存到: {output_path}")
            
        except Exception as e:
            print(f"[错误] 处理序列 {subject}/{seq_folder} 失败: {e}")
            import traceback
            traceback.print_exc()
        
        bar()

print(f"\n{'='*70}")
print("所有序列处理完成！")
print(f"{'='*70}\n")
