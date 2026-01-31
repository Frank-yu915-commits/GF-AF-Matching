import numpy as np
import os
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import re
import matplotlib.pyplot as plt
from tqdm import tqdm, trange
import warnings

# =======================================================
# 1. 维度定义 (v22 - T=32, F=32)
# =======================================================
SEQ_LEN = 32
INPUT_DIM = 32
D_MODEL = 64
N_HEAD = 4
NUM_LAYERS = 3
DIM_FF = 128
DROPOUT = 0.1
V_MIN, V_MAX = -2.0, 2.0
EPSILON = 1e-9
BATCH_SIZE = 64 

# =======================================================
# 2. ★★★ 加载归一化参数 (v22) ★★★
# =======================================================
try:
    norm_params = np.load("norm_params_v21_T32_F32.npy", allow_pickle=True).item()
    GT_DB_MIN = norm_params['gt_db_min']
    GT_DB_MAX = norm_params['gt_db_max']
    SYNTH_MIN = norm_params['synth_min']
    SYNTH_MAX = norm_params['synth_max']
    print("✅ 成功加载 norm_params_v21_T32_F32.npy")
    print(f"   GT (dB) [Min, Max]: [{GT_DB_MIN:.2f}, {GT_DB_MAX:.2f}]")
    print(f"   Synth (Linear) [Min, Max]: [{SYNTH_MIN:.2f}, {SYNTH_MAX:.2f}]")
except FileNotFoundError:
    print("❌ 错误: 找不到 norm_params_v21_T32_F32.npy。")
    print("   请确保 preprocess_v22_heatmaps.py 脚本已成功运行。")
    exit()

# =======================================================
# 3. 模型定义 (v22 - T=32, F=32)
# =======================================================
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

class TransformerAutoencoder_T32_F32(nn.Module):
    def __init__(self, input_dim=INPUT_DIM, d_model=D_MODEL, nhead=N_HEAD, num_layers=NUM_LAYERS, dim_feedforward=DIM_FF, dropout=DROPOUT, seq_len=SEQ_LEN):
        super(TransformerAutoencoder_T32_F32, self).__init__()
        self.d_model = d_model
        self.input_embed = nn.Linear(input_dim, d_model)
        self.pos_encoder = PositionalEncoding(d_model, dropout, max_len=seq_len)
        encoder_layer = nn.TransformerEncoderLayer(d_model, nhead, dim_feedforward, dropout, batch_first=True)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.output_linear = nn.Linear(d_model, input_dim)
        self.sigmoid = nn.Sigmoid()
    def forward(self, src):
        src_emb = self.input_embed(src) * np.sqrt(self.d_model)
        src_pos = self.pos_encoder(src_emb)
        output = self.transformer_encoder(src_pos)
        output = self.output_linear(output)
        output = self.sigmoid(output)
        return output

# =======================================================
# 4. 主推理 (Predict) 函数
# =======================================================
def main_predict():
    
    # ---------- 1. 全局配置 ----------
    # ★★★ 确保使用 *新* 的 synth 路径 (包含大热图) ★★★
    base_input_dir = "/home/tianyi/phd/100_sequence_output" 
    base_output_dir = "/home/tianyi/phd/100_RECONSTRUCTION" 
    
    # ★★★ 路径： 必须是您 *新* 训练的 v22 .pth 文件 ★★★
    model_path = "/home/tianyi/phd/Diff-SRG/Data_Generation_Pipeline/5_Fine_Grain_Translation/100_OUTPUT.pth" 

    person_list = ['01', '02'] 
    
    # ★★★ 速度轴 ★★★
    velocity_axis = np.linspace(V_MIN, V_MAX, INPUT_DIM) # (32,)

    # ---------- 2. 加载模型 ----------
    print("🚀 Loading model...")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    try:
        model = TransformerAutoencoder_T32_F32().to(device)
        model.load_state_dict(torch.load(model_path, map_location=device))
        model.eval()
        print(f"✅ Model loaded from: {model_path}")
    except Exception as e:
        print(f"❌ 加载模型时出错: {e}")
        return

    # ---------- 3. 循环处理每个人 ----------
    for person_id in person_list:
        print(f"\n=========================================")
        print(f"🚀 开始预测 Person '{person_id}'")
        print(f"=========================================")
        
        input_folder = os.path.join(base_input_dir, person_id)
        output_folder = f"{base_output_dir}_{person_id}"

        if not os.path.isdir(input_folder):
            print(f"⚠️ 找不到输入文件夹: {input_folder}, 跳过。")
            continue

        os.makedirs(output_folder, exist_ok=True)
            
        # 1. 加载所有匹配的“大热图”
        for synth_filename in sorted(os.listdir(input_folder)):
            if not synth_filename.endswith("synthDopplerData.npy"):
                continue
                
            print(f"--- 正在处理热图: {synth_filename} ---")
            synth_heatmap_path = os.path.join(input_folder, synth_filename)
            
            try:
                synth_map_raw = np.load(synth_heatmap_path) # (32, N_frames)
                num_frames = synth_map_raw.shape[1]
                
                # 2. 创建滑动窗口
                windows_in = []
                for i in range(num_frames - SEQ_LEN + 1):
                    synth_window = synth_map_raw[:, i : i + SEQ_LEN] # (32, 32)
                    windows_in.append(synth_window.T) # (32, 32) -> (T, F)
                
                if not windows_in:
                    print("    ⚠️ 热图太短，无法创建窗口。")
                    continue
                    
                synth_array_raw = np.stack(windows_in) # (N, 32, 32)
                
                # 3. 归一化 (使用 v22 参数)
                synth_norm = (synth_array_raw - SYNTH_MIN) / (SYNTH_MAX - SYNTH_MIN + 1e-8)
                synth_norm = np.clip(synth_norm, 0, 1)
                
                # 4. 转换为 Tensor
                input_tensor = torch.tensor(synth_norm, dtype=torch.float32).to(device) # (N, 32, 32)

                # 5. 批量预测
                output_norm = []
                with torch.no_grad():
                    for i in trange(0, len(input_tensor), BATCH_SIZE, desc="  Predicting"):
                        batch_in = input_tensor[i : i + BATCH_SIZE]
                        batch_out = model(batch_in) # (B, 32, 32)
                        output_norm.append(batch_out.cpu().numpy())
                
                output_norm = np.concatenate(output_norm, axis=0) # (N, 32, 32) -> (N_windows, T=32, F=32)
                
                # 6. ★★★ 拼接回“大热图” ★★★
                #    (使用简化的“仅第一帧”拼接法)
                stitched_output_norm = output_norm[:, 0, :] # (N_windows, 32) -> (Time, Bins)
                #    (这会创建一个 (N_frames - 31, 32) 的序列)
                
                # --- 反归一化 ---
                stitched_denorm_db = (stitched_output_norm * (GT_DB_MAX - GT_DB_MIN)) + GT_DB_MIN
                
                # 7. ★★★ 计算平均径向速度 ★★★
                weighted_sum = np.sum(stitched_output_norm * velocity_axis, axis=1) # (N_windows,)
                total_intensity = np.sum(stitched_output_norm, axis=1) # (N_windows,)
                average_velocities = weighted_sum / (total_intensity + EPSILON) # (N_windows,)
                
                # --- 8. 绘图 (现在是完整的、拼接起来的热图) ---
                fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), gridspec_kw={'height_ratios': [3, 1]})
                
                data_to_plot = stitched_output_norm.T # (32, N_windows)
                im = ax1.imshow(data_to_plot, aspect='auto', origin='lower', cmap='viridis',
                               extent=[0, data_to_plot.shape[1] - 1, V_MIN, V_MAX]) 
                ax1.set_ylabel("径向速度 (m/s)")
                ax1.set_title(f"{synth_filename} - 重建多普勒热图 (v22 - 拼接)")
                fig.colorbar(im, ax=ax1, label="归一化强度 (dB 尺度)")
                
                # 绘制平均速度
                ax2.plot(average_velocities)
                ax2.set_xlabel("帧索引 (Frames)")
                ax2.set_ylabel("平均速度 (m/s)")
                ax2.set_xlim(0, data_to_plot.shape[1] - 1)
                ax2.set_ylim(V_MIN, V_MAX)
                ax2.grid(True)
                plt.tight_layout()

                # 9. 保存输出
                base_name = synth_filename.replace('.npy', '')
                np.save(os.path.join(output_folder, base_name + '_stitched_reconstructed_db.npy'), stitched_denorm_db)
                np.save(os.path.join(output_folder, base_name + '_stitched_avg_velocity.npy'), average_velocities)
                plt.savefig(os.path.join(output_folder, base_name + '_stitched_heatmap_and_avg.png'))
                plt.close(fig)

                print(f"✅ {synth_filename} 处理完毕，输出已保存至 {output_folder}")

            except Exception as e:
                print(f"    ❌ 处理 {synth_filename} 时出错: {e}")

    print("\n🎉 所有预测完成。")

# =======================================================
# 6. 脚本执行入口
# =======================================================
if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=UserWarning)
    
    main_predict()