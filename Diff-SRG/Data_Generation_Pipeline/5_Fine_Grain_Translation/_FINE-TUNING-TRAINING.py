import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import numpy as np
import os

class StandingCalibrationDataset(Dataset):
    def __init__(self, file_paths, root_dir):
        self.file_paths = file_paths
        self.root_dir = root_dir

    def __len__(self): return len(self.file_paths)

    def __getitem__(self, idx):
        path = os.path.join(self.root_dir, self.file_paths[idx])
        data = np.load(path).astype(np.float32)
        frame = data[np.random.randint(0, data.shape[0])]
        
        # 执行 Min-Max 归一化，防止 Loss 爆炸
        f_min, f_max = frame.min(), frame.max()
        if f_max > f_min:
            frame = (frame - f_min) / (f_max - f_min)
        return torch.from_numpy(frame.reshape(1, 32, 250))

class GaitFlowVelocityModel(nn.Module):
    def __init__(self, hidden_dim: int = 512):
        super().__init__()
        
        # 基础卷积骨架
        self.conv1 = nn.Conv2d(2, hidden_dim, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(hidden_dim, 1, kernel_size=3, padding=1)
        self.relu = nn.ReLU()
        
        # === 身份校准模块 (Calibration Layers) ===
        # 这些层就是所谓的 "modulation" 层，微调时只更新它们
        # 它们会根据时间步或受试者特征调整卷积后的激活分布
        self.adaLN_modulation = nn.Sequential(
            nn.Linear(1, hidden_dim), # 输入可以是时间步 t
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim * 2) # 输出 scale 和 shift
        )
        # 初始化为 identity 变换，保证加载原始权重时不失效
        nn.init.zeros_(self.adaLN_modulation[-1].weight)
        nn.init.zeros_(self.adaLN_modulation[-1].bias)

    def forward(self, xt, t, cond=None):
        # 1. 处理条件输入 (cond)
        # 训练时 cond 为 None，我们假设站立微调时使用 xt 本身或全零作为占位
        if cond is None:
            cond = torch.zeros_like(xt)
            
        # 2. ODE Solver 兼容性处理 (Likelihood 计算时使用)
        if xt.dim() == 2 and xt.shape[1] == 16000:
            batch_size = xt.shape[0]
            xt_4d = xt[:, :8000].reshape(batch_size, 1, 32, 250)
            cond_4d = xt[:, 8000:].reshape(batch_size, 1, 32, 250)
        elif xt.dim() == 2:
            batch_size = xt.shape[0]
            xt_4d = xt.reshape(batch_size, 1, 32, 250)
            cond_4d = cond.reshape(batch_size, 1, 32, 250)
        else:
            xt_4d, cond_4d = xt, cond

        # 3. 前向计算
        x = torch.cat([xt_4d, cond_4d], dim=1)
        x = self.relu(self.conv1(x))
        
        # 应用调制 (SMI 核心步骤)
        # 这里的微调会让模型学会如何根据 t 锁定 Subject 8 的 RCS 特征
        t_emb = t.view(-1, 1).float()
        mod = self.adaLN_modulation(t_emb).unsqueeze(-1).unsqueeze(-1)
        scale, shift = mod.chunk(2, dim=1)
        x = x * (1 + scale) + shift
        
        x = self.relu(self.conv2(x))
        output = self.conv3(x)
        
        return output if xt.dim() == 4 else output.reshape(xt.shape[0], -1)

# ==========================================
# 2. 核心微调执行函数 (补齐第 181 行逻辑)
# ==========================================

standing_list = [
        "subject6/gt_seq_66_raw.npy", "subject1/gt_seq_7_raw.npy",
        "subject8/gt_seq_179_raw.npy", "subject2/gt_seq_10_raw.npy",
        "subject1/gt_seq_6_raw.npy", "subject9/gt_seq_183_raw.npy",
        "subject7/gt_seq_162_raw.npy", "subject7/gt_seq_163_raw.npy",
        "subject7/gt_seq_164_raw.npy", "subject3/gt_seq_21_raw.npy",
        "subject3/gt_seq_30_raw.npy", "subject3/gt_seq_22_raw.npy",
        "subject3/gt_seq_29_raw.npy", "subject3/gt_seq_20_raw.npy",
        "subject3/gt_seq_23_raw.npy", "subject4/gt_seq_36_raw.npy",
        "subject2/gt_seq_15_raw.npy", "subject2/gt_seq_14_raw.npy",
        "subject2/gt_seq_12_raw.npy", "subject2/gt_seq_9_raw.npy"
    ]


def execute_fine_tune(model, standing_files, root_path, device, lr=1e-5, epochs=10):
    print(f">>> Starting fine-tuning with {len(standing_files)} samples")
    
    dataset = StandingCalibrationDataset(standing_files, root_path)
    loader = DataLoader(dataset, batch_size=4, shuffle=True)

    # 策略：冻结模型骨干 (卷积层)，仅微调校准层 (adaLN_modulation)
    # 这解决了 Subject 8 身份耦合导致的 MAE 波动问题
    for name, param in model.named_parameters():
        if "adaLN" in name or "modulation" in name:
            param.requires_grad = True
            print(f"训练参数: {name}")
        else:
            param.requires_grad = False

    optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=lr)
    model.train()

    for epoch in range(epochs):
        epoch_loss = 0
        for x_1 in loader:
            x_1 = x_1.to(device)
            optimizer.zero_grad()

            # Flow Matching 训练逻辑
            t = torch.rand(x_1.shape[0], device=device)
            x_0 = torch.randn_like(x_1)

            t_expand = t.view(-1, 1, 1, 1)
            xt = (1 - t_expand) * x_0 + t_expand * x_1
            target_vel = x_1 - x_0

            # 预测：在站立微调时，cond 设为 None，强制校准层学习静态身份
            pred_vel = model(xt, t, cond=None)
            loss = torch.mean((pred_vel - target_vel) ** 2)

            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()

        print(f"Epoch {epoch+1}/{epochs} | Avg Loss: {epoch_loss/len(loader):.6f}")

    print(">>> Fine-tuning completed.")
    return model



if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    root_directory = "/ExtraLargeDrive/tianyi/RT-Pose/"
    
    # Load pre-trained model
    model = GaitFlowVelocityModel(hidden_dim=512).to(device)
    pretrained_ckpt = "/home/tianyi/phd/Diff-SRG/Data_Generation_Pipeline/5_Fine_Grain_Translation/checkpoint_S8_Calibrated——val3.pth"
    print(f"[*] 加载预训练权重: {pretrained_ckpt}")
    model.load_state_dict(torch.load(pretrained_ckpt, weights_only=False), strict=False)
    
    # Execute fine-tuning
    fine_tuned_model = execute_fine_tune(
        model,
        standing_files=standing_list,
        root_path=root_directory,
        device=device,
        lr=1e-5,
        epochs=10
    )
    
    # 保存微调后的模型权重
    save_path = "/home/tianyi/phd/Diff-SRG/Data_Generation_Pipeline/5_Fine_Grain_Translation/checkpoint_S8_Calibrated——val3_FINAL.pth"
    torch.save(fine_tuned_model.state_dict(), save_path)
    print(f">>> Saved fine-tuned model to: {save_path}")