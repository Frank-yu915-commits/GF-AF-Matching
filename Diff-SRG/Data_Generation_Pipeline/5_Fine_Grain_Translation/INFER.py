import os
import torch
import numpy as np
import glob
import torch.nn as nn

from flow_matching.solver import Solver, ODESolver
from flow_matching.utils import ModelWrapper


def inf_test_gen_4Dradar(batch_size: int = 32, device: str = "cuda:0"):
    # 1. 设定文件路径
    # gt_path 对应基于原始数据生成的 GT [x1]
    # sim_path 对应模拟得到的 4D 雷达数据 [F]
    gt_path = "/ExtraLargeDrive/tianyi/RT-Pose/subject8/gt_seq_177_raw.npy" 
    sim_path = "/ExtraLargeDrive/tianyi/RT-Pose/subject8/177_seq_output/_synthDopplerData_FullHeatmap.npy"

    # 2. 加载数据
    if os.path.exists(gt_path) and os.path.exists(sim_path):
        # x1_all 形状: (465, 32, 250) -> [Frames, Doppler, Range]
        x1_all = np.load(gt_path) 
        # F_all 形状: (32, 496) -> [Doppler, Frames] (根据你的描述)
        F_all = np.load(sim_path) 
        
        # --- 核心修正步骤:转置模拟数据 ---
        # 将 (32, 496) 转置为 (496, 32),使其第一维是帧数
        F_all = F_all.T 

        # 2. 时域对齐:取两者较小的帧数 (465)
        min_frames = min(x1_all.shape[0], F_all.shape[0])
        x1_all = x1_all[:min_frames]
        F_all = F_all[:min_frames]

        # 3. 维度转换与扩充
        # GT: [N, 32, 250] -> [N, 1, 32, 250]
        x1_torch = torch.from_numpy(x1_all).float().unsqueeze(1)
        
        # Sim: [N, 32] -> [N, 32, 1] -> [N, 1, 32, 250]
        # 将 32 维向量在 250 这个宽度维度上进行复制,模拟成一个条件场
        F_torch = torch.from_numpy(F_all).float().unsqueeze(-1) # [N, 32, 1]
        F_torch = F_torch.expand(-1, -1, 250).unsqueeze(1)      # [N, 1, 32, 250]
        
    else:
        # 调试占位数据
        x1_torch = torch.randn(1000, 1, 32, 250)
        F_torch = torch.randn(1000, 1, 32, 250)

    # 4. 同步采样
    indices = torch.randint(0, x1_torch.shape[0], (batch_size,))
    x_1 = x1_torch[indices]
    radar_F = F_torch[indices]

    # 5. 归一化处理 (防止梯度爆炸) - 在 CPU 上进行以避免 RTX 5090 兼容性问题
    x_1 = normalize_minmax(x_1.cpu()).to(device)
    radar_F = normalize_minmax(radar_F.cpu()).to(device)
    
    # 6. 移动到目标设备
    x_1 = x_1.to(device)
    radar_F = radar_F.to(device)

    return x_1, radar_F

# ==========================================
# 1. 核心模型结构 (必须与微调时的定义完全一致)
# ==========================================
class GaitFlowVelocityModel(nn.Module):
    def __init__(self, hidden_dim: int = 512):
        super().__init__()
        self.conv1 = nn.Conv2d(2, hidden_dim, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(hidden_dim, 1, kernel_size=3, padding=1)
        self.relu = nn.ReLU()
        
        # AdaLN 调制层：负责应用微调后的身份特征
        self.modulation = nn.Sequential(
            nn.Linear(1, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim * 2) 
        )

    def forward(self, x, t, cond=None):
        xt = x  # Rename to match internal usage
        if xt.dim() == 2: xt = xt.reshape(xt.shape[0], 1, 32, 250)
        if cond is None: cond = torch.zeros_like(xt)
        elif cond.dim() == 2: cond = cond.reshape(cond.shape[0], 1, 32, 250)

        x = torch.cat([xt, cond], dim=1)
        x = self.relu(self.conv1(x))
        
        t_emb = t.view(-1, 1).float()
        mod = self.modulation(t_emb).unsqueeze(-1).unsqueeze(-1)
        scale, shift = mod.chunk(2, dim=1)
        
        # 应用微调限制
        x = x * (1 + torch.tanh(scale) * 0.1) + (torch.tanh(shift) * 0.1)
        
        x = self.relu(self.conv2(x))
        output = self.conv3(x)
        return output if xt.dim() == 4 else output.reshape(xt.shape[0], -1)

# ==========================================
# 2. 辅助工具：自动寻找 Checkpoint 与归一化
# ==========================================
def get_latest_checkpoint(checkpoint_dir):
    """自动获取目录下迭代序号最大的 .pth 文件"""
    latest_file = None
    max_iter = -1
    for root, _, files in os.walk(checkpoint_dir):
        for file in files:
            if file.startswith('checkpoint_calibrated') and file.endswith('.pth'):
                full_path = os.path.join(root, file)
                try:
                    # 适应你的文件名命名习惯
                    current_iter = 999999 if "FINAL" in file else 0
                    if current_iter >= max_iter:
                        max_iter = current_iter
                        latest_file = full_path
                except: continue
    return latest_file

def normalize_minmax(tensor):
    """关键修正：确保推理端与微调端的量级严格对齐"""
    t_min, t_max = tensor.min(), tensor.max()
    if t_max > t_min:
        return (tensor - t_min) / (t_max - t_min)
    return tensor

# ==========================================
# 3. 推理主逻辑
# ==========================================
def run_sampling():
    # --- 1. 环境配置 ---
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint_dir = "/ExtraLargeDrive/tianyi/RT-Pose/subject8/"
    step_size = 0.05
    batch_size = 100
    
    # --- 2. 加载模型与权重 ---
    model = GaitFlowVelocityModel(hidden_dim=512).to(device)
    
    # 获取最新的微调权重
    latest_ckpt = "/home/tianyi/phd/Diff-SRG/Data_Generation_Pipeline/5_Fine_Grain_Translation/checkpoint_S8_Calibrated——val7.pth"
    if latest_ckpt:
        print(f"[*] Loading weights from: {latest_ckpt}")
        model.load_state_dict(torch.load(latest_ckpt, weights_only=False), strict=False)
    else:
        print("[!] No checkpoint found, using random weights!")
    
    model.eval()

    # --- 3. 准备测试数据 (对齐微调逻辑) ---
    with torch.no_grad():
        T = torch.linspace(0, 1, 10).to(device) # 时间步采样
        
        # 获取 Sequence 177 的测试条件
        _, radar_F_sample = inf_test_gen_4Dradar(batch_size=1, device=device)
        
        # 强制执行 minmax 归一化，消除垂直雪花条纹
        radar_F_sample = normalize_minmax(radar_F_sample)
        radar_F_sample = radar_F_sample.repeat(batch_size, 1, 1, 1)

        # 初始高斯噪声
        x_init = torch.randn((batch_size, 1, 32, 250), device=device)

        # --- 4. 运行 ODE Solver ---
        # 这里的 solver 对应你原项目中的包装类
        solver = ODESolver(velocity_model=model)

        print(f"DEBUG - radar_F Range: {radar_F_sample.min().item()} to {radar_F_sample.max().item()}")
        
        print(f"[*] Starting ODE sampling (Step Size: {step_size})...")
        sol = solver.sample(
            time_grid=T, 
            x_init=x_init, 
            method='midpoint', 
            step_size=step_size, 
            return_intermediates=True,
            cond=radar_F_sample
        )
        
        # --- 5. 保存并分析结果 ---
        os.makedirs("./reconstruction_results/", exist_ok=True)
        save_path = "./reconstruction_results/sampling_result_177_SMI_CALIBRATED_val7.npy"
        np.save(save_path, sol.detach().cpu().numpy())
        print(f"[*] Saved sampling result to: {save_path}")
        # 这里你可以计算 MAE，预期应远低于 0.99

if __name__ == "__main__":
    run_sampling()