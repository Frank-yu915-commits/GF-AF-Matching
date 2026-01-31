# %% [markdown]
# # A simple 2D Flow Matching model

# %% [markdown]
# This notebook trains and evaluates a simple 2D FM model with CondOT (i.e., linear) scheduler.
# 
# Dataset: 2D checkerboard
# Model (velocity): MLP

# %% [markdown]
# ## Imports and init device

# %%
import time
import torch
import torch.optim as optim

from torch import nn, Tensor

# flow_matching
from flow_matching.path.scheduler import CondOTScheduler
from flow_matching.path import AffineProbPath
from flow_matching.solver import Solver, ODESolver
from flow_matching.utils import ModelWrapper

# visualization
import matplotlib.pyplot as plt

from matplotlib import cm


# To avoide meshgrid warning
import warnings

warnings.filterwarnings("ignore", category=UserWarning, module='torch')

# %%
# RTX 5090 暂时不支持,使用 CPU 模式
# PyTorch 2.6.0+cu124 对 RTX 5090 (sm_120) 的支持仍不完整
device = 'cuda:0'
#ßprint('Using CPU (等待 PyTorch 完全支持 RTX 5090)')

if torch.cuda.is_available():
    device = 'cuda:0'
    print('Using GPU')
    print(torch.cuda.get_device_name(0))
else:
    device = 'cpu'
    print('Using CPU')

# %%
torch.manual_seed(42)

# %%
# 检查 PyTorch 和 CUDA 版本
print(f"PyTorch version: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"CUDA version: {torch.version.cuda}")
    print(f"Number of GPUs: {torch.cuda.device_count()}")
    for i in range(torch.cuda.device_count()):
        print(f"GPU {i}: {torch.cuda.get_device_name(i)}")
        print(f"  Compute capability: {torch.cuda.get_device_capability(i)}")
    
    # 测试 GPU 是否真的可用
    try:
        test_tensor = torch.randn(10, 10).cuda()
        result = test_tensor @ test_tensor.T
        print("\n✓ GPU 测试成功! 可以使用 CUDA")
    except RuntimeError as e:
        print(f"\n✗ GPU 测试失败: {e}")
        print("建议继续使用 CPU 模式")

# %% [markdown]
# ## Dataset



# %%
import os
import numpy as np

def inf_train_gen_4Dradar(batch_size: int = 32, device: str = "cpu"):
    # 1. 设定文件路径
    # gt_path 对应基于原始数据生成的 GT [x1]
    # sim_path 对应模拟得到的 4D 雷达数据 [F]
    gt_path = "/ExtraLargeDrive/tianyi/RT-Pose/subject1/gt_seq_4_raw.npy" 
    sim_path = "/ExtraLargeDrive/tianyi/RT-Pose/subject1/4_seq_output/_synthDopplerData_FullHeatmap.npy"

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
    x_1 = x_1 / (x_1.max() + 1e-8)
    radar_F = radar_F / (radar_F.max() + 1e-8)
    
    # 6. 移动到目标设备
    x_1 = x_1.to(device)
    radar_F = radar_F.to(device)
    
    return x_1, radar_F

# 测试调用 - 使用全局 device 变量
# inf_train_gen_4Dradar(device=device)


def build_loso_fold_data(val_subject_id, base_root="/ExtraLargeDrive/tianyi/RT-Pose/"):
    train_x1, train_f = [], []
    val_x1, val_f = None, None

    for sub_id in range(1, 8):
        sub_dir = os.path.join(base_root, f"subject{sub_id}")
        
        # Glob pattern for GT and Simulated data
        gt_files = glob.glob(os.path.join(sub_dir, "gt_seq*.npy"))
        sim_files = glob.glob(os.path.join(sub_dir, "**/_synth*.npy"), recursive=True)

        if gt_files and sim_files:
            x1_raw = np.load(gt_files[0])    # [Frames, 32, 250]
            f_raw = np.load(sim_files[0]).T # Transpose to [Frames, 32]
            
            # Align frames
            ln = min(x1_raw.shape[0], f_raw.shape[0])
            x1_data, f_data = x1_raw[:ln], f_raw[:ln]

            if sub_id == val_subject_id:
                val_x1, val_f = x1_data, f_data
                print(f"Fold validation: Subject {sub_id} ({ln} frames)")
            else:
                train_x1.append(x1_data)
                train_f.append(f_data)
                print(f"Fold training: Added Subject {sub_id} ({ln} frames)")

    return (np.concatenate(train_x1), np.concatenate(train_f)), (val_x1, val_f)




# %%
class GaitFlowVelocityModel(nn.Module):
    def __init__(self, input_dim: int = 2, time_dim: int = 1, cond_dim: int = 8000, hidden_dim: int = 512):
        super().__init__()
        
        self.net = nn.Sequential(
            nn.Conv2d(2, hidden_dim, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(hidden_dim, 1, kernel_size=3, padding=1),
        )
        
        # 保存单个样本的特征维度
        self.feature_dim = 8000  # 1 * 32 * 250

    def forward(self, xt, t, cond):
        # 处理 ODE Solver 在 compute_likelihood 时的连接输入
        if xt.dim() == 2 and xt.shape[1] == 16000:
            batch_size = xt.shape[0]
            xt_part = xt[:, :8000]  # 前半部分是 xt
            cond_part = xt[:, 8000:]  # 后半部分是 cond
            
            # 重塑为 4D 张量
            xt_4d = xt_part.reshape(batch_size, 1, 32, 250)
            cond_4d = cond_part.reshape(batch_size, 1, 32, 250)
            
            # 卷积处理
            inputs = torch.cat([xt_4d, cond_4d], dim=1)
            output = self.net(inputs)
            
            # 展平输出
            return output.reshape(batch_size, -1)
        
        # 处理展平的 2D 输入
        elif xt.dim() == 2 and xt.shape[1] == 8000:
            batch_size = xt.shape[0]
            xt = xt.reshape(batch_size, 1, 32, 250)
            
            if cond.dim() == 2:
                cond = cond.reshape(batch_size, 1, 32, 250)
            
            inputs = torch.cat([xt, cond], dim=1)
            output = self.net(inputs)
            
            # 返回展平的输出
            return output.reshape(batch_size, -1)
        
        # 处理 4D 张量输入（训练时的正常情况）
        elif xt.dim() == 4:
            # xt: [B, 1, 32, 250], cond: [B, 1, 32, 250]
            inputs = torch.cat([xt, cond], dim=1)  # [B, 2, 32, 250]
            output = self.net(inputs)  # [B, 1, 32, 250]
            return output
        
        else:
            raise ValueError(f"Unexpected input shape: xt.shape={xt.shape}, cond.shape={cond.shape}")

# %%
import glob

def build_loso_training_pool(exclude_id, base_root="/ExtraLargeDrive/tianyi/RT-Pose/"):
    """
    Traverses subject directories to find GT and Simulated data, excluding one subject.
    """
    x1_list = []
    f_list = []
    
    # Iterate through subject folders (e.g., subject1, subject2...)
    for sub_id in range(1, 8):
        if sub_id == exclude_id:
            print(f"Skipping Subject {sub_id} for LOSO training...")
            continue
            
        sub_dir = os.path.join(base_root, f"subject{sub_id}")
        
        # Logic: Find GT starting with 'gt_seq' and Sim starting with '_synth'
        gt_files = glob.glob(os.path.join(sub_dir, "gt_seq*.npy"))
        sim_files = glob.glob(os.path.join(sub_dir, "**/_synth*.npy"), recursive=True)
        
        if gt_files and sim_files:
            # Assuming one main pair per subject for simplicity, or loop if multiple exist
            x1_raw = np.load(gt_files[0])    # [Frames, 32, 250]
            f_raw = np.load(sim_files[0]).T # Transpose [32, Frames] to [Frames, 32]
            
            # Temporal Alignment
            min_len = min(x1_raw.shape[0], f_raw.shape[0])
            x1_list.append(x1_raw[:min_len])
            f_list.append(f_raw[:min_len])
            print(f"Successfully pooled Subject {sub_id} with {min_len} frames.")
    
    # Concatenate all valid subjects into a single training pool
    return np.concatenate(x1_list, axis=0), np.concatenate(f_list, axis=0)

# %% [markdown]
# ## Train Velocity Flow Matching model

# %%


# %%






# %%
batch_size = 64 
iterations = 20001
print_every = 100
device = "cuda:0" # 也可以根据全局设置改为 "cuda:0"
path = AffineProbPath(scheduler=CondOTScheduler())

# --- 4. LOSO 7折 训练主循环 ---
for fold_idx in range(1, 8):
    print(f"\n>>> Starting LOSO Fold {fold_idx}/7 (Validating on Subject {fold_idx})")
    
    # 准备当前折的数据池
    (train_x1, train_f), (val_x1, val_f) = build_loso_fold_data(val_subject_id=fold_idx)
    
    # 初始化模型与优化器
    vf = GaitFlowVelocityModel(hidden_dim=512).to(device)
    optimizer = optim.Adam(vf.parameters(), lr=0.001)
    
    # 创建保存目录
    checkpoint_dir = f"./checkpoints_loso/fold_excl_{fold_idx}"
    os.makedirs(checkpoint_dir, exist_ok=True)

    start_time = time.time()
    for i in range(iterations):
        optimizer.zero_grad()

        # 从训练池随机采样
        indices = torch.randint(0, train_x1.shape[0], (batch_size,))
        
        # 转换并格式化 x1 [B, 1, 32, 250]
        x_1 = torch.from_numpy(train_x1[indices]).float().unsqueeze(1).to(device)
        # 转换并广播 F [B, 1, 32, 250]
        radar_F = torch.from_numpy(train_f[indices]).float().unsqueeze(-1).expand(-1, -1, 250).unsqueeze(1).to(device)

        # 归一化
        x_1 = x_1 / (x_1.max() + 1e-8)
        radar_F = radar_F / (radar_F.max() + 1e-8)

        # Flow-Matching 路径采样
        x_0 = torch.randn_like(x_1)
        t = torch.rand(x_1.shape[0]).to(device)
        path_sample = path.sample(t=t, x_0=x_0, x_1=x_1)
        
        # 预测速度场
        pred_v = vf(xt=path_sample.x_t, t=path_sample.t, cond=radar_F)
        
        # 计算 Loss (L2)
        loss = torch.mean((pred_v - path_sample.dx_t)**2)
        
        loss.backward()
        optimizer.step()

        # 打印与定期保存
        if (i+1) % print_every == 0:
            elapsed = time.time() - start_time
            print(f'Fold {fold_idx} | Iter {i+1:4d} | Loss {loss.item():.5f} | {elapsed*1000/print_every:.1f}ms/step')
            
            # 每 200 次迭代保存一次
            if (i+1) % 200 == 0:
                ckpt_path = os.path.join(checkpoint_dir, f"ckpt_iter_{i+1}.pth")
                torch.save({
                    'iteration': i+1,
                    'model_state': vf.state_dict(),
                    'val_subject': fold_idx,
                    'loss': loss.item()
                }, ckpt_path)
            
            start_time = time.time()

print("\nFull LOSO Cross-Validation Training Complete!")

# %% [markdown]
# #### Sample from trained model



