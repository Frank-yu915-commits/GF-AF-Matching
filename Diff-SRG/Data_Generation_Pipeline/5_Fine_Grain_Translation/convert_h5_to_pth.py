"""
将 Keras/TensorFlow .hdf5 模型权重转换为 PyTorch .pth 格式
"""
import h5py
import torch
import numpy as np
import sys
import importlib.util
import torch.nn as nn


class GaitFlowVelocityModel(nn.Module):
    def __init__(self, hidden_dim: int = 512):
        super().__init__()
        
        # 基础卷积层：处理 [xt, cond] 拼接后的 2 通道输入
        self.conv1 = nn.Conv2d(2, hidden_dim, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(hidden_dim, 1, kernel_size=3, padding=1)
        self.relu = nn.ReLU()
        
        # === SMI 校准模块 (AdaLN Modulation) ===
        # 用于将时间步 t 映射为 Scale 和 Shift 参数，调整特征分布
        self.modulation = nn.Sequential(
            nn.Linear(1, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim * 2) # 输出分为 scale 和 shift
        )
        
        # 初始化调制层为接近 0 的状态，确保加载原始权重时保持一致性
        nn.init.zeros_(self.modulation[-1].weight)
        nn.init.zeros_(self.modulation[-1].bias)

    def forward(self, xt, t, cond=None):
        # 1. 维度处理：兼容 ODE Solver 的展平输入
        if xt.dim() == 2 and xt.shape[1] == 16000:
            batch_size = xt.shape[0]
            xt_4d = xt[:, :8000].reshape(batch_size, 1, 32, 250)
            cond_4d = xt[:, 8000:].reshape(batch_size, 1, 32, 250)
        elif xt.dim() == 2:
            batch_size = xt.shape[0]
            xt_4d = xt.reshape(batch_size, 1, 32, 250)
            cond_4d = cond.reshape(batch_size, 1, 32, 250) if cond is not None else torch.zeros_like(xt_4d)
        else:
            xt_4d = xt
            cond_4d = cond if cond is not None else torch.zeros_like(xt)

        # 2. 特征融合与卷积
        x = torch.cat([xt_4d, cond_4d], dim=1)
        x = self.relu(self.conv1(x))
        
        # 3. 应用 AdaLN 调制 (身份锁定的核心步骤)
        # 通过微调此部分，模型学会了 Subject 8 的特定响应特征
        t_emb = t.view(-1, 1).float()
        mod = self.modulation(t_emb).unsqueeze(-1).unsqueeze(-1)
        scale, shift = mod.chunk(2, dim=1)
        x = x * (1 + scale) + shift
        
        x = self.relu(self.conv2(x))
        output = self.conv3(x)
        
        # 4. 根据输入形状返回结果
        return output if xt.dim() == 4 else output.reshape(xt.shape[0], -1)

def inspect_h5_file(h5_path):
    """查看 HDF5 文件的结构"""
    print(f"\n=== 检查文件: {h5_path} ===")
    with h5py.File(h5_path, 'r') as f:
        def print_structure(name, obj):
            if isinstance(obj, h5py.Dataset):
                print(f"Dataset: {name}, shape: {obj.shape}, dtype: {obj.dtype}")
            elif isinstance(obj, h5py.Group):
                print(f"Group: {name}")
        
        f.visititems(print_structure)

def convert_h5_to_pytorch(h5_path, output_path, model=None):
    """
    将 HDF5 权重转换为 PyTorch 格式
    
    参数:
        h5_path: 输入的 .hdf5 文件路径
        output_path: 输出的 .pth 文件路径
        model: PyTorch 模型实例(可选),用于验证权重形状
    """
    print(f"\n=== 开始转换: {h5_path} -> {output_path} ===")
    
    # 读取 HDF5 文件
    with h5py.File(h5_path, 'r') as f:
        pytorch_state_dict = {}
        
        # 方法1: 如果是 Keras 模型,权重通常在 'model_weights' 组中
        if 'model_weights' in f:
            print("检测到 Keras 模型格式")
            model_weights = f['model_weights']
            
            for layer_name in model_weights.keys():
                layer_group = model_weights[layer_name]
                print(f"\n处理层: {layer_name}")
                
                if isinstance(layer_group, h5py.Group):
                    for weight_name in layer_group.keys():
                        weight_group = layer_group[weight_name]
                        if isinstance(weight_group, h5py.Group):
                            for param_name in weight_group.keys():
                                data = weight_group[param_name][:]
                                full_name = f"{layer_name}.{param_name}"
                                print(f"  - {full_name}: {data.shape}")
                                
                                # 转换为 PyTorch tensor
                                tensor = torch.from_numpy(data)
                                pytorch_state_dict[full_name] = tensor
        
        # 方法2: 直接遍历所有数据集
        else:
            print("使用通用格式读取")
            
            def extract_weights(name, obj):
                if isinstance(obj, h5py.Dataset):
                    data = obj[:]
                    print(f"  - {name}: {data.shape}")
                    
                    # 转换 numpy 数组为 PyTorch tensor
                    tensor = torch.from_numpy(data)
                    
                    # 清理名称,移除可能的前缀
                    clean_name = name.replace('/', '.').replace('model_weights.', '')
                    pytorch_state_dict[clean_name] = tensor
            
            f.visititems(extract_weights)
    
    print(f"\n总共转换了 {len(pytorch_state_dict)} 个参数")
    
    # 如果提供了模型,尝试匹配权重
    if model is not None:
        print("\n=== 验证权重匹配 ===")
        model_state = model.state_dict()
        
        print(f"PyTorch 模型参数数量: {len(model_state)}")
        print(f"HDF5 文件参数数量: {len(pytorch_state_dict)}")
        
        print("\nPyTorch 模型参数:")
        for name, param in model_state.items():
            print(f"  {name}: {param.shape}")
        
        print("\nHDF5 文件参数:")
        for name, param in pytorch_state_dict.items():
            print(f"  {name}: {param.shape}")
        
        # 尝试自动映射
        print("\n=== 尝试权重映射 ===")
        mapped_state_dict = {}
        
        # 这里需要根据实际的命名差异进行映射
        # 例如: Keras 的 conv2d/kernel -> PyTorch 的 conv1.weight
        # 这部分需要根据实际情况调整
        
    # 保存为 PyTorch 格式
    torch.save(pytorch_state_dict, output_path)
    print(f"\n✓ 成功保存到: {output_path}")
    
    return pytorch_state_dict

def main():
    # HDF5 文件路径
    h5_file = "/home/tianyi/phd/Diff-SRG/Data_Generation_Pipeline/5_Fine_Grain_Translation/save_weights/autoencoder_LOSO_subject1.hdf5"
    
    # 输出 PyTorch 文件路径
    output_file = "/home/tianyi/phd/Diff-SRG/Data_Generation_Pipeline/5_Fine_Grain_Translation/save_weights/autoencoder_LOSO_subject1.pth"
    
    # 步骤1: 检查 HDF5 文件结构
    inspect_h5_file(h5_file)
    
    # 步骤2: 创建 PyTorch 模型实例
    model = GaitFlowVelocityModel()
    print("\n=== PyTorch 模型结构 ===")
    print(model)
    
    # 步骤3: 转换权重
    state_dict = convert_h5_to_pytorch(h5_file, output_file, model)
    
    # 步骤4: 尝试加载到模型中
    print("\n=== 测试加载转换后的权重 ===")
    try:
        model.load_state_dict(torch.load(output_file, weights_only=True), strict=False)
        print("✓ 成功加载权重 (strict=False)")
    except Exception as e:
        print(f"✗ 加载失败: {e}")
        print("\n需要手动映射权重。请查看上面的参数名称对比。")

if __name__ == "__main__":
    main()
