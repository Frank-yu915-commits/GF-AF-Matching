import argparse
import os
import glob
import re
import numpy as np
import torch as th
from torch.utils.data import Dataset, DataLoader
from PIL import Image

# === 引入项目依赖 ===
from cm import dist_util, logger
from cm.script_util_cond import (
    model_and_diffusion_defaults,
    create_model_and_diffusion,
    add_dict_to_argparser,
    args_to_dict,
)
from cm.random_util import get_generator
from cm.karras_diffusion import karras_sample

DEVICE = "cuda" if th.cuda.is_available() else "cpu"


def _normalize_subject_name(name):
    s = str(name).strip().lower().replace("_", "")
    if s.startswith("subject"):
        s = s[len("subject"):]
    return s


def infer_holdout_subject_from_model_path(model_path):
    """
    从 checkpoint 路径解析被排除的 subject。
    例如: fold_2_exclude_subject7 -> subject7
    """
    model_path = str(model_path)
    match = re.search(r"exclude_(subject\d+|\d+)", model_path, flags=re.IGNORECASE)
    if not match:
        return None
    token = match.group(1)
    if token.lower().startswith("subject"):
        return token.lower()
    return f"subject{token}"


def infer_holdout_subject_from_dataset_dir(dataset_dir):
    """
    从 dataset_dir 推断 holdout subject。
    例如: .../subject1 -> subject1
    """
    if not dataset_dir:
        return None
    base = os.path.basename(os.path.normpath(str(dataset_dir)))
    m = re.match(r"(subject\d+|\d+)$", base, flags=re.IGNORECASE)
    if not m:
        return None
    token = m.group(1)
    if token.lower().startswith("subject"):
        return token.lower()
    return f"subject{token}"


def compute_fold_stats_from_dataset(data_root, holdout_subject=None):
    """
    统计一个 LoSO fold 训练集的全局 min/max。
    训练集 = data_root 下所有 subject，排除 holdout_subject。
    """
    if not data_root or not os.path.isdir(data_root):
        raise ValueError(f"Invalid train_data_root: {data_root}")

    holdout_norm = _normalize_subject_name(holdout_subject) if holdout_subject else None
    subject_dirs = [
        d for d in sorted(os.listdir(data_root))
        if os.path.isdir(os.path.join(data_root, d))
    ]

    synth_min, synth_max = float("inf"), -float("inf")
    real_min, real_max = float("inf"), -float("inf")
    synth_files_count, real_files_count = 0, 0

    for subj in subject_dirs:
        if holdout_norm and _normalize_subject_name(subj) == holdout_norm:
            continue

        subj_dir = os.path.join(data_root, subj)
        synth_dir = os.path.join(subj_dir, "synth")
        real_dir = os.path.join(subj_dir, "real")

        if os.path.isdir(synth_dir):
            for npy_path in glob.glob(os.path.join(synth_dir, "*_synth.npy")):
                arr = np.load(npy_path)
                synth_min = min(synth_min, float(np.min(arr)))
                synth_max = max(synth_max, float(np.max(arr)))
                synth_files_count += 1

        if os.path.isdir(real_dir):
            for npy_path in glob.glob(os.path.join(real_dir, "*_real.npy")):
                arr = np.load(npy_path)
                real_min = min(real_min, float(np.min(arr)))
                real_max = max(real_max, float(np.max(arr)))
                real_files_count += 1

    if synth_files_count == 0 or real_files_count == 0:
        raise RuntimeError(
            f"No valid training npy files found under {data_root} "
            f"(synth_files={synth_files_count}, real_files={real_files_count})"
        )

    return {
        "train_synth_min": synth_min,
        "train_synth_max": synth_max,
        "global_min_val": real_min,
        "global_max_val": real_max,
        "synth_files_count": synth_files_count,
        "real_files_count": real_files_count,
    }

# ==========================================
# 1. 扫描器：匹配 Synth 和 Real 文件（使用 os.walk 遍历所有子目录）
# ==========================================
def scan_parallel_folders(root_dir):
    """
    使用 os.walk 遍历 root_dir 下的所有子目录，
    查找包含 'real' 和 'synth' 文件夹的目录，收集所有配对文件
    """
    pairs = []
    
    print(f"[Scanner] 开始遍历根目录: {root_dir}")
    
    # 使用 os.walk 遍历所有子目录
    for dirpath, dirnames, filenames in os.walk(root_dir):
        # 检查当前目录下是否同时存在 'real' 和 'synth' 子目录
        if 'real' in dirnames and 'synth' in dirnames:
            real_dir = os.path.join(dirpath, "real")
            synth_dir = os.path.join(dirpath, "synth")
            
            subject_name = os.path.basename(dirpath)
            print(f"[Scanner] 发现有效目录: {subject_name}")
            
            # 扫描 synth 文件夹 (以此为基准)
            synth_files = glob.glob(os.path.join(synth_dir, "*_synth.npy"))
            synth_files.sort()
            
            print(f"[Scanner]   - 在 {subject_name}/synth 找到 {len(synth_files)} 个文件")
            
            for synth_path in synth_files:
                filename = os.path.basename(synth_path)
                real_filename = filename.replace("_synth.npy", "_real.npy")
                real_path = os.path.join(real_dir, real_filename)
                
                # 容错查找
                if not os.path.exists(real_path):
                    real_filename_alt = filename.replace("synth", "real")
                    real_path_alt = os.path.join(real_dir, real_filename_alt)
                    if os.path.exists(real_path_alt):
                        real_path = real_path_alt
                
                if os.path.exists(real_path):
                    # 使用 subject_name 作为前缀，避免不同目录下的文件重名
                    file_id = f"{subject_name}_{filename.replace('_synth.npy', '')}"
                    pairs.append({
                        "real_path": real_path,
                        "synth_path": synth_path,
                        "id": file_id,
                        "subject": subject_name
                    })
                else:
                    print(f"[Warning]   - 找不到对应的 Real 文件: {real_filename}")
    
    print(f"[Scanner] 总共找到 {len(pairs)} 组配对文件")
    return pairs

# ==========================================
# 2. 归一化工具 (仅用于可视化)
# ==========================================
def normalize_for_vis(data):
    data = data.squeeze()
    min_val = data.min()
    max_val = data.max()
    if max_val - min_val < 1e-5:
        return np.zeros_like(data, dtype=np.uint8)
    norm_data = (data - min_val) / (max_val - min_val) * 255.0
    return norm_data.astype(np.uint8)

# ==========================================
# 3. 数据集定义
# ==========================================
class PairedDataset(Dataset):
    def __init__(self, pairs):
        self.pairs = pairs
        print(f"[Dataset] 成功配对 {len(pairs)} 组数据")

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        pair = self.pairs[idx]
        try:
            # 强制深拷贝
            synth = np.array(np.load(pair["synth_path"]))
            if len(synth.shape) == 2: synth = synth[np.newaxis, ...] 
            
            real = np.array(np.load(pair["real_path"]))
            if len(real.shape) == 2: real = real[np.newaxis, ...] 
            
            return th.tensor(synth.copy(), dtype=th.float32), th.tensor(real.copy(), dtype=th.float32), pair["id"]
        except Exception as e:
            print(f"Error loading {pair['id']}: {e}")
            return th.zeros((1,32,32)), th.zeros((1,32,32)), "error"

# ==========================================
# 4. 主流程
# ==========================================
def main():
    args = create_argparser().parse_args()
    args.in_ch = 2   
    args.out_ch = 1  
    
    # 默认使用手动统计值；若启用 auto_stats_from_fold 则自动覆盖。
    TRAIN_SYNTH_MIN = args.train_synth_min
    TRAIN_SYNTH_MAX = args.train_synth_max
    GLOBAL_MIN_VAL = args.global_min_val
    GLOBAL_MAX_VAL = args.global_max_val

    if args.auto_stats_from_fold:
        holdout_subject = args.holdout_subject
        if not holdout_subject:
            holdout_subject = infer_holdout_subject_from_model_path(args.model_path)
        if not holdout_subject:
            holdout_subject = infer_holdout_subject_from_dataset_dir(args.dataset_dir)

        if not holdout_subject:
            print(
                "[Stats][Warning] Cannot infer holdout subject from model_path/dataset_dir. "
                "Fold stats will include all subjects. You can set --holdout_subject subjectX explicitly."
            )

        stats = compute_fold_stats_from_dataset(args.train_dataset_root, holdout_subject)
        TRAIN_SYNTH_MIN = stats["train_synth_min"]
        TRAIN_SYNTH_MAX = stats["train_synth_max"]
        GLOBAL_MIN_VAL = stats["global_min_val"]
        GLOBAL_MAX_VAL = stats["global_max_val"]

        print(
            f"[Stats] Auto fold stats loaded | holdout={holdout_subject} | "
            f"synth=[{TRAIN_SYNTH_MIN:.4f}, {TRAIN_SYNTH_MAX:.4f}] "
            f"real=[{GLOBAL_MIN_VAL:.4f}, {GLOBAL_MAX_VAL:.4f}] "
            f"files(synth/real)={stats['synth_files_count']}/{stats['real_files_count']}"
        )
    else:
        print(
            f"[Stats] Manual stats | synth=[{TRAIN_SYNTH_MIN:.4f}, {TRAIN_SYNTH_MAX:.4f}] "
            f"real=[{GLOBAL_MIN_VAL:.4f}, {GLOBAL_MAX_VAL:.4f}]"
        )

    dist_util.setup_dist()
    logger.configure(dir=args.output_dir)
    
    pairs = scan_parallel_folders(args.dataset_dir)
    if not pairs: return
    dataset = PairedDataset(pairs)
    dataloader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)
    
    # 加载模型
    model, diffusion = create_model_and_diffusion(
        **args_to_dict(args, model_and_diffusion_defaults().keys()),
        distillation=False,
    )
    checkpoint = th.load(args.model_path, map_location="cpu")
    if 'ema' in checkpoint: model.load_state_dict(checkpoint['ema'])
    elif 'model' in checkpoint: model.load_state_dict(checkpoint['model'])
    else: model.load_state_dict({k.replace("module.", ""): v for k, v in checkpoint.items()})
    
    model.to(dist_util.dev())
    model.eval()

    generator = get_generator(args.generator, args.num_samples, args.seed)
    if not os.path.exists(args.output_dir): os.makedirs(args.output_dir)
    
    mae_list = []
    logger.log("Start Sampling...")
    
    for i, (synth, real, ids) in enumerate(dataloader):
        if ids[0] == "error": continue

        cond_batch = synth[0]
        real_batch = real[0]
        base_id = ids[0]

        if len(cond_batch.shape) == 3: cond_batch = cond_batch.unsqueeze(1)
        if len(real_batch.shape) == 3: real_batch = real_batch.unsqueeze(1)

        n_frames = min(cond_batch.shape[0], real_batch.shape[0])
        cond_batch = cond_batch[:n_frames]
        real_batch = real_batch[:n_frames]
        
        # -------------------------------------------------------
        # 🔧 修正 1: 输入归一化 (Input Normalization)
        # Synth: 归一化到 [-1, 1]
        # Real: 也需要归一化以便后续对比
        # -------------------------------------------------------
        scale_c = TRAIN_SYNTH_MAX - TRAIN_SYNTH_MIN
        cond_input = (cond_batch - TRAIN_SYNTH_MIN) / (scale_c + 1e-5) * 2.0 - 1.0
        cond_input = cond_input.to(dist_util.dev())
        
        # Real 也归一化到 [-1, 1] 范围（用于后续计算归一化MAE）
        scale_r = GLOBAL_MAX_VAL - GLOBAL_MIN_VAL
        real_normalized = (real_batch - GLOBAL_MIN_VAL) / (scale_r + 1e-5) * 2.0 - 1.0

        # 定义拼接 Wrapper，确保 Condition 被拼接到 Input Channel
        def model_fn(x, t, y=None, **kwargs):
            if y is None:
                y = kwargs.get("y")
            # x 是当前噪声 (B, 1, 32, 32), y 是条件 (B, 1, 32, 32)
            # 拼接后变成 (B, 2, 32, 32)
            return model(th.cat([y, x], dim=1), t, **kwargs)
        
        # -------------------------------------------------------
        # 采样过程 (Sampling)
        # -------------------------------------------------------
        sample = karras_sample(
            diffusion=diffusion,
            model=model_fn,         # ⚠️ 使用上面定义的 wrapper
            shape=cond_input.shape, # (B, 1, 32, 32)
            steps=100,              # ⚠️ 100 步以消除雪花噪点
            model_kwargs={"y": cond_input},
            device=dist_util.dev(),
            clip_denoised=False,
            sampler="euler",        # ⚠️ Euler 采样器更稳定
            generator=generator,
        )

        # -------------------------------------------------------
        # 🔧 修正 2: 输出反归一化 (Output De-normalization)
        # 还原回物理尺度 [65.84, 200.24]
        # -------------------------------------------------------
        sample_denorm = (sample + 1.0) / 2.0 * scale_r + GLOBAL_MIN_VAL
        real_denorm = (real_normalized + 1.0) / 2.0 * scale_r + GLOBAL_MIN_VAL

        # 转 numpy
        pred_np = sample_denorm.cpu().numpy()  
        real_np = real_denorm.cpu().numpy()     # 使用反归一化的real
        real_orig_np = real_batch.cpu().numpy() # 原始real（用于验证）
        synth_np = cond_batch.cpu().numpy()    

        for j in range(n_frames):
            fid = f"{base_id}_frame_{j}"
            
            p = pred_np[j, 0]
            r = real_np[j, 0]
            r_orig = real_orig_np[j, 0]
            s = synth_np[j, 0]

            print(f"Frame {j} - Pred: [{np.min(p):.2f}, {np.max(p):.2f}], Real: [{np.min(r):.2f}, {np.max(r):.2f}]")

            # 计算 MAE (物理尺度)
            mae_physical = np.mean(np.abs(p - r))
            
            # 计算归一化空间的MAE（用于公平对比）
            p_norm = (p - GLOBAL_MIN_VAL) / scale_r
            r_norm = (r - GLOBAL_MIN_VAL) / scale_r
            mae_normalized = np.mean(np.abs(p_norm - r_norm))

            standard_deviation = np.std(np.abs(p_norm - r_norm))
            
            mae_list.append(mae_normalized)  # 存储归一化MAE

            # 保存 .npy (原始数值)
            np.save(os.path.join(args.output_dir, f"{fid}_pred.npy"), p)
            np.save(os.path.join(args.output_dir, f"{fid}_real.npy"), r_orig)  # 保存原始real
            
            # 保存可视化图片
            Image.fromarray(normalize_for_vis(s)).save(os.path.join(args.output_dir, f"{fid}_input.png"))
            Image.fromarray(normalize_for_vis(r_orig)).save(os.path.join(args.output_dir, f"{fid}_gt.png"))
            Image.fromarray(normalize_for_vis(p)).save(os.path.join(args.output_dir, f"{fid}_pred.png"))

        if i % 5 == 0:
            logger.log(f"Processed {base_id}: {n_frames} frames. MAE(norm): {mae_normalized:.4f}, MAE(phys): {mae_physical:.4f}, SD(norm): {standard_deviation:.4f}")

    logger.log(f"Inference Done. Avg MAE (normalized): {np.mean(mae_list):.4f}")

def create_argparser():
    defaults = model_and_diffusion_defaults()
    
    my_config = dict(
        training_mode="edm",
        generator="determ",
        num_samples=100,
        batch_size=1, 
        sampler="heun", # 这里保留默认，但在 main 中会覆盖为 euler
        s_churn=0.0, s_tmin=0.0, s_tmax=float("inf"), s_noise=1.0,
        steps=100,      # 这里的默认值仅供参考，main 中已硬编码
        seed=42,
        
        # === 路径配置 ===
        model_path="/home/tianyi/phd/Diff-SRG/Radar-Diffusion/diffusion_consistency_radar/train_results/Train_LOSO_Radar_Diffusion_CORRECT_DIMENSION/fold_7/ema_0.9999_005000.pt", 
        dataset_dir="/home/tianyi/phd/Diff-SRG/Diffusion_Model/Processed_32x32_RollingWindow_RTPOSE_CORRECT_DIMENSION/subject10", 
        train_dataset_root="/home/tianyi/phd/Diff-SRG/Diffusion_Model/Processed_32x32_RollingWindow_RTPOSE_CORRECT_DIMENSION",
        auto_stats_from_fold=True,
        holdout_subject="",
        train_synth_min=0.0,
        train_synth_max=0.8428,
        global_min_val=65.84,
        global_max_val=200.24,
        output_dir="./INFERENCE_VAL9_DIFFUSION_CORRECT_DIMENSION",
        
        # === 模型参数 (与训练时保持一致) ===
        image_size=32,
        num_channels=64,
        channel_mult="1,2,2,2",       # 32->16->8->4
        num_res_blocks=3,
        num_head_channels=64,
        attention_resolutions="32,16,8", 
        resblock_updown=True,          
        use_scale_shift_norm=True,     
        dropout=0.1,                   
        class_cond=False,              
        use_fp16=False,                
    )

    defaults.update(my_config)
    parser = argparse.ArgumentParser()
    add_dict_to_argparser(parser, defaults)
    return parser

if __name__ == "__main__":
    main()