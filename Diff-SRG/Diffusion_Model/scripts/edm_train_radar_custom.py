"""
Train a diffusion model on images.
"""
import torch
import argparse
import os
import numpy as np

import torch.distributed as dist
from torch.utils.data import DataLoader, Dataset

# 假设这些是你现有的 cm 库
from cm import dist_util, logger
from cm.resample import create_named_schedule_sampler
from cm.script_util_cond import (
    model_and_diffusion_defaults,
    create_model_and_diffusion,
    args_to_dict,
    add_dict_to_argparser,
)
from cm.train_util_cond import TrainLoop

os.environ['CUDA_VISIBLE_DEVICES'] = '1' 

def main():
    args = create_argparser().parse_args()
    dist_util.setup_dist()
    logger.configure()



    logger.configure(dir = args.out_dir)
    model, diffusion = create_model_and_diffusion(
        **args_to_dict(args, model_and_diffusion_defaults().keys())
    )
    model.to(dist_util.dev())
    print("dist_util.dev()", dist_util.dev())
    model = torch.nn.parallel.DistributedDataParallel(model, find_unused_parameters=True)
    schedule_sampler = create_named_schedule_sampler(args.schedule_sampler, diffusion)

    logger.log(f"model params: {sum(p.numel() for p in model.parameters())}")


    #print(parameter_count_table(model))

    logger.log("creating data loader...")
    if args.batch_size == -1:
        batch_size = args.global_batch_size // dist.get_world_size()
        if args.global_batch_size % dist.get_world_size() != 0:
            logger.log(
                f"warning, using smaller global_batch_size of {dist.get_world_size()*batch_size} instead of {args.global_batch_size}"
            )
    else:
        batch_size = args.batch_size


    logger.log("creating data loader...")
    

    ### Dataloader ###
    data_dir = args.dataset_dir    

    train_subjects = ['suject1', 'subject2', 'subject3', 'subject4','subject5', 'subject6', 'subject7']

    all_synth_data = []
    all_real_data = []

    total_patches = 0

    for subj in train_subjects:
        subj_real_dir = os.path.join(data_dir, subj, 'real')
        subj_synth_dir = os.path.join(data_dir, subj, 'synth')

        #Check whether the directry exists
        if not os.path.exists(subj_real_dir) or not os.path.exists(subj_synth_dir):
            print(f"Skipping {subj}, path does not exist.")
            continue

        real_files = sorted([f for f in os.listdir(subj_real_dir) if f.endswith('_real.npy')])

        subj_count = 0

        for real_file in real_files:
            synth_file = real_file.replace('_real.npy', '_synth.npy')
            real_path = os.path.join(subj_real_dir, real_file)
            synth_path = os.path.join(subj_synth_dir, synth_file)

            if not os.path.exists(synth_path):
                print(f"  [Warning] Synth file not found for {real_file}, skipping.")
                continue

            # Load files
            r_data = np.load(real_path)  # shape (32,32,250)
            s_data = np.load(synth_path) # shape (32,32,250)

            if r_data.shape != s_data.shape:
                print(f"  [Warning] Shape mismatch for {real_file}, skipping.")
                min_len = min(len(r_data), len(s_data))

                r_data= r_data[:,:,:min_len]
                s_data= s_data[:,:,:min_len]

            all_real_data.append(r_data)
            all_synth_data.append(s_data)
            subj_count += r_data.shape[0]

        print(f"Loaded {subj}: {subj_count} samples.")
        total_patches += subj_count

    if total_patches ==0:
        raise ValueError("No data loaded. Please check the dataset directory and files.")


    data_array = np.concatenate(all_synth_data, axis=0)  # Shape: (Total_N, 32, 32)
    labels_array = np.concatenate(all_real_data, axis=0) # Shape: (Total_N, 32, 32)

    logger.log(f"Total samples loaded: {data_array.shape[0]}")
    logger.log(f"Data shape: {data_array.shape}")

    train_dataset = myDopplerDataset(data_array, labels_array)

    train_loader = DataLoader(
        train_dataset,
        num_workers=8,
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
    )

    logger.log("data loader created.")
    TrainLoop(
        model=model,
        diffusion=diffusion,
        data=train_loader, # 传入 DataLoader
        batch_size=batch_size,
        microbatch=args.microbatch,
        lr=args.lr,
        ema_rate=args.ema_rate,
        log_interval=args.log_interval,
        save_interval=args.save_interval,
        resume_checkpoint=args.resume_checkpoint,
        use_fp16=args.use_fp16,
        fp16_scale_growth=args.fp16_scale_growth,
        schedule_sampler=schedule_sampler,
        weight_decay=args.weight_decay,
        lr_anneal_steps=args.lr_anneal_steps,
    ).run_loop()



def create_argparser():
    defaults = dict(
        schedule_sampler="uniform",
        lr=1e-4,
        weight_decay=0.0,
        lr_anneal_steps=30000,
        global_batch_size=128, # 根据显存调整，2048 可能太大
        batch_size=-1,
        microbatch=-1, 
        ema_rate="0.9999", 
        log_interval=100,
        save_interval=5000, # 稍微频繁一点保存
        resume_checkpoint="",
        use_fp16=False,
        fp16_scale_growth=1e-3,
        in_ch = 1, # 你的数据是单通道 (32x32)
        out_ch = 1, # 输出也是单通道
        # 修改输出路径
        out_dir='./train_results/rtpose_diffusion_v1', 
        # 修改为你的预处理数据路径
        dataset_dir = '/home/tianyi/phd/Diff-SRG/Diffusion_Model/Processed_32x32_RollingWindow_RTPOSE/',
    )
    defaults.update(model_and_diffusion_defaults())
    parser = argparse.ArgumentParser()
    add_dict_to_argparser(parser, defaults)
    return parser


class myDopplerDataset(Dataset):
    def __init__(self, data, label=None):
        self.data = data
        self.label = label
        self.len = len(data)

    def __getitem__(self, index):
        # 获取 numpy 数据
        x = self.data[index] # (32, 32)
        
        # 转换为 Tensor 并增加 Channel 维度 -> (1, 32, 32)
        x = th.tensor(x, dtype=th.float32).unsqueeze(0)

        # [可选] 归一化
        # 如果你的雷达数据数值很大，Diffusion Model 可能会崩溃。
        # 通常建议归一化到 [-1, 1] 或 [0, 1]。
        # 例如: x = (x - min) / (max - min) ...
        # 这里先保持原样，取决于你的 TrainLoop 内部是否处理了。

        if self.label is not None:
            y = self.label[index] # (32, 32)
            y = th.tensor(y, dtype=th.float32).unsqueeze(0)
            return x, y # 返回 (Input, GT)

        return x

    def __len__(self):
        return self.len

if __name__ == "__main__":
    main()

    
    