import argparse
import os
import glob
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

# ---- utility functions ----
def scan_parallel_folders(subject_dir):
    pairs = []
    real_dir = os.path.join(subject_dir, "real")
    synth_dir = os.path.join(subject_dir, "synth")

    if not os.path.exists(real_dir):
        print(f"[Error] 找不到 Real 文件夹: {real_dir}")
        return []
    if not os.path.exists(synth_dir):
        print(f"[Error] 找不到 Synth 文件夹: {synth_dir}")
        return []

    synth_files = glob.glob(os.path.join(synth_dir, "*_synth.npy"))
    synth_files.sort()
    print(f"[Scanner] 在 Synth 文件夹找到 {len(synth_files)} 个文件")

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
            pairs.append({
                "real_path": real_path,
                "synth_path": synth_path,
                "id": filename.replace("_synth.npy", "")
            })
        else:
            print(f"[Warning] 找不到对应的 Real 文件: {real_filename}")

    return pairs


def normalize_for_vis(data):
    data = data.squeeze()
    min_val = data.min()
    max_val = data.max()
    if max_val - min_val < 1e-5:
        return np.zeros_like(data, dtype=np.uint8)
    norm_data = (data - min_val) / (max_val - min_val) * 255.0
    return norm_data.astype(np.uint8)


class PairedDataset(Dataset):
    def __init__(self, pairs):
        self.pairs = pairs
        print(f"[Dataset] 成功配对 {len(pairs)} 组数据")

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        pair = self.pairs[idx]
        try:
            synth = np.array(np.load(pair["synth_path"]))
            if len(synth.shape) == 2:
                synth = synth[np.newaxis, ...]
            real = np.array(np.load(pair["real_path"]))
            if len(real.shape) == 2:
                real = real[np.newaxis, ...]
            return th.tensor(synth.copy(), dtype=th.float32), th.tensor(real.copy(), dtype=th.float32), pair["id"]
        except Exception as e:
            print(f"Error loading {pair['id']}: {e}")
            return th.zeros((1,32,32)), th.zeros((1,32,32)), "error"


def main():
    args = create_argparser().parse_args()

    # 训练时用到的归一化统计（确保与训练一致）
    TRAIN_SYNTH_MIN = 0.0
    TRAIN_SYNTH_MAX = 0.8428

    GLOBAL_MIN_VAL = 65.84
    GLOBAL_MAX_VAL = 200.24

    dist_util.setup_dist()
    logger.configure(dir=args.output_dir)

    # Ensure model channel configuration matches the checkpoint/training setup
    # Training used in_channels=2 and out_channels=1; force those here to avoid size mismatch
    args.in_ch = 2
    args.out_ch = 1

    pairs = scan_parallel_folders(args.dataset_dir)
    if not pairs:
        print("No pairs found, exiting")
        return

    dataset = PairedDataset(pairs)
    dataloader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)

    # 加载模型
    model, diffusion = create_model_and_diffusion(
        **args_to_dict(args, model_and_diffusion_defaults().keys()),
        distillation=False,
    )
    checkpoint = th.load(args.model_path, map_location="cpu")
    print("Checkpoint keys:", list(checkpoint.keys())[:20])
    if 'ema' in checkpoint:
        model.load_state_dict(checkpoint['ema'])
        print("Loaded EMA weights")
    elif 'model' in checkpoint:
        model.load_state_dict(checkpoint['model'])
        print("Loaded model weights under 'model'")
    else:
        model.load_state_dict({k.replace("module.", ""): v for k, v in checkpoint.items()})
        print("Loaded plain checkpoint")

    model.to(dist_util.dev())
    model.eval()

    generator = get_generator(args.generator, args.num_samples, args.seed)
    if not os.path.exists(args.output_dir):
        os.makedirs(args.output_dir)

    logger.log("Start Sampling...")

    def save_outputs(pred, real_batch, synth_batch, base_id, out_subdir):
        """Save pred/real/input as npy and png."""
        pred_np = pred.cpu().numpy()
        real_np = real_batch.cpu().numpy()
        synth_np = synth_batch.cpu().numpy()
        n_frames = min(pred_np.shape[0], real_np.shape[0])
        for j in range(n_frames):
            fid = f"{base_id}_frame_{j}"
            p = pred_np[j, 0]
            r = real_np[j, 0]
            s = synth_np[j, 0]
            np.save(os.path.join(out_subdir, f"{fid}_pred.npy"), p)
            np.save(os.path.join(out_subdir, f"{fid}_real.npy"), r)
            Image.fromarray(normalize_for_vis(s)).save(os.path.join(out_subdir, f"{fid}_input.png"))
            Image.fromarray(normalize_for_vis(r)).save(os.path.join(out_subdir, f"{fid}_gt.png"))
            Image.fromarray(normalize_for_vis(p)).save(os.path.join(out_subdir, f"{fid}_pred.png"))

    def run_once(cond_batch, real_batch, base_id, mode="y", sampler_override=None, clip_override=None, out_root=None):
        """Run inference with specified mode, sampler, and clip settings."""
        if len(cond_batch.shape) == 3:
            cond_batch = cond_batch.unsqueeze(1)
        if len(real_batch.shape) == 3:
            real_batch = real_batch.unsqueeze(1)
        n_frames = min(cond_batch.shape[0], real_batch.shape[0])
        cond_batch = cond_batch[:n_frames]
        real_batch = real_batch[:n_frames]
        scale_c = TRAIN_SYNTH_MAX - TRAIN_SYNTH_MIN
        cond_input = (cond_batch - TRAIN_SYNTH_MIN) / (scale_c + 1e-8) * 2.0 - 1.0
        cond_input = cond_input.to(dist_util.dev())
        print(f"[DEBUG] raw synth min/max: {cond_batch.min().item():.6f}/{cond_batch.max().item():.6f}")
        print(f"[DEBUG] cond_input min/max: {cond_input.min().item():.6f}/{cond_input.max().item():.6f}")
        if mode == "y":
            def model_fn(x, t, **kwargs):
                return model(x, t, y=kwargs.get("y"))
            model_kwargs = {"y": cond_input}
        elif mode == "concat":
            def model_fn(x, t, **kwargs):
                y = kwargs.get("y")
                x_cat = th.cat([y, x], dim=1)
                return model(x_cat, t)
            model_kwargs = {"y": cond_input}
        else:
            raise ValueError(f"Unknown mode {mode}")
        def cb(info):
            if not args.save_intermediate:
                return
            i = info.get("i")
            den = info.get("denoised")
            if den is None or i is None:
                return
            if i % args.intermediate_interval == 0:
                inter_dir = os.path.join(out_root, f"intermediate_step_{i}")
                os.makedirs(inter_dir, exist_ok=True)
                den_np = den[0, 0].cpu().numpy()
                np.save(os.path.join(inter_dir, f"denoised_step_{i}.npy"), den_np)
        sampler_to_use = sampler_override if sampler_override is not None else args.sampler
        clip_flag = clip_override if clip_override is not None else args.clip_denoised
        sample = karras_sample(
            diffusion=diffusion,
            model=model_fn,
            shape=cond_input.shape,
            steps=args.steps,
            model_kwargs=model_kwargs,
            device=dist_util.dev(),
            clip_denoised=clip_flag,
            sampler=sampler_to_use,
            generator=generator,
            callback=cb,
        )
        scale_r = GLOBAL_MAX_VAL - GLOBAL_MIN_VAL
        sample_denorm = (sample + 1.0) / 2.0 * scale_r + GLOBAL_MIN_VAL
        print(f"[DEBUG] sample_denorm min/max: {sample_denorm.min().item():.4f}/{sample_denorm.max().item():.4f}")
        os.makedirs(out_root, exist_ok=True)
        save_outputs(sample_denorm, real_batch.to(dist_util.dev()), cond_batch.to(dist_util.dev()), base_id, out_root)

    samplers = [s.strip() for s in args.ab_samplers.split(",")]
    clip_list = [s.strip().lower() == "true" for s in args.ab_clip.split(",")]
    modes = [m.strip() for m in args.ab_modes.split(",")]

    for i, (synth, real, ids) in enumerate(dataloader):
        if args.max_pairs is not None and args.max_pairs >= 0 and i >= args.max_pairs:
            break
        if ids[0] == "error":
            continue
        cond_batch = synth[0]
        real_batch = real[0]
        base_id = ids[0]
        for mode in modes:
            for sampler_opt in samplers:
                for clip_opt in clip_list:
                    run_dir = os.path.join(args.output_dir, f"{base_id}_{mode}_{sampler_opt}_clip{clip_opt}")
                    print(f"\n[AB-RUN] mode={mode}, sampler={sampler_opt}, clip={clip_opt} -> {run_dir}")
                    run_once(cond_batch, real_batch, base_id, mode=mode, sampler_override=sampler_opt, clip_override=clip_opt, out_root=run_dir)

    logger.log("Inference AB Done")


def create_argparser():
    defaults = model_and_diffusion_defaults()
    my_config = dict(
        training_mode="edm",
        generator="determ",
        num_samples=100,
        batch_size=1,
        sampler="heun",
        s_churn=0.0, s_tmin=0.0, s_tmax=float("inf"), s_noise=1.0,
        steps=100,
        seed=42,
        model_path="/home/tianyi/phd/Diff-SRG/Radar-Diffusion/diffusion_consistency_radar/train_results/rtpose_diffusion_v_norm_final/ema_0.9999_005000.pt",
        dataset_dir="/home/tianyi/phd/Diff-SRG/Diffusion_Model/Processed_32x32_RollingWindow_RTPOSE1/subject7",
        output_dir="/home/tianyi/phd/Diff-SRG/Diffusion_Model/inference_results_fixed",
        max_pairs=-1,
        clip_denoised=True,
        ab_modes="y,concat",
        ab_samplers="heun,euler",
        ab_clip="True,False",
        save_intermediate=False,
        intermediate_interval=100,
        image_size=32,
        num_channels=64,
        channel_mult="1,2,2,2",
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
