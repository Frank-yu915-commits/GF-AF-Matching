"""
LoSo Inference and Evaluation Script
Runs inference on each held-out subject using the model trained on all other subjects.
"""

import os
import argparse
import numpy as np
import torch as th
import torch.nn.functional as F
from pathlib import Path
from PIL import Image

from cm import dist_util, logger
from cm.script_util_cond import (
    model_and_diffusion_defaults,
    create_model_and_diffusion,
    args_to_dict,
)
import json


def load_subject_test_data(data_dir, subject_name):
    """Load synth and real data for a single subject."""
    subj_real_dir = os.path.join(data_dir, subject_name, 'real')
    subj_synth_dir = os.path.join(data_dir, subject_name, 'synth')

    if not os.path.exists(subj_real_dir) or not os.path.exists(subj_synth_dir):
        print(f"Skipping {subject_name}, path does not exist.")
        return None, None

    real_files = sorted([f for f in os.listdir(subj_real_dir) if f.endswith('_real.npy')])

    synth_data = []
    real_data = []

    for real_file in real_files:
        synth_file = real_file.replace('_real.npy', '_synth.npy')
        real_path = os.path.join(subj_real_dir, real_file)
        synth_path = os.path.join(subj_synth_dir, synth_file)

        if not os.path.exists(synth_path):
            continue

        r_data = np.load(real_path)
        s_data = np.load(synth_path)

        if r_data.ndim != 3 or s_data.ndim != 3:
            continue

        if r_data.shape[1] != 32 or r_data.shape[2] != 32:
            continue

        if r_data.shape[0] != s_data.shape[0]:
            min_len = min(len(r_data), len(s_data))
            r_data = r_data[:min_len]
            s_data = s_data[:min_len]

        if len(r_data) == 0:
            continue

        synth_data.append(s_data)
        real_data.append(r_data)

    if not synth_data:
        return None, None

    return np.concatenate(synth_data, axis=0), np.concatenate(real_data, axis=0)


def normalize_data(data, data_min, data_max):
    """Normalize data to [-1, 1]."""
    normalized = (data - data_min) / (data_max - data_min + 1e-8)
    normalized = normalized * 2 - 1
    return normalized


def denormalize_data(data_norm, data_min, data_max):
    """Denormalize data from [-1, 1]."""
    data = (data_norm + 1) / 2 * (data_max - data_min) + data_min
    return data


def save_image(arr, path):
    """Save a single 32x32 array as PNG."""
    # Normalize to [0, 255]
    arr_normalized = ((arr - arr.min()) / (arr.max() - arr.min() + 1e-8) * 255).astype(np.uint8)
    img = Image.fromarray(arr_normalized, mode='L')
    img.save(path)


def run_loso_inference(args):
    """Run inference on specified test subject using models from all LoSo folds.
    
    This evaluates how well models trained on different fold combinations
    generalize to a held-out test subject.
    """
    
    # If no test_subject specified, default to subject8
    test_subject = args.test_subject if hasattr(args, 'test_subject') and args.test_subject else 'subject8'
    print(f"\n{'='*70}")
    print(f"Testing on: {test_subject}")
    print(f"Will load models from all folds and evaluate on {test_subject} data")
    print(f"{'='*70}\n")
    
    # Auto-detect fold directories from checkpoint_dir
    # Fold directories follow the pattern: fold_X_exclude_subjectY
    fold_dirs = sorted([d for d in os.listdir(args.checkpoint_dir) 
                        if d.startswith('fold_') and os.path.isdir(os.path.join(args.checkpoint_dir, d))])
    
    if not fold_dirs:
        print(f"ERROR: No fold directories found in {args.checkpoint_dir}")
        return
    
    print(f"Found {len(fold_dirs)} fold directories:")
    for fd in fold_dirs:
        print(f"  - {fd}")
    print()
    
    # Summary statistics: {fold_name: metrics}
    all_fold_metrics = {}
    
    for fold_idx, fold_dir in enumerate(fold_dirs):
        print(f"\n{'='*70}")
        print(f"Fold {fold_idx + 1}/{len(fold_dirs)}: Testing with {fold_dir}")
        print(f"Evaluating on {test_subject}")
        print(f"{'='*70}\n")
        
        # Locate model checkpoint for this fold
        model_dir = os.path.join(args.checkpoint_dir, fold_dir)
        if not os.path.exists(model_dir):
            print(f"WARNING: Model directory not found: {model_dir}")
            print(f"Skipping fold {fold_idx}")
            continue
        
        # Find best checkpoint (usually the last one, but EMA weights if available)
        ckpt_files = sorted([f for f in os.listdir(model_dir) if f.endswith('.pt')])
        if not ckpt_files:
            print(f"WARNING: No checkpoints found in {model_dir}")
            continue
        
        ckpt_path = os.path.join(model_dir, ckpt_files[6])  # Last checkpoint
        print(f"Loading checkpoint: {ckpt_path}")
        
        # Create model
        model, diffusion = create_model_and_diffusion(
            **args_to_dict(args, model_and_diffusion_defaults().keys())
        )
        
        # Load checkpoint
        state_dict = th.load(ckpt_path, map_location='cpu')
        
        # Handle different checkpoint formats
        if 'model' in state_dict:
            model_state = state_dict['model']
        elif 'ema' in state_dict:
            model_state = state_dict['ema']
        else:
            model_state = state_dict
        
        # Remove 'module.' prefix if present (from DistributedDataParallel)
        if all(k.startswith('module.') for k in model_state.keys()):
            model_state = {k.replace('module.', '', 1): v for k, v in model_state.items()}
        
        model.load_state_dict(model_state)
        model = model.to(dist_util.dev())
        model.eval()
        
        # Load test data
        print(f"Loading test data for {test_subject}...")
        synth_test, real_test = load_subject_test_data(args.dataset_dir, test_subject)
        
        if synth_test is None:
            print(f"ERROR: No test data found for {test_subject}")
            continue
        
        print(f"Test set: {synth_test.shape[0]} samples")
        
        # Normalize test data
        synth_min, synth_max = synth_test.min(), synth_test.max()
        real_min, real_max = real_test.min(), real_test.max()
        
        synth_norm = normalize_data(synth_test, synth_min, synth_max)
        real_norm = normalize_data(real_test, real_min, real_max)
        
        # Create output directory for this fold
        output_dir = os.path.join(args.output_dir, f"{fold_dir}_test_{test_subject}")
        os.makedirs(output_dir, exist_ok=True)
        
        # Run inference on a subset of samples
        num_samples = min(args.num_samples, synth_norm.shape[0])
        fold_metrics = {
            'fold_dir': fold_dir,
            'test_subject': test_subject,
            'num_samples': num_samples,
            'mae': [],
            'mse': [],
        }
        
        print(f"Running inference on {num_samples} samples...")
        
        for idx in range(num_samples):
            if (idx + 1) % max(1, num_samples // 5) == 0 or idx == 0:
                print(f"  Processing sample {idx + 1}/{num_samples}")
            
            cond = th.tensor(synth_norm[idx:idx+1], dtype=th.float32).unsqueeze(0).to(dist_util.dev())
            real_gt = th.tensor(real_norm[idx:idx+1], dtype=th.float32).unsqueeze(0).to(dist_util.dev())
            
            # Simple model forward pass (deterministic evaluation)
            with th.no_grad():
                # Add timestep t (use t=0 for single forward pass)
                t = th.zeros(1, dtype=th.long).to(dist_util.dev())
                noise = th.randn_like(cond)
                
                # Get model output
                output = model(th.cat([cond, noise], dim=1), t, y=cond)
                
            # Compute metrics
            mae = th.abs(output - real_gt).mean().item()
            mse = F.mse_loss(output, real_gt).item()
            
            fold_metrics['mae'].append(mae)
            fold_metrics['mse'].append(mse)
            
            # Save visualization
            output_denorm = denormalize_data(output[0, 0].cpu().numpy(), real_min, real_max)
            real_denorm = denormalize_data(real_gt[0, 0].cpu().numpy(), real_min, real_max)
            
            if args.save_visualizations and idx < args.num_visualizations:
                vis_dir = os.path.join(output_dir, 'visualizations')
                os.makedirs(vis_dir, exist_ok=True)
                
                save_image(output_denorm, os.path.join(vis_dir, f"sample_{idx:04d}_output.png"))
                save_image(real_denorm, os.path.join(vis_dir, f"sample_{idx:04d}_real.png"))
                if idx == 0:
                    cond_denorm = denormalize_data(cond[0, 0].cpu().numpy(), synth_min, synth_max)
                    save_image(cond_denorm, os.path.join(vis_dir, f"sample_{idx:04d}_cond.png"))
        
        # Compute average metrics
        avg_mae = np.mean(fold_metrics['mae'])
        avg_mse = np.mean(fold_metrics['mse'])
        
        print(f"\n{fold_dir} Results on {test_subject}:")
        print(f"  MAE:  {avg_mae:.4f}")
        print(f"  MSE:  {avg_mse:.4f}")
        
        fold_metrics['avg_mae'] = float(avg_mae)
        fold_metrics['avg_mse'] = float(avg_mse)
        
        # Save metrics
        metrics_path = os.path.join(output_dir, 'metrics.json')
        with open(metrics_path, 'w') as f:
            json.dump(fold_metrics, f, indent=2)
        
        all_fold_metrics[fold_dir] = {
            'mae': float(avg_mae),
            'mse': float(avg_mse),
        }
    
    # Save overall summary
    summary_path = os.path.join(args.output_dir, f'loso_summary_test_{test_subject}.json')
    with open(summary_path, 'w') as f:
        json.dump(all_fold_metrics, f, indent=2)
    
    print(f"\n{'='*70}")
    print("LoSo Cross-Fold Evaluation Complete!")
    print(f"{'='*70}")
    print(f"Test subject: {test_subject}")
    print(f"Results saved to: {args.output_dir}")
    print(f"Summary: {summary_path}")
    
    # Print summary
    print(f"\nCross-Fold Performance Summary (test on {test_subject}):")
    for fold_name, metrics in all_fold_metrics.items():
        print(f"  {fold_name}: MAE={metrics['mae']:.4f}, MSE={metrics['mse']:.4f}")
    
    if all_fold_metrics:
        avg_mae_all = np.mean([m['mae'] for m in all_fold_metrics.values()])
        avg_mse_all = np.mean([m['mse'] for m in all_fold_metrics.values()])
        print(f"\nOverall Average Across All Folds: MAE={avg_mae_all:.4f}, MSE={avg_mse_all:.4f}")


def create_argparser():
    # Get library defaults first
    defaults = model_and_diffusion_defaults()
    
    # Then override with our task-specific parameters
    task_overrides = dict(
        test_subject='subject8',  # 指定测试主体（默认 subject8）
        in_ch=2,
        out_ch=1,
        num_channels=64,  # Match training configuration
        checkpoint_dir='/home/tianyi/phd/Diff-SRG/Radar-Diffusion/diffusion_consistency_radar/train_results/rtpose_diffusion_loso',
        output_dir='./eval_results/rtpose_diffusion_loso',
        dataset_dir='/home/tianyi/phd/Diff-SRG/Diffusion_Model/Processed_32x32_RollingWindow_RTPOSE1',
        num_samples=10,
        num_visualizations=3,
        save_visualizations=True,
    )
    defaults.update(task_overrides)
    
    parser = argparse.ArgumentParser()
    
    for k, v in defaults.items():
        if isinstance(v, bool):
            parser.add_argument(f'--{k}', type=bool, default=v)
        else:
            parser.add_argument(f'--{k}', type=type(v), default=v)
    
    return parser


if __name__ == "__main__":
    args = create_argparser().parse_args()
    run_loso_inference(args)
