import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
import matplotlib.pyplot as plt
import os
import glob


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
    def __init__(self, input_dim=32, output_dim=64, output_seq_len=298, d_model=256, nhead=8, num_layers=6, dim_feedforward=512):
        super().__init__()
        self.output_seq_len = output_seq_len
        self.embedding = nn.Linear(input_dim, d_model)
        self.pos_encoder = PositionalEncoding(d_model)
        encoder_layer = nn.TransformerEncoderLayer(d_model, nhead, dim_feedforward, batch_first=True)
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers)
        decoder_layer = nn.TransformerDecoderLayer(d_model, nhead, dim_feedforward, batch_first=True)
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers)
        self.output_layer = nn.Linear(d_model, output_dim)

    def forward(self, src):
        src_emb = self.embedding(src)
        src_emb = self.pos_encoder(src_emb)
        memory = self.encoder(src_emb)

        # Upsample the sequence from input_seq_len (32 freq) to output_seq_len (64 freq)
        tgt = F.interpolate(
            memory.transpose(1, 2),
            size=self.output_seq_len,
            mode='linear',
            align_corners=False
        ).transpose(1, 2)
        tgt = self.pos_encoder(tgt)
        output = self.decoder(tgt, memory)
        return self.output_layer(output)

class RadarDataset(Dataset):
    def __init__(self, coarse, fine):
        # coarse/fine shape: [N_sequences, Seq_Len, Features]
        assert len(coarse) == len(fine), f"Mismatch: Coarse ({len(coarse)}) vs Fine ({len(fine)})"
        self.coarse_data = coarse
        self.fine_data = fine

    def __len__(self):
        return len(self.coarse_data)

    def __getitem__(self, idx):
        coarse = torch.tensor(self.coarse_data[idx], dtype=torch.float32)
        fine = torch.tensor(self.fine_data[idx], dtype=torch.float32)
        return coarse, fine


ROOT_DIR = "/ExtraLargeDrive/tianyi/RT-Pose/"
INPUT_SEQ_LEN = 32
INPUT_FEATURES = 250
GT_SEQ_LEN = 64
GT_FEATURES = 298
DRY_RUN = os.getenv('DRY_RUN', '0') == '1'


def resample_time_axis(batch_data, target_time):
    """Resample (batch, freq, time) to target time length with linear interpolation."""
    if batch_data.shape[2] == target_time:
        return batch_data

    bsz, freq_bins, cur_t = batch_data.shape
    x_old = np.linspace(0.0, 1.0, cur_t, dtype=np.float32)
    x_new = np.linspace(0.0, 1.0, target_time, dtype=np.float32)
    out = np.empty((bsz, freq_bins, target_time), dtype=batch_data.dtype)

    for b in range(bsz):
        for f in range(freq_bins):
            out[b, f] = np.interp(x_new, x_old, batch_data[b, f])
    return out



def load_data_for_subjects(subject_ids, root_dir, input_seq_len, input_features, gt_seq_len, gt_features):
    all_gt_list = []
    all_synth_list = []
    
    print(f"\n>>> Loading data for subjects: {subject_ids}")

    for subj_id in subject_ids:
        # --- 1. Flexible subject folder lookup ---
        subj_name = f"subject{subj_id}"
        subj_dir = os.path.join(root_dir, subj_name)
        
        # Fallback to zero-padded naming
        if not os.path.exists(subj_dir):
            subj_name_pad = f"subject{int(subj_id):02d}"
            subj_dir_pad = os.path.join(root_dir, subj_name_pad)
            if os.path.exists(subj_dir_pad):
                subj_dir = subj_dir_pad
            else:
                print(f"  [Warning] Folder missing: {subj_dir}")
                continue
            
        sequence_dirs = [d for d in os.listdir(subj_dir) if os.path.isdir(os.path.join(subj_dir, d))]
        sequence_dirs.sort()

        print(f"  > Processing {os.path.basename(subj_dir)}: found {len(sequence_dirs)} folders")

        for seq_folder_name in sequence_dirs:
            seq_path = os.path.join(subj_dir, seq_folder_name)
            
            seq_id_pure = seq_folder_name.split('_')[0]
            
            # --- 3. Look for GT file ---
            gt_candidates = [
                f"{seq_id_pure}.npy",       
            ]
            
            gt_path = None

            for fname in gt_candidates:
                full_p = os.path.join(subj_dir, fname)
                if os.path.exists(full_p):
                    gt_path = full_p
                    break
            
            if gt_path is None:
                continue

            # --- 4. Look for Synth file ---
            import glob
            search_pattern_1 = os.path.join(seq_path, "*_FullHeatmap.npy")
            search_pattern_2 = os.path.join(seq_path, "human_0", "*_FullHeatmap.npy")
            
            synth_files = glob.glob(search_pattern_1)
            if not synth_files:
                synth_files = glob.glob(search_pattern_2)
            
            if not synth_files:
                continue

            synth_file_path = synth_files[0]

            # --- 5. Load data ---
            try:
                gt_data = np.load(gt_path)
                synth_data = np.load(synth_file_path)
            except Exception as e:
                print(f"    [Error] File corrupted: {e}")
                continue

            # --- 6. Data alignment and normalization ---
            # Handle GT dimension
            if gt_data.ndim == 4 and gt_data.shape[-1] == 2:
                gt_data = np.sqrt(gt_data[..., 0]**2 + gt_data[..., 1]**2)
            elif gt_data.ndim == 4 and gt_data.shape[-1] == 1:
                gt_data = gt_data.squeeze(-1)
            # Ensure GT uses (batch, freq, time) with freq=64
            if gt_data.ndim == 2:
                if gt_data.shape[0] == gt_seq_len:
                    gt_data = np.expand_dims(gt_data, axis=0)
                elif gt_data.shape[1] == gt_seq_len:
                    gt_data = np.expand_dims(gt_data.T, axis=0)
                else:
                    continue
            elif gt_data.ndim == 3:
                if gt_data.shape[1] == gt_seq_len:
                    pass
                elif gt_data.shape[2] == gt_seq_len:
                    gt_data = np.transpose(gt_data, (0, 2, 1))
                else:
                    continue
            else:
                continue

            # Ensure Synth uses (batch, freq, time) with freq=32
            if synth_data.ndim == 2:
                if synth_data.shape[0] == input_seq_len:
                    synth_data = np.expand_dims(synth_data, axis=0)
                elif synth_data.shape[1] == input_seq_len:
                    synth_data = np.expand_dims(synth_data.T, axis=0)
                else:
                    continue
            elif synth_data.ndim == 3:
                if synth_data.shape[1] == input_seq_len:
                    pass
                elif synth_data.shape[2] == input_seq_len:
                    synth_data = np.transpose(synth_data, (0, 2, 1))
                else:
                    continue
            else:
                continue

            # Batch size alignment
            min_batch = min(synth_data.shape[0], gt_data.shape[0])
            synth_data = synth_data[:min_batch]
            gt_data = gt_data[:min_batch]
            
            # GT time alignment to target length (298)
            # Time alignment with interpolation (avoid zero-padding that destroys dynamics)
            gt_data = resample_time_axis(gt_data, gt_features)
            synth_data = resample_time_axis(synth_data, input_features)

            all_synth_list.append(synth_data)
            all_gt_list.append(gt_data)

    if not all_gt_list:
        print("  [Error] No valid data found.")
        return np.array([]), np.array([])
    
    print(f"  > Success! Total sequences loaded: {len(all_gt_list)}")
    print(f"    Synth shape before transpose: {all_synth_list[0].shape}, GT shape before transpose: {all_gt_list[0].shape}")
    
    synth_concat = np.concatenate(all_synth_list, axis=0)  # (N, 32, 250)
    gt_concat = np.concatenate(all_gt_list, axis=0)  # (N, 64, 298)
    
    # Transpose from (batch, freq, time) to (batch, time, freq)
    # (N, 32, 250) → (N, 250, 32)
    # (N, 64, 298) → (N, 298, 64)
    synth_concat = np.transpose(synth_concat, (0, 2, 1))
    gt_concat = np.transpose(gt_concat, (0, 2, 1))
    
    print(f"    Synth shape after transpose: {synth_concat.shape}, GT shape after transpose: {gt_concat.shape}")
    return synth_concat, gt_concat


# ==========================================
# LOSO Configuration
# ==========================================
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {device}")

ALL_SUBJECTS = [1, 2, 3, 4, 5, 7, 9]
RUN_SUBJECTS = [1, 2, 3, 4, 5, 7, 9]
BATCH_SIZE = 32
LEARNING_RATE = 5e-5
NUM_EPOCHS = 5500
PATIENCE = 30
VAL_INTERVAL = 10
GRAD_CLIP_NORM = 1.0
TEMP_LOSS_WEIGHT = 1.6
STD_RATIO_WEIGHT = 1.2
STD_RATIO_TARGET = 1.0
MIN_EPOCHS_BEFORE_STOP = 800
MIN_RATIO_FOR_STOP = 0.70
LR_SCHED_FACTOR = 0.7
LR_SCHED_PATIENCE = 60
MIN_LR = 1e-5
RATIO_LR_GATE = 0.50
TEMP_WEIGHT_MIN = 1.0
TEMP_WEIGHT_MAX = 3.0
TEMP_WEIGHT_UP_FACTOR = 1.15
TEMP_WEIGHT_DOWN_FACTOR = 0.95
RATIO_DROP_TOL = 0.12
RATIO_DROP_PATIENCE = 8

print(f"LOSO training with {len(RUN_SUBJECTS)} folds")
print(f"Device: {device}, Batch size: {BATCH_SIZE}")
print(
    f"Learning rate: {LEARNING_RATE}, Epochs: {NUM_EPOCHS}, Grad clip: {GRAD_CLIP_NORM}, "
    f"Temp loss weight: {TEMP_LOSS_WEIGHT}, Std ratio weight: {STD_RATIO_WEIGHT}"
)
print(
    f"Early-stop gate: min_epoch={MIN_EPOCHS_BEFORE_STOP}, min_time_std_ratio={MIN_RATIO_FOR_STOP}"
)
print(
    f"Scheduler: factor={LR_SCHED_FACTOR}, patience={LR_SCHED_PATIENCE}, min_lr={MIN_LR}"
)
print(
    f"Adaptive temp weight: [{TEMP_WEIGHT_MIN}, {TEMP_WEIGHT_MAX}], "
    f"up={TEMP_WEIGHT_UP_FACTOR}, down={TEMP_WEIGHT_DOWN_FACTOR}, lr_gate_ratio={RATIO_LR_GATE}"
)
print(
    f"Ratio-collapse guard: drop_tol={RATIO_DROP_TOL}, drop_patience={RATIO_DROP_PATIENCE}"
)

for fold_idx, val_sub_id in enumerate(RUN_SUBJECTS):
    print(f"\n" + "="*40)
    print(f"  FOLD {fold_idx+1}/{len(RUN_SUBJECTS)}: Leave Subject {val_sub_id} Out")
    print(f"  Validation Subject: {val_sub_id}")
    
    # --- 1. Dynamic data split ---
    train_subs = [s for s in ALL_SUBJECTS if s != val_sub_id]
    val_subs = [val_sub_id]
    
    print(f"  Training Subjects: {train_subs}")
    print(f"  Validation Subjects: {val_subs}")
    
    # --- 2. Load data ---
    train_synth, train_gt = load_data_for_subjects(
        train_subs, ROOT_DIR, INPUT_SEQ_LEN, INPUT_FEATURES, GT_SEQ_LEN, GT_FEATURES
    )
    val_synth, val_gt = load_data_for_subjects(
        val_subs, ROOT_DIR, INPUT_SEQ_LEN, INPUT_FEATURES, GT_SEQ_LEN, GT_FEATURES
    )
    
    if len(train_synth) == 0 or len(val_synth) == 0:
        print(f"  [Error] Data missing for fold {fold_idx+1}. Skipping...")
        continue

    # --- Data normalization using TRAINING SET statistics ---
    train_synth_mean = train_synth.mean()
    train_synth_std = train_synth.std() + 1e-6
    train_gt_mean = train_gt.mean()
    train_gt_std = train_gt.std() + 1e-6
    
    # Normalize data
    train_synth_norm = (train_synth - train_synth_mean) / train_synth_std
    train_gt_norm = (train_gt - train_gt_mean) / train_gt_std
    val_synth_norm = (val_synth - train_synth_mean) / train_synth_std  # Use train stats
    val_gt_norm = (val_gt - train_gt_mean) / train_gt_std

    print(f"  >> Data Normalization:")
    print(f"     Train Synth: mean={train_synth_mean:.4f}, std={train_synth_std:.4f}")
    print(f"     Train GT: mean={train_gt_mean:.4f}, std={train_gt_std:.4f}")
    print(f"     Val Synth (normalized): mean={val_synth_norm.mean():.4f}, std={val_synth_norm.std():.4f}")
    
    # Save normalization parameters for prediction
    norm_params = {
        'train_synth_mean': train_synth_mean,
        'train_synth_std': train_synth_std,
        'train_gt_mean': train_gt_mean,
        'train_gt_std': train_gt_std
    }
    norm_params_file = f"normalization_params_subject_{val_sub_id}.npy"
    np.save(norm_params_file, norm_params)
    print(f"  >> Saved normalization params to {norm_params_file}")
    
    # Create DataLoader
    train_dataset = RadarDataset(train_synth_norm, train_gt_norm)
    val_dataset = RadarDataset(val_synth_norm, val_gt_norm)
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
    
    print(f"  >> DataLoader created: train={len(train_loader)} batches, val={len(val_loader)} batches")
    
    # --- 3. Initialize model ---
    # After transpose: data is (batch, time, freq)
    # Synth: (batch, 250, 32) - input_dim should be 32 (freq), seq_len implicitly 250
    # GT: (batch, 298, 64) - output_dim should be 64 (freq), output_seq_len should be 298
    model = TransformerAutoencoder(
        input_dim=INPUT_SEQ_LEN,      # 32 (synth freq bins)
        output_dim=GT_SEQ_LEN,         # 64 (GT freq bins)
        output_seq_len=GT_FEATURES,    # 298 (GT time frames)
        d_model=256,
        nhead=8,
        num_layers=6,
        dim_feedforward=512
    ).to(device)
    
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    criterion = nn.MSELoss()
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode='min',
        factor=LR_SCHED_FACTOR,
        patience=LR_SCHED_PATIENCE,
        min_lr=MIN_LR
    )
    
    # --- 4. Training loop ---
    best_val_loss = float('inf')
    best_dynamic_score = float('inf')
    best_dynamic_epoch = -1
    best_dynamic_ratio = 0.0
    best_ratio_epoch = -1
    best_ratio_seen = 0.0
    ratio_drop_counter = 0
    patience_counter = 0
    temp_loss_weight_current = TEMP_LOSS_WEIGHT
    train_losses = []
    val_losses = []
    
    print(f"  >> Starting training...")
    for epoch in range(NUM_EPOCHS):
        # Train
        model.train()
        train_loss = 0.0
        train_mse_loss = 0.0
        train_temp_loss = 0.0
        for coarse, fine in train_loader:
            coarse = coarse.to(device)
            fine = fine.to(device)
            
            optimizer.zero_grad()
            output = model(coarse)
            mse_loss = criterion(output, fine)
            pred_dt = output[:, 1:, :] - output[:, :-1, :]
            gt_dt = fine[:, 1:, :] - fine[:, :-1, :]
            temp_loss = criterion(pred_dt, gt_dt)
            loss = mse_loss + temp_loss_weight_current * temp_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP_NORM)
            optimizer.step()
            
            train_loss += loss.item()
            train_mse_loss += mse_loss.item()
            train_temp_loss += temp_loss.item()
        
        train_loss /= len(train_loader)
        train_mse_loss /= len(train_loader)
        train_temp_loss /= len(train_loader)
        train_losses.append(train_loss)
        
        # Validation
        if (epoch + 1) % VAL_INTERVAL == 0:
            model.eval()
            val_loss = 0.0
            val_mse_loss = 0.0
            val_temp_loss = 0.0
            val_out_std_time = 0.0
            val_out_std_freq = 0.0
            val_gt_std_time = 0.0
            val_gt_std_freq = 0.0
            val_batch_count = 0
            with torch.no_grad():
                for coarse, fine in val_loader:
                    coarse = coarse.to(device)
                    fine = fine.to(device)
                    
                    output = model(coarse)
                    mse_loss = criterion(output, fine)
                    pred_dt = output[:, 1:, :] - output[:, :-1, :]
                    gt_dt = fine[:, 1:, :] - fine[:, :-1, :]
                    temp_loss = criterion(pred_dt, gt_dt)
                    loss = mse_loss + temp_loss_weight_current * temp_loss
                    val_loss += loss.item()
                    val_mse_loss += mse_loss.item()
                    val_temp_loss += temp_loss.item()

                    # output/fine shape: (batch, time, freq)
                    val_out_std_time += float(output.std(dim=1).mean().item())
                    val_out_std_freq += float(output.std(dim=2).mean().item())
                    val_gt_std_time += float(fine.std(dim=1).mean().item())
                    val_gt_std_freq += float(fine.std(dim=2).mean().item())
                    val_batch_count += 1
            
            val_loss /= len(val_loader)
            val_mse_loss /= len(val_loader)
            val_temp_loss /= len(val_loader)
            val_losses.append(val_loss)

            if val_batch_count > 0:
                val_out_std_time /= val_batch_count
                val_out_std_freq /= val_batch_count
                val_gt_std_time /= val_batch_count
                val_gt_std_freq /= val_batch_count
            
            if (epoch + 1) % 100 == 0:
                current_lr = optimizer.param_groups[0]['lr']
                std_ratio_time = val_out_std_time / (val_gt_std_time + 1e-8)
                print(
                    f"    Epoch {epoch+1}/{NUM_EPOCHS}: "
                    f"train_loss={train_loss:.6f} (mse={train_mse_loss:.6f}, temp={train_temp_loss:.6f}), "
                    f"val_loss={val_loss:.6f} (mse={val_mse_loss:.6f}, temp={val_temp_loss:.6f}), lr={current_lr:.2e}, "
                    f"out_std_time={val_out_std_time:.4f}, out_std_freq={val_out_std_freq:.4f}, "
                    f"gt_std_time={val_gt_std_time:.4f}, gt_std_freq={val_gt_std_freq:.4f}, "
                    f"time_std_ratio={std_ratio_time:.3f}, best_ratio={best_ratio_seen:.3f}, "
                    f"temp_w={temp_loss_weight_current:.3f}"
                )

            std_ratio_time = val_out_std_time / (val_gt_std_time + 1e-8)
            dynamic_score = val_loss + STD_RATIO_WEIGHT * abs(STD_RATIO_TARGET - std_ratio_time)

            # Fold-adaptive temporal constraint: push harder when temporal dynamics collapse.
            if std_ratio_time < 0.45:
                temp_loss_weight_current = min(TEMP_WEIGHT_MAX, temp_loss_weight_current * TEMP_WEIGHT_UP_FACTOR)
            elif std_ratio_time > 0.80:
                temp_loss_weight_current = max(TEMP_WEIGHT_MIN, temp_loss_weight_current * TEMP_WEIGHT_DOWN_FACTOR)

            # Avoid decaying LR too early when temporal dynamics are still poor.
            if std_ratio_time >= RATIO_LR_GATE:
                scheduler.step(dynamic_score)
            
            # Save model by pure validation loss (legacy)
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                # Save best-by-loss model
                best_model_path = f"TRANS_EXPAND_leave_{val_sub_id}_DIMENSION_CORRECT.pth"
                torch.save(model.state_dict(), best_model_path)

            # Save model by dynamic-aware score (recommended for visualization quality)
            if dynamic_score < best_dynamic_score:
                best_dynamic_score = dynamic_score
                best_dynamic_epoch = epoch + 1
                best_dynamic_ratio = std_ratio_time
                patience_counter = 0
                dynamic_model_path = f"TRANS_EXPAND_leave_{val_sub_id}_DYNAMIC_BEST.pth"
                torch.save(model.state_dict(), dynamic_model_path)
            else:
                patience_counter += 1

            # If temporal dynamics still improve, keep training and save dedicated ratio-best checkpoint.
            if std_ratio_time > best_ratio_seen + 1e-4:
                best_ratio_seen = std_ratio_time
                best_ratio_epoch = epoch + 1
                patience_counter = 0
                ratio_drop_counter = 0
                ratio_model_path = f"TRANS_EXPAND_leave_{val_sub_id}_RATIO_BEST.pth"
                torch.save(model.state_dict(), ratio_model_path)
            elif best_ratio_seen >= MIN_RATIO_FOR_STOP and std_ratio_time < (best_ratio_seen - RATIO_DROP_TOL):
                ratio_drop_counter += 1
            else:
                ratio_drop_counter = max(0, ratio_drop_counter - 1)

            # Guard early stopping until model reaches sufficient dynamic behavior.
            can_early_stop = (epoch + 1) >= MIN_EPOCHS_BEFORE_STOP and best_ratio_seen >= MIN_RATIO_FOR_STOP
            if can_early_stop and patience_counter >= PATIENCE:
                print(f"    Early stopping at epoch {epoch+1}")
                break

            # Stop when model has clearly collapsed from its best temporal dynamics.
            if best_ratio_seen >= MIN_RATIO_FOR_STOP and ratio_drop_counter >= RATIO_DROP_PATIENCE:
                print(
                    f"    Ratio collapse stop at epoch {epoch+1}: "
                    f"current_ratio={std_ratio_time:.3f}, best_ratio={best_ratio_seen:.3f}"
                )
                break
    
    # --- 5. Plot training curves ---
    plt.figure(figsize=(10, 6))
    plt.plot(train_losses, label='Train Loss', marker='o', markersize=2)
    # Align validation losses to the validation intervals
    val_epochs = [(i+1) * VAL_INTERVAL for i in range(len(val_losses))]
    plt.plot(val_epochs, val_losses, label='Val Loss', marker='s', markersize=2)
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title(f'Fold {fold_idx+1}: Leave Subject {val_sub_id} Out')
    plt.legend()
    plt.grid()
    loss_plot_path = f"training_loss_fold_{val_sub_id}.png"
    plt.savefig(loss_plot_path)
    plt.close()
    print(f"  >> Saved training curve to {loss_plot_path}")
    
    print(
        f"  >> FOLD {fold_idx+1} Complete! Best val loss: {best_val_loss:.6f}, "
        f"Best dynamic score: {best_dynamic_score:.6f} (epoch={best_dynamic_epoch}, ratio={best_dynamic_ratio:.3f}), "
        f"Best ratio: {best_ratio_seen:.3f} (epoch={best_ratio_epoch})"
    )

print("\n" + "="*40)
print("LOSO training completed!")
