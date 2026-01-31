import numpy as np 


data = np.load('/ExtraLargeDrive/tianyi/RT-Pose/subject8/177_seq_output/_synthDopplerData_FullHeatmap.npy')
recon_data = np.load('/ExtraLargeDrive/tianyi/RT-Pose/subject8/177_seq_output/_reconstructed_s1.npy')
recon_data_conv = np.load('/ExtraLargeDrive/tianyi/RT-Pose/subject8/177_seq_output/reconstructed_convolutions_val1.npy')
gt_data = np.load('/ExtraLargeDrive/tianyi/RT-Pose/subject8/177_seq_output/gt_seq_177_raw.npy')
print("Data shape:", data.shape)  # 输出数据的形状
print("Reconstructed Data shape:", recon_data.shape)  # 输出重构数据的形状
print("Reconstructed Convolution Data shape:", recon_data_conv.shape)  # 输出重构卷积数据的形状
print("Ground Truth Data shape:", gt_data.shape)  # 输出真实数据的形状