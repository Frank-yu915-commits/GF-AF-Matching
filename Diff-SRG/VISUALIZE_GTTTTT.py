import numpy as np
import matplotlib.pyplot as plt
import os
import re
from scipy.ndimage import gaussian_filter

def generate_full_spectrogram(input_dir, output_path,output_npy_path):
    
    def get_num(f):
        nums = re.findall(r'\d+', f)
        return int(nums[-1]) if nums else 0

    files = [f for f in os.listdir(input_dir) if f.endswith('.npy')]
    files.sort(key=get_num)
    
    if not files:
        print("文件夹内没找到 .npy 文件")
        return

    print(f"正在处理 {len(files)} 个时间帧...")
    
    all_profiles = []

    for f in files:
        cube = np.load(os.path.join(input_dir, f), allow_pickle=True)

        cube_abs = np.abs(cube)
        
       
        profile = np.max(cube_abs, axis=(1, 2, 3))
        all_profiles.append(profile)

    
    spectrogram = np.column_stack(all_profiles)

   

    
    spectrogram_log = 20 * np.log10(spectrogram + 1e-6)

    
    spectrogram_final = gaussian_filter(spectrogram_log, sigma=0.8)


    np.save(output_npy_path, spectrogram_final)
    print(f"✅ Spectrogram data saved at: {output_npy_path}")
   
    plt.figure(figsize=(20, 8), dpi=200)
   
    plt.imshow(spectrogram_final, aspect='auto', cmap='magma', origin='lower',
               extent=[0, len(files), -2.0, 2.0]) 
    
    plt.axhline(y=0, color='white', linestyle='--', alpha=0.3)
    plt.title("30s Full Sequence Micro-Doppler Spectrogram (Projected from 4D Cubes)")
    plt.xlabel("Time (Frames)")
    plt.ylabel("Velocity (m/s)")
    plt.colorbar(label="Intensity (dB)")
    
    plt.savefig(output_path, bbox_inches='tight')
    plt.show()
    print(f"✅ 热图已保存至: {output_path}")


generate_full_spectrogram("/ExtraLargeDrive/tianyi/RT-Pose/sequences/235/radar/npy_DZYX_complex", "/home/tianyi/phd/Diff-SRG/GT_VIS/235.png", "/ExtraLargeDrive/tianyi/RT-Pose/subject10/235.npy")
