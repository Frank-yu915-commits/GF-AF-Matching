import os
import numpy as np
import glob





def get_original_data(data):
    #Return the original dimension without slicing
    if data.ndim != 2:
        raise ValueError("Input data must be a 2D array.")
    
    return np.expand_dims(data, axis=0)  # Add a new dimension at the beginning [1, 64, 298]


    

def keep_original_dimension(data):
    if data is None or data.ndim != 2:
        return None
    
    h, w = data.shape

    # Keep original height, make width the longer axis for consistency.
    if h > w:
        data = data.T
    
    return data



def main():

    input_root_dir = "/ExtraLargeDrive/tianyi/RT-Pose"
    output_dir = "/home/tianyi/phd/Diff-SRG/Diffusion_Model/Midas_DKK_Processed_RAW_64x298_NO_SLICE_ALL/"

    subjects = ['subject1', 'subject2', 'subject3', 'subject4', 'subject5',  'subject7', 'subject8','subject9', 'subject10']

    if not os.path.exists(input_root_dir):
        print(f"Input root not found: {input_root_dir}")
        return

    for subj in subjects:
        
        subj_path = os.path.join(input_root_dir, subj)
        if not os.path.exists(subj_path):
            print(f"Subject path not found: {subj_path}")
            continue

        os.makedirs(os.path.join(output_dir, subj, 'real'), exist_ok=True)
        os.makedirs(os.path.join(output_dir, subj, 'synth'), exist_ok=True)

        print(f"Processing {subj}...")

        saved_count = 0
        skipped_shape = 0
        skipped_missing_synth = 0
        skipped_other = 0

        gt_files = [
            f for f in os.listdir(subj_path)
            if f.endswith('.npy') and os.path.splitext(f)[0].isdigit()
        ]

        for gt_file in gt_files:
            try:
                seq_id = os.path.splitext(gt_file)[0]
                

                synth_folder = os.path.join(subj_path, f"{seq_id}_seq_output")
                if not os.path.exists(synth_folder):
                    skipped_missing_synth += 1
                    continue
                
                search = os.path.join(synth_folder, "*synthDopplerData_FullHeatmap.npy")
                found = glob.glob(search)
                if not found:
                    skipped_missing_synth += 1
                    continue
                

                real_data = np.load(os.path.join(subj_path, gt_file), allow_pickle=True)
                synth_data = np.load(found[0], allow_pickle=True)

                if real_data.ndim == 3: real_data = np.mean(real_data, axis=0)
                if synth_data.ndim == 3: synth_data = np.squeeze(synth_data)


                if real_data.ndim != 2 or synth_data.ndim != 2:
                    skipped_shape += 1
                    continue

  
                real_data = keep_original_dimension(real_data)
                synth_data = keep_original_dimension(synth_data)
                if real_data is None or synth_data is None:
                    skipped_shape += 1
                    continue

                # Save one full-size patch per sequence: [1, H, W]
                real_patch = get_original_data(real_data)
                synth_patch = get_original_data(synth_data)

                np.save(
                    os.path.join(output_dir, subj, 'real', f"{subj}_{seq_id}_real.npy"),
                    real_patch
                )
                np.save(
                    os.path.join(output_dir, subj, 'synth', f"{subj}_{seq_id}_synth.npy"),
                    synth_patch
                )
                saved_count += 1

            except Exception as e:
                print(f"Error processing {gt_file}: {e}")
                skipped_other += 1
                continue

        print(f"Finished processing {subj}. Saved: {saved_count}, Skipped (shape): {skipped_shape}, Skipped (missing synth): {skipped_missing_synth}, Skipped (other): {skipped_other}")

    

if __name__ == "__main__":
    main()