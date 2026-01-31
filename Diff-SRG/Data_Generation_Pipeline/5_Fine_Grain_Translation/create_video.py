import cv2
import os
import argparse
from natsort import natsorted

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--image_folder', type=str, default='/home/tianyi/phd/Diff-SRG/Data_Generation_Pipeline/5_Fine_Grain_Translation/visual_correct_RA')
    parser.add_argument('--output_video', type=str, default='./Radar_RA.mp4')
    parser.add_argument('--fps', type=int, default=5)
    parser.add_argument('--resize_width', type=int, default=640)
    parser.add_argument('--resize_height', type=int, default=480)
    return parser.parse_args()

def main():
    args = parse_args()
    image_files = [f for f in os.listdir(args.image_folder) if f.endswith('.png')]
    image_files = natsorted(image_files)  # 按自然顺序排序

    if not image_files:
        print("没有找到图像文件。")
        return

    first_frame = cv2.imread(os.path.join(args.image_folder, image_files[0]))
    frame_size = (args.resize_width, args.resize_height)

    out = cv2.VideoWriter(args.output_video, cv2.VideoWriter_fourcc(*'mp4v'), args.fps, frame_size)

    for img_name in image_files:
        img_path = os.path.join(args.image_folder, img_name)
        frame = cv2.imread(img_path)
        frame = cv2.resize(frame, frame_size)
        out.write(frame)

    out.release()
    print(f"视频已保存到：{args.output_video}")

if __name__ == "__main__":
    main()