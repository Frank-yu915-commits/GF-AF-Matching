import os
import os.path as osp
import glob
import subprocess

def video_to_images(vid_file, img_folder=None):
    """
    把单个视频拆成 png 帧。
    :param vid_file: 输入视频完整路径
    :param img_folder: 输出帧目录；如果为 None，则放在默认位置
    :return: 输出帧目录
    """
    if img_folder is None:
        img_folder = osp.join('/home/tianyi/real_image_data',
                              osp.basename(vid_file).replace('.', '_'))

    os.makedirs(img_folder, exist_ok=True)

    cmd = [
        'ffmpeg', '-i', vid_file,
        '-f', 'image2',
        '-v', 'error',
        f'{img_folder}/%06d.png'
    ]
    print(f'Running: {" ".join(cmd)}')
    subprocess.run(cmd, check=True)
    print(f'Done => {img_folder}')
    return img_folder


def run():
    vid_dir = "/home/tianyi/phd/video_data/zzh/0/01"
    video_list = glob.glob(osp.join(vid_dir, '*.mp4'))
    if not video_list:
        print(f'No .mp4 found under {vid_dir}')
        return

    for vid_path in video_list:
        forename = osp.splitext(osp.basename(vid_path))[0]
        out_dir = osp.join(vid_dir, 'images', forename)
        video_to_images(vid_path, out_dir)


if __name__ == '__main__':
    run()




