import cv2
import os
from natsort import natsorted  # 自动按数字排序文件名

# 设置参数
image_folder = '/ExtraLargeDrive/tianyi/RT-Pose/sequences/181/camera/left'  # 图片所在文件夹
output_video = 'GT_VIDEO_SEQUENCE_S9_181.mp4'         # 输出视频文件名
fps = 10                                      # 帧率（每秒几张图）

# 获取所有图片并排序
images = [img for img in os.listdir(image_folder) if img.endswith('.png')]
images = natsorted(images)  # 按数字顺序排序

# 读取第一张图确定尺寸
first_frame = cv2.imread(os.path.join(image_folder, images[0]))
height, width, layers = first_frame.shape

# 创建视频写入器
fourcc = cv2.VideoWriter_fourcc(*'mp4v')  # 编码格式
video = cv2.VideoWriter(output_video, fourcc, fps, (width, height))

# 写入每一帧
for image in images:
    frame = cv2.imread(os.path.join(image_folder, image))
    video.write(frame)

video.release()
print("✅ 视频已保存为:", output_video)