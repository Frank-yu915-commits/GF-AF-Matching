import cv2
import numpy as np
import sys


def combine_videos_side_by_side(video_path1, video_path2, output_path):
    cap1 = cv2.VideoCapture(video_path1)
    cap2 = cv2.VideoCapture(video_path2)

    if not cap1.isOpened():
        print(f"Error: Could not open video {video_path1}")
        return
    if not cap2.isOpened():
        print(f"Error: Could not open video {video_path2}")
        return

    fps1 = cap1.get(cv2.CAP_PROP_FPS)
    fps2 = cap2.get(cv2.CAP_PROP_FPS)
    fps = min(fps1, fps2)

    try:
        width1 = int(cap1.get(cv2.CAP_PROP_FRAME_WIDTH))
        height1 = int(cap1.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps1 = cap1.get(cv2.CAP_PROP_FPS)
        
        # 获取 video2 的原始尺寸
        width2 = int(cap2.get(cv2.CAP_PROP_FRAME_WIDTH))
        height2 = int(cap2.get(cv2.CAP_PROP_FRAME_HEIGHT))
    except Exception as e:
        print(f"读取视频属性时出错: {e}")
        cap1.release()
        cap2.release()
        return

    
    if height1 == 0 or fps1 == 0 or height2 ==0:
        print("Error! 视频属性无效。")

        cap1.release()
        cap2.release()
        return

    print(f"视频1 (基准): {width1}x{height1} @ {fps1:.2f} FPS")
    print(f"视频2 (原始): {width2}x{height2}")

    target_height = height1
    aspect_ratio2 = width2 / height2
    target_width2 = int(target_height * aspect_ratio2)


    print(f"调整视频2尺寸为: {target_width2}x{target_height}")

    print(f"视频2 (调整后): {target_width2}x{target_height}")

    # 4. 计算输出视频的尺寸
    output_width = width1 + target_width2
    output_height = height1

    print(f"输出视频尺寸: {output_width}x{output_height}")

    # 5. 设置 VideoWriter
    # 使用 'mp4v' 编码器来输出 .mp4 文件
    fourcc = cv2.VideoWriter_fourcc(*'mp4v') 
    out = cv2.VideoWriter(output_path, fourcc, fps1, (output_width, output_height))

    if not out.isOpened():
        print(f"错误: 无法创建输出文件 {output_path}")
        cap1.release()
        cap2.release()
        return

    # 6. 逐帧处理
    frame_count = 0
    while True:
        # 读取两路视频流
        ret1, frame1 = cap1.read()
        ret2, frame2 = cap2.read()

        # 如果任何一个视频结束，就停止循环
        # 这意味着输出视频的长度 = 较短视频的长度
        if not ret1 or not ret2:
            print("一个视频已结束。停止处理。")
            break

        # 调整 video2 的帧大小
        # 检查是否真的需要调整大小，以避免不必要的计算
        if frame2.shape[0] != target_height or frame2.shape[1] != target_width2:
            frame2_resized = cv2.resize(frame2, (target_width2, target_height), interpolation=cv2.INTER_AREA)
        else:
            frame2_resized = frame2
            
        # 使用 numpy.hstack 水平拼接
        # [frame1, frame2_resized]
        combined_frame = np.hstack((frame1, frame2_resized))

        # 写入合并后的帧
        out.write(combined_frame)
        
        frame_count += 1
        if frame_count % 100 == 0:
            print(f"已处理 {frame_count} 帧...")

    # 7. 释放所有资源
    print(f"处理完成！总共 {frame_count} 帧。")
    print(f"输出文件已保存到: {output_path}")
    cap1.release()
    cap2.release()
    out.release()
    cv2.destroyAllWindows()



if __name__ == "__main__":
    

    video_file1 = "/home/tianyi/phd/lidar_visualization.mp4"
    video_file2 = "/home/tianyi/phd/lidar_vis.mp4"
    pic_file = "/home/tianyi/phd/smoothed_dopplr.png"

    output_file = "combined_output.mp4" # 你想要的输出文件名

    combine_videos_side_by_side(video_file1, video_file2, output_file)

