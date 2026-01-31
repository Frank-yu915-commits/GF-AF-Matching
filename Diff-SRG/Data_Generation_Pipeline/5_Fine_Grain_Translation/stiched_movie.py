import cv2
import numpy as np

def stack_videos_opencv(video_file_1, video_file_2, video_file_3, video_file_4, video_file_5, output_file, height=720):
    """
    使用 OpenCV 将两个视频并排合成。
    !!! 警告: 此方法会删除所有音轨 !!!
    """
    
    print("正在使用 OpenCV (无音频) 合成...")
    
    cap1 = cv2.VideoCapture(video_file_1)
    cap2 = cv2.VideoCapture(video_file_2)
    cap3 = cv2.VideoCapture(video_file_3)  # 仅用于获取帧率
    cap4 = cv2.VideoCapture(video_file_4)  # 仅用于获取帧率
    cap5 = cv2.VideoCapture(video_file_5)  # 仅用于获取帧率

    
    if not cap1.isOpened() or not cap2.isOpened():
        print("错误: 无法打开一个或两个视频文件。")
        return

    # 获取视频属性 (使用视频1的帧率)
    fps = cap1.get(cv2.CAP_PROP_FPS)
    
    # 确定输出尺寸
    width1 = int(cap1.get(cv2.CAP_PROP_FRAME_WIDTH) * (height / cap1.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    width2 = int(cap2.get(cv2.CAP_PROP_FRAME_WIDTH) * (height / cap2.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    width3 = int(cap3.get(cv2.CAP_PROP_FRAME_WIDTH) * (height / cap3.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    width4 = int(cap4.get(cv2.CAP_PROP_FRAME_WIDTH) * (height / cap4.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    width5 = int(cap5.get(cv2.CAP_PROP_FRAME_WIDTH) * (height / cap5.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    
    total_width = width1 + width2 + width3 + width4 + width5
    
    # 创建 VideoWriter 对象
    fourcc = cv2.VideoWriter_fourcc(*'mp4v') # 编码器
    writer = cv2.VideoWriter(output_file, fourcc, fps, (total_width, height))

    print(f"输出尺寸: ({total_width}, {height}) @ {fps:.2f} FPS")

    while True:
        ret1, frame1 = cap1.read()
        ret2, frame2 = cap2.read()
        ret3, frame3 = cap3.read()
        ret4, frame4 = cap4.read()
        ret5, frame5 = cap5.read()
        
        # 如果任一视频结束，则停止
        if not ret1 or not ret2 or not ret3 or not ret4 or not ret5:
            break
            
        # 调整帧大小
        frame1_resized = cv2.resize(frame1, (width1, height))
        frame2_resized = cv2.resize(frame2, (width2, height))
        frame3_resized = cv2.resize(frame3, (width3, height))
        frame4_resized = cv2.resize(frame4, (width4, height))
        frame5_resized = cv2.resize(frame5, (width5, height))
        
        # 水平堆叠
        stacked_frame = np.hstack((frame1_resized, frame2_resized, frame3_resized, frame4_resized, frame5_resized))

        
        # 写入帧
        writer.write(stacked_frame)

    # 释放资源
    cap1.release()
    cap2.release()
    writer.release()
    cv2.destroyAllWindows()
    print("OpenCV 合成完成 (无音频)。")

# --- 如何使用 ---
if __name__ == "__main__":
    video1 = "/home/tianyi/phd/Diff-SRG/Data_Generation_Pipeline/5_Fine_Grain_Translation/Radar_AE.mp4" 
    video2 = "/home/tianyi/phd/Diff-SRG/Data_Generation_Pipeline/5_Fine_Grain_Translation/Radar_RA.mp4"
    video3 = "/home/tianyi/phd/Diff-SRG/Data_Generation_Pipeline/5_Fine_Grain_Translation/Radar_RE.mp4"
    video4 = "/home/tianyi/phd/Diff-SRG/Data_Generation_Pipeline/5_Fine_Grain_Translation/lidar_visualization.mp4"
    video5 = "/home/tianyi/phd/Diff-SRG/Data_Generation_Pipeline/5_Fine_Grain_Translation/lidar_front_video.mp4"
    output_cv = "movie_seq101.mp4"
    
    # 注意: 这是方案一，拼接
    # stitch_videos_ffmpeg(video1, video2, "output_stitched.mp4")
    
    # 方案二，并排 (OpenCV)
    stack_videos_opencv(video1, video2, video3, video4, video5, output_cv, height=720)