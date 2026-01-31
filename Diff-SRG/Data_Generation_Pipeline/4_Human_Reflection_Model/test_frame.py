import glob, os
folder = "/home/tianyi/phd/OSX/demo/output_frame_rtpose/frame_test/David"  # 换成你的
objs = sorted(glob.glob(os.path.join(folder, "*.obj")))
print("num_frames:", len(objs))