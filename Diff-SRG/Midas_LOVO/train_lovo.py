#!/usr/bin/env python3
import json, sys, subprocess
from pathlib import Path

# 1. 根目录
ROOT = Path(__file__).parent.resolve()

# 2. 读 split
split_file = Path(sys.argv[1])
with open(split_file) as f:
    split = json.load(f)

# 3. 拼路径（全部转 str，避免 PosixPath 引号问题）
train_dir = str("/home/tianyi/phd/video_data/" + split["train"][0])   # 如脚本一次只能处理一个目录
test_dir  = str("/home/tianyi/phd/video_data/" + split["test"])
out_dir   = str(ROOT / "results" / split_file.stem)
Path(out_dir).mkdir(parents=True, exist_ok=True)

# 4. 构造命令
cmd = [
    "python",
    "/home/tianyi/phd/Diff-SRG/Data_Generation_Pipeline/4_Human_Reflection_Model/generateCourseDopplerDataBatch.py",
    "--input_folder",  train_dir,
    "--output_folder", out_dir,
    "--depth_folder",  test_dir
]

# 5. 运行
print("CMD:", " ".join(cmd))
subprocess.run(cmd, check=True)