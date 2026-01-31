import os, json, sys
from pathlib import Path 

root = Path(__file__).parent / "/home/tianyi/phd/video_data"
out_dir = Path(__file__).parent / "splits"
out_dir.mkdir(exist_ok=True)

videos= sorted([p.name for p in root.iterdir() if p.is_dir()])
for i, test_vid in enumerate(videos):
    train = [v for v in videos if v != test_vid]
    split = {"train": train, "test": test_vid}

    with open(out_dir / f"split_{i:04d}.json", "w") as f:
        json.dump(split, f)
        
    
print(f"[INFO] 已生成 {len(videos)} 份 split 文件到 {out_dir}")