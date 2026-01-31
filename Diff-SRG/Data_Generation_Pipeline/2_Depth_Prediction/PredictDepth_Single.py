import torch
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

# 1️⃣ 加载模型
midas = torch.hub.load("intel-isl/MiDaS", "DPT_Large")
midas.eval()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
midas.to(device)

# 2️⃣ 加载预处理
midas_transforms = torch.hub.load("intel-isl/MiDaS", "transforms")
transform = midas_transforms.dpt_transform  # 可改成 small_transform / dpt_transform

# 3️⃣ 载入图像
img_path = "/home/tianyi/phd/Diff-SRG/Data_Generation_Pipeline/human_1/human_0/frame_000.png"
img = Image.open(img_path)
img = np.array(img)  # ✅ 转 numpy 数组

# 4️⃣ 预测深度
input_batch = transform(img).to(device)
with torch.no_grad():
    prediction = midas(input_batch)

# 5️⃣ 调整大小到原图尺寸
h, w = img.shape[:2]
prediction = torch.nn.functional.interpolate(
    prediction.unsqueeze(1),
    size=(h, w),  # ✅ 用 numpy 的 shape，而不是 img.size
    mode="bicubic",
    align_corners=False,
).squeeze()

# 6️⃣ 转 numpy 并显示
depth_map = prediction.cpu().numpy()

plt.figure(figsize=(8, 6))
plt.imshow(depth_map, cmap="plasma")
plt.colorbar(label="Relative Depth")
plt.title("Predicted Depth Map")
plt.axis("off")
plt.savefig("predicted_depth_map.png", bbox_inches='tight', pad_inches=0)
plt.show()