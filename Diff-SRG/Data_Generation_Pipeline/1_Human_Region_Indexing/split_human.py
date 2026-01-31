from ultralytics import YOLO
import cv2
import os

# 1️⃣ 模型加载（人体检测）
model = YOLO('yolov8n.pt')  # 你可以改成 yolov8s.pt 更准确

# 2️⃣ 输入输出路径
input_dir = '/home/tianyi/phd/paired_camera_frames'
output_dir_1 = os.path.join(input_dir, '01')
output_dir_2 = os.path.join(input_dir, '02')
os.makedirs(output_dir_1, exist_ok=True)
os.makedirs(output_dir_2, exist_ok=True)

# 3️⃣ 逐张处理
for fname in os.listdir(input_dir):
    if not fname.endswith('.png'):
        continue
    img_path = os.path.join(input_dir, fname)
    img = cv2.imread(img_path)

    # 检测
    results = model(img)
    boxes = results[0].boxes.xyxy.cpu().numpy()
    classes = results[0].boxes.cls.cpu().numpy()

    # 只保留人类目标（COCO类别中 person = 0）
    person_boxes = [b for b, c in zip(boxes, classes) if int(c) == 0]
    if len(person_boxes) != 2:
        print(f"[Warning] {fname}: 检测到 {len(person_boxes)} 个人，跳过。")
        continue

    # 按 x 坐标排序（左边的为 01，右边为 02）
    person_boxes = sorted(person_boxes, key=lambda x: x[0])

    # 4️⃣ 裁剪并保存
    for i, box in enumerate(person_boxes, start=1):
        x1, y1, x2, y2 = map(int, box)
        person_crop = img[y1:y2, x1:x2]
        save_path = os.path.join(input_dir, f"{i:02d}", fname)
        cv2.imwrite(save_path, person_crop)

    print(f"✅ {fname} done.")

print("全部处理完成！")