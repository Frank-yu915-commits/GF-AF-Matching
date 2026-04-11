import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix

# --- 1. 加载模型与数据 ---
model = tf.keras.models.load_model("vgg16_loso_sub8_expert.h5")
# 替换为你的 FM 重构数据和对应的标签路径
x_recon = np.load("/path/to/subject8_fm_recon.npy") 
y_true = np.load("/path/to/subject8_labels.npy")

# --- 2. 预处理 (必须与训练时完全一致) ---
if x_recon.ndim == 4:
    x_recon = np.squeeze(x_recon, axis=1)

# 截取 72 列，归一化，转 3 通道
x_recon = x_recon[:, :, :72]
x_min = x_recon.min(axis=(1,2), keepdims=True)
x_max = x_recon.max(axis=(1,2), keepdims=True)
x_recon = (x_recon - x_min) / (x_max - x_min + 1e-8)
x_input = np.repeat(x_recon[..., np.newaxis], 3, axis=-1)

# --- 3. 执行预测 ---
y_pred_probs = model.predict(x_input)
y_pred = np.argmax(y_pred_probs, axis=1)

# --- 4. 绘图 ---
# 假设你有 12 个动作，这里填入它们的实际名称
action_names = [f"Act {i}" for i in range(12)] 

cm = confusion_matrix(y_true, y_pred)
# 归一化，显示百分比
cm_perc = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]

plt.figure(figsize=(10, 8))
sns.heatmap(cm_perc, annot=True, fmt='.2f', cmap='Blues',
            xticklabels=action_names, yticklabels=action_names)
plt.title('Confusion Matrix: FM Reconstruction (Subject 8)')
plt.xlabel('Predicted Label')
plt.ylabel('True Label')
plt.show()