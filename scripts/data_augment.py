import cv2
import numpy as np
import os
import random

# ======================== 配置区 ========================
INPUT_IMG_DIR = "/home/jacey/桌面/yolo_project/data_set/final_merged_dataset/images/train"
INPUT_LABEL_DIR = "/home/jacey/桌面/yolo_project/data_set/final_merged_dataset/labels/train"
OUTPUT_IMG_DIR = "/home/jacey/桌面/yolo_project/data_set/final_merged_dataset/images/train_aug"
OUTPUT_LABEL_DIR = "/home/jacey/桌面/yolo_project/data_set/final_merged_dataset/labels/train_aug"
os.makedirs(OUTPUT_IMG_DIR, exist_ok=True)
os.makedirs(OUTPUT_LABEL_DIR, exist_ok=True)

# ======================== 增强函数 ========================
# 1. 水平翻转
def flip_img_label(img, label_lines):
    img_flip = cv2.flip(img, 1)  # 水平翻转
    new_label_lines = []
    for line in label_lines:
        cls, x, y, w, h = map(float, line.strip().split())
        x_new = 1 - x  # 翻转后x坐标
        new_label_lines.append(f"{cls} {x_new:.6f} {y:.6f} {w:.6f} {h:.6f}\n")
    return img_flip, new_label_lines

# 2. 随机遮挡（模拟行人部分遮挡）
def add_occlusion(img, label_lines):
    h, w = img.shape[:2]
    # 随机选1个标注框添加遮挡
    if len(label_lines) > 0:
        line = random.choice(label_lines)
        cls, x, y, bw, bh = map(float, line.strip().split())
        # 转像素坐标
        x_pix = int(x * w)
        y_pix = int(y * h)
        bw_pix = int(bw * w)
        bh_pix = int(bh * h)
        # 生成遮挡矩形
        occl_w = random.randint(int(bw_pix*0.2), int(bw_pix*0.5))
        occl_h = random.randint(int(bh_pix*0.2), int(bh_pix*0.5))
        occl_x = random.randint(x_pix - bw_pix//2, x_pix + bw_pix//2 - occl_w)
        occl_y = random.randint(y_pix - bh_pix//2, y_pix + bh_pix//2 - occl_h)
        # 绘制遮挡（灰色矩形）
        cv2.rectangle(img, (occl_x, occl_y), (occl_x+occl_w, occl_y+occl_h), (128,128,128), -1)
    return img, label_lines

# 3. 低光照增强（模拟夜晚/逆光）
def low_light(img):
    # 降低亮度
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    v = v * random.uniform(0.3, 0.7)  # 亮度降低30%-70%
    v = np.clip(v, 0, 255).astype(np.uint8)
    hsv_new = cv2.merge((h, s, v))
    img_low = cv2.cvtColor(hsv_new, cv2.COLOR_HSV2BGR)
    return img_low

# ======================== 批量增强 ========================
for img_name in os.listdir(INPUT_IMG_DIR):
    if not img_name.endswith(".jpg"):
        continue
    # 读取图片和标注
    img_path = os.path.join(INPUT_IMG_DIR, img_name)
    label_name = os.path.splitext(img_name)[0] + ".txt"
    label_path = os.path.join(INPUT_LABEL_DIR, label_name)
    img = cv2.imread(img_path)
    with open(label_path, "r") as f:
        label_lines = f.readlines()
    
    # 1. 水平翻转增强
    img_flip, label_flip = flip_img_label(img.copy(), label_lines)
    cv2.imwrite(os.path.join(OUTPUT_IMG_DIR, f"{os.path.splitext(img_name)[0]}_flip.jpg"), img_flip)
    with open(os.path.join(OUTPUT_LABEL_DIR, f"{os.path.splitext(img_name)[0]}_flip.txt"), "w") as f:
        f.writelines(label_flip)
    
    # 2. 遮挡增强
    img_occl, label_occl = add_occlusion(img.copy(), label_lines)
    cv2.imwrite(os.path.join(OUTPUT_IMG_DIR, f"{os.path.splitext(img_name)[0]}_occl.jpg"), img_occl)
    with open(os.path.join(OUTPUT_LABEL_DIR, f"{os.path.splitext(img_name)[0]}_occl.txt"), "w") as f:
        f.writelines(label_occl)
    
    # 3. 低光照增强
    img_low = low_light(img.copy())
    cv2.imwrite(os.path.join(OUTPUT_IMG_DIR, f"{os.path.splitext(img_name)[0]}_low.jpg"), img_low)
    with open(os.path.join(OUTPUT_LABEL_DIR, f"{os.path.splitext(img_name)[0]}_low.txt"), "w") as f:
        f.writelines(label_lines)

print("✅ 数据增强完成！增强样本保存在train_aug目录")
