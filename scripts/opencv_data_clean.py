import cv2
import os
import shutil
import random

# ======================== 配置区 ========================
FINAL_MERGED = "/home/jacey/桌面/yolo_project/data_set/final_merged_dataset"
PUBLIC_IMGS = "/home/jacey/桌面/yolo_project/data_set/merged_dataset/images/train"
PUBLIC_LABELS = "/home/jacey/桌面/yolo_project/data_set/merged_dataset/labels/train"
BLUR_THRESHOLD = 100  # 拉普拉斯方差<100判定为模糊
TARGET_TOTAL = 550    # 目标总数量（训练+验证）

# ======================== 1. 检查图片-标注匹配度 ========================
def check_match(img_dir, label_dir):
    mismatch = []
    # 获取所有图片/标注文件名（去后缀）
    img_names = [os.path.splitext(f)[0] for f in os.listdir(img_dir) if f.endswith(".jpg")]
    label_names = [os.path.splitext(f)[0] for f in os.listdir(label_dir) if f.endswith(".txt")]
    # 检查不匹配项
    for name in img_names:
        if name not in label_names:
            mismatch.append(f"图片{name}.jpg无对应标注")
    for name in label_names:
        if name not in img_names:
            mismatch.append(f"标注{name}.txt无对应图片")
    return mismatch

# 检查train/val集匹配度
train_mismatch = check_match(f"{FINAL_MERGED}/images/train", f"{FINAL_MERGED}/labels/train")
val_mismatch = check_match(f"{FINAL_MERGED}/images/val", f"{FINAL_MERGED}/labels/val")
if train_mismatch or val_mismatch:
    print("❌ 匹配度检查失败：")
    print("\n".join(train_mismatch + val_mismatch))
else:
    print("✅ 图片-标注匹配度100%")

# ======================== 2. 检测并删除模糊样本 ========================
def detect_blur(img_path):
    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    laplacian = cv2.Laplacian(img, cv2.CV_64F)
    return laplacian.var()  # 拉普拉斯方差，值越小越模糊

# 遍历所有图片检测模糊度
blur_imgs = []
# 检查train集
for img_name in os.listdir(f"{FINAL_MERGED}/images/train"):
    if img_name.endswith(".jpg"):
        img_path = f"{FINAL_MERGED}/images/train/{img_name}"
        blur_score = detect_blur(img_path)
        if blur_score < BLUR_THRESHOLD:
            blur_imgs.append(("train", img_name))
# 检查val集
for img_name in os.listdir(f"{FINAL_MERGED}/images/val"):
    if img_name.endswith(".jpg"):
        img_path = f"{FINAL_MERGED}/images/val/{img_name}"
        blur_score = detect_blur(img_path)
        if blur_score < BLUR_THRESHOLD:
            blur_imgs.append(("val", img_name))

# 删除模糊样本
for set_type, img_name in blur_imgs:
    # 删除图片
    img_path = f"{FINAL_MERGED}/images/{set_type}/{img_name}"
    if os.path.exists(img_path):
        os.remove(img_path)
    # 删除对应标注
    label_name = os.path.splitext(img_name)[0] + ".txt"
    label_path = f"{FINAL_MERGED}/labels/{set_type}/{label_name}"
    if os.path.exists(label_path):
        os.remove(label_path)
print(f"✅ 删除模糊样本{len(blur_imgs)}张")

# ======================== 3. 补充有效样本至≥550张 ========================
current_total = len(os.listdir(f"{FINAL_MERGED}/images/train")) + len(os.listdir(f"{FINAL_MERGED}/images/val"))
need_supplement = max(0, TARGET_TOTAL - current_total)

if need_supplement > 0:
    print(f"🔍 需要补充{need_supplement}张有效样本")
    # 从公共数据集选有标注、非模糊的样本补充
    public_imgs = [f for f in os.listdir(PUBLIC_IMGS) if f.endswith(".jpg")]
    random.shuffle(public_imgs)
    supplement_count = 0
    for img_name in public_imgs:
        if supplement_count >= need_supplement:
            break
        # 检查标注是否非空
        label_name = os.path.splitext(img_name)[0] + ".txt"
        label_path = f"{PUBLIC_LABELS}/{label_name}"
        if not os.path.exists(label_path) or os.path.getsize(label_path) == 0:
            continue
        # 检查图片是否模糊
        img_path = f"{PUBLIC_IMGS}/{img_name}"
        if detect_blur(img_path) < BLUR_THRESHOLD:
            continue
        # 补充到train集
        shutil.copy(img_path, f"{FINAL_MERGED}/images/train/{img_name}")
        shutil.copy(label_path, f"{FINAL_MERGED}/labels/train/{label_name}")
        supplement_count += 1
    print(f"✅ 补充有效样本{supplement_count}张")

# 最终数量校验
final_train = len(os.listdir(f"{FINAL_MERGED}/images/train"))
final_val = len(os.listdir(f"{FINAL_MERGED}/images/val"))
print(f"🎉 最终数据集数量：训练集{final_train}张 + 验证集{final_val}张 = {final_train+final_val}张")
