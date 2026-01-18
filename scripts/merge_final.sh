#!/bin/bash

# ======================== 配置区（已匹配你的当前路径） ========================
PROJECT_ROOT="$HOME/桌面/yolo_project/data_set"
# 公共数据集（转化后的YOLO格式）
PUBLIC_IMGS="$PROJECT_ROOT/merged_dataset/images/train"
PUBLIC_LABELS="$PROJECT_ROOT/merged_dataset/labels/train"
# 自定义数据集根目录
CUSTOM_ROOT="$PROJECT_ROOT/mydata"
# 最终融合输出目录
FINAL_MERGED="$PROJECT_ROOT/final_merged_dataset"
# 目标数量：公共500张 + 自定义100张 = 600张
TARGET_PUBLIC=500
TARGET_CUSTOM=100
TARGET_TRAIN=500
TARGET_VAL=100

# ======================== 初始化：清空旧数据 ========================
echo "🔍 初始化：清空旧的融合数据集..."
rm -rf $FINAL_MERGED
mkdir -p $FINAL_MERGED/images/{train,val} $FINAL_MERGED/labels/{train,val}

# ======================== 第一步：复制公共数据集（500张） ========================
echo "📥 复制公共数据集（500张）..."
ls $PUBLIC_IMGS/*.jpg | shuf -n $TARGET_PUBLIC | while read img_path; do
    img_name=$(basename $img_path)
    label_name=${img_name%.jpg}.txt
    cp $img_path $FINAL_MERGED/images/
    cp $PUBLIC_LABELS/$label_name $FINAL_MERGED/labels/
done

# ======================== 第二步：复制自定义数据集（100张） ========================
echo "📥 复制自定义数据集（100张）..."
for dir in $CUSTOM_ROOT/*/; do
    for img_path in $dir/*.jpg; do
        img_name=$(basename $img_path)
        label_name=${img_name%.jpg}.txt
        cp $img_path $FINAL_MERGED/images/
        cp $dir/$label_name $FINAL_MERGED/labels/
    done
done

# ======================== 第三步：划分train（500张）/val（100张） ========================
echo "🔀 划分训练集（500张）和验证集（100张）..."
ls $FINAL_MERGED/images/*.jpg | shuf -n $TARGET_VAL | while read img_path; do
    img_name=$(basename $img_path)
    label_name=${img_name%.jpg}.txt
    mv $img_path $FINAL_MERGED/images/val/
    mv $FINAL_MERGED/labels/$label_name $FINAL_MERGED/labels/val/
done

mv $FINAL_MERGED/images/*.jpg $FINAL_MERGED/images/train/
mv $FINAL_MERGED/labels/*.txt $FINAL_MERGED/labels/train/

# ======================== 第四步：校验数量 ========================
echo "✅ 校验数量："
train_imgs=$(ls $FINAL_MERGED/images/train/*.jpg | wc -l)
train_labels=$(ls $FINAL_MERGED/labels/train/*.txt | wc -l)
val_imgs=$(ls $FINAL_MERGED/images/val/*.jpg | wc -l)
val_labels=$(ls $FINAL_MERGED/labels/val/*.txt | wc -l)

echo "训练集：图片 $train_imgs 张，标注 $train_labels 个"
echo "验证集：图片 $val_imgs 张，标注 $val_labels 个"
echo "总数据集：$((train_imgs + val_imgs)) 张（目标：600张）"

if [ $train_imgs -eq $TARGET_TRAIN ] && [ $val_imgs -eq $TARGET_VAL ] && [ $train_imgs -eq $train_labels ] && [ $val_imgs -eq $val_labels ]; then
    echo "🎉 融合完成！数量完全匹配！"
    # 生成dataset.yaml
    cat > $FINAL_MERGED/dataset.yaml << EOF
train: $FINAL_MERGED/images/train
val: $FINAL_MERGED/images/val
nc: 1
names: ['person']
EOF
    echo "✅ 已生成 dataset.yaml 配置文件"
else
    echo "⚠️  数量不匹配，请检查数据集完整性！"
fi
