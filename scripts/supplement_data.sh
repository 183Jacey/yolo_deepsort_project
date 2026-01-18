#!/bin/bash

# 配置路径
FINAL_MERGED="/home/jacey/桌面/yolo_project/data_set/final_merged_dataset"
PUBLIC_IMGS="/home/jacey/桌面/yolo_project/data_set/merged_dataset/images/train"
PUBLIC_LABELS="/home/jacey/桌面/yolo_project/data_set/merged_dataset/labels/train"

# 补充训练集到500张（需要70张）
echo "🔍 补充训练集有效图片..."
need_train=$((500 - $(ls $FINAL_MERGED/images/train/*.jpg | wc -l)))
ls $PUBLIC_IMGS/*.jpg | shuf -n $need_train | while read img_path; do
    img_name=$(basename $img_path)
    label_name=${img_name%.jpg}.txt
    # 仅复制有非空标注的图片
    if [ -s $PUBLIC_LABELS/$label_name ]; then
        cp $img_path $FINAL_MERGED/images/train/
        cp $PUBLIC_LABELS/$label_name $FINAL_MERGED/labels/train/
        echo "✅ 补充训练集：$img_name"
    fi
done

# 补充验证集到100张（需要15张）
echo "🔍 补充验证集有效图片..."
need_val=$((100 - $(ls $FINAL_MERGED/images/val/*.jpg | wc -l)))
ls $PUBLIC_IMGS/*.jpg | shuf -n $need_val | while read img_path; do
    img_name=$(basename $img_path)
    label_name=${img_name%.jpg}.txt
    if [ -s $PUBLIC_LABELS/$label_name ]; then
        cp $img_path $FINAL_MERGED/images/val/
        cp $PUBLIC_LABELS/$label_name $FINAL_MERGED/labels/val/
        echo "✅ 补充验证集：$img_name"
    fi
done

# 最终数量校验
echo "✅ 补充完成！最终数量："
train_imgs=$(ls $FINAL_MERGED/images/train/*.jpg | wc -l)
train_labels=$(ls $FINAL_MERGED/labels/train/*.txt | wc -l)
val_imgs=$(ls $FINAL_MERGED/images/val/*.jpg | wc -l)
val_labels=$(ls $FINAL_MERGED/labels/val/*.txt | wc -l)

echo "训练集：图片 $train_imgs 张，标注 $train_labels 个"
echo "验证集：图片 $val_imgs 张，标注 $val_labels 个"
