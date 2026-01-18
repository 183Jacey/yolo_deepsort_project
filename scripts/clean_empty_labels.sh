#!/bin/bash

# 配置融合数据集路径
FINAL_MERGED="/home/jacey/桌面/yolo_project/data_set/final_merged_dataset"

# 清理train集空标注
echo "🔍 清理训练集空标注..."
find $FINAL_MERGED/labels/train -name "*.txt" -size 0 | while read empty_label; do
    img_name=$(basename $empty_label .txt).jpg
    img_path=$FINAL_MERGED/images/train/$img_name
    rm $empty_label
    if [ -f $img_path ]; then
        rm $img_path
        echo "✅ 删除空标注及对应图片：$img_name"
    fi
done

# 清理val集空标注
echo "🔍 清理验证集空标注..."
find $FINAL_MERGED/labels/val -name "*.txt" -size 0 | while read empty_label; do
    img_name=$(basename $empty_label .txt).jpg
    img_path=$FINAL_MERGED/images/val/$img_name
    rm $empty_label
    if [ -f $img_path ]; then
        rm $img_path
        echo "✅ 删除空标注及对应图片：$img_name"
    fi
done

# 重新校验数量
echo "✅ 清理完成！当前数量："
train_imgs=$(ls $FINAL_MERGED/images/train/*.jpg | wc -l)
train_labels=$(ls $FINAL_MERGED/labels/train/*.txt | wc -l)
val_imgs=$(ls $FINAL_MERGED/images/val/*.jpg | wc -l)
val_labels=$(ls $FINAL_MERGED/labels/val/*.txt | wc -l)

echo "训练集：图片 $train_imgs 张，标注 $train_labels 个"
echo "验证集：图片 $val_imgs 张，标注 $val_labels 个"
