#!/bin/bash

# ========== 配置区（适配新目录：scripts 与 data_set 同级） ==========
# 获取当前脚本（check_dataset.sh）所在的目录（scripts）
SCRIPT_DIR=$(dirname "$(realpath "$0")")
# 上一级目录就是 yolo_project 根目录，再进入 data_set
PROJECT_ROOT="$SCRIPT_DIR/../data_set"
MERGED_ROOT="$PROJECT_ROOT/final_merged_dataset"

# 行人类别ID（必须为0）
TARGET_CLASS_ID=0
# 允许的坐标范围（0-1）
MIN_COORD=0.0
MAX_COORD=1.0

# ========== 颜色定义（美化输出） ==========
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# ========== 初始化统计变量 ==========
total_labels=0
empty_labels=0
format_error=0
class_error=0
coord_error=0
error_files=()

# ========== 检查标注文件函数 ==========
check_label_file() {
    local label_file=$1
    total_labels=$((total_labels + 1))

    # 检查标注文件是否为空
    if [ ! -s "$label_file" ]; then
        echo -e "${YELLOW}⚠️ $label_file：标注文件为空${NC}"
        empty_labels=$((empty_labels + 1))
        error_files+=("$label_file：空标注文件")
        return
    fi

    # 逐行检查标注格式
    local line_num=0
    while IFS= read -r line; do
        line_num=$((line_num + 1))
        # 跳过空行
        if [ -z "$line" ]; then
            continue
        fi

        # 拆分标注字段（class_id x y w h）
        local fields=($line)
        if [ ${#fields[@]} -ne 5 ]; then
            echo -e "${RED}❌ $label_file 第$line_num行：标注字段数量错误（需为5个）${NC}"
            format_error=$((format_error + 1))
            error_files+=("$label_file 第$line_num行：字段数量错误")
            continue
        fi

        # 提取字段（兼容浮点数）
        local class_id=${fields[0]}
        local x=${fields[1]}
        local y=${fields[2]}
        local w=${fields[3]}
        local h=${fields[4]}

        # ========== 修改1：类别ID比较（兼容浮点数） ==========
        if (( $(echo "$class_id != $TARGET_CLASS_ID" | bc -l) )); then
            echo -e "${RED}❌ $label_file 第$line_num行：类别ID错误（需为$TARGET_CLASS_ID）${NC}"
            class_error=$((class_error + 1))
            error_files+=("$label_file 第$line_num行：类别ID错误")
        fi

        # ========== 修改2：x坐标范围检查（兼容浮点数） ==========
        if (( $(echo "$x < $MIN_COORD || $x > $MAX_COORD" | bc -l) )); then
            echo -e "${RED}❌ $label_file 第$line_num行：x坐标$x超出范围（需在$MIN_COORD-$MAX_COORD之间）${NC}"
            coord_error=$((coord_error + 1))
            error_files+=("$label_file 第$line_num行：x坐标超出范围")
        fi

        # ========== 修改3：y坐标范围检查（兼容浮点数） ==========
        if (( $(echo "$y < $MIN_COORD || $y > $MAX_COORD" | bc -l) )); then
            echo -e "${RED}❌ $label_file 第$line_num行：y坐标$y超出范围（需在$MIN_COORD-$MAX_COORD之间）${NC}"
            coord_error=$((coord_error + 1))
            error_files+=("$label_file 第$line_num行：y坐标超出范围")
        fi

        # ========== 修改4：w宽度范围检查（兼容浮点数） ==========
        if (( $(echo "$w < $MIN_COORD || $w > $MAX_COORD" | bc -l) )); then
            echo -e "${RED}❌ $label_file 第$line_num行：宽度$w超出范围（需在$MIN_COORD-$MAX_COORD之间）${NC}"
            coord_error=$((coord_error + 1))
            error_files+=("$label_file 第$line_num行：宽度超出范围")
        fi

        # ========== 修改5：h高度范围检查（兼容浮点数） ==========
        if (( $(echo "$h < $MIN_COORD || $h > $MAX_COORD" | bc -l) )); then
            echo -e "${RED}❌ $label_file 第$line_num行：高度$h超出范围（需在$MIN_COORD-$MAX_COORD之间）${NC}"
            coord_error=$((coord_error + 1))
            error_files+=("$label_file 第$line_num行：高度超出范围")
        fi

    done < "$label_file"
}

# ========== 遍历所有标注文件 ==========
echo -e "${GREEN}🔍 开始检查数据集标注格式：$MERGED_ROOT${NC}"
# 检查训练集标注
for label_file in "$MERGED_ROOT"/labels/train/*.txt; do
    if [ -f "$label_file" ]; then
        check_label_file "$label_file"
    fi
done
# 检查验证集标注
for label_file in "$MERGED_ROOT"/labels/val/*.txt; do
    if [ -f "$label_file" ]; then
        check_label_file "$label_file"
    fi
done

# ========== 输出检查报告 ==========
echo -e "\n========================================"
echo -e "${GREEN}📊 数据集标注检查报告${NC}"
echo -e "总标注文件数：$total_labels"
echo -e "空标注文件数：$empty_labels"
echo -e "格式错误数：$format_error"
echo -e "类别ID错误数：$class_error"
echo -e "坐标范围错误数：$coord_error"

if [ ${#error_files[@]} -eq 0 ]; then
    echo -e "\n${GREEN}✅ 数据集校验通过！可以直接用于YOLOv8训练！${NC}"
else
    echo -e "\n${RED}❌ 发现${#error_files[@]}个错误，需修复后再训练：${NC}"
    for error in "${error_files[@]}"; do
        echo -e " - $error"
    done
    exit 1
fi