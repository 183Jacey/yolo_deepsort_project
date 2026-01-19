from ultralytics import YOLO
import json
from datetime import datetime
import pandas as pd
import os

# 1. 定义训练配置（方便后续修改和记录）
train_config = {
    "model_name": "YOLOv8n",
    "epochs": 100,
    "batch_size": 16,
    "img_size": 640,
    "dataset_path": "/root/autodl-tmp/final_merged_dataset/dataset.yaml",
    "dataset_size": "95张图片",
    "train_device": "RTX 5090",
    "train_start_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
}

# 2. 加载模型并训练
model = YOLO('yolov8n.pt')
results = model.train(
    data=train_config["dataset_path"],
    epochs=train_config["epochs"],
    batch=train_config["batch_size"],
    imgsz=train_config["img_size"],
    device=0,
    save=True,
    project="yolov8_training_logs",
    name=f"v1_{train_config['model_name']}",
    exist_ok=True
)

# 3. 从自动生成的 results.csv 读取训练损失
train_log_dir = f"yolov8_training_logs/v1_{train_config['model_name']}"
csv_path = os.path.join(train_log_dir, "results.csv")

# 读取 CSV 并取最后一行的训练损失
df = pd.read_csv(csv_path)
final_box_loss = df["train/box_loss"].iloc[-1] if "train/box_loss" in df.columns else 0.0
final_cls_loss = df["train/cls_loss"].iloc[-1] if "train/cls_loss" in df.columns else 0.0

# 4. 提取关键指标并保存到JSON文件
train_metrics = {
    **train_config,
    "train_end_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    "mAP50": results.results_dict.get("metrics/mAP50(B)", 0.0),
    "mAP50-95": results.results_dict.get("metrics/mAP50-95(B)", 0.0),
    "box_loss": final_box_loss,
    "cls_loss": final_cls_loss,
    "train_time": f"{results.trainer.time.total:.2f} 分钟" if hasattr(results, 'trainer') else "未知"
}

# 保存日志到JSON文件
log_file = os.path.join(train_log_dir, f"v1_{train_config['model_name']}_log.json")
with open(log_file, 'w', encoding='utf-8') as f:
    json.dump(train_metrics, f, ensure_ascii=False, indent=4)

print(f"训练日志已保存到：{log_file}")
print(f"核心指标：mAP50={train_metrics['mAP50']:.3f}, mAP50-95={train_metrics['mAP50-95']:.3f}")