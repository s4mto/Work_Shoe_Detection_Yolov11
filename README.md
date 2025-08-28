# 🥾 Work Shoe Detection with YOLOv11

## 📌 Project Overview
This repository contains my solution for the Anticipai Internship Technical Task.  
The objective was to train and evaluate a YOLOv11 model to detect work shoes while reasoning about the trade-off between accuracy and efficiency.

Main contributions:
- Built a custom dataset by extracting frames from 8 videos.
- Labeled 535 images with bounding boxes using Roboflow.
- Trained and evaluated a YOLOv11 nano-sized model for an efficient accuracy vs. speed balance.
- Reproducible scripts for data preparation, training, evaluation, and inference.

---

## 📊 Dataset Preparation
1. **Frame extraction**
   - `extract_frames.py` samples frames at 1 FPS, resized to 640×480, from 8 collected videos.
   - Output is stored under `datasets/raw_images`.

2. **Annotation**
   - Uploaded frames to Roboflow and labeled a single class: `work_shoes`.
   - Final dataset size: **535 images**.

3. **Dataset organization**
   - `import_roboflow.py` normalizes the Roboflow export into the expected YOLO layout and writes `datasets/data.yaml`.
   - Optional split utility: `data_prep.py` creates `train`, `val`, and `test` folders if starting from a flat set.

Resulting structure:
datasets/
images/{train,val,test}
labels/{train,val,test}
data.yaml

# 📊 Results – Work Shoe Detection with YOLOv11

This document summarizes the training and evaluation results for the **work shoe detection task**.

---

## 🏋️ Training Setup
- **Base model**: `yolov8n.pt` (YOLOv11-nano)
- **Epochs**: 50 (with early stopping at patience=15)
- **Image size**: 640 × 640
- **Batch size**: 8
- **Framework**: Ultralytics YOLO
- **Hardware**: [Specify if GPU/CPU used]

---

## 📈 Training Curves
The training process produced the following learning curves:

![Training Curves](results.png)

- **Blue** → Training loss  
- **Orange** → Validation loss  
- Other curves represent precision, recall, and mAP evolution.

---

## ✅ Final Evaluation Metrics
From the last epoch (`results.csv`):

| Metric     | Value  |
|------------|--------|
| Precision  | **0.812** |
| Recall     | **0.833** |
| mAP@50     | **0.861** |
| mAP@50-95  | **0.521** |

---

## 🔄 Accuracy vs. Efficiency
- The **YOLOv11-nano** model was chosen for its balance of **fast inference** and **good accuracy** on a small dataset.  
- Larger models (`small`, `medium`) could achieve higher accuracy, but would require more compute resources.  
- Given the dataset size (535 images), nano was sufficient to reach good performance.
