# Work Shoe Detection with YOLOv11

## 1. Objective
Train and evaluate a YOLOv11 model to detect work shoes and analyze the trade-off between model size and accuracy.

---

## 2. Dataset
- Source: Roboflow / custom dataset
- Images: XXX total
- Classes: 1 (work_shoes)
- Split: train / val / test

---

## 3. Training Setup
| Parameter     | Value      |
|--------------|-----------|
| Model        | YOLOv11n / YOLOv11s |
| Epochs       | 50        |
| Image Size   | 640x640   |
| Batch Size   | 16        |

---

## 4. Results

| Model | Size (MB) | Precision | Recall | mAP@0.5 | Inference Speed |
|-------|-----------|-----------|--------|----------|------------------|
| YOLOv11n |   |   |   |   |   |
| YOLOv11s |   |   |   |   |   |
| YOLOv11m |   |   |   |   |   |

---

## 5. Inference Examples
![Example](outputs/results/example1.jpg)

---

## 6. Trade-off Analysis
- YOLOv11n → small, fast, real-time
- YOLOv11s → balanced speed & accuracy
- YOLOv11m → best accuracy, slower inference

---

## 7. Future Work
- Larger dataset
- Hyperparameter tuning
- ONNX export for deployment