from ultralytics import YOLO

if __name__ == "__main__":
    model = YOLO("yolov8n.pt")
    model.train(
        data="datasets/data.yaml",
        epochs=50,        # good default
        patience=15,      # early stop if no val improvement
        imgsz=640,
        batch=8,          # lower if needed
        workers=0,        # Windows-safe
        project="outputs",
        name="workshoe_yolo11n",
        plots=True,
    )