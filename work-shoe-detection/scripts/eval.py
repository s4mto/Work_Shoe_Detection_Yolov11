import argparse, os, glob
from ultralytics import YOLO

def latest_best():
    files = glob.glob("outputs/*/weights/best.pt")
    if not files:
        raise FileNotFoundError("No best.pt found under outputs/*/weights/")
    return max(files, key=os.path.getmtime)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", type=str, default=None)
    ap.add_argument("--run", type=str, default=None)  # e.g. workshoe_yolo11n
    args = ap.parse_args()

    if args.weights:
        weights = args.weights
    elif args.run:
        weights = os.path.join("outputs", args.run, "weights", "best.pt")
    else:
        weights = latest_best()

    print(f"Evaluating: {weights}")
    model = YOLO(weights)
    metrics = model.val(data="datasets/data.yaml")
    print(metrics)