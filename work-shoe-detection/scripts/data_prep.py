import os
import shutil
from sklearn.model_selection import train_test_split

BASE_DIR = "datasets"
IMG_DIR = os.path.join(BASE_DIR, "images", "all")
LBL_DIR = os.path.join(BASE_DIR, "labels", "all")

TRAIN_IMG = os.path.join(BASE_DIR, "images", "train")
VAL_IMG = os.path.join(BASE_DIR, "images", "val")
TEST_IMG = os.path.join(BASE_DIR, "images", "test")

TRAIN_LBL = os.path.join(BASE_DIR, "labels", "train")
VAL_LBL = os.path.join(BASE_DIR, "labels", "val")
TEST_LBL = os.path.join(BASE_DIR, "labels", "test")

# Create folders
for path in [TRAIN_IMG, VAL_IMG, TEST_IMG, TRAIN_LBL, VAL_LBL, TEST_LBL]:
    os.makedirs(path, exist_ok=True)

def split_dataset(test_size=0.2, val_size=0.1):
    images = [f for f in os.listdir(IMG_DIR) if f.endswith((".jpg", ".png"))]
    labels = [f.replace(".jpg", ".txt").replace(".png", ".txt") for f in images]

    train_imgs, test_imgs = train_test_split(images, test_size=test_size, random_state=42)
    train_imgs, val_imgs = train_test_split(train_imgs, test_size=val_size, random_state=42)

    def move(files, img_dest, lbl_dest):
        for img in files:
            shutil.copy(os.path.join(IMG_DIR, img), os.path.join(img_dest, img))
            lbl = img.rsplit(".", 1)[0] + ".txt"
            shutil.copy(os.path.join(LBL_DIR, lbl), os.path.join(lbl_dest, lbl))

    move(train_imgs, TRAIN_IMG, TRAIN_LBL)
    move(val_imgs, VAL_IMG, VAL_LBL)
    move(test_imgs, TEST_IMG, TEST_LBL)

    print(f"Train: {len(train_imgs)}, Val: {len(val_imgs)}, Test: {len(test_imgs)}")

if __name__ == "__main__":
    split_dataset()
