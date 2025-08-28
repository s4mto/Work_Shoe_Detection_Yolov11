import os
import cv2

# Make sure this folder exists
os.makedirs("datasets/raw_images", exist_ok=True)

# List of your uploaded video files
video_files = [
    "Discover the Secrets of Making High-Quality Safety Shoes with the Latest Shoe Machinery & Processes.mp4",
    "videoplayback (3).mp4",
    "Product Review_ CAT Excavator Superlite Work Boots _ Mister Safety Shoes.mp4",
    "The Process of Making Slip Resistant Leather Shoes. Korean Safety Footwear Factory (1).mp4",
    "The Process of Making Slip Resistant Leather Shoes. Korean Safety Footwear Factory.mp4",
    "videoplayback (2).mp4",
    "videoplayback (1).mp4",
    "videoplayback.mp4"
]

# Parameters
fps_extract = 1   # how many frames per second to extract
resize_to = (640, 480)  # resize (width, height), set to None to keep original

def extract_frames(video_path, out_dir, fps=fps_extract, resize=None):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"❌ Could not open {video_path}")
        return
    
    native_fps = cap.get(cv2.CAP_PROP_FPS) or 30
    frame_interval = int(max(native_fps // fps, 1))
    frame_id = 0
    saved = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if frame_id % frame_interval == 0:
            if resize:
                frame = cv2.resize(frame, resize)
            filename = os.path.join(out_dir, f"{os.path.basename(video_path).split('.')[0]}_{frame_id:05d}.jpg")
            cv2.imwrite(filename, frame)
            saved += 1
        frame_id += 1
    
    cap.release()
    print(f"✅ Extracted {saved} frames from {video_path}")

if __name__ == "__main__":
    for video in video_files:
        if os.path.exists(video):
            extract_frames(video, "datasets/raw_images", fps=fps_extract, resize=resize_to)
        else:
            print(f"⚠️ File not found: {video}")