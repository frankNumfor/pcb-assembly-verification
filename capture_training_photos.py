import cv2
import os
import time
from datetime import datetime

BASE_DIR = r"C:\Users\Knightingale\Desktop\PCB DETECT\AI_Version"
BOARDS_DIR = os.path.join(BASE_DIR, "boards")
BOARD_NAME = "Board2"
TARGET_PHOTOS = 850
CAPTURE_INTERVAL = 1.0

def main():
    board_path = os.path.join(BOARDS_DIR, BOARD_NAME)
    photos_dir = os.path.join(board_path, "photos")
    os.makedirs(photos_dir, exist_ok=True)
    existing_photos = [f for f in os.listdir(photos_dir) if f.endswith(".jpg")]
    photo_count = len(existing_photos)
    print(f"Starting from {photo_count} existing photos")
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("ERROR: Could not open camera!")
        return
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    last_capture_time = 0
    window_name = f"Auto Capture - {BOARD_NAME}"
    while photo_count < TARGET_PHOTOS:
        ret, frame = cap.read()
        if not ret:
            print("WARNING: Failed to read frame from camera")
            break
        display = frame.copy()
        cv2.putText(
            display,
            f"{BOARD_NAME} | Photos: {photo_count}/{TARGET_PHOTOS}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2,
        )
        cv2.putText(
            display,
            "AUTO CAPTURING... | Q = quit",
            (10, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 255),
            1,
        )
        cv2.imshow(window_name, display)
        current_time = time.time()
        if current_time - last_capture_time >= CAPTURE_INTERVAL:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            filename = f"board_{photo_count:04d}_{timestamp}.jpg"
            filepath = os.path.join(photos_dir, filename)
            cv2.imwrite(filepath, frame)
            photo_count += 1
            last_capture_time = current_time
            if photo_count % 50 == 0:
                print(f"Captured {photo_count}/{TARGET_PHOTOS} images")
        key = cv2.waitKey(30) & 0xFF
        if key in (ord("q"), ord("Q")):
            print("Capture stopped by user.")
            break
    cap.release()
    cv2.destroyAllWindows()
    print("Done.")

if __name__ == "__main__":
    main()
