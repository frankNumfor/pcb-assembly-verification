import cv2
import numpy as np
import json
import os
import random

BASE_DIR = r"C:\Users\Knightingale\Desktop\PCB DETECT\AI_Version"
BOARDS_DIR = os.path.join(BASE_DIR, "boards")
BOARD_NAME = "Board2"
CROP_SIZE = (128, 128)

def align_image_to_golden(test_img, golden_img):
    try:
        gray_test = cv2.cvtColor(test_img, cv2.COLOR_BGR2GRAY)
        gray_golden = cv2.cvtColor(golden_img, cv2.COLOR_BGR2GRAY)
        orb = cv2.ORB_create(nfeatures=1000)
        kp1, des1 = orb.detectAndCompute(gray_test, None)
        kp2, des2 = orb.detectAndCompute(gray_golden, None)
        if des1 is None or des2 is None:
            return test_img
        bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        matches = bf.match(des1, des2)
        matches = sorted(matches, key=lambda x: x.distance)[:50]
        if len(matches) < 10:
            return test_img
        src_pts = np.float32([kp1[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
        dst_pts = np.float32([kp2[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)
        M, _ = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
        if M is None:
            return test_img
        h, w = golden_img.shape[:2]
        return cv2.warpPerspective(test_img, M, (w, h))
    except Exception:
        return test_img

def crop_roi(image, roi, size=CROP_SIZE):
    x1, y1, x2, y2 = roi["x1"], roi["y1"], roi["x2"], roi["y2"]
    h, w = image.shape[:2]
    x1, x2 = max(0, min(x1, w - 1)), max(0, min(x2, w))
    y1, y2 = max(0, min(y1, h - 1)), max(0, min(y2, h))
    crop = image[y1:y2, x1:x2]
    if crop.size == 0:
        return None
    return cv2.resize(crop, size)

def generate_missing_inpaint(image, roi):
    x1, y1, x2, y2 = roi["x1"], roi["y1"], roi["x2"], roi["y2"]
    h, w = image.shape[:2]
    x1, x2 = max(0, min(x1, w - 1)), max(0, min(x2, w))
    y1, y2 = max(0, min(y1, h - 1)), max(0, min(y2, h))
    roi_h, roi_w = y2 - y1, x2 - x1
    if roi_h <= 0 or roi_w <= 0:
        return None
    result = image.copy()
    mask = np.zeros((h, w), dtype=np.uint8)
    margin_x = int(roi_w * 0.1)
    margin_y = int(roi_h * 0.1)
    inner_x1 = x1 + margin_x
    inner_y1 = y1 + margin_y
    inner_x2 = x2 - margin_x
    inner_y2 = y2 - margin_y
    if inner_x2 <= inner_x1 or inner_y2 <= inner_y1:
        return None
    mask[inner_y1:inner_y2, inner_x1:inner_x2] = 255
    return cv2.inpaint(result, mask, inpaintRadius=7, flags=cv2.INPAINT_TELEA)

def generate_missing_blur(image, roi):
    x1, y1, x2, y2 = roi["x1"], roi["y1"], roi["x2"], roi["y2"]
    h, w = image.shape[:2]
    x1, x2 = max(0, min(x1, w - 1)), max(0, min(x2, w))
    y1, y2 = max(0, min(y1, h - 1)), max(0, min(y2, h))
    result = image.copy()
    roi_region = result[y1:y2, x1:x2]
    if roi_region.size == 0:
        return None
    edge_colors = []
    if y1 > 0:
        edge_colors.extend(image[y1 - 1, x1:x2].tolist())
    if y2 < h:
        edge_colors.extend(image[y2, x1:x2].tolist())
    if edge_colors:
        avg_color = np.mean(edge_colors, axis=0).astype(np.uint8)
    else:
        avg_color = np.array([34, 139, 34], dtype=np.uint8)
    base = np.full_like(roi_region, avg_color)
    noise = np.random.normal(0, 10, roi_region.shape).astype(np.int16)
    base = np.clip(base.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    blurred = cv2.GaussianBlur(roi_region, (31, 31), 0)
    mixed = cv2.addWeighted(base, 0.6, blurred, 0.4, 0)
    result[y1:y2, x1:x2] = mixed
    return result

def augment_image(image):
    result = image.copy()
    if random.random() > 0.5:
        alpha = random.uniform(0.8, 1.2)
        result = cv2.convertScaleAbs(result, alpha=alpha, beta=0)
    if random.random() > 0.5:
        alpha = random.uniform(0.8, 1.2)
        mean = np.mean(result)
        result = cv2.convertScaleAbs(result, alpha=alpha, beta=mean * (1 - alpha))
    if random.random() > 0.7:
        noise = np.random.normal(0, 5, result.shape).astype(np.int16)
        result = np.clip(result.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    return result

def main():
    board_path = os.path.join(BOARDS_DIR, BOARD_NAME)
    golden_dir = os.path.join(board_path, "golden")
    photos_dir = os.path.join(board_path, "photos")
    rois_dir = os.path.join(board_path, "rois")
    dataset_dir = os.path.join(board_path, "dataset")
    if not os.path.exists(board_path):
        print(f"ERROR: Board folder not found at {board_path}")
        return
    rois_path = os.path.join(rois_dir, "component_rois.json")
    if not os.path.exists(rois_path):
        print(f"ERROR: ROI file not found: {rois_path}")
        return
    with open(rois_path, "r") as f:
        rois = json.load(f)
    golden_path = os.path.join(golden_dir, "golden_board.jpg")
    if not os.path.exists(golden_path):
        print("ERROR: Golden image not found")
        return
    golden_img = cv2.imread(golden_path)
    if golden_img is None:
        print("ERROR: Golden image exists but OpenCV couldn't read it")
        return
    photo_files = [f for f in os.listdir(photos_dir) if f.endswith(".jpg")]
    if len(photo_files) < 50:
        print("WARNING: Very few training photos. Recommend at least ~200.")
        ans = input("Continue anyway? (y/n): ").strip().lower()
        if ans != "y":
            return
    for roi in rois:
        name = roi["name"]
        os.makedirs(os.path.join(dataset_dir, name, "present"), exist_ok=True)
        os.makedirs(os.path.join(dataset_dir, name, "missing"), exist_ok=True)
    print(f"Processing {len(photo_files)} photos...")
    for idx, photo_file in enumerate(photo_files):
        photo_path = os.path.join(photos_dir, photo_file)
        photo = cv2.imread(photo_path)
        if photo is None:
            continue
        aligned = align_image_to_golden(photo, golden_img)
        for roi in rois:
            name = roi["name"]
            present_dir = os.path.join(dataset_dir, name, "present")
            missing_dir = os.path.join(dataset_dir, name, "missing")
            crop = crop_roi(aligned, roi)
            if crop is not None:
                cv2.imwrite(os.path.join(present_dir, f"present_{idx:04d}.jpg"), crop)
                for aug_idx in range(2):
                    aug_crop = augment_image(crop)
                    cv2.imwrite(
                        os.path.join(present_dir, f"present_{idx:04d}_aug{aug_idx}.jpg"),
                        aug_crop,
                    )
            missing_img = generate_missing_inpaint(aligned, roi)
            if missing_img is not None:
                miss_crop = crop_roi(missing_img, roi)
                if miss_crop is not None:
                    cv2.imwrite(os.path.join(missing_dir, f"missing_{idx:04d}_v1.jpg"), miss_crop)
            missing_img2 = generate_missing_blur(aligned, roi)
            if missing_img2 is not None:
                miss_crop2 = crop_roi(missing_img2, roi)
                if miss_crop2 is not None:
                    cv2.imwrite(os.path.join(missing_dir, f"missing_{idx:04d}_v2.jpg"), miss_crop2)
                    aug_miss = augment_image(miss_crop2)
                    cv2.imwrite(os.path.join(missing_dir, f"missing_{idx:04d}_v2_aug.jpg"), aug_miss)
        if (idx + 1) % 50 == 0:
            print(f"Done {idx+1}/{len(photo_files)} photos")
    print("Dataset generation finished.")

if __name__ == "__main__":
    main()
