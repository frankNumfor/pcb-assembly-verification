import cv2
import json
import os

BASE_DIR = r"C:\Users\Knightingale\Desktop\PCB DETECT\AI_Version"
BOARDS_DIR = os.path.join(BASE_DIR, "boards")
BOARD_NAME = "Board2"

drawing = False
start_x, start_y = -1, -1
end_x, end_y = -1, -1
current_box = None
all_rois = []
temp_frame = None
original_frame = None

def mouse_callback(event, x, y, flags, param):
    global drawing, start_x, start_y, end_x, end_y, current_box, temp_frame, original_frame
    if event == cv2.EVENT_LBUTTONDOWN:
        drawing = True
        start_x, start_y = x, y
        end_x, end_y = x, y
    elif event == cv2.EVENT_MOUSEMOVE:
        if drawing:
            end_x, end_y = x, y
            temp_frame = original_frame.copy()
            draw_existing_rois(temp_frame)
            cv2.rectangle(temp_frame, (start_x, start_y), (end_x, end_y), (0, 255, 0), 2)
    elif event == cv2.EVENT_LBUTTONUP:
        drawing = False
        end_x, end_y = x, y
        x1 = min(start_x, end_x)
        y1 = min(start_y, end_y)
        x2 = max(start_x, end_x)
        y2 = max(start_y, end_y)
        if abs(x2 - x1) > 10 and abs(y2 - y1) > 10:
            current_box = (x1, y1, x2, y2)
        else:
            current_box = None

def draw_existing_rois(frame):
    colors = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0), (255, 0, 255), (0, 255, 255)]
    for i, roi in enumerate(all_rois):
        color = colors[i % len(colors)]
        x1, y1, x2, y2 = roi['x1'], roi['y1'], roi['x2'], roi['y2']
        name = roi['name']
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        label = f"{i+1}. {name}"
        (label_w, label_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(frame, (x1, y1 - 25), (x1 + label_w + 10, y1), color, -1)
        cv2.putText(frame, label, (x1 + 5, y1 - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

def main():
    global temp_frame, original_frame, current_box, all_rois
    board_path = os.path.join(BOARDS_DIR, BOARD_NAME)
    golden_dir = os.path.join(board_path, "golden")
    rois_dir = os.path.join(board_path, "rois")
    os.makedirs(rois_dir, exist_ok=True)
    golden_path = os.path.join(golden_dir, "golden_board.jpg")
    if not os.path.exists(golden_path):
        print(f"ERROR: Golden image not found at {golden_path}")
        return
    original_frame = cv2.imread(golden_path)
    temp_frame = original_frame.copy()
    rois_path = os.path.join(rois_dir, "component_rois.json")
    if os.path.exists(rois_path):
        with open(rois_path, 'r') as f:
            all_rois = json.load(f)
    window_name = f"Define ROIs - {BOARD_NAME}"
    cv2.namedWindow(window_name)
    cv2.setMouseCallback(window_name, mouse_callback)
    while True:
        display = temp_frame.copy() if temp_frame is not None else original_frame.copy()
        draw_existing_rois(display)
        if current_box and not drawing:
            cv2.rectangle(display, (current_box[0], current_box[1]),
                         (current_box[2], current_box[3]), (0, 255, 0), 2)
            cv2.putText(display, "Press ENTER to confirm",
                       (current_box[0], current_box[1] - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        cv2.putText(display, f"ROIs: {len(all_rois)} | ENTER=confirm | S=save | R=reset | Q=quit",
                   (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.imshow(window_name, display)
        key = cv2.waitKey(30) & 0xFF
        if key == 13 and current_box is not None:
            cv2.destroyAllWindows()
            name = input("Enter component name (e.g., Yellow_Capacitor): ").strip()
            if name:
                name = name.replace(' ', '_')
                roi = {
                    'name': name,
                    'x1': current_box[0],
                    'y1': current_box[1],
                    'x2': current_box[2],
                    'y2': current_box[3]
                }
                all_rois.append(roi)
            current_box = None
            temp_frame = original_frame.copy()
            cv2.namedWindow(window_name)
            cv2.setMouseCallback(window_name, mouse_callback)
        elif key == ord('s') or key == ord('S'):
            if len(all_rois) == 0:
                print("WARNING: No ROIs defined! Draw at least one box.")
            else:
                with open(rois_path, 'w') as f:
                    json.dump(all_rois, f, indent=2)
                annotated = original_frame.copy()
                draw_existing_rois(annotated)
                annotated_path = os.path.join(rois_dir, "golden_with_rois.jpg")
                cv2.imwrite(annotated_path, annotated)
                break
        elif key == ord('r') or key == ord('R'):
            all_rois = []
            current_box = None
            temp_frame = original_frame.copy()
        elif key == ord('q') or key == ord('Q'):
            break
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
