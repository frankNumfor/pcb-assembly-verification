import cv2
import torch
import torch.nn as nn
import numpy as np
import json
import os
import csv
import threading
import time
from datetime import datetime, timedelta
from torchvision import transforms, models
from PIL import Image, ImageTk
import tkinter as tk
from tkinter import ttk, messagebox, filedialog

BASE_DIR = r"C:\Users\Knightingale\Desktop\PCB DETECT\AI_Version"
BOARDS_DIR = os.path.join(BASE_DIR, "boards")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
SCRIPTS_DIR = os.path.join(BASE_DIR, "scripts")
CONFIG_PATH = os.path.join(BASE_DIR, "system_config.json")
LOG_PATH = os.path.join(BASE_DIR, "inspection_log.csv")
EXCEL_PATH = os.path.join(BASE_DIR, "inspection_results.xlsx")

for d in [BASE_DIR, BOARDS_DIR, RESULTS_DIR, SCRIPTS_DIR]:
    os.makedirs(d, exist_ok=True)

IMAGE_SIZE = 128

class SystemConfig:
    def __init__(self):
        self.confidence_threshold = 0.7
        self.auto_save_results = True
        self.show_confidence = True
        self.camera_index = 0
        self.selected_board = ""
        self.selected_mode = "Manual"
        self.auto_interval = 1.0
        self.load()

    def save(self):
        data = {
            'confidence_threshold': self.confidence_threshold,
            'auto_save_results': self.auto_save_results,
            'show_confidence': self.show_confidence,
            'camera_index': self.camera_index,
            'selected_board': self.selected_board,
            'selected_mode': self.selected_mode,
            'auto_interval': self.auto_interval
        }
        with open(CONFIG_PATH, 'w') as f:
            json.dump(data, f, indent=2)

    def load(self):
        if os.path.exists(CONFIG_PATH):
            try:
                with open(CONFIG_PATH, 'r') as f:
                    data = json.load(f)
                    self.confidence_threshold = data.get('confidence_threshold', 0.7)
                    self.auto_save_results = data.get('auto_save_results', True)
                    self.show_confidence = data.get('show_confidence', True)
                    self.camera_index = data.get('camera_index', 0)
                    self.selected_board = data.get('selected_board', "")
                    self.selected_mode = data.get('selected_mode', "Manual")
                    self.auto_interval = data.get('auto_interval', 1.0)
            except:
                pass

config = SystemConfig()

class BoardManager:
    @staticmethod
    def get_boards():
        if not os.path.exists(BOARDS_DIR):
            return []
        boards = []
        for d in os.listdir(BOARDS_DIR):
            board_path = os.path.join(BOARDS_DIR, d)
            if os.path.isdir(board_path):
                model_dir = os.path.join(board_path, "model")
                if os.path.exists(model_dir):
                    boards.append(d)
        return sorted(boards)

    @staticmethod
    def get_board_path(name):
        return os.path.join(BOARDS_DIR, name)

    @staticmethod
    def board_is_ready(name):
        board_path = os.path.join(BOARDS_DIR, name)
        golden = os.path.join(board_path, "golden", "golden_board.jpg")
        if not os.path.exists(golden):
            return False, "Golden image not found"
        rois = os.path.join(board_path, "rois", "component_rois.json")
        if not os.path.exists(rois):
            return False, "ROIs not defined"
        model_dir = os.path.join(board_path, "model")
        if not os.path.exists(model_dir):
            return False, "Models not trained"
        models_list = [f for f in os.listdir(model_dir) if f.endswith('.pth')]
        if not models_list:
            return False, "No trained models found"
        return True, f"Ready ({len(models_list)} components)"

    @staticmethod
    def get_component_count(name):
        rois_path = os.path.join(BOARDS_DIR, name, "rois", "component_rois.json")
        if os.path.exists(rois_path):
            try:
                with open(rois_path, 'r') as f:
                    rois = json.load(f)
                return len(rois)
            except:
                pass
        return 0

class CameraManager:
    def __init__(self):
        self.cap = None
        self.is_open = False

    def open(self, index=0):
        if self.is_open:
            self.release()
        self.cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
        if not self.cap.isOpened():
            self.cap = cv2.VideoCapture(index)
        if self.cap.isOpened():
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            self.is_open = True
            return True
        return False

    def read(self):
        if not self.is_open:
            return None
        ret, frame = self.cap.read()
        return frame if ret else None

    def release(self):
        if self.cap:
            self.cap.release()
        self.is_open = False

camera = CameraManager()

class AIModelManager:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.models = {}
        self.rois = []
        self.golden_img = None
        self.current_board = ""
        self.transform = transforms.Compose([
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
        self.is_loaded = False

    def load_single_model(self, model_path):
        model = models.mobilenet_v3_small(weights=None)
        num_features = model.classifier[3].in_features
        model.classifier[3] = nn.Linear(num_features, 2)
        checkpoint = torch.load(model_path, map_location=self.device)
        model.load_state_dict(checkpoint['model_state_dict'])
        model = model.to(self.device)
        model.eval()
        return model, checkpoint.get('accuracy', 0)

    def load_board(self, board_name):
        self.models = {}
        self.rois = []
        self.golden_img = None
        self.is_loaded = False
        self.current_board = board_name
        if not board_name:
            return False, "No board selected"
        board_path = BoardManager.get_board_path(board_name)
        rois_path = os.path.join(board_path, "rois", "component_rois.json")
        if not os.path.exists(rois_path):
            return False, f"ROIs not found for {board_name}"
        try:
            with open(rois_path, 'r') as f:
                self.rois = json.load(f)
        except Exception as e:
            return False, f"Error loading ROIs: {e}"
        golden_path = os.path.join(board_path, "golden", "golden_board.jpg")
        if not os.path.exists(golden_path):
            return False, f"Golden image not found for {board_name}"
        self.golden_img = cv2.imread(golden_path)
        if self.golden_img is None:
            return False, "Failed to load golden image"
        model_dir = os.path.join(board_path, "model")
        missing_models = []
        loaded_models = []
        for roi in self.rois:
            name = roi['name']
            model_path = os.path.join(model_dir, f"{name}_model.pth")
            if os.path.exists(model_path):
                try:
                    model, accuracy = self.load_single_model(model_path)
                    self.models[name] = model
                    loaded_models.append(name)
                except Exception as e:
                    missing_models.append(f"{name}")
            else:
                missing_models.append(name)
        if missing_models:
            return False, f"Missing models: {', '.join(missing_models)}"
        self.is_loaded = True
        return True, f"Loaded {len(self.models)} models for {board_name}"

    def align_image(self, test_img):
        if self.golden_img is None:
            return test_img
        try:
            gray_test = cv2.cvtColor(test_img, cv2.COLOR_BGR2GRAY)
            gray_golden = cv2.cvtColor(self.golden_img, cv2.COLOR_BGR2GRAY)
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
            h, w = self.golden_img.shape[:2]
            return cv2.warpPerspective(test_img, M, (w, h))
        except:
            return test_img

    def crop_roi(self, image, roi):
        x1, y1, x2, y2 = roi['x1'], roi['y1'], roi['x2'], roi['y2']
        h, w = image.shape[:2]
        x1, x2 = max(0, min(x1, w-1)), max(0, min(x2, w))
        y1, y2 = max(0, min(y1, h-1)), max(0, min(y2, h))
        crop = image[y1:y2, x1:x2]
        return crop if crop.size > 0 else None

    def predict(self, model, image_crop):
        image_rgb = cv2.cvtColor(image_crop, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(image_rgb)
        input_tensor = self.transform(pil_image).unsqueeze(0).to(self.device)
        with torch.no_grad():
            outputs = model(input_tensor)
            probabilities = torch.softmax(outputs, dim=1)
            confidence, predicted = torch.max(probabilities, 1)
        return predicted.item(), confidence.item()

    def inspect(self, frame):
        if not self.is_loaded:
            return None, None, "Models not loaded"
        aligned = self.align_image(frame)
        results = {}
        for roi in self.rois:
            name = roi['name']
            if name not in self.models:
                results[name] = {'status': 'ERROR', 'confidence': 0.0, 'roi': roi}
                continue
            crop = self.crop_roi(aligned, roi)
            if crop is None:
                results[name] = {'status': 'ERROR', 'confidence': 0.0, 'roi': roi}
                continue
            prediction, confidence = self.predict(self.models[name], crop)
            status = 'PRESENT' if prediction == 1 and confidence >= config.confidence_threshold else 'MISSING'
            results[name] = {'status': status, 'confidence': confidence, 'roi': roi}
        return results, aligned, None

ai_manager = AIModelManager()

FIELDNAMES = ['timestamp', 'board', 'result', 'total_components', 'missing_count', 'missing_components']

def migrate_csv_if_needed():
    if not os.path.exists(LOG_PATH):
        return
    try:
        with open(LOG_PATH, 'r', encoding='utf-8') as f:
            first_line = f.readline().strip()
            if 'board' in first_line:
                return
        old_rows = []
        with open(LOG_PATH, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for row in reader:
                old_rows.append(row)
        backup_path = LOG_PATH + '.backup'
        os.rename(LOG_PATH, backup_path)
        with open(LOG_PATH, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
            writer.writeheader()
            for old_row in old_rows:
                new_row = {
                    'timestamp': old_row.get('timestamp', ''),
                    'board': old_row.get('board', 'N/A'),
                    'result': old_row.get('result', ''),
                    'total_components': old_row.get('total_components', ''),
                    'missing_count': old_row.get('missing_count', ''),
                    'missing_components': old_row.get('missing_components', '')
                }
                writer.writerow(new_row)
    except:
        pass

def append_log(row):
    file_exists = os.path.exists(LOG_PATH)
    if file_exists:
        migrate_csv_if_needed()
    with open(LOG_PATH, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)

def export_to_excel():
    try:
        import importlib
        openpyxl = importlib.import_module('openpyxl')
        openpyxl_styles = importlib.import_module('openpyxl.styles')
    except ImportError:
        return False, "openpyxl not installed. Install with: pip install openpyxl"
    if not os.path.exists(LOG_PATH):
        return False, "No inspection data to export"
    try:
        Workbook = openpyxl.Workbook
        Font = openpyxl_styles.Font
        Alignment = openpyxl_styles.Alignment
        PatternFill = openpyxl_styles.PatternFill
        wb = Workbook()
        ws = wb.active
        ws.title = "Inspection Results"
        headers = ['Time', 'Board', 'Result', 'Components', 'Missing Count', 'Missing Components']
        header_fill = PatternFill(start_color="0f3460", end_color="0f3460", fill_type="solid")
        header_font = Font(bold=True, color="FFFFFF")
        for col, header in enumerate(headers, 1):
            cell = ws.cell(row=1, column=col, value=header)
            cell.fill = header_fill
            cell.font = header_font
            cell.alignment = Alignment(horizontal='center')
        with open(LOG_PATH, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for row_idx, row in enumerate(reader, 2):
                ws.cell(row=row_idx, column=1, value=row.get('timestamp', ''))
                ws.cell(row=row_idx, column=2, value=row.get('board', 'N/A'))
                result_cell = ws.cell(row=row_idx, column=3, value=row.get('result', ''))
                if row.get('result') == 'PASS':
                    result_cell.fill = PatternFill(start_color="27ae60", end_color="27ae60", fill_type="solid")
                    result_cell.font = Font(bold=True, color="FFFFFF")
                elif row.get('result') == 'FAIL':
                    result_cell.fill = PatternFill(start_color="e74c3c", end_color="e74c3c", fill_type="solid")
                    result_cell.font = Font(bold=True, color="FFFFFF")
                ws.cell(row=row_idx, column=4, value=row.get('total_components', ''))
                ws.cell(row=row_idx, column=5, value=row.get('missing_count', ''))
                ws.cell(row=row_idx, column=6, value=row.get('missing_components', ''))
        ws.column_dimensions['A'].width = 20
        ws.column_dimensions['B'].width = 12
        ws.column_dimensions['C'].width = 10
        ws.column_dimensions['D'].width = 12
        ws.column_dimensions['E'].width = 14
        ws.column_dimensions['F'].width = 50
        wb.save(EXCEL_PATH)
        return True, EXCEL_PATH
    except Exception as e:
        return False, str(e)

def get_statistics():
    stats = {'total': 0, 'passed': 0, 'failed': 0, 'pass_rate': 0.0}
    if not os.path.exists(LOG_PATH):
        return stats
    try:
        with open(LOG_PATH, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for row in reader:
                stats['total'] += 1
                if row.get('result') == 'PASS':
                    stats['passed'] += 1
                else:
                    stats['failed'] += 1
    except:
        pass
    if stats['total'] > 0:
        stats['pass_rate'] = (stats['passed'] / stats['total']) * 100
    return stats

class PCBInspectionApp:
    def __init__(self, root):
        self.root = root
        self.root.title("PCB Inspection System")
        self.root.geometry("1450x900")
        self.root.configure(bg="#1a1a2e")
        self.preview_active = False
        self.auto_inspection_running = False
        self.last_results = None
        self.inspection_count = 0
        if not camera.open(config.camera_index):
            messagebox.showwarning("Camera", "Could not open camera.")
        self.setup_styles()
        self.setup_ui()
        boards = BoardManager.get_boards()
        if config.selected_board and config.selected_board in boards:
            self.board_var.set(config.selected_board)
            self.on_board_changed(None)
        elif boards:
            self.board_var.set(boards[0])
            self.on_board_changed(None)
        self.mode_var.set(config.selected_mode)
        self.on_mode_changed(None)
        self.update_statistics()

    def setup_styles(self):
        style = ttk.Style()
        style.theme_use('clam')
        style.configure('TNotebook', background='#1a1a2e')
        style.configure('TNotebook.Tab', background='#16213e', foreground='white',
                        padding=[20, 10], font=('Segoe UI', 11, 'bold'))
        style.map('TNotebook.Tab', background=[('selected', '#0f3460')])
        style.configure('Treeview', background='#16213e', foreground='white',
                        fieldbackground='#16213e', rowheight=25)
        style.configure('Treeview.Heading', background='#0f3460',
                        foreground='white', font=('Segoe UI', 10, 'bold'))
        style.map('Treeview', background=[('selected', '#0f3460')])
        style.configure('TCombobox', font=('Segoe UI', 12))

    def setup_ui(self):
        self.create_header()
        self.notebook = ttk.Notebook(self.root)
        self.notebook.pack(fill='both', expand=True, padx=10, pady=(0, 10))
        self.create_inspect_tab()
        self.create_history_tab()
        self.create_settings_tab()
        self.create_help_tab()

    def create_header(self):
        header = tk.Frame(self.root, bg='#0f3460', height=120)
        header.pack(fill='x')
        header.pack_propagate(False)
        top_row = tk.Frame(header, bg='#0f3460')
        top_row.pack(fill='x', padx=20, pady=(10, 5))
        tk.Label(top_row, text="🔬", font=('Segoe UI', 28),
                 bg='#0f3460').pack(side='left', padx=(0, 10))
        title_block = tk.Frame(top_row, bg='#0f3460')
        title_block.pack(side='left')
        tk.Label(title_block, text="PCB Inspection System",
                 font=('Segoe UI', 20, 'bold'), fg='white', bg='#0f3460').pack(anchor='w')
        tk.Label(title_block, text="Neural Network Component Detection • MobileNetV3",
                 font=('Segoe UI', 10), fg='#a0a0a0', bg='#0f3460').pack(anchor='w')
        right = tk.Frame(top_row, bg='#0f3460')
        right.pack(side='right')
        device_text = "⚡ GPU" if ai_manager.device.type == "cuda" else "🔬 CPU"
        device_color = "#27ae60" if ai_manager.device.type == "cuda" else "#f39c12"
        tk.Label(right, text=device_text, font=('Segoe UI', 10, 'bold'),
                 fg=device_color, bg='#0f3460').pack(side='right', padx=10)
        self.model_status_label = tk.Label(right, text="Select a board",
                                           font=('Segoe UI', 10, 'bold'), fg='#f39c12', bg='#0f3460')
        self.model_status_label.pack(side='right', padx=10)
        bottom_row = tk.Frame(header, bg='#0f3460')
        bottom_row.pack(fill='x', padx=20, pady=(5, 10))
        tk.Label(bottom_row, text="Select Board:", font=('Segoe UI', 12, 'bold'),
                 fg='white', bg='#0f3460').pack(side='left', padx=(0, 10))
        self.board_var = tk.StringVar()
        boards = BoardManager.get_boards()
        self.board_dropdown = ttk.Combobox(
            bottom_row,
            textvariable=self.board_var,
            values=boards,
            state='readonly',
            width=15,
            font=('Segoe UI', 12)
        )
        self.board_dropdown.pack(side='left', padx=5)
        self.board_dropdown.bind('<<ComboboxSelected>>', self.on_board_changed)
        tk.Button(
            bottom_row,
            text="↻",
            command=self.refresh_boards,
            font=('Segoe UI', 12),
            bg='#16213e',
            fg='white',
            bd=0,
            padx=10,
            pady=2
        ).pack(side='left', padx=5)
        self.board_status_label = tk.Label(
            bottom_row,
            text="",
            font=('Segoe UI', 10),
            fg='#a0a0a0',
            bg='#0f3460'
        )
        self.board_status_label.pack(side='left', padx=(10, 20))
        tk.Label(bottom_row, text="|", font=('Segoe UI', 14), fg='#4a4a6a',
                 bg='#0f3460').pack(side='left', padx=10)
        tk.Label(bottom_row, text="Mode:", font=('Segoe UI', 12, 'bold'),
                 fg='white', bg='#0f3460').pack(side='left', padx=(10, 10))
        self.mode_var = tk.StringVar(value="Manual")
        self.mode_dropdown = ttk.Combobox(
            bottom_row,
            textvariable=self.mode_var,
            values=["Manual", "Automatic"],
            state='readonly',
            width=12,
            font=('Segoe UI', 12)
        )
        self.mode_dropdown.pack(side='left', padx=5)
        self.mode_dropdown.bind('<<ComboboxSelected>>', self.on_mode_changed)
        self.mode_status_label = tk.Label(
            bottom_row,
            text="Click inspect for each test",
            font=('Segoe UI', 10),
            fg='#a0a0a0',
            bg='#0f3460'
        )
        self.mode_status_label.pack(side='left', padx=10)

    def refresh_boards(self):
        boards = BoardManager.get_boards()
        self.board_dropdown['values'] = boards
        if boards and not self.board_var.get():
            self.board_var.set(boards[0])
            self.on_board_changed(None)

    def on_board_changed(self, event):
        board_name = self.board_var.get()
        if not board_name:
            return
        if self.auto_inspection_running:
            self.stop_auto_inspection()
        config.selected_board = board_name
        config.save()
        is_ready, status_msg = BoardManager.board_is_ready(board_name)
        if is_ready:
            self.board_status_label.config(text=f"✓ {status_msg}", fg='#27ae60')
            self.load_board_models(board_name)
        else:
            self.board_status_label.config(text=f"✗ {status_msg}", fg='#e74c3c')
            self.model_status_label.config(text="⚠ Board not ready", fg='#e74c3c')
            ai_manager.is_loaded = False
        self.init_component_display()

    def on_mode_changed(self, event):
        mode = self.mode_var.get()
        if self.auto_inspection_running:
            self.stop_auto_inspection()
        config.selected_mode = mode
        config.save()
        if mode == "Manual":
            self.mode_status_label.config(text="Click inspect for each test", fg='#a0a0a0')
            self.inspect_btn.config(text="🔬 RUN INSPECTION", bg='#3498db')
        else:
            self.mode_status_label.config(text=f"Auto-inspect every {config.auto_interval}s", fg='#f39c12')
            self.inspect_btn.config(text="🔬 START AUTO INSPECTION", bg='#27ae60')

    def load_board_models(self, board_name):
        self.model_status_label.config(text="⏳ Loading...", fg='#f39c12')
        self.root.update()
        def load():
            success, message = ai_manager.load_board(board_name)
            self.root.after(0, lambda: self.models_loaded_callback(success, message))
        threading.Thread(target=load, daemon=True).start()

    def models_loaded_callback(self, success, message):
        if success:
            self.model_status_label.config(text=f"✓ {message}", fg='#27ae60')
            self.init_component_display()
        else:
            self.model_status_label.config(text=f"⚠ {message}", fg='#e74c3c')

    def create_inspect_tab(self):
        tab = tk.Frame(self.notebook, bg='#1a1a2e')
        self.notebook.add(tab, text='  🔬 Inspect  ')
        main = tk.Frame(tab, bg='#1a1a2e')
        main.pack(fill='both', expand=True, padx=10, pady=10)
        left = tk.Frame(main, bg='#1a1a2e')
        left.pack(side='left', fill='both', expand=True, padx=(0, 10))
        ctrl = tk.Frame(left, bg='#1a1a2e')
        ctrl.pack(fill='x', pady=(0, 10))
        self.preview_btn = tk.Button(ctrl, text="▶ Start Preview",
                                     command=self.toggle_preview, font=('Segoe UI', 11, 'bold'),
                                     bg='#27ae60', fg='white', bd=0, padx=20, pady=8)
        self.preview_btn.pack(side='left', padx=5)
        self.preview_status = tk.Label(ctrl, text="● Preview Off",
                                       font=('Segoe UI', 10, 'bold'), fg='#e74c3c', bg='#1a1a2e')
        self.preview_status.pack(side='left', padx=15)
        preview_container = tk.Frame(left, bg='#16213e', relief='solid', bd=2)
        preview_container.pack(fill='both', expand=True)
        self.preview_label = tk.Label(preview_container,
                                      text="🔬 Camera Preview\n\nClick 'Start Preview'",
                                      font=('Segoe UI', 14), fg='#a0a0a0', bg='#16213e')
        self.preview_label.pack(expand=True)
        right = tk.Frame(main, bg='#1a1a2e', width=500)
        right.pack(side='right', fill='both', padx=(10, 0))
        right.pack_propagate(False)
        stats_frame = tk.Frame(right, bg='#1a1a2e')
        stats_frame.pack(fill='x', pady=(0, 10))
        self.stats_cards = {}
        for i, (key, label, color) in enumerate([('total', 'Total', '#3498db'),
                                                  ('passed', 'Passed', '#27ae60'),
                                                  ('failed', 'Failed', '#e74c3c'),
                                                  ('pass_rate', 'Rate', '#9b59b6')]):
            card = tk.Frame(stats_frame, bg='#16213e', relief='solid', bd=1)
            card.grid(row=0, column=i, sticky='nsew', padx=3, pady=3)
            stats_frame.grid_columnconfigure(i, weight=1)
            tk.Label(card, text=label, font=('Segoe UI', 9), fg='#a0a0a0',
                     bg='#16213e').pack(pady=(8, 0))
            self.stats_cards[key] = tk.Label(card, text='0', font=('Segoe UI', 18, 'bold'),
                                              fg=color, bg='#16213e')
            self.stats_cards[key].pack(pady=(0, 8))
        self.result_banner = tk.Frame(right, bg='#2c3e50', height=100)
        self.result_banner.pack(fill='x', pady=10)
        self.result_banner.pack_propagate(False)
        self.result_label = tk.Label(self.result_banner, text="READY",
                                     font=('Segoe UI', 36, 'bold'), fg='white', bg='#2c3e50')
        self.result_label.pack(expand=True)
        self.status_label = tk.Label(right, text="Select a board and click 'Run Inspection'",
                                     font=('Segoe UI', 11), fg='#a0a0a0', bg='#1a1a2e', wraplength=450)
        self.status_label.pack(pady=5)
        comp_container = tk.LabelFrame(right, text=" Component Status ",
                                       font=('Segoe UI', 11, 'bold'), fg='white', bg='#16213e',
                                       relief='solid', bd=1)
        comp_container.pack(fill='both', expand=True, pady=10)
        comp_canvas = tk.Canvas(comp_container, bg='#16213e', highlightthickness=0)
        self.component_frame = tk.Frame(comp_canvas, bg='#16213e')
        comp_canvas.create_window((0, 0), window=self.component_frame, anchor='nw')
        self.component_frame.bind("<Configure>", lambda e: comp_canvas.configure(
            scrollregion=comp_canvas.bbox("all")))
        comp_canvas.pack(fill='both', expand=True, padx=5, pady=5)
        self.component_labels = {}
        self.init_component_display()
        btn_frame = tk.Frame(right, bg='#1a1a2e')
        btn_frame.pack(fill='x', pady=10)
        self.inspect_btn = tk.Button(
            btn_frame,
            text="🔬 RUN INSPECTION",
            command=self.on_inspect_button_click,
            font=('Segoe UI', 14, 'bold'),
            bg='#3498db',
            fg='white',
            bd=0,
            padx=30,
            pady=15
        )
        self.inspect_btn.pack(fill='x', pady=5)
        self.auto_counter_label = tk.Label(
            btn_frame,
            text="",
            font=('Segoe UI', 10),
            fg='#a0a0a0',
            bg='#1a1a2e'
        )
        self.auto_counter_label.pack(pady=2)

    def init_component_display(self):
        for w in self.component_frame.winfo_children():
            w.destroy()
        if ai_manager.rois:
            for roi in ai_manager.rois:
                self.add_component_row(roi['name'], 'WAITING', 0.0)
        else:
            board = self.board_var.get()
            if board:
                tk.Label(self.component_frame,
                         text=f"Board '{board}' not ready.\n\nRun setup scripts to configure.",
                         font=('Segoe UI', 11), fg='#a0a0a0', bg='#16213e').pack(pady=20)
            else:
                tk.Label(self.component_frame,
                         text="No board selected.\n\nSelect a board from dropdown above.",
                         font=('Segoe UI', 11), fg='#a0a0a0', bg='#16213e').pack(pady=20)

    def add_component_row(self, name, status, confidence):
        row = tk.Frame(self.component_frame, bg='#16213e')
        row.pack(fill='x', pady=5, padx=5)
        if status == 'PRESENT':
            indicator, color, status_bg = "✓", '#27ae60', '#1e5631'
        elif status == 'MISSING':
            indicator, color, status_bg = "✗", '#e74c3c', '#5c1e1e'
        else:
            indicator, color, status_bg = "○", '#7f8c8d', '#2c3e50'
        tk.Label(row, text=indicator, font=('Segoe UI', 18, 'bold'), fg=color,
                 bg='#16213e', width=2).pack(side='left')
        tk.Label(row, text=name, font=('Segoe UI', 11), fg='white', bg='#16213e',
                 anchor='w').pack(side='left', padx=10, fill='x', expand=True)
        status_text = f"{status} ({confidence:.0%})" if config.show_confidence and confidence > 0 else status
        tk.Label(row, text=status_text, font=('Segoe UI', 10, 'bold'), fg=color,
                 bg=status_bg, padx=10, pady=2).pack(side='right')

    def update_component_display(self, results):
        for w in self.component_frame.winfo_children():
            w.destroy()
        if results:
            for name, data in results.items():
                self.add_component_row(name, data['status'], data['confidence'])

    def create_history_tab(self):
        tab = tk.Frame(self.notebook, bg='#1a1a2e')
        self.notebook.add(tab, text='  📋 History  ')
        content = tk.Frame(tab, bg='#1a1a2e')
        content.pack(fill='both', expand=True, padx=20, pady=20)
        tk.Label(content, text="Inspection History", font=('Segoe UI', 20, 'bold'),
                 fg='white', bg='#1a1a2e').pack(pady=(0, 15))
        btn_frame = tk.Frame(content, bg='#1a1a2e')
        btn_frame.pack(fill='x', pady=10)
        tk.Button(btn_frame, text="📄 Open CSV Log",
                  command=lambda: os.startfile(LOG_PATH) if os.path.exists(LOG_PATH)
                  else messagebox.showinfo("Info", "No log file yet"),
                  font=('Segoe UI', 11, 'bold'), bg='#3498db', fg='white', bd=0,
                  padx=20, pady=8).pack(side='left', padx=5)
        tk.Button(btn_frame, text="📊 Export to Excel", command=self.export_excel,
                  font=('Segoe UI', 11, 'bold'), bg='#27ae60', fg='white', bd=0,
                  padx=20, pady=8).pack(side='left', padx=5)
        tk.Button(btn_frame, text="📁 Results Folder", command=lambda: os.startfile(RESULTS_DIR),
                  font=('Segoe UI', 11, 'bold'), bg='#9b59b6', fg='white', bd=0,
                  padx=20, pady=8).pack(side='left', padx=5)
        tk.Button(btn_frame, text="↻ Refresh", command=self.refresh_history,
                  font=('Segoe UI', 11, 'bold'), bg='#95a5a6', fg='white', bd=0,
                  padx=20, pady=8).pack(side='left', padx=5)
        table_frame = tk.Frame(content, bg='#16213e', relief='solid', bd=1)
        table_frame.pack(fill='both', expand=True, pady=10)
        columns = ('time', 'board', 'result', 'components', 'missing')
        self.history_tree = ttk.Treeview(table_frame, columns=columns, show='headings', height=20)
        self.history_tree.heading('time', text='Time', anchor='w')
        self.history_tree.heading('board', text='Board', anchor='center')
        self.history_tree.heading('result', text='Result', anchor='center')
        self.history_tree.heading('components', text='Components', anchor='center')
        self.history_tree.heading('missing', text='Missing', anchor='w')
        self.history_tree.column('time', width=150, minwidth=150, anchor='w')
        self.history_tree.column('board', width=80, minwidth=80, anchor='center')
        self.history_tree.column('result', width=70, minwidth=70, anchor='center')
        self.history_tree.column('components', width=90, minwidth=90, anchor='center')
        self.history_tree.column('missing', width=400, minwidth=200, anchor='w')
        scrollbar = ttk.Scrollbar(table_frame, orient='vertical', command=self.history_tree.yview)
        self.history_tree.configure(yscrollcommand=scrollbar.set)
        self.history_tree.pack(side='left', fill='both', expand=True)
        scrollbar.pack(side='right', fill='y')
        self.refresh_history()

    def export_excel(self):
        success, result = export_to_excel()
        if success:
            messagebox.showinfo("Export Successful", f"Data exported to:\n{result}")
            os.startfile(result)
        else:
            messagebox.showerror("Export Failed", result)

    def refresh_history(self):
        for item in self.history_tree.get_children():
            self.history_tree.delete(item)
        if not os.path.exists(LOG_PATH):
            return
        migrate_csv_if_needed()
        try:
            with open(LOG_PATH, 'r', encoding='utf-8') as f:
                reader = csv.DictReader(f)
                rows = list(reader)
                for row in reversed(rows[-100:]):
                    timestamp = row.get('timestamp', '')
                    board = row.get('board', 'N/A')
                    result = row.get('result', '')
                    total_comp = row.get('total_components', '0')
                    missing = row.get('missing_components', '')
                    if not board or board == '':
                        board = 'N/A'
                    if not missing or missing == '' or missing.lower() == 'none':
                        missing = 'None'
                    self.history_tree.insert('', 'end', values=(
                        timestamp, board, result, total_comp, missing
                    ))
        except:
            pass

    def create_settings_tab(self):
        tab = tk.Frame(self.notebook, bg='#1a1a2e')
        self.notebook.add(tab, text='  ⚡ Settings  ')
        content = tk.Frame(tab, bg='#1a1a2e')
        content.pack(fill='both', expand=True, padx=40, pady=30)
        tk.Label(content, text="Settings", font=('Segoe UI', 20, 'bold'),
                 fg='white', bg='#1a1a2e').pack(pady=(0, 30))
        general_frame = tk.LabelFrame(content, text=" General Settings ",
                                      font=('Segoe UI', 11, 'bold'), fg='white', bg='#16213e',
                                      relief='solid', bd=1)
        general_frame.pack(fill='x', pady=10)
        self.setting_vars = {}
        for label, key, default, help_text in [
            ("Confidence Threshold (0.0-1.0):", "confidence",
             str(config.confidence_threshold), "Lower=sensitive, Higher=strict"),
            ("Camera Index (0,1,2...):", "camera", str(config.camera_index),
             "Change if wrong camera"),
        ]:
            row = tk.Frame(general_frame, bg='#16213e')
            row.pack(fill='x', padx=20, pady=15)
            left = tk.Frame(row, bg='#16213e')
            left.pack(side='left', fill='x', expand=True)
            tk.Label(left, text=label, font=('Segoe UI', 11), fg='white',
                     bg='#16213e').pack(anchor='w')
            tk.Label(left, text=help_text, font=('Segoe UI', 9), fg='#a0a0a0',
                     bg='#16213e').pack(anchor='w')
            var = tk.StringVar(value=default)
            tk.Entry(row, textvariable=var, width=15, font=('Segoe UI', 11)).pack(side='right', padx=5)
            self.setting_vars[key] = var
        conf_frame = tk.Frame(general_frame, bg='#16213e')
        conf_frame.pack(fill='x', padx=20, pady=15)
        self.show_conf_var = tk.BooleanVar(value=config.show_confidence)
        tk.Checkbutton(conf_frame, text="Show confidence percentages",
                       variable=self.show_conf_var, font=('Segoe UI', 11), fg='white',
                       bg='#16213e', selectcolor='#0f3460').pack(anchor='w')
        self.auto_save_var = tk.BooleanVar(value=config.auto_save_results)
        tk.Checkbutton(conf_frame, text="Auto-save result images",
                       variable=self.auto_save_var, font=('Segoe UI', 11), fg='white',
                       bg='#16213e', selectcolor='#0f3460').pack(anchor='w')
        auto_frame = tk.LabelFrame(content, text=" Automatic Mode Settings ",
                                   font=('Segoe UI', 11, 'bold'), fg='white', bg='#16213e',
                                   relief='solid', bd=1)
        auto_frame.pack(fill='x', pady=10)
        row = tk.Frame(auto_frame, bg='#16213e')
        row.pack(fill='x', padx=20, pady=15)
        left = tk.Frame(row, bg='#16213e')
        left.pack(side='left', fill='x', expand=True)
        tk.Label(left, text="Inspection Interval (seconds):", font=('Segoe UI', 11),
                 fg='white', bg='#16213e').pack(anchor='w')
        tk.Label(left, text="Time between automatic inspections (0.5 - 10.0)",
                 font=('Segoe UI', 9), fg='#a0a0a0', bg='#16213e').pack(anchor='w')
        self.setting_vars['auto_interval'] = tk.StringVar(value=str(config.auto_interval))
        tk.Entry(row, textvariable=self.setting_vars['auto_interval'], width=15,
                 font=('Segoe UI', 11)).pack(side='right', padx=5)
        btn_frame = tk.Frame(content, bg='#1a1a2e')
        btn_frame.pack(fill='x', pady=20)
        tk.Button(btn_frame, text="💾 Save Settings", command=self.save_settings,
                  font=('Segoe UI', 12, 'bold'), bg='#27ae60', fg='white', bd=0,
                  padx=30, pady=12).pack(side='left', padx=5)
        tk.Button(btn_frame, text="📁 Open Scripts Folder",
                  command=lambda: os.startfile(SCRIPTS_DIR),
                  font=('Segoe UI', 12, 'bold'), bg='#3498db', fg='white', bd=0,
                  padx=30, pady=12).pack(side='left', padx=5)
        tk.Button(btn_frame, text="📁 Open Boards Folder",
                  command=lambda: os.startfile(BOARDS_DIR),
                  font=('Segoe UI', 12, 'bold'), bg='#9b59b6', fg='white', bd=0,
                  padx=30, pady=12).pack(side='left', padx=5)

    def save_settings(self):
        try:
            config.confidence_threshold = float(self.setting_vars['confidence'].get())
            new_camera = int(self.setting_vars['camera'].get())
            config.show_confidence = self.show_conf_var.get()
            config.auto_save_results = self.auto_save_var.get()
            auto_interval = float(self.setting_vars['auto_interval'].get())
            if auto_interval < 0.5:
                auto_interval = 0.5
            elif auto_interval > 10.0:
                auto_interval = 10.0
            config.auto_interval = auto_interval
            if new_camera != config.camera_index:
                config.camera_index = new_camera
                camera.open(new_camera)
            config.save()
            if self.mode_var.get() == "Automatic":
                self.mode_status_label.config(text=f"Auto-inspect every {config.auto_interval}s")
            messagebox.showinfo("Success", "Settings saved!")
        except Exception as e:
            messagebox.showerror("Error", f"Invalid input: {e}")

    def create_help_tab(self):
        tab = tk.Frame(self.notebook, bg='#1a1a2e')
        self.notebook.add(tab, text='  ❓ Help  ')
        help_text = """
PCB INSPECTION SYSTEM - USER GUIDE
═══════════════════════════════════════════════
   MULTI-BOARD SUPPORT:
   • Select board from dropdown at top of screen
   • Each board has its own models and ROIs

   INSPECTION MODES:

   MANUAL MODE:
   • Click 'Run Inspection' for each board you want to test
   • Best for: occasional testing, debugging, careful inspection

   AUTOMATIC MODE:
   • Click 'Start Auto Inspection' once to begin
   • System inspects continuously at set interval
   • Click 'Stop Auto Inspection' to end
   • Best for: production line, high-volume testing
   • Adjust interval in Settings tab (default: 1 second)

   DAILY INSPECTION:
   1. Select board from dropdown
   2. Select mode (Manual or Automatic)
   3. Click 'Start Preview'
   4. Place PCB under camera
   5. Click inspection button
   6. GREEN ✓ = PRESENT | RED ✗ = MISSING

   STATISTICS & EXPORT:
   • Stats update automatically after each inspection
   • History tab shows all past inspections
   • Click 'Export to Excel' for analysis

   ADJUSTING SETTINGS:
   • Confidence Threshold: Lower=sensitive, Higher=strict
   • Auto Interval: Time between automatic inspections
   • Camera Index: Change if wrong camera selected

   TIPS:
   ✓ Consistent lighting (ring light)
   ✓ Fixed camera position
   ✓ Use Automatic mode for production
   ✓ Use Manual mode for debugging
        """
        content = tk.Frame(tab, bg='#16213e')
        content.pack(fill='both', expand=True, padx=20, pady=20)
        text = tk.Text(content, wrap='word', font=('Consolas', 11), bg='#16213e',
                       fg='#e0e0e0', padx=20, pady=20, relief='flat')
        text.insert('1.0', help_text)
        text.config(state='disabled')
        text.pack(fill='both', expand=True)

    def toggle_preview(self):
        self.preview_active = not self.preview_active
        if self.preview_active:
            self.preview_btn.config(text="⏹ Stop Preview", bg='#e74c3c')
            self.preview_status.config(text="● Preview On", fg='#27ae60')
            threading.Thread(target=self.preview_loop, daemon=True).start()
        else:
            self.preview_btn.config(text="▶ Start Preview", bg='#27ae60')
            self.preview_status.config(text="● Preview Off", fg='#e74c3c')

    def preview_loop(self):
        while self.preview_active:
            frame = camera.read()
            if frame is not None:
                display = frame.copy()
                if ai_manager.rois:
                    for roi in ai_manager.rois:
                        x1, y1, x2, y2 = roi['x1'], roi['y1'], roi['x2'], roi['y2']
                        if self.last_results and roi['name'] in self.last_results:
                            color = (0, 255, 0) if self.last_results[roi['name']]['status'] == 'PRESENT' else (0, 0, 255)
                        else:
                            color = (0, 255, 255)
                        cv2.rectangle(display, (x1, y1), (x2, y2), color, 2)
                        cv2.putText(display, roi['name'], (x1, y1-5),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
                h, w = display.shape[:2]
                if h > 550:
                    scale = 550 / h
                    display = cv2.resize(display, (int(w * scale), int(h * scale)))
                rgb = cv2.cvtColor(display, cv2.COLOR_BGR2RGB)
                photo = ImageTk.PhotoImage(image=Image.fromarray(rgb))
                self.preview_label.config(image=photo, text='')
                self.preview_label.image = photo
            time.sleep(0.033)

    def on_inspect_button_click(self):
        mode = self.mode_var.get()
        if mode == "Manual":
            self.run_inspection()
        else:
            if self.auto_inspection_running:
                self.stop_auto_inspection()
            else:
                self.start_auto_inspection()

    def start_auto_inspection(self):
        if not ai_manager.is_loaded:
            board = self.board_var.get()
            if not board:
                messagebox.showerror("Error", "No board selected.\n\nSelect a board from the dropdown.")
            else:
                messagebox.showerror("Error", f"Board '{board}' is not ready.\n\nRun setup scripts to configure this board.")
            return
        self.auto_inspection_running = True
        self.inspect_btn.config(text="⏹ STOP AUTO INSPECTION", bg='#e74c3c')
        self.mode_status_label.config(text=f"🔬 Auto-inspecting every {config.auto_interval}s", fg='#27ae60')
        self.auto_counter_label.config(text="Auto inspection running...", fg='#27ae60')
        self.mode_dropdown.config(state='disabled')
        self.board_dropdown.config(state='disabled')
        self.auto_inspection_loop()

    def stop_auto_inspection(self):
        self.auto_inspection_running = False
        self.inspect_btn.config(text="🔬 START AUTO INSPECTION", bg='#27ae60')
        self.mode_status_label.config(text=f"Auto-inspect every {config.auto_interval}s", fg='#f39c12')
        self.auto_counter_label.config(text="Auto inspection stopped", fg='#a0a0a0')
        self.mode_dropdown.config(state='readonly')
        self.board_dropdown.config(state='readonly')

    def auto_inspection_loop(self):
        if self.auto_inspection_running:
            self.run_inspection()
            interval_ms = int(config.auto_interval * 1000)
            self.root.after(interval_ms, self.auto_inspection_loop)

    def run_inspection(self):
        if not ai_manager.is_loaded:
            board = self.board_var.get()
            if not board:
                messagebox.showerror("Error", "No board selected.\n\nSelect a board from the dropdown.")
            else:
                messagebox.showerror("Error", f"Board '{board}' is not ready.\n\nRun setup scripts to configure this board.")
            return
        self.result_label.config(text="⏳ INSPECTING...", bg='#f39c12')
        self.status_label.config(text="Analyzing...")
        self.root.update()
        frame = camera.read()
        if frame is None:
            if self.auto_inspection_running:
                self.result_label.config(text="⚠ NO CAMERA", bg='#e74c3c')
                self.status_label.config(text="Camera error - check connection", fg='#e74c3c')
            else:
                messagebox.showerror("Error", "Failed to capture image")
            return
        try:
            results, aligned, error = ai_manager.inspect(frame)
            if error:
                raise RuntimeError(error)
            self.last_results = results
            self.inspection_count += 1
            missing = [n for n, d in results.items() if d['status'] == 'MISSING']
            total_components = len(results)
            if missing:
                self.result_label.config(text="✗ FAIL", bg='#e74c3c')
                self.status_label.config(text=f"MISSING: {', '.join(missing)}", fg='#e74c3c')
                result = 'FAIL'
            else:
                self.result_label.config(text="✓ PASS", bg='#27ae60')
                self.status_label.config(text=f"All {total_components} components present", fg='#27ae60')
                result = 'PASS'
            self.update_component_display(results)
            if config.auto_save_results:
                self.save_result_image(aligned, results)
            board_name = self.board_var.get()
            append_log({
                'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                'board': board_name,
                'result': result,
                'total_components': total_components,
                'missing_count': len(missing),
                'missing_components': ', '.join(missing) if missing else 'None'
            })
            self.update_statistics()
            if self.auto_inspection_running:
                stats = get_statistics()
                self.auto_counter_label.config(
                    text=f"Inspections: {stats['total']} | Pass: {stats['passed']} | Fail: {stats['failed']}",
                    fg='#27ae60'
                )
        except Exception as e:
            self.result_label.config(text="ERROR", bg='#e74c3c')
            if not self.auto_inspection_running:
                messagebox.showerror("Error", str(e))

    def save_result_image(self, image, results):
        annotated = image.copy()
        for name, data in results.items():
            roi = data['roi']
            x1, y1, x2, y2 = roi['x1'], roi['y1'], roi['x2'], roi['y2']
            color = (0, 255, 0) if data['status'] == 'PRESENT' else (0, 0, 255)
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 3)
            label = f"{name}: {data['status']} ({data['confidence']:.0%})"
            cv2.putText(annotated, label, (x1, y1-5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        board_name = self.board_var.get()
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        cv2.imwrite(os.path.join(RESULTS_DIR, f"{board_name}_inspection_{timestamp}.jpg"), annotated)

    def update_statistics(self):
        stats = get_statistics()
        self.stats_cards['total'].config(text=str(stats['total']))
        self.stats_cards['passed'].config(text=str(stats['passed']))
        self.stats_cards['failed'].config(text=str(stats['failed']))
        self.stats_cards['pass_rate'].config(text=f"{stats['pass_rate']:.1f}%")

    def on_close(self):
        self.preview_active = False
        self.auto_inspection_running = False
        time.sleep(0.2)
        camera.release()
        self.root.destroy()

if __name__ == "__main__":
    root = tk.Tk()
    app = PCBInspectionApp(root)
    root.protocol("WM_DELETE_WINDOW", app.on_close)
    root.mainloop()
