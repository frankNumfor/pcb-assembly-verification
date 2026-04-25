# PCB Assembly Verification System

An AI-powered quality control system for verifying the presence of components on printed circuit boards (PCBs). The system uses MobileNetV3 neural networks trained on per-component classifiers and provides a real-time inspection GUI with manual and automatic modes.

Achieved **100% accuracy** across 88 production inspections during testing.

---

## Screenshots

**Successful inspection — all components present**
![HMI PASS](screenshots/hmi_pass.png)

**Failed inspection — missing components highlighted in red**
![HMI FAIL](screenshots/hmi_fail.png)

**Inspection history log**
![History Tab](screenshots/history_tab.png)

**Settings panel**
![Settings Tab](screenshots/settings_tab.png)

---

## How It Works

The system follows a five-stage pipeline:

```
capture_training_photos.py  →  define_Region_Of_Interest.py  →  create_dataset.py  →  train_models.py  →  HMI.py
        (collect data)               (label components)            (build dataset)       (train AI)        (inspect)
```

1. **Capture training photos** — Records 850 images of a "golden" (known-good) board using a fixed overhead webcam.
2. **Define ROIs** — Interactive GUI where you draw bounding boxes around each component to monitor.
3. **Create dataset** — Generates 35,000–50,000 labeled training images per board using ORB feature alignment, synthetic "missing" generation (inpainting + blur blending), and augmentation.
4. **Train models** — Trains one MobileNetV3-Small classifier per component (present vs. missing) using PyTorch with pretrained ImageNet weights.
5. **HMI** — Production GUI supporting manual and automatic inspection modes, live camera preview with ROI overlay, per-component status, statistics dashboard, CSV logging, and Excel export.

---

## Hardware Requirements

| Component | Specification |
|---|---|
| OS | Windows 10/11 |
| GPU | NVIDIA GPU recommended (tested on RTX 5050) — CPU fallback supported |
| Camera | Logitech C920 or equivalent USB webcam (1280×720) |
| Lighting | 5W LED ring light, mounted overhead |
| Camera height | 25–35 cm above the board |

---

## Setup

**1. Install dependencies**
```bash
pip install -r requirements.txt
```

**2. Set the base directory**

In each script, update `BASE_DIR` to point to your working folder:
```python
BASE_DIR = r"C:\path\to\your\project"
```

**3. Create the folder structure**
```
boards/
└── Board1/
    ├── photos/        # raw training images
    ├── golden/        # golden_board.jpg
    ├── rois/          # component_rois.json
    ├── dataset/       # generated training data
    └── model/         # trained .pth files
```

---

## Usage

Run the scripts in order for each new board:

```bash
# Step 1 — collect 850 photos of the good board
python capture_training_photos.py

# Step 2 — draw bounding boxes around components
python define_Region_Of_Interest.py

# Step 3 — generate training dataset (~35k–50k images)
python create_dataset.py

# Step 4 — train one classifier per component (~4–7 hours with GPU)
python train_models.py

# Step 5 — launch the inspection interface
python HMI.py
```

### Inspection modes

| Mode | Description |
|---|---|
| **Manual** | Single inspection per button click — best for debugging |
| **Automatic** | Continuous inspections at a configurable interval (0.5–10s) — best for production |

### Result interpretation

- **✓ PASS** — all components detected above the confidence threshold
- **✗ FAIL** — one or more components missing or below threshold
- Each component shows its individual status and confidence score

---

## Multi-board support

The system supports any number of boards simultaneously. Switch between boards using the dropdown in the GUI — models load automatically. Each board maintains its own golden image, ROI definitions, dataset, and trained models.

---

## Output files

| File | Description |
|---|---|
| `inspection_log.csv` | Full inspection history with timestamps, results, and missing components |
| `inspection_results.xlsx` | Styled Excel export (colour-coded PASS/FAIL rows) |
| `results/` | Annotated result images saved after each inspection |
| `system_config.json` | Persisted settings (threshold, camera index, interval) |

---

## Tech Stack

- **PyTorch** + **TorchVision** — MobileNetV3-Small, transfer learning
- **OpenCV** — ORB feature detection, homography alignment, inpainting, image augmentation
- **Tkinter** — GUI framework
- **Pillow** — image handling for PyTorch transforms
- **openpyxl** — styled Excel export
- **NumPy** — array operations

---

