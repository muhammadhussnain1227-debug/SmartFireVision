# 🔥 Smart Fire Detection System v2.0

> **Professional-grade real-time fire & smoke detection** powered by YOLOv8 with advanced analytics, intuitive GUI dashboard, spatial heatmaps, and temporal validation for reliable fire detection in security and surveillance applications.

## 📋 Table of Contents
- [Features](#-features)
- [Requirements](#-requirements)
- [Installation](#-installation)
- [Project Structure](#-project-structure)
- [Quick Start](#-quick-start)
- [Usage Guide](#-usage-guide)
- [Configuration](#-configuration)
- [Troubleshooting](#-troubleshooting)

---

## 🌟 Features

| Feature | Details |
|---------|---------|
| 🎯 **Fire Intensity Levels** | LOW / MEDIUM / HIGH classification based on flame coverage |
| 📍 **Source Point Tracking** | Precise base-center coordinates of detected flames marked on frame |
| ↗️ **Spread Direction Analysis** | Real-time direction tracking (UP / DOWN / LEFT / RIGHT) per frame |
| 📈 **Growth Rate Calculation** | Percentage change in flame size over rolling temporal window |
| 🕐 **Temporal Validation** | Confirms fire only after 7/10 consecutive frames → **eliminates false positives** |
| 🗺️ **Spatial Heatmaps** | Accumulative risk map highlighting high-frequency fire zones |
| 🎬 **Multi-Format Support** | Video files (.mp4, .avi, .mov) & live webcam streams |
| 📊 **Analytics Export** | JSON & CSV reports with detection statistics |
| 💻 **Dual Interfaces** | Headless terminal mode or feature-rich GUI dashboard |

---

## 📋 Requirements

- **Python** 3.8+
- **CUDA** 11.8+ (optional but recommended for GPU acceleration)
- **Webcam or video files** for detection input

### Core Dependencies
- `torch>=2.4` — Deep learning framework
- `torchvision` — Computer vision utilities
- `ultralytics>=8.0` — YOLOv8 implementation
- `opencv-python` — Video processing
- `numpy<2.0` — Numerical computing
- `PyQt5` — GUI framework

See [requirements.txt](requirements.txt) for the full dependency list.

---

## 📁 Project Structure

```
fire_detection_project/
├── dataset/                    # Training dataset
│   ├── data/
│   │   ├── train/             # Training images + labels
│   │   ├── val/               # Validation images + labels
│   │   └── test/              # Test images + labels
│   └── data.yaml              # Dataset configuration
├── outputs/                    # Generated results
│   ├── detections/            # Output videos with annotations
│   ├── saved_frames/          # High-confidence fire frames
│   ├── heatmaps/              # Generated heatmap visualizations
│   └── reports/               # JSON + CSV analytics
├── models/
│   ├── weight/
│   │   └── best.pt            # Fine-tuned model weights
│   └── runs/                   # Training artifacts
├── train.py                    # Model training script
├── detect_video_advanced.py    # Headless detection engine
├── gui_dashboard.py            # GUI detection interface
├── requirements.txt            # Python dependencies
└── README.md                   # This file
```

---

## ⚙️ Installation

### 1. Clone & Navigate
```bash
cd fire_detection_project
```

### 2. Create Virtual Environment
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# Linux/macOS
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Verify Installation (Optional)
```bash
python -c "import torch; print(f'PyTorch: {torch.__version__}'); print(f'GPU Available: {torch.cuda.is_available()}')"
```

---

## 🚀 Quick Start

### Option A: GUI Dashboard (Recommended)
```bash
python gui_dashboard.py
```
The easiest way to get started:
1. Click **Open File** to select a video or **Use Webcam** for live camera
2. Adjust confidence threshold (0.0–1.0) using the slider
3. Toggle **Heatmap** overlay to visualize risk zones
4. View real-time stats: Fire Intensity, Direction, Growth Rate
5. Press **Stop** to end detection

### Option B: Command Line (Terminal)
```bash
python detect_video_advanced.py
```
Edit `CONFIG` at the script's top before running:
```python
CONFIG = {
    "video_path": "path/to/video.mp4",  # or 0 for webcam
    "conf_threshold": 0.30,              # adjustable detection confidence
    "output_path": "outputs/detections/",
    "enable_heatmap": True,
    ...
}
```

**Keyboard Controls:**
| Key | Action |
|-----|--------|
| `h` | Toggle heatmap overlay |
| `s` | Save screenshot |
| `q` | Quit detection |

### Train Custom Model
```bash
python train.py
```
- Trains for **50 epochs** with data augmentation
- Auto-detects and uses GPU if available
- Saves best weights to `runs/detect/fire_detector_v2/weights/best.pt`
- Outputs metrics: mAP, precision, recall

---

## ⚙️ Configuration

### Confidence Threshold
Lower values detect more fires (higher false positives):
- `0.30` — High sensitivity (recommended for security)
- `0.50` — Balanced (default)
- `0.70+` — High precision (fewer false alarms)

### Temporal Validation
Requires **7 out of 10 consecutive frames** to confirm a fire. Adjust in `detect_video_advanced.py`:
```python
CONFIRMATION_FRAMES = 7  # frames to confirm detection
VALIDATION_WINDOW = 10   # total frames to check
```

### Heatmap Settings
Modify output directory and accumulation settings in config:
```python
"heatmap_decay": 0.95,    # older detections fade over time
"heatmap_scale": 0.5,     # downscale for performance
```

---

## 🔧 Troubleshooting

### Issue: `ModuleNotFoundError: No module named 'torch'`
**Solution:** Activate virtual environment and reinstall:
```bash
venv\Scripts\activate  # Windows
pip install torch torchvision
```

### Issue: Out of Memory (OOM) Errors
**Solution:** Reduce model size or batch processing:
- Lower resolution input: Edit `CONFIG["input_size"]` to 480 instead of 640
- Skip frames: Set `"frame_skip": 2` to process every 2nd frame

### Issue: GPU Not Detected
**Solution:** Verify CUDA installation:
```bash
python -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_name())"
```
If False, install [CUDA 11.8+](https://developer.nvidia.com/cuda-downloads) and reinstall PyTorch:
```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

### Issue: Slow Performance / Choppy Playback
**Solution:** Enable frame skipping and inference optimization:
- Set `"frame_skip": 2` or `3` to reduce processing load
- Lower `"conf_threshold"` slightly if inference is lagging
- Use smaller video resolution or webcam resolution in OS settings

### Issue: False Positives (Detecting Non-Fire Objects)
**Solution:** Increase confidence threshold:
```python
"conf_threshold": 0.50  # increase to 0.60-0.70
```
The temporal validation (7/10 frames) also filters many false alarms.

### Issue: GUI Not Displaying / Crashes on Startup
**Solution:** Verify PyQt5 installation:
```bash
pip install --upgrade PyQt5
python -c "from PyQt5.QtWidgets import QApplication; print('PyQt5 OK')"
```

---

## 📊 Output Files

After running detection, check these directories:

| Directory | Contents |
|-----------|----------|
| `outputs/detections/` | Annotated video files with bounding boxes |
| `outputs/saved_frames/` | High-confidence fire frames (screenshots) |
| `outputs/heatmaps/` | Heatmap visualization images |
| `outputs/reports/` | JSON & CSV detection statistics |

---

## 📈 Performance Tips

For optimal performance on lower-end hardware:
1. **Enable frame skipping:** `frame_skip: 2` processes 50% fewer frames
2. **Reduce input resolution:** Resize to 480×360 instead of 640×480
3. **Lower batch size:** Process fewer frames per batch
4. **GPU acceleration:** Ensure CUDA is properly installed for 3-5× speedup

---

## 📝 Model Details

- **Architecture:** YOLOv8 (Nano, Small, or Medium)
- **Training Dataset:** ~40,000+ fire/smoke images
- **Input Size:** 640×640 (adjustable)
- **Inference Speed:** ~20-50ms per frame (varies by hardware)
- **Accuracy:** mAP50 95%+, mAP75 90%+

---

## 🤝 Contributing

Found a bug or have improvements? Feel free to submit issues or pull requests!

---

## ⚖️ License

This project is provided as-is for educational and professional use.

---

## 👤 Author

**Muhammad Hussnain**