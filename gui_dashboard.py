"""
╔══════════════════════════════════════════════════════════════════════╗
║    SMART FIRE DETECTION — PyQt5 GUI DASHBOARD v4.0                 ║
║    Premium UI  |  Clean feed  |  All logic preserved               ║
╚══════════════════════════════════════════════════════════════════════╝
"""

import sys
import cv2
import numpy as np
import time
import os
import logging
import traceback
from collections import deque
from datetime import datetime
from multiprocessing import Process, Queue, Event

from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QLabel, QPushButton,
    QVBoxLayout, QHBoxLayout, QGridLayout, QFrame, QFileDialog,
    QStatusBar, QProgressBar, QSlider, QGroupBox, QMessageBox, QSizePolicy
)
from PyQt5.QtCore import Qt, QTimer, QThread, pyqtSignal, QRect
from PyQt5.QtGui import (
    QImage, QPixmap, QFont, QColor, QPainter, QPen,
    QLinearGradient, QBrush, QPainterPath, QRadialGradient
)
from ultralytics import YOLO

# ──────────────────────────────────────────────────────────────────────
logging.basicConfig(level=logging.INFO, format='[%(asctime)s] %(levelname)s: %(message)s')
logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────────────────────────────
# INFERENCE SUBPROCESS  (unchanged)
# ──────────────────────────────────────────────────────────────────────

def inference_subprocess(model_path, input_queue, output_queue, stop_event):
    try:
        if not os.path.exists(model_path):
            output_queue.put({'success': False, 'error': f'Model not found: {model_path}'})
            return
        model = YOLO(model_path)
        logger.info("[Subprocess] Model loaded OK")

        while not stop_event.is_set():
            try:
                frame_data = input_queue.get(timeout=0.5)
            except:
                continue
            if frame_data is None:
                break
            frame, frame_id, conf_thresh = frame_data
            if not isinstance(frame, np.ndarray) or frame.size == 0:
                continue

            results = model(frame, conf=conf_thresh, verbose=False)
            detections = []
            for r in results:
                for box in r.boxes:
                    try:
                        x1, y1, x2, y2 = map(int, box.xyxy[0])
                        conf  = float(box.conf[0])
                        label = model.names[int(box.cls[0])]
                        detections.append({'bbox': (x1, y1, x2, y2), 'conf': conf, 'label': label})
                    except:
                        continue
            output_queue.put({'frame_id': frame_id, 'detections': detections, 'success': True})

    except Exception as e:
        logger.error(f"[Subprocess] Fatal: {e}\n{traceback.format_exc()}")
        output_queue.put({'success': False, 'error': str(e)})

# ──────────────────────────────────────────────────────────────────────
# DESIGN TOKENS  — refined dark industrial palette
# ──────────────────────────────────────────────────────────────────────
BG      = "#080a0f"       # near-black canvas
SURFACE = "#0f1218"       # main surface
CARD    = "#141820"       # card background
CARD2   = "#1a2030"       # card hover / elevated
BORDER  = "#1e2638"       # subtle border
BORDER2 = "#2a3550"       # active border

ACCENT  = "#ff4422"       # fire red-orange
ACCENT2 = "#ff7744"       # warm orange glow
WARN    = "#f5a623"       # amber warning
SAFE    = "#00d68f"       # emerald clear
BLUE    = "#3b82f6"       # electric blue
BLUE2   = "#60a5fa"       # lighter blue
PURPLE  = "#8b5cf6"       # purple accent

TEXT    = "#f0f4ff"       # primary text
TEXT2   = "#8899bb"       # secondary text
MUTED   = "#4a5568"       # muted labels
DIM     = "#2d3748"       # very dim

MODEL_PATH = "runs/detect/fire_detector/weights/best.pt"

# ──────────────────────────────────────────────────────────────────────
# STYLESHEET  — premium professional dark UI
# ──────────────────────────────────────────────────────────────────────
STYLE = f"""
QMainWindow, QWidget {{
    background: {BG};
    color: {TEXT};
    font-family: 'Segoe UI', 'SF Pro Display', sans-serif;
    font-size: 14px;
}}

/* ── Scrollbars ── */
QScrollBar {{ background: {SURFACE}; width: 6px; }}
QScrollBar::handle {{ background: {BORDER2}; border-radius: 3px; }}

/* ── Labels ── */
QLabel {{ color: {TEXT}; background: transparent; }}

/* ── Buttons — base ── */
QPushButton {{
    background: {CARD2};
    color: {TEXT};
    border: 1px solid {BORDER2};
    border-radius: 8px;
    padding: 10px 22px;
    font-size: 13px;
    font-weight: 600;
    letter-spacing: 0.3px;
}}
QPushButton:hover {{
    background: #202840;
    border-color: {BLUE};
    color: {BLUE2};
}}
QPushButton:pressed {{
    background: #141c2e;
    border-color: {BLUE2};
}}
QPushButton:disabled {{
    background: {CARD};
    color: {MUTED};
    border-color: {BORDER};
}}

/* ── Danger button (Stop) ── */
QPushButton#danger {{
    background: qlineargradient(x1:0,y1:0,x2:1,y2:0, stop:0 #c0220a, stop:1 {ACCENT});
    border: 1px solid {ACCENT};
    color: white;
    font-weight: 700;
}}
QPushButton#danger:hover {{
    background: qlineargradient(x1:0,y1:0,x2:1,y2:0, stop:0 {ACCENT}, stop:1 {ACCENT2});
    border-color: {ACCENT2};
}}
QPushButton#danger:disabled {{
    background: #2a1510;
    border-color: #3a2020;
    color: #664433;
}}

/* ── Safe button (Screenshot) ── */
QPushButton#safe {{
    background: #0a2018;
    border: 1px solid {SAFE};
    color: {SAFE};
    font-weight: 700;
}}
QPushButton#safe:hover {{
    background: #0f2e22;
    border-color: #00ffaa;
    color: #00ffaa;
}}

/* ── Frames ── */
QFrame {{ border: none; background: transparent; }}

/* ── GroupBox — section headers ── */
QGroupBox {{
    color: {TEXT2};
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 2px;
    text-transform: uppercase;
    border: 1px solid {BORDER};
    border-radius: 12px;
    margin-top: 18px;
    padding: 14px 10px 10px 10px;
    background: {SURFACE};
}}
QGroupBox::title {{
    subcontrol-origin: margin;
    left: 14px;
    padding: 0 8px;
    background: {BG};
    color: {TEXT2};
}}

/* ── Progress Bar ── */
QProgressBar {{
    background: {CARD};
    border: 1px solid {BORDER};
    border-radius: 8px;
    height: 44px;
    text-align: center;
    color: {TEXT};
    font-weight: 700;
    font-size: 15px;
    letter-spacing: 1px;
}}
QProgressBar::chunk {{
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
        stop:0 {ACCENT}, stop:0.5 {ACCENT2}, stop:1 {WARN});
    border-radius: 7px;
    margin: 2px;
}}

/* ── Slider ── */
QSlider::groove:horizontal {{
    background: {CARD2};
    height: 5px;
    border-radius: 3px;
    border: 1px solid {BORDER};
}}
QSlider::handle:horizontal {{
    background: {BLUE};
    width: 18px;
    height: 18px;
    border-radius: 9px;
    margin: -7px 0;
    border: 2px solid {BLUE2};
}}
QSlider::handle:horizontal:hover {{
    background: {BLUE2};
}}
QSlider::sub-page:horizontal {{
    background: qlineargradient(x1:0,y1:0,x2:1,y2:0, stop:0 {BLUE}, stop:1 {BLUE2});
    border-radius: 3px;
}}

/* ── Status bar ── */
QStatusBar {{
    background: {SURFACE};
    color: {TEXT2};
    font-size: 12px;
    border-top: 1px solid {BORDER};
    padding: 4px 12px;
}}
"""

# ──────────────────────────────────────────────────────────────────────
# BBOX SMOOTHER  (unchanged logic)
# ──────────────────────────────────────────────────────────────────────

class BBoxSmoother:
    def __init__(self, alpha=0.35):
        self.alpha    = alpha
        self.smoothed = {}

    def update(self, detections):
        seen   = set()
        result = []
        for det in detections:
            label        = det['label']
            x1,y1,x2,y2 = det['bbox']
            seen.add(label)
            if label in self.smoothed:
                sx1,sy1,sx2,sy2 = self.smoothed[label]
                a = self.alpha
                nx1 = int(sx1 + a*(x1-sx1))
                ny1 = int(sy1 + a*(y1-sy1))
                nx2 = int(sx2 + a*(x2-sx2))
                ny2 = int(sy2 + a*(y2-sy2))
            else:
                nx1,ny1,nx2,ny2 = x1,y1,x2,y2
            self.smoothed[label] = (nx1,ny1,nx2,ny2)
            result.append({**det, 'bbox': (nx1,ny1,nx2,ny2)})
        for lbl in list(self.smoothed):
            if lbl not in seen:
                del self.smoothed[lbl]
        return result

# ──────────────────────────────────────────────────────────────────────
# STAT CARD  — premium glass card with colored top bar
# ──────────────────────────────────────────────────────────────────────

class StatCard(QFrame):
    def __init__(self, label, value="—", accent=BLUE, parent=None):
        super().__init__(parent)
        self._accent = accent
        self._build_style(accent)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        # Top accent bar (3px)
        self._bar = QFrame()
        self._bar.setFixedHeight(3)
        self._bar.setStyleSheet(f"background: {accent}; border-radius: 2px; border: none;")
        outer.addWidget(self._bar)

        # Content
        inner = QVBoxLayout()
        inner.setContentsMargins(16, 10, 16, 12)
        inner.setSpacing(4)

        self.lbl = QLabel(label.upper())
        self.lbl.setStyleSheet(
            f"color:{MUTED}; font-size:10px; font-weight:700;"
            f" letter-spacing:2px; border:none; background:transparent;")

        self.val = QLabel(str(value))
        self.val.setStyleSheet(
            f"color:{TEXT}; font-size:22px; font-weight:800; border:none; background:transparent;")
        self.val.setWordWrap(True)

        inner.addWidget(self.lbl)
        inner.addWidget(self.val)
        outer.addLayout(inner)

    def _build_style(self, accent):
        self.setStyleSheet(f"""
            StatCard {{
                background: {CARD};
                border: 1px solid {BORDER};
                border-radius: 10px;
            }}
            StatCard:hover {{
                border-color: {accent};
                background: {CARD2};
            }}
        """)

    def set_value(self, v, color=None):
        self.val.setText(str(v))
        c = color if color else TEXT
        self.val.setStyleSheet(
            f"color:{c}; font-size:22px; font-weight:800; border:none; background:transparent;")

# ──────────────────────────────────────────────────────────────────────
# ALERT BANNER  — full-width status strip
# ──────────────────────────────────────────────────────────────────────

class AlertBanner(QLabel):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAlignment(Qt.AlignCenter)
        self.setFixedHeight(44)
        self.set_safe()

    def set_safe(self):
        self.setText("  ALL SYSTEMS CLEAR  —  MONITORING ACTIVE")
        self.setStyleSheet(f"""
            background: qlineargradient(x1:0,y1:0,x2:1,y2:0,
                stop:0 #071a10, stop:0.5 #0a2418, stop:1 #071a10);
            color: {SAFE};
            font-size: 13px;
            font-weight: 700;
            border-radius: 8px;
            border: 1px solid #0f3a22;
            letter-spacing: 3px;
        """)

    def set_warning(self, msg):
        self.setText(f"  WARNING  —  {msg}")
        self.setStyleSheet(f"""
            background: qlineargradient(x1:0,y1:0,x2:1,y2:0,
                stop:0 #1a1200, stop:0.5 #221800, stop:1 #1a1200);
            color: {WARN};
            font-size: 13px;
            font-weight: 700;
            border-radius: 8px;
            border: 1px solid #3a2e00;
            letter-spacing: 2px;
        """)

    def set_danger(self, msg):
        self.setText(f"  FIRE ALERT  —  {msg}")
        self.setStyleSheet(f"""
            background: qlineargradient(x1:0,y1:0,x2:1,y2:0,
                stop:0 #1f0500, stop:0.5 #2a0800, stop:1 #1f0500);
            color: {ACCENT2};
            font-size: 14px;
            font-weight: 800;
            border-radius: 8px;
            border: 1px solid {ACCENT};
            letter-spacing: 2px;
        """)

# ──────────────────────────────────────────────────────────────────────
# DIVIDER LINE  — subtle horizontal separator
# ──────────────────────────────────────────────────────────────────────

class Divider(QFrame):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedHeight(1)
        self.setStyleSheet(f"background: {BORDER}; border: none;")

# ──────────────────────────────────────────────────────────────────────
# FLAME GRAPH  (same logic, refined painting)
# ──────────────────────────────────────────────────────────────────────

class FlameGraph(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.data = deque(maxlen=80)
        self.setMinimumHeight(80)
        self.setAttribute(Qt.WA_StyledBackground, True)
        self.setStyleSheet(f"background: {CARD}; border-radius: 8px;")

    def push(self, value):
        self.data.append(value)
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        w, h = self.width(), self.height()
        pad  = 10

        # Background
        painter.fillRect(0, 0, w, h, QColor(CARD))

        if len(self.data) < 2:
            painter.setPen(QColor(MUTED))
            painter.setFont(QFont("Segoe UI", 9))
            painter.drawText(0, 0, w, h, Qt.AlignCenter, "Awaiting data...")
            return

        mx  = max(self.data) or 1
        pts = []
        for i, v in enumerate(self.data):
            x = pad + int(i * (w - 2*pad) / (len(self.data) - 1))
            y = h - pad - int(v / mx * (h - 2*pad))
            pts.append((x, y))

        # Gradient fill under curve
        path = QPainterPath()
        path.moveTo(pts[0][0], h - pad)
        for x, y in pts:
            path.lineTo(x, y)
        path.lineTo(pts[-1][0], h - pad)
        path.closeSubpath()

        grad = QLinearGradient(0, 0, 0, h)
        grad.setColorAt(0.0, QColor(255, 100, 40, 140))
        grad.setColorAt(0.6, QColor(255, 80, 20, 50))
        grad.setColorAt(1.0, QColor(255, 60, 10, 0))
        painter.fillPath(path, QBrush(grad))

        # Line
        pen = QPen(QColor(ACCENT2), 2)
        pen.setCapStyle(Qt.RoundCap)
        pen.setJoinStyle(Qt.RoundJoin)
        painter.setPen(pen)
        for i in range(len(pts) - 1):
            painter.drawLine(pts[i][0], pts[i][1], pts[i+1][0], pts[i+1][1])

        # Dots at peaks
        peak_val = max(self.data)
        if peak_val > 0:
            peak_idx = list(self.data).index(peak_val)
            px, py = pts[peak_idx]
            painter.setBrush(QBrush(QColor(ACCENT)))
            painter.setPen(QPen(QColor(ACCENT2), 1))
            painter.drawEllipse(px - 4, py - 4, 8, 8)

        # Label
        painter.setPen(QColor(MUTED))
        painter.setFont(QFont("Segoe UI", 8, QFont.Bold))
        painter.drawText(pad, pad + 12, "FLAME SIZE TREND")

# ──────────────────────────────────────────────────────────────────────
# VIDEO WORKER  (logic completely unchanged)
# ──────────────────────────────────────────────────────────────────────

class VideoWorker(QThread):
    frame_ready    = pyqtSignal(np.ndarray, dict)
    finished       = pyqtSignal()
    error_occurred = pyqtSignal(str)

    def __init__(self, source, model_path, conf_thresh=0.30):
        super().__init__()
        self.source       = source
        self.model_path   = model_path
        self.conf         = conf_thresh
        self.running      = True
        self.show_heatmap = False

        self.temporal_hist = deque(maxlen=10)
        self.area_hist     = deque(maxlen=10)
        self.prev_center   = None
        self.smoother      = BBoxSmoother(alpha=0.35)

        self.inference_input_queue  = Queue(maxsize=3)
        self.inference_output_queue = Queue()
        self.stop_event             = Event()
        self.inference_process      = None

        self.frame_skip  = 2
        self.frame_count = 0
        self.target_fps  = 30

    def stop(self):
        self.running = False
        self.stop_event.set()
        if self.inference_process and self.inference_process.is_alive():
            self.inference_process.join(timeout=3)
            if self.inference_process.is_alive():
                self.inference_process.terminate()
                self.inference_process.join(timeout=1)

    def _drain_queue(self):
        latest = {}
        try:
            while True:
                r = self.inference_output_queue.get(block=False)
                if r.get('success'):
                    latest = r
        except:
            pass
        return latest

    def run(self):
        try:
            if not os.path.exists(self.model_path):
                self.error_occurred.emit(f"Model not found: {self.model_path}")
                self.finished.emit()
                return

            self.inference_process = Process(
                target=inference_subprocess,
                args=(self.model_path, self.inference_input_queue,
                      self.inference_output_queue, self.stop_event),
                daemon=False
            )
            self.inference_process.start()

            cap = cv2.VideoCapture(self.source)
            if not cap.isOpened():
                self.error_occurred.emit(f"Cannot open: {self.source}")
                self.finished.emit()
                return

            ret, sample = cap.read()
            if not ret:
                self.error_occurred.emit("Cannot read first frame")
                cap.release()
                self.finished.emit()
                return

            h_f, w_f    = sample.shape[:2]
            frame_area  = h_f * w_f
            heatmap_acc = np.zeros((h_f, w_f), dtype=np.float32)
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

            fps_t           = time.time()
            frame_time_tgt  = 1.0 / self.target_fps
            last_frame_time = time.time()
            last_results    = {}

            while self.running and cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break

                now = time.time()
                fps = 1.0 / max(now - fps_t, 1e-6)
                fps_t = now

                if self.frame_count % self.frame_skip == 0:
                    try:
                        self.inference_input_queue.put(
                            (frame.copy(), self.frame_count, self.conf), block=False)
                    except:
                        pass

                new = self._drain_queue()
                if new:
                    last_results = new

                self.frame_count += 1

                raw_dets   = last_results.get('detections', [])
                detections = self.smoother.update(raw_dets)

                fire_bboxes = []
                best = {"conf": 0, "bbox": None, "label": ""}

                for det in detections:
                    x1,y1,x2,y2 = det['bbox']
                    conf         = det['conf']
                    label        = det['label']

                    if label == "fire":
                        fire_bboxes.append((x1,y1,x2,y2))

                    if conf > best["conf"]:
                        best = {"conf": conf, "bbox": (x1,y1,x2,y2), "label": label}

                    color = (0, 110, 255) if label == "fire" else (160, 160, 160)
                    cv2.rectangle(frame, (x1,y1), (x2,y2), color, 2)
                    cv2.putText(frame, f"{label} {conf:.2f}",
                                (x1, max(y1-8, 14)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

                heatmap_acc *= 0.98
                for (bx1,by1,bx2,by2) in fire_bboxes:
                    heatmap_acc[by1:by2, bx1:bx2] += 1.0

                if self.show_heatmap and heatmap_acc.max() > 0:
                    norm    = cv2.normalize(heatmap_acc, None, 0, 255, cv2.NORM_MINMAX)
                    colored = cv2.applyColorMap(norm.astype(np.uint8), cv2.COLORMAP_JET)
                    mask    = norm > 10
                    frame[mask] = cv2.addWeighted(frame, 0.55, colored, 0.45, 0)[mask]

                self.temporal_hist.append(int(len(fire_bboxes) > 0))
                confirmed = (len(self.temporal_hist) == 10 and sum(self.temporal_hist) >= 7)

                stats = {
                    "fps": f"{fps:.1f}", "confirmed": confirmed,
                    "intensity": "—", "conf_val": 0.0,
                    "source": "—", "direction": "—",
                    "growth": "—", "alert_level": 0, "bbox_area": 0
                }

                if best["bbox"] and best["label"] == "fire":
                    bx1,by1,bx2,by2 = best["bbox"]
                    bbox_area = (bx2-bx1) * (by2-by1)
                    curr_c    = ((bx1+bx2)//2, (by1+by2)//2)
                    src_pt    = ((bx1+bx2)//2, by2)

                    cov = bbox_area / frame_area
                    if   cov > 0.12: intensity, alert_level = "HIGH",   3
                    elif cov > 0.04: intensity, alert_level = "MEDIUM", 2
                    else:            intensity, alert_level = "LOW",    1

                    dx = (curr_c[0] - self.prev_center[0]) if self.prev_center else 0
                    dy = (curr_c[1] - self.prev_center[1]) if self.prev_center else 0
                    if   abs(dx) < 2 and abs(dy) < 2: direction = "STABLE"
                    elif abs(dx) > abs(dy):            direction = "RIGHT" if dx > 0 else "LEFT"
                    else:                              direction = "DOWN"  if dy > 0 else "UP"

                    self.area_hist.append(bbox_area)
                    if len(self.area_hist) >= 2 and self.area_hist[0] > 0:
                        pct = ((self.area_hist[-1] - self.area_hist[0]) / self.area_hist[0]) * 100
                        if   pct >  20: growth = f"RAPID +{pct:.0f}%"
                        elif pct >   5: growth = f"GROWING +{pct:.0f}%"
                        elif pct <  -5: growth = f"SHRINK {pct:.0f}%"
                        else:           growth = f"STABLE ~{pct:.0f}%"
                    else:
                        growth = "MEASURING"

                    cv2.circle(frame, src_pt, 8, (0, 0, 220), -1)

                    self.prev_center = curr_c
                    stats.update({
                        "intensity":   intensity,
                        "conf_val":    best["conf"],
                        "source":      f"({src_pt[0]}, {src_pt[1]})",
                        "direction":   direction,
                        "growth":      growth,
                        "alert_level": alert_level,
                        "bbox_area":   bbox_area,
                    })

                self.frame_ready.emit(frame, stats)

                elapsed    = time.time() - last_frame_time
                sleep_time = max(frame_time_tgt - elapsed, 0)
                if sleep_time > 0:
                    self.msleep(int(sleep_time * 1000))
                last_frame_time = time.time()

            cap.release()

        except Exception as e:
            logger.error(f"Worker error: {e}\n{traceback.format_exc()}")
            self.error_occurred.emit(str(e))
        finally:
            self.stop()
            self.finished.emit()

# ──────────────────────────────────────────────────────────────────────
# MAIN WINDOW
# ──────────────────────────────────────────────────────────────────────

class FireDetectionGUI(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Smart Fire Detection System  v4.0")
        self.setMinimumSize(1340, 820)
        self.setStyleSheet(STYLE)

        self.worker      = None
        self._last_frame = None
        self._last_stats = {}
        self.frame_count = 0

        self._conf_buffer = deque(maxlen=8)
        self._area_buffer = deque(maxlen=8)
        self._persist_secs   = 4.0
        self._last_fire_t    = 0.0
        self._cached_cards   = {}
        self._last_card_t    = 0.0

        self._init_ui()

    # ── UI CONSTRUCTION ───────────────────────────────────────────────

    def _init_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # ── TOP HEADER BAR ────────────────────────────────────────────
        header_bar = QWidget()
        header_bar.setFixedHeight(62)
        header_bar.setStyleSheet(f"""
            background: qlineargradient(x1:0,y1:0,x2:1,y2:0,
                stop:0 #0c0e14, stop:1 #0f1220);
            border-bottom: 1px solid {BORDER};
        """)
        hdr = QHBoxLayout(header_bar)
        hdr.setContentsMargins(24, 0, 24, 0)

        # Left: logo dot + title
        logo_dot = QLabel()
        logo_dot.setFixedSize(12, 12)
        logo_dot.setStyleSheet(f"""
            background: {ACCENT};
            border-radius: 6px;
            border: 2px solid {ACCENT2};
        """)
        hdr.addWidget(logo_dot)
        hdr.addSpacing(10)

        title = QLabel("SMART FIRE DETECTION SYSTEM")
        title.setStyleSheet(f"""
            color: {TEXT};
            font-size: 16px;
            font-weight: 800;
            letter-spacing: 3px;
            background: transparent;
        """)
        hdr.addWidget(title)
        hdr.addSpacing(16)

        pipe = QLabel("|")
        pipe.setStyleSheet(f"color:{MUTED}; font-size:14px; background:transparent;")
        hdr.addWidget(pipe)
        hdr.addSpacing(12)

        sub = QLabel("Real-Time AI Detection   YOLOv8")
        sub.setStyleSheet(f"color:{TEXT2}; font-size:12px; letter-spacing:1px; background:transparent;")
        hdr.addWidget(sub)
        hdr.addStretch()

        # Right: status indicator + clock
        self.live_dot = QLabel()
        self.live_dot.setFixedSize(10, 10)
        self.live_dot.setStyleSheet(f"background:{MUTED}; border-radius:5px; border:none;")
        self.live_lbl = QLabel("IDLE")
        self.live_lbl.setStyleSheet(f"color:{MUTED}; font-size:11px; font-weight:700; letter-spacing:2px; background:transparent;")
        hdr.addWidget(self.live_dot)
        hdr.addSpacing(6)
        hdr.addWidget(self.live_lbl)
        hdr.addSpacing(24)

        self.clock_lbl = QLabel()
        self.clock_lbl.setStyleSheet(f"color:{TEXT2}; font-size:12px; font-weight:500; background:transparent;")
        hdr.addWidget(self.clock_lbl)

        root.addWidget(header_bar)

        # ── ALERT BANNER ──────────────────────────────────────────────
        banner_wrap = QWidget()
        banner_wrap.setStyleSheet(f"background:{BG};")
        bw_layout = QHBoxLayout(banner_wrap)
        bw_layout.setContentsMargins(16, 8, 16, 4)
        self.banner = AlertBanner()
        bw_layout.addWidget(self.banner)
        root.addWidget(banner_wrap)

        # ── MAIN CONTENT ──────────────────────────────────────────────
        content = QWidget()
        content.setStyleSheet(f"background:{BG};")
        content_layout = QHBoxLayout(content)
        content_layout.setContentsMargins(16, 8, 16, 8)
        content_layout.setSpacing(14)

        # ── LEFT: Video feed ──────────────────────────────────────────
        video_box = QGroupBox("LIVE FEED")
        vbl = QVBoxLayout(video_box)
        vbl.setContentsMargins(8, 8, 8, 8)

        self.video_lbl = QLabel()
        self.video_lbl.setAlignment(Qt.AlignCenter)
        self.video_lbl.setMinimumSize(680, 500)
        self.video_lbl.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.video_lbl.setStyleSheet(f"""
            background: {SURFACE};
            border: 1px solid {BORDER};
            border-radius: 8px;
            color: {TEXT2};
            font-size: 14px;
        """)
        self.video_lbl.setText("No source loaded.\nClick  Open File  or  Use Webcam  to begin.")
        vbl.addWidget(self.video_lbl)
        content_layout.addWidget(video_box, 3)

        # ── RIGHT: Analytics panel ────────────────────────────────────
        right = QVBoxLayout()
        right.setSpacing(10)

        # Stat cards grid
        cards_box = QGroupBox("DETECTION ANALYTICS")
        cg = QGridLayout(cards_box)
        cg.setSpacing(8)
        cg.setContentsMargins(8, 8, 8, 8)

        self.sc_intensity  = StatCard("Intensity",    "—",   ACCENT)
        self.sc_confidence = StatCard("Confidence",   "—",   BLUE)
        self.sc_source     = StatCard("Source Point", "—",   WARN)
        self.sc_direction  = StatCard("Direction",    "—",   SAFE)
        self.sc_growth     = StatCard("Growth Rate",  "—",   WARN)
        self.sc_confirmed  = StatCard("Confirmed",    "NO",  SAFE)
        self.sc_fps        = StatCard("FPS",          "—",   BLUE)
        self.sc_frames     = StatCard("Frames",       "0",   PURPLE)

        cg.addWidget(self.sc_intensity,  0, 0)
        cg.addWidget(self.sc_confidence, 0, 1)
        cg.addWidget(self.sc_source,     1, 0)
        cg.addWidget(self.sc_direction,  1, 1)
        cg.addWidget(self.sc_growth,     2, 0)
        cg.addWidget(self.sc_confirmed,  2, 1)
        cg.addWidget(self.sc_fps,        3, 0)
        cg.addWidget(self.sc_frames,     3, 1)
        right.addWidget(cards_box)

        # Confidence bar
        conf_box = QGroupBox("DETECTION CONFIDENCE")
        cbl = QVBoxLayout(conf_box)
        cbl.setContentsMargins(10, 6, 10, 10)
        self.conf_bar = QProgressBar()
        self.conf_bar.setRange(0, 100)
        self.conf_bar.setValue(0)
        self.conf_bar.setFormat("%p%")
        self.conf_bar.setTextVisible(True)
        self.conf_bar.setMinimumHeight(44)
        cbl.addWidget(self.conf_bar)
        right.addWidget(conf_box)

        # Flame trend
        trend_box = QGroupBox("FLAME SIZE TREND")
        tbl = QVBoxLayout(trend_box)
        tbl.setContentsMargins(8, 6, 8, 8)
        self.flame_graph = FlameGraph()
        tbl.addWidget(self.flame_graph)
        right.addWidget(trend_box)

        content_layout.addLayout(right, 1)
        root.addWidget(content, 1)

        # ── CONTROLS BAR ──────────────────────────────────────────────
        ctrl_bar = QWidget()
        ctrl_bar.setFixedHeight(68)
        ctrl_bar.setStyleSheet(f"""
            background: {SURFACE};
            border-top: 1px solid {BORDER};
        """)
        ctrl_row = QHBoxLayout(ctrl_bar)
        ctrl_row.setContentsMargins(20, 0, 20, 0)
        ctrl_row.setSpacing(10)

        self.btn_file   = QPushButton("  Open File")
        self.btn_webcam = QPushButton("  Use Webcam")
        self.btn_stop   = QPushButton("  Stop")
        self.btn_stop.setEnabled(False)
        self.btn_ss     = QPushButton("  Screenshot")
        self.btn_hm     = QPushButton("  Heatmap")

        self.btn_file.clicked.connect(self.open_file)
        self.btn_webcam.clicked.connect(self.open_webcam)
        self.btn_stop.clicked.connect(self.stop_worker)
        self.btn_ss.clicked.connect(self.take_screenshot)
        self.btn_hm.clicked.connect(self.toggle_heatmap)

        self.btn_stop.setObjectName("danger")
        self.btn_ss.setObjectName("safe")

        for b in [self.btn_file, self.btn_webcam, self.btn_stop, self.btn_ss, self.btn_hm]:
            b.setFixedHeight(40)
            ctrl_row.addWidget(b)

        ctrl_row.addStretch()

        # Confidence slider section
        conf_lbl = QLabel("CONF THRESHOLD")
        conf_lbl.setStyleSheet(
            f"color:{TEXT2}; font-size:10px; font-weight:700; letter-spacing:2px; background:transparent;")
        self.conf_slider = QSlider(Qt.Horizontal)
        self.conf_slider.setRange(10, 90)
        self.conf_slider.setValue(30)
        self.conf_slider.setFixedWidth(130)
        self.conf_slider.setFixedHeight(30)
        self.conf_slider.valueChanged.connect(self._slider_changed)
        self.conf_val_lbl = QLabel("0.30")
        self.conf_val_lbl.setFixedWidth(40)
        self.conf_val_lbl.setStyleSheet(
            f"color:{BLUE2}; font-size:14px; font-weight:800; background:transparent;")

        ctrl_row.addWidget(conf_lbl)
        ctrl_row.addSpacing(8)
        ctrl_row.addWidget(self.conf_slider)
        ctrl_row.addSpacing(6)
        ctrl_row.addWidget(self.conf_val_lbl)

        root.addWidget(ctrl_bar)

        # ── STATUS BAR ────────────────────────────────────────────────
        self.status = QStatusBar()
        self.setStatusBar(self.status)
        self.status.showMessage("Ready.  Load a video file or connect a webcam to begin.")

        # ── CLOCK TIMER ───────────────────────────────────────────────
        self.clock_timer = QTimer()
        self.clock_timer.timeout.connect(self._tick_clock)
        self.clock_timer.start(1000)
        self._tick_clock()

    # ── SLOTS (all logic unchanged) ───────────────────────────────────

    def _tick_clock(self):
        self.clock_lbl.setText(datetime.now().strftime("%Y-%m-%d   %H:%M:%S"))

    def _slider_changed(self, val):
        self.conf_val_lbl.setText(f"{val/100:.2f}")
        if self.worker:
            self.worker.conf = val / 100

    def open_file(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Open Video", "", "Video Files (*.mp4 *.avi *.mov *.mkv *.wmv)")
        if path:
            self._start_worker(path)

    def open_webcam(self):
        self._start_worker(0)

    def _set_live_status(self, live: bool):
        if live:
            self.live_dot.setStyleSheet(f"background:{SAFE}; border-radius:5px; border:none;")
            self.live_lbl.setStyleSheet(
                f"color:{SAFE}; font-size:11px; font-weight:700; letter-spacing:2px; background:transparent;")
            self.live_lbl.setText("LIVE")
        else:
            self.live_dot.setStyleSheet(f"background:{MUTED}; border-radius:5px; border:none;")
            self.live_lbl.setStyleSheet(
                f"color:{MUTED}; font-size:11px; font-weight:700; letter-spacing:2px; background:transparent;")
            self.live_lbl.setText("IDLE")

    def _start_worker(self, source):
        self.stop_worker()
        self.frame_count = 0
        self._conf_buffer.clear()
        self._area_buffer.clear()
        self._last_fire_t  = 0.0
        self._cached_cards = {}
        conf = self.conf_slider.value() / 100
        self.worker = VideoWorker(source, MODEL_PATH, conf)
        self.worker.frame_ready.connect(self._on_frame)
        self.worker.finished.connect(self._on_finished)
        self.worker.error_occurred.connect(self._on_error)
        self.worker.start()
        self.btn_stop.setEnabled(True)
        self.btn_file.setEnabled(False)
        self.btn_webcam.setEnabled(False)
        self._set_live_status(True)
        self.status.showMessage(f"  Processing:  {source}")

    def stop_worker(self):
        if self.worker and self.worker.isRunning():
            self.worker.stop()
            self.worker.wait(3000)
        self.btn_stop.setEnabled(False)
        self.btn_file.setEnabled(True)
        self.btn_webcam.setEnabled(True)
        self.banner.set_safe()
        self._set_live_status(False)

    def _on_finished(self):
        self.stop_worker()
        self.status.showMessage("  Finished.")

    def _on_error(self, msg):
        QMessageBox.critical(self, "Error", msg)
        self.stop_worker()

    def take_screenshot(self):
        if self._last_frame is not None:
            os.makedirs("outputs/saved_frames", exist_ok=True)
            ts   = datetime.now().strftime("%Y%m%d_%H%M%S")
            path = f"outputs/saved_frames/screenshot_{ts}.jpg"
            cv2.imwrite(path, self._last_frame)
            self.status.showMessage(f"  Screenshot saved:  {path}")

    def toggle_heatmap(self):
        if self.worker:
            self.worker.show_heatmap = not self.worker.show_heatmap
            state = "ON" if self.worker.show_heatmap else "OFF"
            self.btn_hm.setText(f"  Heatmap  {state}")

    # ── FRAME CALLBACK (all logic unchanged) ──────────────────────────

    def _on_frame(self, frame: np.ndarray, stats: dict):
        self._last_frame  = frame.copy()
        self.frame_count += 1

        # Show video
        rgb  = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, _ = rgb.shape
        qimg = QImage(rgb.data, w, h, 3*w, QImage.Format_RGB888)
        tw   = self.video_lbl.width() or 680
        pix  = QPixmap.fromImage(qimg).scaledToWidth(tw, Qt.SmoothTransformation)
        self.video_lbl.setPixmap(pix)

        # Extract stats
        intensity  = stats.get("intensity",   "—")
        conf_val   = stats.get("conf_val",    0.0)
        confirmed  = stats.get("confirmed",   False)
        alert_lvl  = stats.get("alert_level", 0)
        bbox_area  = stats.get("bbox_area",   0)

        self._conf_buffer.append(conf_val)
        self._area_buffer.append(float(bbox_area))
        smooth_conf = sum(self._conf_buffer) / len(self._conf_buffer)
        smooth_area = sum(self._area_buffer) / len(self._area_buffer)

        now            = time.time()
        fire_now       = intensity != "—"
        within_persist = (now - self._last_fire_t) < self._persist_secs

        if fire_now:
            self._last_fire_t = now
            self._cached_cards = {
                "intensity":  (intensity,
                               {"HIGH": ACCENT, "MEDIUM": WARN, "LOW": "#ffe066"}.get(intensity, TEXT)),
                "confidence": (f"{smooth_conf:.2f}", BLUE2),
                "source":     (stats.get("source",    "—"), TEXT),
                "direction":  (stats.get("direction", "—"), TEXT),
                "growth":     (stats.get("growth",    "—"), TEXT),
                "confirmed":  ("YES" if confirmed else "tracking...",
                               SAFE  if confirmed else MUTED),
            }

        # Update cards
        if fire_now or within_persist:
            c = self._cached_cards
            if "intensity"  in c: self.sc_intensity.set_value(*c["intensity"])
            if "confidence" in c: self.sc_confidence.set_value(*c["confidence"])

            if now - self._last_card_t >= 0.20:
                self._last_card_t = now
                if "source"    in c: self.sc_source.set_value(*c["source"])
                if "direction" in c: self.sc_direction.set_value(*c["direction"])
                if "growth"    in c: self.sc_growth.set_value(*c["growth"])
                if "confirmed" in c: self.sc_confirmed.set_value(*c["confirmed"])
        else:
            self.sc_intensity.set_value("—")
            self.sc_confidence.set_value("—")
            self.sc_source.set_value("—")
            self.sc_direction.set_value("—")
            self.sc_growth.set_value("—")
            self.sc_confirmed.set_value("NO", MUTED)

        self.sc_fps.set_value(stats.get("fps", "—"))
        self.sc_frames.set_value(str(self.frame_count))

        bar_val = int(smooth_conf * 100) if (fire_now or within_persist) else 0
        self.conf_bar.setValue(bar_val)

        self.flame_graph.push(smooth_area)

        if   alert_lvl == 3:     self.banner.set_danger("HIGH INTENSITY — EMERGENCY RESPONSE REQUIRED")
        elif alert_lvl == 2:     self.banner.set_warning("MEDIUM FIRE DETECTED — IMMEDIATE ACTION NEEDED")
        elif alert_lvl == 1:     self.banner.set_warning("LOW LEVEL FIRE — CAUTION ADVISED")
        elif not within_persist: self.banner.set_safe()

        self._last_stats = stats.copy()

    def closeEvent(self, e):
        self.stop_worker()
        e.accept()

# ──────────────────────────────────────────────────────────────────────
# ENTRY POINT
# ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    win = FireDetectionGUI()
    win.show()
    sys.exit(app.exec_())