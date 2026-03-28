"""
╔══════════════════════════════════════════════════════════════════════╗
║          🔥 SMART FIRE DETECTION SYSTEM v2.0 - Advanced             ║
║          Features: Intensity | Growth Rate | Temporal Tracking       ║
║                    Multi-Level Alerts | Heat Map | Reports           ║
╚══════════════════════════════════════════════════════════════════════╝
"""

import cv2
import numpy as np
import os
import time
import json
import csv
from collections import deque
from datetime import datetime
from ultralytics import YOLO

# ─────────────────────────────────────────────
# OPTIONAL IMPORTS (comment out if not installed)
# ─────────────────────────────────────────────
try:
    import smtplib
    EMAIL_AVAILABLE = True
except ImportError:
    EMAIL_AVAILABLE = False

try:
    from twilio.rest import Client as TwilioClient
    TWILIO_AVAILABLE = True
except ImportError:
    TWILIO_AVAILABLE = False

# ─────────────────────────────────────────────
# CONFIG — Edit these to customize behavior
# ─────────────────────────────────────────────
CONFIG = {
    "model_path": "runs/detect/fire_detector/weights/best.pt",
    "video_path": "fire_video.mp4",           # 0 for webcam
    "output_dir": "outputs",
    "conf_threshold": 0.30,
    "temporal_window": 10,                    # frames to track
    "temporal_min_hits": 7,                   # hits needed to confirm
    "heatmap_decay": 0.98,                    # heatmap fade rate
    "save_detections": True,
    "save_heatmap": True,
    "save_report": True,
    # Email alerts (set EMAIL_AVAILABLE = True and fill these)
    "email_enabled": False,
    "email_sender": "your_email@gmail.com",
    "email_password": "your_app_password",
    "email_receiver": "alert_receiver@email.com",
    # SMS alerts (requires Twilio)
    "sms_enabled": False,
    "twilio_sid": "YOUR_TWILIO_SID",
    "twilio_token": "YOUR_TWILIO_TOKEN",
    "twilio_from": "+1234567890",
    "twilio_to": "+0987654321",
}

# ─────────────────────────────────────────────
# COLOR PALETTE
# ─────────────────────────────────────────────
COLORS = {
    "fire":   (0,   69, 255),   # BGR Orange-Red
    "smoke":  (160, 160, 160),  # Grey
    "LOW":    (0,   200, 255),  # Yellow
    "MEDIUM": (0,   140, 255),  # Orange
    "HIGH":   (0,   0,   255),  # Red
    "source": (0,   0,   200),
    "hud_bg": (20,  20,  20),
    "hud_fg": (200, 230, 255),
}

# ─────────────────────────────────────────────────────────────────────
# UTILITY FUNCTIONS
# ─────────────────────────────────────────────────────────────────────

def ensure_dirs():
    for sub in ["detections", "saved_frames", "heatmaps", "reports"]:
        os.makedirs(os.path.join(CONFIG["output_dir"], sub), exist_ok=True)


def timestamp_str():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def filename_ts():
    return datetime.now().strftime("%Y%m%d_%H%M%S")


# ─────────────────────────────────────────────────────────────────────
# 1. FIRE INTENSITY
# ─────────────────────────────────────────────────────────────────────

def calculate_fire_intensity(bbox_area: int, frame_area: int) -> tuple:
    """
    Returns (intensity_label, alert_message, color)
    based on how much of the frame the fire covers.
    """
    coverage = bbox_area / max(frame_area, 1)

    if coverage > 0.12:
        return "HIGH",   "🔴 EMERGENCY — Immediate evacuation needed!", COLORS["HIGH"]
    elif coverage > 0.04:
        return "MEDIUM", "🟠 WARNING — Fire spreading, take action now!", COLORS["MEDIUM"]
    else:
        return "LOW",    "🟡 CAUTION — Small fire, monitor closely.",      COLORS["LOW"]


# ─────────────────────────────────────────────────────────────────────
# 2. FIRE SOURCE POINT
# ─────────────────────────────────────────────────────────────────────

def get_fire_source(x1, y1, x2, y2):
    """Base-center of the bounding box = flame origin."""
    return ((x1 + x2) // 2, y2)


# ─────────────────────────────────────────────────────────────────────
# 3. SMOKE / FIRE SPREAD DIRECTION
# ─────────────────────────────────────────────────────────────────────

def analyze_direction(prev_center, curr_center) -> str:
    if prev_center is None:
        return "ANALYZING..."
    dx = curr_center[0] - prev_center[0]
    dy = curr_center[1] - prev_center[1]
    if abs(dx) < 2 and abs(dy) < 2:
        return "STABLE ●"
    if abs(dx) > abs(dy):
        return "→ RIGHT" if dx > 0 else "← LEFT"
    else:
        return "↓ DOWN" if dy > 0 else "↑ UP"


# ─────────────────────────────────────────────────────────────────────
# 4. GROWTH RATE
# ─────────────────────────────────────────────────────────────────────

def calculate_growth_rate(area_history: deque) -> str:
    if len(area_history) < 2:
        return "MEASURING..."
    prev = area_history[0]
    curr = area_history[-1]
    if prev == 0:
        return "MEASURING..."
    pct = ((curr - prev) / prev) * 100
    if pct > 20:
        return f"RAPID +{pct:.0f}% 🚨"
    elif pct > 5:
        return f"GROWING +{pct:.0f}% ⚠️"
    elif pct < -5:
        return f"SHRINKING {pct:.0f}% ✅"
    else:
        return f"STABLE ~{pct:.0f}% ✅"


# ─────────────────────────────────────────────────────────────────────
# 5. MULTI-LEVEL ALERT
# ─────────────────────────────────────────────────────────────────────

class AlertManager:
    def __init__(self):
        self.last_alert_time = {}   # level → epoch
        self.cooldown = 30          # seconds between same-level alerts

    def should_alert(self, level: str) -> bool:
        now = time.time()
        last = self.last_alert_time.get(level, 0)
        if now - last > self.cooldown:
            self.last_alert_time[level] = now
            return True
        return False

    def trigger(self, level: str, intensity: str, source_pt, confidence: float):
        if not self.should_alert(level):
            return
        msg = (f"[{timestamp_str()}] ALERT LVL={level} | "
               f"Intensity={intensity} | Source={source_pt} | Conf={confidence:.2f}")
        print(f"\n{'='*60}\n🔥  {msg}\n{'='*60}")

        if CONFIG["email_enabled"] and EMAIL_AVAILABLE:
            self._send_email(msg)
        if CONFIG["sms_enabled"] and TWILIO_AVAILABLE:
            self._send_sms(msg)

    def _send_email(self, message: str):
        try:
            with smtplib.SMTP("smtp.gmail.com", 587) as s:
                s.starttls()
                s.login(CONFIG["email_sender"], CONFIG["email_password"])
                subject = "🔥 FIRE DETECTED — Smart Fire Detection System"
                body = f"Subject: {subject}\n\n{message}"
                s.sendmail(CONFIG["email_sender"], CONFIG["email_receiver"], body)
            print("📧 Email alert sent.")
        except Exception as e:
            print(f"Email error: {e}")

    def _send_sms(self, message: str):
        try:
            client = TwilioClient(CONFIG["twilio_sid"], CONFIG["twilio_token"])
            client.messages.create(
                body=f"🔥 FIRE ALERT: {message}",
                from_=CONFIG["twilio_from"],
                to=CONFIG["twilio_to"]
            )
            print("📱 SMS alert sent.")
        except Exception as e:
            print(f"SMS error: {e}")


# ─────────────────────────────────────────────────────────────────────
# 6. HEAT MAP
# ─────────────────────────────────────────────────────────────────────

class HeatMapTracker:
    def __init__(self, h: int, w: int):
        self.map = np.zeros((h, w), dtype=np.float32)
        self.decay = CONFIG["heatmap_decay"]

    def update(self, detections: list):
        self.map *= self.decay
        for (x1, y1, x2, y2) in detections:
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(self.map.shape[1], x2), min(self.map.shape[0], y2)
            self.map[y1:y2, x1:x2] += 1.0

    def render(self, frame: np.ndarray, alpha: float = 0.45) -> np.ndarray:
        norm = cv2.normalize(self.map, None, 0, 255, cv2.NORM_MINMAX)
        colored = cv2.applyColorMap(norm.astype(np.uint8), cv2.COLORMAP_JET)
        mask = norm > 10
        overlay = frame.copy()
        overlay[mask] = cv2.addWeighted(frame, 1 - alpha, colored, alpha, 0)[mask]
        return overlay

    def save(self, path: str):
        norm = cv2.normalize(self.map, None, 0, 255, cv2.NORM_MINMAX)
        colored = cv2.applyColorMap(norm.astype(np.uint8), cv2.COLORMAP_JET)
        cv2.imwrite(path, colored)


# ─────────────────────────────────────────────────────────────────────
# 7. TEMPORAL TRACKER  (false-alarm prevention)
# ─────────────────────────────────────────────────────────────────────

class TemporalTracker:
    def __init__(self, window: int = 10, min_hits: int = 7):
        self.window = window
        self.min_hits = min_hits
        self.history: deque = deque(maxlen=window)

    def update(self, detected: bool) -> bool:
        self.history.append(int(detected))
        if len(self.history) < self.window:
            return False
        return sum(self.history) >= self.min_hits


# ─────────────────────────────────────────────────────────────────────
# 8. REPORT WRITER
# ─────────────────────────────────────────────────────────────────────

class ReportWriter:
    def __init__(self):
        self.events = []

    def log(self, frame_id: int, label: str, intensity: str,
            conf: float, source: tuple, growth: str, direction: str):
        self.events.append({
            "frame": frame_id,
            "time": timestamp_str(),
            "label": label,
            "intensity": intensity,
            "confidence": round(conf, 3),
            "source_x": source[0],
            "source_y": source[1],
            "growth_rate": growth,
            "direction": direction,
        })

    def save(self, path: str):
        if not self.events:
            return
        # JSON
        json_path = path + ".json"
        with open(json_path, "w") as f:
            json.dump(self.events, f, indent=2)
        # CSV
        csv_path = path + ".csv"
        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=self.events[0].keys())
            writer.writeheader()
            writer.writerows(self.events)
        print(f"📊 Report saved → {json_path}  |  {csv_path}")


# ─────────────────────────────────────────────────────────────────────
# 9. HUD OVERLAY  (professional on-screen dashboard)
# ─────────────────────────────────────────────────────────────────────

def draw_hud(frame: np.ndarray, stats: dict) -> np.ndarray:
    h, w = frame.shape[:2]
    panel_w = 310
    panel_h = 260
    margin = 14

    # Semi-transparent dark panel
    overlay = frame.copy()
    cv2.rectangle(overlay, (w - panel_w - margin, margin),
                  (w - margin, margin + panel_h), (15, 15, 15), -1)
    cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)

    # Panel border
    cv2.rectangle(frame, (w - panel_w - margin, margin),
                  (w - margin, margin + panel_h),
                  stats.get("border_color", (80, 80, 80)), 2)

    # Title bar
    cv2.rectangle(frame,
                  (w - panel_w - margin, margin),
                  (w - margin, margin + 30),
                  stats.get("border_color", (60, 60, 60)), -1)
    cv2.putText(frame, "  FIRE DETECTION SYSTEM v2.0",
                (w - panel_w - margin + 6, margin + 20),
                cv2.FONT_HERSHEY_DUPLEX, 0.46, (255, 255, 255), 1, cv2.LINE_AA)

    lines = [
        ("Status",     stats.get("status",    "MONITORING")),
        ("Intensity",  stats.get("intensity", "—")),
        ("Confidence", stats.get("confidence","—")),
        ("Source",     stats.get("source",    "—")),
        ("Direction",  stats.get("direction", "—")),
        ("Growth",     stats.get("growth",    "—")),
        ("Confirmed",  stats.get("confirmed", "No")),
        ("FPS",        stats.get("fps",       "—")),
    ]

    y0 = margin + 48
    for key, val in lines:
        cv2.putText(frame, key + ":", (w - panel_w - margin + 10, y0),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (150, 180, 210), 1, cv2.LINE_AA)
        cv2.putText(frame, str(val), (w - panel_w - margin + 120, y0),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (240, 240, 240), 1, cv2.LINE_AA)
        y0 += 24

    # Timestamp
    cv2.putText(frame, timestamp_str(),
                (w - panel_w - margin + 10, margin + panel_h - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.38, (100, 130, 160), 1, cv2.LINE_AA)
    return frame


# ─────────────────────────────────────────────────────────────────────
# 10. MAIN DETECTION LOOP
# ─────────────────────────────────────────────────────────────────────

def run_detection():
    ensure_dirs()
    print("🔥 Loading model …")
    model = YOLO(CONFIG["model_path"])

    src = CONFIG["video_path"]
    cap = cv2.VideoCapture(0 if src == "0" else src)
    if not cap.isOpened():
        print(f"❌  Cannot open source: {src}")
        return

    ret, sample = cap.read()
    if not ret:
        print("❌  Cannot read first frame.")
        return
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    h, w = sample.shape[:2]
    frame_area = h * w

    # ── Sub-systems ──────────────────────────────
    heatmap    = HeatMapTracker(h, w)
    temporal   = TemporalTracker(CONFIG["temporal_window"], CONFIG["temporal_min_hits"])
    alert_mgr  = AlertManager()
    reporter   = ReportWriter()

    # ── State variables ──────────────────────────
    prev_center       = None
    area_history      = deque(maxlen=CONFIG["temporal_window"])
    frame_id          = 0
    fps_timer         = time.time()
    fps               = 0.0
    show_heatmap      = False
    session_ts        = filename_ts()

    # ── Video writer ─────────────────────────────
    out_path = os.path.join(CONFIG["output_dir"], "detections",
                            f"output_{session_ts}.mp4")
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    fps_cap = cap.get(cv2.CAP_PROP_FPS) or 25
    writer  = cv2.VideoWriter(out_path, fourcc, fps_cap, (w, h))

    print(f"▶  Processing: {src}")
    print("   Keys: [q] quit  [h] toggle heatmap  [s] screenshot\n")

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        # FPS calc
        now = time.time()
        fps = 1.0 / max(now - fps_timer, 1e-6)
        fps_timer = now

        # ── Run YOLO ──────────────────────────────
        results = model(frame, conf=CONFIG["conf_threshold"], verbose=False)

        fire_bboxes    = []
        best_conf      = 0.0
        best_bbox      = None
        best_label     = ""

        for r in results:
            for box in r.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                conf  = float(box.conf[0])
                label = model.names[int(box.cls[0])]

                if label == "fire":
                    fire_bboxes.append((x1, y1, x2, y2))

                if conf > best_conf:
                    best_conf  = conf
                    best_bbox  = (x1, y1, x2, y2)
                    best_label = label

                # Draw bounding box
                color = COLORS.get(label, (0, 255, 0))
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(frame, f"{label} {conf:.2f}",
                            (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX,
                            0.65, color, 2, cv2.LINE_AA)

        # ── Update subsystems ─────────────────────
        heatmap.update(fire_bboxes)
        fire_detected_now = len(fire_bboxes) > 0
        confirmed = temporal.update(fire_detected_now)

        # ── Per-detection analytics ───────────────
        stats = {
            "status":     "MONITORING",
            "intensity":  "—",
            "confidence": "—",
            "source":     "—",
            "direction":  "—",
            "growth":     "—",
            "confirmed":  "No",
            "fps":        f"{fps:.1f}",
            "border_color": (60, 60, 60),
        }

        if best_bbox and best_label == "fire":
            x1, y1, x2, y2 = best_bbox
            bbox_area       = (x2 - x1) * (y2 - y1)
            curr_center     = ((x1 + x2) // 2, (y1 + y2) // 2)
            source_pt       = get_fire_source(x1, y1, x2, y2)
            intensity, alert_msg, int_color = calculate_fire_intensity(bbox_area, frame_area)
            direction       = analyze_direction(prev_center, curr_center)
            area_history.append(bbox_area)
            growth          = calculate_growth_rate(area_history)

            # Mark source point
            cv2.circle(frame, source_pt, 10, COLORS["source"], -1)
            cv2.putText(frame, "SRC", (source_pt[0] - 18, source_pt[1] - 14),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

            # Alert banner at bottom
            if confirmed:
                banner_color = int_color
                cv2.rectangle(frame, (0, h - 50), (w, h), banner_color, -1)
                cv2.putText(frame, alert_msg, (12, h - 18),
                            cv2.FONT_HERSHEY_DUPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
                alert_mgr.trigger(intensity, intensity, source_pt, best_conf)

                # Save detection frame
                if CONFIG["save_detections"]:
                    det_path = os.path.join(CONFIG["output_dir"], "saved_frames",
                                            f"fire_{frame_id:06d}.jpg")
                    cv2.imwrite(det_path, frame)

            reporter.log(frame_id, best_label, intensity, best_conf,
                         source_pt, growth, direction)

            stats.update({
                "status":       f"FIRE DETECTED {'✓' if confirmed else '(tracking)'}",
                "intensity":    intensity,
                "confidence":   f"{best_conf:.2f}",
                "source":       f"({source_pt[0]}, {source_pt[1]})",
                "direction":    direction,
                "growth":       growth,
                "confirmed":    "YES ✓" if confirmed else "tracking...",
                "border_color": int_color,
            })
            prev_center = curr_center

        # ── Optional heatmap overlay ──────────────
        if show_heatmap:
            frame = heatmap.render(frame)

        # ── HUD ───────────────────────────────────
        frame = draw_hud(frame, stats)

        # ── Heatmap indicator ─────────────────────
        hm_label = "HEATMAP: ON " if show_heatmap else "HEATMAP: OFF"
        cv2.putText(frame, hm_label, (10, h - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    (0, 255, 100) if show_heatmap else (100, 100, 100),
                    1, cv2.LINE_AA)

        writer.write(frame)
        cv2.imshow("🔥 Smart Fire Detection System v2.0", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("h"):
            show_heatmap = not show_heatmap
        elif key == ord("s"):
            ss_path = os.path.join(CONFIG["output_dir"], "saved_frames",
                                   f"screenshot_{filename_ts()}.jpg")
            cv2.imwrite(ss_path, frame)
            print(f"📸 Screenshot saved → {ss_path}")

        frame_id += 1

    # ── Cleanup ───────────────────────────────────
    cap.release()
    writer.release()
    cv2.destroyAllWindows()

    if CONFIG["save_heatmap"]:
        hm_path = os.path.join(CONFIG["output_dir"], "heatmaps",
                               f"heatmap_{session_ts}.jpg")
        heatmap.save(hm_path)
        print(f"🗺  Heatmap saved → {hm_path}")

    if CONFIG["save_report"]:
        rpt_path = os.path.join(CONFIG["output_dir"], "reports",
                                f"report_{session_ts}")
        reporter.save(rpt_path)

    print(f"\n✅  Done! Output video → {out_path}")
    print(f"   Frames processed : {frame_id}")


if __name__ == "__main__":
    run_detection()