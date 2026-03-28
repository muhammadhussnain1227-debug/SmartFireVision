"""
╔══════════════════════════════════════════════════════════════════════╗
║         🔥 SMART FIRE DETECTION — Training Script v2.0              ║
╚══════════════════════════════════════════════════════════════════════╝
"""

from ultralytics import YOLO
import torch
import os

# ─────────────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────────────
TRAIN_CFG = {
    "data":        "dataset/data.yaml",
    "model":       "yolov8n.pt",          # switch to yolov8s.pt for higher accuracy
    "epochs":      24,                    # was 8 → 50 for much better results
    "imgsz":       640,
    "batch":       16,
    "name":        "fire_detector_v2",
    "patience":    10,                    # early stopping
    "optimizer":   "AdamW",
    "lr0":         0.001,
    "lrf":         0.01,
    "momentum":    0.937,
    "weight_decay":0.0005,
    "warmup_epochs":3,
    # Augmentations — helps with fire dataset
    "hsv_h":       0.015,
    "hsv_s":       0.7,
    "hsv_v":       0.4,
    "degrees":     5.0,
    "translate":   0.1,
    "scale":       0.5,
    "flipud":      0.0,
    "fliplr":      0.5,
    "mosaic":      1.0,
    "mixup":       0.1,
    # Logging
    "plots":       True,
    "save":        True,
    "save_period": 10,
    "verbose":     True,
    "project":     "runs/detect",
    "exist_ok":    True,
}

# ─────────────────────────────────────────────────────────────────────
# DEVICE CHECK
# ─────────────────────────────────────────────────────────────────────
def check_device():
    if torch.cuda.is_available():
        name = torch.cuda.get_device_name(0)
        vram = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"✅  GPU detected: {name}  ({vram:.1f} GB VRAM)")
        if vram < 4:
            TRAIN_CFG["batch"] = 8
            print("⚠️  Low VRAM — batch reduced to 8")
    else:
        print("⚠️  No GPU found — training on CPU (will be slow)")
        TRAIN_CFG["batch"] = 4
        TRAIN_CFG["epochs"] = min(TRAIN_CFG["epochs"], 20)
        print(f"   Reduced to {TRAIN_CFG['epochs']} epochs on CPU.")

# ─────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    check_device()

    print(f"\n🔥  Loading base model: {TRAIN_CFG['model']}")
    model = YOLO(TRAIN_CFG.pop("model"))

    print(f"📊  Starting training for {TRAIN_CFG['epochs']} epochs …\n")
    results = model.train(**TRAIN_CFG)

    print("\n✅  Training complete!")
    print(f"   Best weights  → runs/detect/{TRAIN_CFG['name']}/weights/best.pt")
    print(f"   Last weights  → runs/detect/{TRAIN_CFG['name']}/weights/last.pt")

    # ── Validation ────────────────────────────────────────────────────
    print("\n📈  Running validation on best weights …")
    best_model = YOLO(f"runs/detect/{TRAIN_CFG['name']}/weights/best.pt")
    val_results = best_model.val(data="dataset/data.yaml", verbose=True)

    print("\n📊  Validation Results:")
    print(f"   mAP50   : {val_results.box.map50:.4f}")
    print(f"   mAP50-95: {val_results.box.map:.4f}")
    print(f"   Precision: {val_results.box.mp:.4f}")
    print(f"   Recall   : {val_results.box.mr:.4f}")