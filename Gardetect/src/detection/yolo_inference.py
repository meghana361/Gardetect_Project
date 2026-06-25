# """detection/yolo_inference.py — GarDetect v2"""
# import os, cv2, numpy as np, random
# from typing import List, Dict, Optional

# try:
#     from ultralytics import YOLO
#     YOLO_AVAILABLE = True
# except ImportError:
#     YOLO_AVAILABLE = False

# MODEL_PATH = os.path.join(os.path.dirname(__file__), "../../models/best.pt")
# _model = None

# def load_model(model_path: str = MODEL_PATH):
#     global _model

#     if _model is not None:
#         return _model

#     print("="*60)
#     print("Loading model...")
#     print("Path:", os.path.abspath(model_path))
#     print("Exists:", os.path.exists(model_path))
#     print("="*60)

#     if not YOLO_AVAILABLE:
#         print("Ultralytics NOT installed!")
#         return None

#     if not os.path.exists(model_path):
#         print("best.pt NOT FOUND!")
#         return None

#     _model = YOLO(model_path)

#     print("Model Loaded Successfully!")
#     print("Classes:", _model.names)

#     return _model

# def run_inference(frame: np.ndarray, confidence_threshold: float = 0.45) -> List[Dict]:
#     model = load_model()
#     if model is None:
#         return _demo_detections(frame, confidence_threshold)
#     results = model(frame, conf=confidence_threshold, verbose=False)
#     dets = []
#     for result in results:
#         if result.boxes is None:
#             continue
#         for box in result.boxes:
#             conf = float(box.conf[0])
#             print(f"Detected: {result.names.get(int(box.cls[0]), 'garbage')}  Confidence={conf:.3f}")
#             if conf < confidence_threshold:
#                 continue
#             x1,y1,x2,y2 = map(int, box.xyxy[0].tolist())
#             area = abs(x2-x1)*abs(y2-y1)
#             cls  = int(box.cls[0])
#             name = result.names.get(cls, "garbage")
#             dets.append({"confidence":round(conf,3),"x1":x1,"y1":y1,"x2":x2,"y2":y2,
#                          "area":float(area),"class_name":name})
#     return dets

# def draw_detections(frame: np.ndarray, detections: List[Dict]) -> np.ndarray:
#     ann = frame.copy()
#     for det in detections:
#         x1,y1,x2,y2 = det["x1"],det["y1"],det["x2"],det["y2"]
#         conf  = det["confidence"]
#         label = f"{det.get('class_name','garbage')} {conf:.0%}"
#         intensity = int(conf*255)
#         color = (0, 255-intensity, intensity)
#         cv2.rectangle(ann,(x1,y1),(x2,y2),color,2)
#         (tw,th),_ = cv2.getTextSize(label,cv2.FONT_HERSHEY_SIMPLEX,0.55,1)
#         cv2.rectangle(ann,(x1,y1-th-8),(x1+tw+4,y1),color,-1)
#         cv2.putText(ann,label,(x1+2,y1-4),cv2.FONT_HERSHEY_SIMPLEX,0.55,(255,255,255),1,cv2.LINE_AA)
#     return ann

# _rng = random.Random(42)
# def _demo_detections(frame, threshold):
#     h,w = frame.shape[:2]
#     n = _rng.randint(0,3)
#     dets = []
#     for _ in range(n):
#         conf = round(_rng.uniform(threshold, 0.95),3)
#         x1 = _rng.randint(50,w-200); y1 = _rng.randint(50,h-200)
#         x2 = min(x1+_rng.randint(60,180),w-1); y2 = min(y1+_rng.randint(60,180),h-1)
#         dets.append({"confidence":conf,"x1":x1,"y1":y1,"x2":x2,"y2":y2,
#                      "area":float((x2-x1)*(y2-y1)),"class_name":"garbage"})
#     return dets
"""detection/yolo_inference.py — YOLOv5 version"""

import os
import cv2
import numpy as np
import random
import torch
from typing import List, Dict

# Path to your YOLOv5 repository
YOLOV8_mod = "/home/meghana/yolov8"

# Path to model
MODEL_PATH = os.path.join(os.path.dirname(__file__), "../../models/best.pt")

_model = None


def load_model(model_path: str = MODEL_PATH):
    global _model

    if _model is not None:
        return _model

    print("=" * 60)
    print("Loading model...")
    print("Model:", os.path.abspath(model_path))
    print("=" * 60)

    if not os.path.exists(model_path):
        print("Model not found!")
        return None

    _model = torch.hub.load(
        YOLOV8_mod,
        "custom",
        path=model_path,
        source="local"
    )

    _model.conf = 0.45

    print("model loaded successfully!")

    return _model


def run_inference(frame: np.ndarray,
                  confidence_threshold: float = 0.45) -> List[Dict]:

    model = load_model()

    if model is None:
        return []

    results = model(frame)

    df = results.pandas().xyxy[0]

    detections = []

    for _, row in df.iterrows():

        conf = float(row["confidence"])

        if conf < confidence_threshold:
            continue

        x1 = int(row["xmin"])
        y1 = int(row["ymin"])
        x2 = int(row["xmax"])
        y2 = int(row["ymax"])

        detections.append({

            "confidence": round(conf, 3),

            "x1": x1,
            "y1": y1,
            "x2": x2,
            "y2": y2,

            "area": float((x2 - x1) * (y2 - y1)),

            "class_name": str(row["name"])

        })

    return detections


def draw_detections(frame, detections):

    img = frame.copy()

    for det in detections:

        x1 = det["x1"]
        y1 = det["y1"]
        x2 = det["x2"]
        y2 = det["y2"]

        label = f'{det["class_name"]} {det["confidence"]:.2f}'

        cv2.rectangle(img, (x1, y1), (x2, y2), (0,255,0), 2)

        cv2.putText(
            img,
            label,
            (x1, y1 - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0,255,0),
            2
        )

    return img