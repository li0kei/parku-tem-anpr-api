# =====================================================
# IMPORTS
# =====================================================

from typing import Any, Dict, List

import cv2
import numpy as np
from ultralytics import YOLO


# =====================================================
# MODEL CACHE
# =====================================================

_MODEL_CACHE = {}


# =====================================================
# LOAD YOLO MODEL
# =====================================================

def get_yolo_model(model_name: str = "yolov8n.pt") -> YOLO:
    if model_name not in _MODEL_CACHE:
        _MODEL_CACHE[model_name] = YOLO(model_name)

    return _MODEL_CACHE[model_name]


# =====================================================
# DECODE IMAGE FROM BYTES
# =====================================================

def decode_image_from_bytes(frame_bytes: bytes):
    image_array = np.frombuffer(frame_bytes, dtype=np.uint8)
    image = cv2.imdecode(image_array, cv2.IMREAD_COLOR)

    if image is None:
        raise ValueError("Unable to decode image frame.")

    return image


# =====================================================
# DETECT OBJECTS FROM FRAME
# =====================================================

def detect_objects_from_frame(
    *,
    frame_bytes: bytes,
    model_name: str = "yolov8n.pt",
    confidence_threshold: float = 0.25,
) -> Dict[str, Any]:
    image = decode_image_from_bytes(frame_bytes)
    image_height, image_width = image.shape[:2]

    model = get_yolo_model(model_name)

    results = model.predict(
        source=image,
        conf=confidence_threshold,
        verbose=False,
    )

    detections: List[Dict[str, Any]] = []

    for result in results:
        names = result.names

        for box in result.boxes:
            class_id = int(box.cls[0].item())
            confidence = float(box.conf[0].item())
            x1, y1, x2, y2 = box.xyxy[0].tolist()

            detections.append(
                {
                    "class_id": class_id,
                    "class_name": names.get(class_id, str(class_id)),
                    "confidence": round(confidence * 100, 2),
                    "bbox": {
                        "x1": round(float(x1), 2),
                        "y1": round(float(y1), 2),
                        "x2": round(float(x2), 2),
                        "y2": round(float(y2), 2),
                    },
                }
            )

    detections.sort(key=lambda item: item["confidence"], reverse=True)

    return {
        "success": True,
        "model_name": model_name,
        "confidence_threshold": confidence_threshold,
        "image": {
            "width": image_width,
            "height": image_height,
        },
        "total_detections": len(detections),
        "detections": detections,
    }