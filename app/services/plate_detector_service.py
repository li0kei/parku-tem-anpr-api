# =====================================================
# IMPORTS
# =====================================================

from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
from ultralytics import YOLO


# =====================================================
# MODEL CONFIG
# =====================================================

DEFAULT_PLATE_MODEL_PATH = Path("models/plate_detector/best.pt")

ACCEPTED_PLATE_CLASS_NAMES = {
    "plate",
    "license_plate",
    "licence_plate",
    "number_plate",
    "car_plate",
    "vehicle_plate",
    "registration_plate",
    "vehicle_registration_plate",
}


# =====================================================
# MODEL CACHE
# =====================================================

_MODEL_CACHE = {}


# =====================================================
# CHECK PLATE MODEL STATUS
# =====================================================

def get_plate_detector_status() -> Dict[str, Any]:
    model_exists = DEFAULT_PLATE_MODEL_PATH.exists()

    return {
        "success": True,
        "model_ready": model_exists,
        "model_path": str(DEFAULT_PLATE_MODEL_PATH).replace("\\", "/"),
        "message": (
            "License plate detector model is ready."
            if model_exists
            else "License plate detector model not found. Add best.pt into models/plate_detector/."
        ),
    }


# =====================================================
# LOAD PLATE YOLO MODEL
# =====================================================

def get_plate_yolo_model(model_path: Optional[str] = None) -> YOLO:
    selected_model_path = Path(model_path) if model_path else DEFAULT_PLATE_MODEL_PATH

    if not selected_model_path.exists():
        raise FileNotFoundError(
            f"Plate detector model not found: {selected_model_path}. "
            "Place best.pt in models/plate_detector/."
        )

    cache_key = str(selected_model_path)

    if cache_key not in _MODEL_CACHE:
        _MODEL_CACHE[cache_key] = YOLO(cache_key)

    return _MODEL_CACHE[cache_key]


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
# NORMALIZE CLASS NAME
# =====================================================

def normalize_class_name(class_name: str) -> str:
    return str(class_name or "").strip().lower().replace(" ", "_").replace("-", "_")


# =====================================================
# CHECK WHETHER CLASS IS PLATE
# =====================================================

def is_plate_class(class_name: str, total_classes: int) -> bool:
    normalized_class_name = normalize_class_name(class_name)

    if normalized_class_name in ACCEPTED_PLATE_CLASS_NAMES:
        return True

    # Many custom plate datasets only have one class.
    # If model has only one class, assume it is license plate.
    if total_classes == 1:
        return True

    return False


# =====================================================
# DETECT LICENSE PLATE FROM FRAME
# =====================================================

def detect_license_plate_from_frame(
    *,
    frame_bytes: bytes,
    model_path: Optional[str] = None,
    confidence_threshold: float = 0.25,
) -> Dict[str, Any]:
    status = get_plate_detector_status()

    if not status["model_ready"] and not model_path:
        return {
            "success": True,
            "model_ready": False,
            "detection_processed": False,
            "message": status["message"],
            "model_path": status["model_path"],
            "total_detections": 0,
            "plate_detections": [],
            "best_plate": None,
        }

    image = decode_image_from_bytes(frame_bytes)
    image_height, image_width = image.shape[:2]

    model = get_plate_yolo_model(model_path)
    results = model.predict(
        source=image,
        conf=confidence_threshold,
        verbose=False,
    )

    plate_detections: List[Dict[str, Any]] = []

    for result in results:
        names = result.names
        total_classes = len(names)

        for box in result.boxes:
            class_id = int(box.cls[0].item())
            class_name = names.get(class_id, str(class_id))
            confidence = float(box.conf[0].item())
            x1, y1, x2, y2 = box.xyxy[0].tolist()

            if not is_plate_class(class_name, total_classes):
                continue

            width = max(0, float(x2) - float(x1))
            height = max(0, float(y2) - float(y1))

            plate_detections.append(
                {
                    "class_id": class_id,
                    "class_name": class_name,
                    "confidence": round(confidence * 100, 2),
                    "bbox": {
                        "x1": round(float(x1), 2),
                        "y1": round(float(y1), 2),
                        "x2": round(float(x2), 2),
                        "y2": round(float(y2), 2),
                        "width": round(width, 2),
                        "height": round(height, 2),
                    },
                }
            )

    plate_detections.sort(key=lambda item: item["confidence"], reverse=True)

    best_plate = plate_detections[0] if plate_detections else None

    return {
        "success": True,
        "model_ready": True,
        "detection_processed": True,
        "model_path": str(model_path or DEFAULT_PLATE_MODEL_PATH).replace("\\", "/"),
        "confidence_threshold": confidence_threshold,
        "image": {
            "width": image_width,
            "height": image_height,
        },
        "total_detections": len(plate_detections),
        "plate_detections": plate_detections,
        "best_plate": best_plate,
        "message": (
            "License plate detected."
            if best_plate
            else "No license plate detected in this frame."
        ),
    }