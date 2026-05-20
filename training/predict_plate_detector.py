# =====================================================
# IMPORTS
# =====================================================

import sys
from pathlib import Path

from ultralytics import YOLO


# =====================================================
# MODEL CONFIG
# =====================================================

MODEL_PATH = Path("models/plate_detector/best.pt")


# =====================================================
# PREDICT PLATE FROM IMAGE
# =====================================================

def predict_plate(image_path: str) -> None:
    if not MODEL_PATH.exists():
        print("ERROR: Plate detector model not found.")
        print("Expected: models/plate_detector/best.pt")
        return

    image_file = Path(image_path)

    if not image_file.exists():
        print(f"ERROR: Image not found: {image_file}")
        return

    model = YOLO(str(MODEL_PATH))

    results = model.predict(
        source=str(image_file),
        conf=0.25,
        save=True,
        project="runs/plate_predictions",
        name="test_output",
    )

    print("=====================================================")
    print("PREDICTION COMPLETE")
    print("=====================================================")
    print(f"Image: {image_file}")
    print(f"Detections: {len(results[0].boxes)}")
    print("Output saved in: runs/plate_predictions/test_output")
    print("=====================================================")


# =====================================================
# MAIN
# =====================================================

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage:")
        print("python training/predict_plate_detector.py path/to/image.jpg")
    else:
        predict_plate(sys.argv[1])