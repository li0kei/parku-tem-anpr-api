# =====================================================
# IMPORTS
# =====================================================

from pathlib import Path

import torch
from ultralytics import YOLO


# =====================================================
# TRAINING CONFIG
# =====================================================

DATASET_YAML_PATH = Path("datasets/plate_detection/data.yaml")

BASE_MODEL = "yolov8n.pt"

EPOCHS = 50
IMAGE_SIZE = 640

# GTX 1650 4GB VRAM: keep batch small first.
BATCH_SIZE = 4

PROJECT_NAME = "runs/plate_detector"
RUN_NAME = "yolov8n_baseline"


# =====================================================
# GET TRAINING DEVICE
# =====================================================

def get_training_device():
    if torch.cuda.is_available():
        return 0

    return "cpu"


# =====================================================
# COUNT FILES
# =====================================================

def count_files(folder_path: Path, extensions: tuple[str, ...]) -> int:
    if not folder_path.exists():
        return 0

    return len(
        [
            file
            for file in folder_path.iterdir()
            if file.is_file() and file.suffix.lower() in extensions
        ]
    )


# =====================================================
# VALIDATE DATASET STRUCTURE
# =====================================================

def validate_dataset() -> bool:
    image_extensions = (".jpg", ".jpeg", ".png", ".webp")

    train_images = count_files(
        Path("datasets/plate_detection/images/train"),
        image_extensions,
    )

    val_images = count_files(
        Path("datasets/plate_detection/images/val"),
        image_extensions,
    )

    train_labels = count_files(
        Path("datasets/plate_detection/labels/train"),
        (".txt",),
    )

    val_labels = count_files(
        Path("datasets/plate_detection/labels/val"),
        (".txt",),
    )

    print("=====================================================")
    print("PARKUTEM PLATE DATASET CHECK")
    print("=====================================================")
    print(f"Train images : {train_images}")
    print(f"Train labels : {train_labels}")
    print(f"Val images   : {val_images}")
    print(f"Val labels   : {val_labels}")
    print("=====================================================")

    if not DATASET_YAML_PATH.exists():
        print("ERROR: data.yaml not found.")
        return False

    if train_images <= 0 or val_images <= 0:
        print("Dataset is empty.")
        print("Add labelled plate images before training.")
        return False

    if train_labels <= 0 or val_labels <= 0:
        print("Labels are missing.")
        print("Each image needs a matching YOLO .txt label file.")
        return False

    return True


# =====================================================
# PRINT DEVICE INFO
# =====================================================

def print_device_info() -> None:
    print("=====================================================")
    print("TRAINING DEVICE")
    print("=====================================================")
    print(f"Torch version   : {torch.__version__}")
    print(f"CUDA available  : {torch.cuda.is_available()}")
    print(f"CUDA version    : {torch.version.cuda}")

    if torch.cuda.is_available():
        print(f"GPU             : {torch.cuda.get_device_name(0)}")
    else:
        print("GPU             : CPU only")

    print("=====================================================")


# =====================================================
# TRAIN PLATE DETECTOR
# =====================================================

def train_plate_detector() -> None:
    print_device_info()

    is_valid = validate_dataset()

    if not is_valid:
        return

    training_device = get_training_device()

    print("Loading base YOLO model...")
    model = YOLO(BASE_MODEL)

    print("Starting training...")
    model.train(
        data=str(DATASET_YAML_PATH),
        epochs=EPOCHS,
        imgsz=IMAGE_SIZE,
        batch=BATCH_SIZE,
        project=PROJECT_NAME,
        name=RUN_NAME,
        workers=0,
        device=training_device,
    )

    print("=====================================================")
    print("TRAINING COMPLETE")
    print("=====================================================")
    print(f"Best model should be inside: {PROJECT_NAME}/{RUN_NAME}/weights/best.pt")
    print("Copy best.pt to: models/plate_detector/best.pt")
    print("=====================================================")


# =====================================================
# MAIN
# =====================================================

if __name__ == "__main__":
    train_plate_detector()