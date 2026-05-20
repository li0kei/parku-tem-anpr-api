# =====================================================
# IMPORTS
# =====================================================

from datetime import datetime
from pathlib import Path
from typing import Any, Dict
from uuid import uuid4

from fastapi import UploadFile


# =====================================================
# UPLOAD CONFIG
# =====================================================

UPLOAD_ROOT = Path("uploads")
FRAME_UPLOAD_DIR = UPLOAD_ROOT / "camera_frames"


# =====================================================
# ENSURE UPLOAD DIRECTORIES
# =====================================================

def ensure_upload_directories() -> None:
    FRAME_UPLOAD_DIR.mkdir(parents=True, exist_ok=True)


# =====================================================
# GET SAFE FILE EXTENSION
# =====================================================

def get_safe_file_extension(filename: str | None, content_type: str | None) -> str:
    if filename and "." in filename:
        extension = filename.rsplit(".", 1)[-1].lower()

        if extension in ["jpg", "jpeg", "png", "webp"]:
            return extension

    if content_type == "image/png":
        return "png"

    if content_type == "image/webp":
        return "webp"

    return "jpg"


# =====================================================
# SAVE CAMERA FRAME
# =====================================================

async def save_camera_frame(frame: UploadFile) -> Dict[str, Any]:
    ensure_upload_directories()

    frame_bytes = await frame.read()
    extension = get_safe_file_extension(frame.filename, frame.content_type)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    file_name = f"frame_{timestamp}_{uuid4().hex[:8]}.{extension}"

    file_path = FRAME_UPLOAD_DIR / file_name

    with open(file_path, "wb") as output_file:
        output_file.write(frame_bytes)

    return {
        "success": True,
        "file_name": file_name,
        "file_path": str(file_path).replace("\\", "/"),
        "size_bytes": len(frame_bytes),
        "content_type": frame.content_type,
        "original_filename": frame.filename,
    }