# =====================================================
# IMPORTS
# =====================================================

import time
from typing import Any, Dict, Optional

from app.services.plate_normalizer import normalize_plate_number
from app.services.supabase_service import process_anpr_detection_rpc


# =====================================================
# PROCESS CAMERA FRAME WITH ANPR ENGINE
# =====================================================

def process_camera_frame_with_engine(
    *,
    frame_bytes: bytes,
    frame_filename: Optional[str],
    frame_content_type: Optional[str],
    plate_number: Optional[str],
    detection_type: str,
    gate_location: str,
    source_device: str,
    processing_mode: str,
    confidence_score: float,
    duplicate_window_seconds: int,
    update_bay: bool,
    started_at: float,
) -> Dict[str, Any]:
    """
    Phase 2C ANPR engine.

    Current:
    - Receives camera frame bytes.
    - Uses manual plate fallback.
    - Sends plate decision to Supabase RPC.

    Future:
    - YOLO will detect plate from frame_bytes.
    - OCR will read plate text.
    - Same Supabase RPC will be used.
    """

    frame_size = len(frame_bytes)
    normalized_plate = normalize_plate_number(plate_number or "")
    processing_time_ms = int((time.time() - started_at) * 1000)

    # =====================================================
    # NO PLATE YET: FRAME RECEIVED ONLY
    # =====================================================

    if not normalized_plate:
        return {
            "success": True,
            "detection_processed": False,
            "message": (
                "Frame received successfully, but plate number is required "
                "until YOLO/OCR is enabled."
            ),
            "frame": {
                "filename": frame_filename,
                "content_type": frame_content_type,
                "size_bytes": frame_size,
            },
            "processing_time_ms": processing_time_ms,
            "next_step": "Enter manual plate number or enable YOLO/OCR later.",
        }

    # =====================================================
    # CALL SUPABASE ANPR BRAIN
    # =====================================================

    rpc_payload = {
        "plate_number": plate_number,
        "detection_type": detection_type,
        "gate_location": gate_location,
        "source_device": source_device,
        "processing_mode": processing_mode,
        "confidence_score": confidence_score,
        "duplicate_window_seconds": duplicate_window_seconds,
        "update_bay": update_bay,
        "processing_time_ms": processing_time_ms,
        "raw_payload": {
            "api_mode": "camera_frame_phase_2c_in_memory",
            "manual_plate_fallback": True,
            "frame_filename": frame_filename,
            "frame_content_type": frame_content_type,
            "frame_size_bytes": frame_size,
            "processing_time_ms": processing_time_ms,
            "storage_mode": "no_storage",
        },
    }

    rpc_result = process_anpr_detection_rpc(rpc_payload)

    if not rpc_result.get("success"):
        return {
            "success": False,
            "detection_processed": False,
            "message": rpc_result.get("error", "ANPR processing failed."),
            "frame": {
                "filename": frame_filename,
                "content_type": frame_content_type,
                "size_bytes": frame_size,
            },
            "processing_time_ms": processing_time_ms,
            "data": rpc_result,
        }

    return {
        "success": True,
        "detection_processed": True,
        "message": "Camera frame processed successfully.",
        "frame": {
            "filename": frame_filename,
            "content_type": frame_content_type,
            "size_bytes": frame_size,
        },
        "processing_time_ms": processing_time_ms,
        "normalized_plate_number": rpc_result.get("normalized_plate_number"),
        "access_decision": rpc_result.get("access_decision"),
        "access_status": rpc_result.get("access_status"),
        "user_type": rpc_result.get("user_type"),
        "reason": rpc_result.get("reason"),
        "data": rpc_result,
    }