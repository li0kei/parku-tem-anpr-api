# =====================================================
# IMPORTS
# =====================================================

from typing import Any, Dict

import requests

from app.config import settings
from app.services.plate_normalizer import normalize_plate_number


# =====================================================
# SUPABASE RPC CONFIG
# =====================================================

def get_rpc_url(function_name: str) -> str:
    return f"{settings.SUPABASE_URL}/rest/v1/rpc/{function_name}"


def get_supabase_headers() -> Dict[str, str]:
    return {
        "apikey": settings.SUPABASE_SERVICE_ROLE_KEY,
        "Authorization": f"Bearer {settings.SUPABASE_SERVICE_ROLE_KEY}",
        "Content-Type": "application/json",
    }


# =====================================================
# PROCESS ANPR DETECTION THROUGH SUPABASE RPC
# =====================================================

def process_anpr_detection_rpc(payload: Dict[str, Any]) -> Dict[str, Any]:
    plate_number = payload.get("plate_number", "")
    normalized_plate = normalize_plate_number(plate_number)

    if not normalized_plate:
        return {
            "success": False,
            "error": "Plate number is empty after normalization.",
        }

    raw_payload = payload.get("raw_payload") or {}

    rpc_payload = {
        "p_plate_number": plate_number,
        "p_detection_type": payload.get("detection_type", "entry"),
        "p_gate_location": payload.get("gate_location", "Main Gate"),
        "p_source_device": payload.get("source_device", "fastapi_manual_test"),
        "p_processing_mode": payload.get("processing_mode", "manual_test"),
        "p_confidence_score": payload.get("confidence_score", 99),
        "p_image_url": payload.get("image_url"),
        "p_processing_time_ms": payload.get("processing_time_ms"),
        "p_raw_payload": {
            **raw_payload,
            "api_source": "parku_tem_fastapi",
            "python_normalized_plate": normalized_plate,
        },
        "p_duplicate_window_seconds": payload.get("duplicate_window_seconds", 0),
        "p_update_bay": payload.get("update_bay", True),
    }

    response = requests.post(
        get_rpc_url("process_anpr_detection"),
        headers=get_supabase_headers(),
        json=rpc_payload,
        timeout=20,
    )

    if response.status_code >= 400:
        return {
            "success": False,
            "error": "Supabase RPC request failed.",
            "status_code": response.status_code,
            "details": response.text,
        }

    result = response.json()

    if not isinstance(result, dict):
        return {
            "success": False,
            "error": "Unexpected Supabase RPC response format.",
            "details": result,
        }

    return result