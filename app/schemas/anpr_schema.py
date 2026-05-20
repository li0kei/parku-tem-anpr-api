# =====================================================
# IMPORTS
# =====================================================

from typing import Any, Dict, Literal, Optional

from pydantic import BaseModel, Field


# =====================================================
# MANUAL ANPR REQUEST SCHEMA
# =====================================================

class ManualAnprRequest(BaseModel):
    plate_number: str = Field(..., min_length=1)
    detection_type: Literal["entry", "exit"] = "entry"

    gate_location: str = "Main Gate"
    source_device: str = "fastapi_manual_test"
    processing_mode: str = "manual_test"

    confidence_score: float = Field(default=99.0, ge=0, le=100)
    duplicate_window_seconds: int = Field(default=0, ge=0)
    update_bay: bool = True

    raw_payload: Optional[Dict[str, Any]] = None


# =====================================================
# ANPR API RESPONSE SCHEMA
# =====================================================

class AnprApiResponse(BaseModel):
    success: bool
    message: str

    normalized_plate_number: Optional[str] = None
    access_decision: Optional[str] = None
    access_status: Optional[str] = None
    user_type: Optional[str] = None
    reason: Optional[str] = None

    data: Optional[Dict[str, Any]] = None