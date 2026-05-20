# =====================================================
# IMPORTS
# =====================================================

import time
from typing import Optional

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import HTMLResponse

from app.schemas.anpr_schema import AnprApiResponse, ManualAnprRequest
from app.services.anpr_engine_service import process_camera_frame_with_engine
from app.services.image_storage_service import save_camera_frame
from app.services.plate_normalizer import normalize_plate_number
from app.services.supabase_service import process_anpr_detection_rpc

from app.services.yolo_detector_service import detect_objects_from_frame

from app.services.plate_detector_service import (
    detect_license_plate_from_frame,
    get_plate_detector_status,
)

# =====================================================
# ROUTER
# =====================================================

router = APIRouter(
    prefix="/anpr",
    tags=["ANPR"],
)


# =====================================================
# NORMALIZE PLATE ENDPOINT
# =====================================================

@router.get("/normalize/{plate_number}")
def normalize_plate(plate_number: str):
    normalized_plate = normalize_plate_number(plate_number)

    return {
        "success": True,
        "plate_number": plate_number,
        "normalized_plate_number": normalized_plate,
    }


# =====================================================
# MANUAL ANPR PROCESSING ENDPOINT
# =====================================================

@router.post("/manual", response_model=AnprApiResponse)
def process_manual_anpr(request: ManualAnprRequest):
    try:
        result = process_anpr_detection_rpc(request.model_dump())

        if not result.get("success"):
            raise HTTPException(
                status_code=400,
                detail=result.get("error", "ANPR detection failed."),
            )

        return AnprApiResponse(
            success=True,
            message="ANPR detection processed successfully.",
            normalized_plate_number=result.get("normalized_plate_number"),
            access_decision=result.get("access_decision"),
            access_status=result.get("access_status"),
            user_type=result.get("user_type"),
            reason=result.get("reason"),
            data=result,
        )

    except HTTPException:
        raise

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to process ANPR detection: {str(error)}",
        )

# =====================================================
# REAL-TIME FRAME PROCESSING ENDPOINT
# =====================================================

@router.post("/frame")
async def process_camera_frame(
    frame: UploadFile = File(...),
    plate_number: Optional[str] = Form(default=None),
    detection_type: str = Form(default="entry"),
    gate_location: str = Form(default="Main Gate"),
    source_device: str = Form(default="phone_camera"),
    processing_mode: str = Form(default="phone_realtime"),
    confidence_score: float = Form(default=99.0),
    duplicate_window_seconds: int = Form(default=20),
    update_bay: bool = Form(default=True),
):
    """
    Receive one camera frame from phone/webcam.

    Phase 2C:
    - Process frame in memory.
    - No Supabase Storage.
    - No local image saving by default.
    - Manual plate fallback for now.

    Later:
    - YOLO detects plate from frame bytes.
    - OCR reads plate text.
    - Same Supabase RPC is called automatically.
    """

    started_at = time.time()

    try:
        frame_bytes = await frame.read()

        result = process_camera_frame_with_engine(
            frame_bytes=frame_bytes,
            frame_filename=frame.filename,
            frame_content_type=frame.content_type,
            plate_number=plate_number,
            detection_type=detection_type,
            gate_location=gate_location,
            source_device=source_device,
            processing_mode=processing_mode,
            confidence_score=confidence_score,
            duplicate_window_seconds=duplicate_window_seconds,
            update_bay=update_bay,
            started_at=started_at,
        )

        if not result.get("success"):
            raise HTTPException(
                status_code=400,
                detail=result.get("message", "ANPR frame processing failed."),
            )

        return result

    except HTTPException:
        raise

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to process camera frame: {str(error)}",
        )

# =====================================================
# YOLO FRAME TEST ENDPOINT
# =====================================================

@router.post("/yolo-test")
async def yolo_test_frame(
    frame: UploadFile = File(...),
    model_name: str = Form(default="yolov8n.pt"),
    confidence_threshold: float = Form(default=0.25),
):
    """
    Test YOLO object detection using uploaded phone/webcam frame.

    This does not read license plates yet.
    It only confirms that YOLO can receive and process a camera frame.
    """

    started_at = time.time()

    try:
        frame_bytes = await frame.read()

        result = detect_objects_from_frame(
            frame_bytes=frame_bytes,
            model_name=model_name,
            confidence_threshold=confidence_threshold,
        )

        processing_time_ms = int((time.time() - started_at) * 1000)

        return {
            **result,
            "frame": {
                "filename": frame.filename,
                "content_type": frame.content_type,
                "size_bytes": len(frame_bytes),
            },
            "processing_time_ms": processing_time_ms,
            "note": (
                "This is generic YOLO object detection. "
                "License plate detection needs a trained/custom plate model later."
            ),
        }

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"YOLO test failed: {str(error)}",
        )
  
# =====================================================
# YOLO CAMERA TEST PAGE
# =====================================================

@router.get("/yolo-camera-test", response_class=HTMLResponse)
def yolo_camera_test_page():
    return """
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />

  <title>ParkUTeM YOLO Camera Test</title>

  <style>
    * {
      box-sizing: border-box;
      font-family: Inter, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    }

    body {
      margin: 0;
      min-height: 100vh;
      background: #f1f5f9;
      color: #0f172a;
    }

    .page {
      width: min(1100px, 100%);
      margin: 0 auto;
      padding: 18px;
    }

    .hero {
      background: #020617;
      color: white;
      border-radius: 28px;
      padding: 24px;
      margin-bottom: 18px;
    }

    .hero small {
      color: #67e8f9;
      font-weight: 900;
      letter-spacing: 0.22em;
      text-transform: uppercase;
    }

    .hero h1 {
      margin: 10px 0;
      font-size: 30px;
    }

    .hero p {
      margin: 0;
      color: #cbd5e1;
      line-height: 1.7;
      font-weight: 600;
    }

    .grid {
      display: grid;
      grid-template-columns: 1.15fr 0.85fr;
      gap: 18px;
    }

    .card {
      background: white;
      border: 1px solid #e2e8f0;
      border-radius: 28px;
      padding: 18px;
      box-shadow: 0 14px 35px rgba(15, 23, 42, 0.08);
    }

    video,
    canvas {
      width: 100%;
      border-radius: 22px;
      background: #020617;
    }

    canvas {
      display: none;
    }

    label {
      display: block;
      margin: 14px 0 8px;
      font-size: 12px;
      font-weight: 900;
      letter-spacing: 0.16em;
      text-transform: uppercase;
      color: #94a3b8;
    }

    input {
      width: 100%;
      height: 52px;
      border: 1px solid #dbe3ef;
      border-radius: 18px;
      padding: 0 14px;
      font-weight: 800;
      color: #334155;
      background: #f8fafc;
      outline: none;
    }

    button {
      width: 100%;
      height: 54px;
      margin-top: 16px;
      border: 0;
      border-radius: 18px;
      background: #020617;
      color: white;
      font-weight: 900;
      cursor: pointer;
    }

    .status {
      margin-top: 16px;
      min-height: 240px;
      border-radius: 22px;
      padding: 16px;
      background: #f8fafc;
      border: 1px solid #e2e8f0;
      white-space: pre-wrap;
      font-size: 14px;
      line-height: 1.7;
      font-weight: 700;
      color: #334155;
    }

    .hint {
      margin-top: 12px;
      font-size: 13px;
      line-height: 1.7;
      color: #64748b;
      font-weight: 600;
    }

    @media (max-width: 850px) {
      .grid {
        grid-template-columns: 1fr;
      }

      .page {
        padding: 14px;
      }
    }
  </style>
</head>

<body>
  <main class="page">
    <section class="hero">
      <small>ParkUTeM ANPR</small>
      <h1>YOLO Camera Test</h1>
      <p>
        This page tests whether YOLO can process phone/webcam frames.
        It uses the default YOLO model, so it detects general objects first.
      </p>
    </section>

    <section class="grid">
      <div class="card">
        <video id="video" autoplay playsinline muted></video>
        <canvas id="canvas"></canvas>

        <button onclick="runYoloOnce()">Run YOLO Once</button>

        <p class="hint">
          Expected for now: person, laptop, keyboard, phone, car, etc.
          License plate detection comes after custom plate model setup.
        </p>
      </div>

      <div class="card">
        <label>YOLO Model</label>
        <input id="modelName" value="yolov8n.pt" />

        <label>Confidence Threshold</label>
        <input id="confidenceThreshold" type="number" value="0.25" step="0.05" min="0.05" max="0.95" />

        <div id="statusBox" class="status">
          Waiting for camera...
        </div>
      </div>
    </section>
  </main>

  <script>
    const video = document.getElementById("video")
    const canvas = document.getElementById("canvas")
    const statusBox = document.getElementById("statusBox")

    let isProcessing = false

    async function startCamera() {
      try {
        const stream = await navigator.mediaDevices.getUserMedia({
          video: {
            facingMode: "environment"
          },
          audio: false
        })

        video.srcObject = stream
        statusBox.textContent = "Camera ready. Click Run YOLO Once."
      } catch (error) {
        statusBox.textContent = "Camera error: " + error.message
      }
    }

    function formatDetections(detections) {
      if (!detections || detections.length === 0) {
        return "No objects detected."
      }

      return detections
        .slice(0, 10)
        .map((item, index) => {
          return (
            (index + 1) + ". " +
            item.class_name +
            " — " +
            item.confidence +
            "%"
          )
        })
        .join("\\n")
    }

    async function runYoloOnce() {
      if (isProcessing) {
        return
      }

      if (!video.videoWidth || !video.videoHeight) {
        statusBox.textContent = "Camera not ready yet."
        return
      }

      isProcessing = true
      statusBox.textContent = "Running YOLO... first run may take a few seconds."

      try {
        canvas.width = video.videoWidth
        canvas.height = video.videoHeight

        const context = canvas.getContext("2d")
        context.drawImage(video, 0, 0, canvas.width, canvas.height)

        const blob = await new Promise((resolve) => {
          canvas.toBlob(resolve, "image/jpeg", 0.85)
        })

        const formData = new FormData()
        formData.append("frame", blob, "yolo-camera-frame.jpg")
        formData.append("model_name", document.getElementById("modelName").value)
        formData.append("confidence_threshold", document.getElementById("confidenceThreshold").value)

        const response = await fetch("/anpr/yolo-test", {
          method: "POST",
          body: formData
        })

        const result = await response.json()

        statusBox.textContent =
          "Success: " + result.success + "\\n" +
          "Model: " + result.model_name + "\\n" +
          "Image: " + result.image.width + "x" + result.image.height + "\\n" +
          "Total detections: " + result.total_detections + "\\n" +
          "Processing time: " + result.processing_time_ms + "ms\\n\\n" +
          formatDetections(result.detections)
      } catch (error) {
        statusBox.textContent = "YOLO error: " + error.message
      } finally {
        isProcessing = false
      }
    }

    startCamera()
  </script>
</body>
</html>
    """

# =====================================================
# PLATE DETECTOR STATUS ENDPOINT
# =====================================================

@router.get("/plate-detector/status")
def plate_detector_status():
    return get_plate_detector_status()


# =====================================================
# LICENSE PLATE DETECTION TEST ENDPOINT
# =====================================================

@router.post("/plate-test")
async def plate_test_frame(
    frame: UploadFile = File(...),
    model_path: Optional[str] = Form(default=None),
    confidence_threshold: float = Form(default=0.25),
):
    """
    Test YOLO license plate detection.

    If models/plate_detector/best.pt does not exist yet,
    this endpoint returns a friendly not-ready message.
    """

    started_at = time.time()

    try:
        frame_bytes = await frame.read()

        result = detect_license_plate_from_frame(
            frame_bytes=frame_bytes,
            model_path=model_path,
            confidence_threshold=confidence_threshold,
        )

        processing_time_ms = int((time.time() - started_at) * 1000)

        return {
            **result,
            "frame": {
                "filename": frame.filename,
                "content_type": frame.content_type,
                "size_bytes": len(frame_bytes),
            },
            "processing_time_ms": processing_time_ms,
        }

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Plate detection test failed: {str(error)}",
        )
    
# =====================================================
# CAMERA TEST PAGE
# =====================================================

@router.get("/camera-test", response_class=HTMLResponse)
def camera_test_page():
    return """
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />

  <title>ParkUTeM ANPR Camera Test</title>

  <style>
    * {
      box-sizing: border-box;
      font-family: Inter, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    }

    body {
      margin: 0;
      min-height: 100vh;
      background: #f1f5f9;
      color: #0f172a;
    }

    .page {
      width: min(1100px, 100%);
      margin: 0 auto;
      padding: 24px;
    }

    .hero {
      background: #020617;
      color: white;
      border-radius: 28px;
      padding: 24px;
      margin-bottom: 18px;
      box-shadow: 0 20px 50px rgba(15, 23, 42, 0.16);
    }

    .hero small {
      color: #67e8f9;
      font-weight: 900;
      letter-spacing: 0.22em;
      text-transform: uppercase;
    }

    .hero h1 {
      margin: 10px 0 8px;
      font-size: 28px;
      line-height: 1.1;
    }

    .hero p {
      margin: 0;
      color: #cbd5e1;
      line-height: 1.7;
      font-weight: 600;
    }

    .grid {
      display: grid;
      grid-template-columns: 1.2fr 0.8fr;
      gap: 18px;
    }

    .card {
      background: white;
      border: 1px solid #e2e8f0;
      border-radius: 28px;
      padding: 18px;
      box-shadow: 0 14px 35px rgba(15, 23, 42, 0.08);
    }

    video,
    canvas {
      width: 100%;
      border-radius: 22px;
      background: #020617;
      border: 1px solid #e2e8f0;
    }

    canvas {
      display: none;
    }

    label {
      display: block;
      margin: 14px 0 8px;
      font-size: 12px;
      font-weight: 900;
      letter-spacing: 0.16em;
      text-transform: uppercase;
      color: #94a3b8;
    }

    input,
    select {
      width: 100%;
      height: 52px;
      border: 1px solid #dbe3ef;
      border-radius: 18px;
      padding: 0 14px;
      font-weight: 800;
      color: #334155;
      background: #f8fafc;
      outline: none;
    }

    .row {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 12px;
    }

    .buttons {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 12px;
      margin-top: 16px;
    }

    button {
      height: 52px;
      border: 0;
      border-radius: 18px;
      font-weight: 900;
      cursor: pointer;
    }

    .start {
      background: #020617;
      color: white;
    }

    .stop {
      background: #fee2e2;
      color: #b91c1c;
    }

    .capture {
      background: #ecfeff;
      color: #0e7490;
      margin-top: 12px;
      width: 100%;
    }

    .status {
      margin-top: 14px;
      border-radius: 22px;
      padding: 16px;
      background: #f8fafc;
      border: 1px solid #e2e8f0;
      min-height: 140px;
      white-space: pre-wrap;
      font-size: 14px;
      line-height: 1.6;
      font-weight: 700;
      color: #334155;
    }

    .allowed {
      background: #ecfdf5;
      border-color: #a7f3d0;
      color: #047857;
    }

    .denied {
      background: #fef2f2;
      border-color: #fecaca;
      color: #b91c1c;
    }

    .flagged {
      background: #fffbeb;
      border-color: #fde68a;
      color: #b45309;
    }

    .hint {
      margin-top: 12px;
      font-size: 13px;
      line-height: 1.7;
      color: #64748b;
      font-weight: 600;
    }

    @media (max-width: 850px) {
      .grid {
        grid-template-columns: 1fr;
      }

      .page {
        padding: 14px;
      }
    }
  </style>
</head>

<body>
  <main class="page">
    <section class="hero">
      <small>ParkUTeM ANPR</small>
      <h1>Phone / Webcam Real-Time Test</h1>
      <p>
        Phase 2B uses camera frames with manual plate fallback.
        Later, YOLO and OCR will automatically fill the plate number.
      </p>
    </section>

    <section class="grid">
      <div class="card">
        <video id="video" autoplay playsinline muted></video>
        <canvas id="canvas"></canvas>

        <button class="capture" onclick="captureOnce()">
          Capture One Frame
        </button>

        <p class="hint">
          For laptop testing, localhost camera should work. For phone testing,
          use HTTPS tunnel later if browser blocks camera permission.
        </p>
      </div>

      <div class="card">
        <label>Plate Number Manual Fallback</label>
        <input id="plateNumber" value="ABC1122" placeholder="ABC1122" />

        <div class="row">
          <div>
            <label>Detection Type</label>
            <select id="detectionType">
              <option value="entry">Entry</option>
              <option value="exit">Exit</option>
            </select>
          </div>

          <div>
            <label>Confidence</label>
            <input id="confidenceScore" type="number" value="99" min="0" max="100" />
          </div>
        </div>

        <label>Gate Location</label>
        <input id="gateLocation" value="Main Gate" />

        <div class="buttons">
          <button class="start" onclick="startRealtime()">Start</button>
          <button class="stop" onclick="stopRealtime()">Stop</button>
        </div>

        <div id="statusBox" class="status">
          Waiting for camera...
        </div>
      </div>
    </section>
  </main>

  <script>
    const video = document.getElementById("video")
    const canvas = document.getElementById("canvas")
    const statusBox = document.getElementById("statusBox")

    let realtimeTimer = null
    let isProcessing = false

    async function startCamera() {
      try {
        const stream = await navigator.mediaDevices.getUserMedia({
          video: {
            facingMode: "environment"
          },
          audio: false
        })

        video.srcObject = stream
        statusBox.textContent = "Camera ready. Enter plate and click Start."
      } catch (error) {
        statusBox.textContent = "Camera error: " + error.message
      }
    }

    function getFormValues() {
      return {
        plateNumber: document.getElementById("plateNumber").value,
        detectionType: document.getElementById("detectionType").value,
        gateLocation: document.getElementById("gateLocation").value,
        confidenceScore: document.getElementById("confidenceScore").value
      }
    }

    function setResultStyle(result) {
      statusBox.classList.remove("allowed", "denied", "flagged")

      if (!result.detection_processed) {
        return
      }

      if (result.access_status === "flagged") {
        statusBox.classList.add("flagged")
        return
      }

      if (result.access_decision === "allowed") {
        statusBox.classList.add("allowed")
        return
      }

      statusBox.classList.add("denied")
    }

    async function captureOnce() {
      if (isProcessing) {
        return
      }

      if (!video.videoWidth || !video.videoHeight) {
        statusBox.textContent = "Camera not ready yet."
        return
      }

      isProcessing = true

      try {
        const values = getFormValues()

        canvas.width = video.videoWidth
        canvas.height = video.videoHeight

        const context = canvas.getContext("2d")
        context.drawImage(video, 0, 0, canvas.width, canvas.height)

        const blob = await new Promise((resolve) => {
          canvas.toBlob(resolve, "image/jpeg", 0.82)
        })

        const formData = new FormData()
        formData.append("frame", blob, "camera-frame.jpg")
        formData.append("plate_number", values.plateNumber)
        formData.append("detection_type", values.detectionType)
        formData.append("gate_location", values.gateLocation)
        formData.append("source_device", "phone_camera_test_page")
        formData.append("processing_mode", "phone_realtime")
        formData.append("confidence_score", values.confidenceScore)
        formData.append("duplicate_window_seconds", "20")
        formData.append("update_bay", "true")

        const response = await fetch("/anpr/frame", {
          method: "POST",
          body: formData
        })

        const result = await response.json()

        setResultStyle(result)

        statusBox.textContent =
          "Success: " + result.success + "\\n" +
          "Processed: " + result.detection_processed + "\\n" +
          "Plate: " + (result.normalized_plate_number || "-") + "\\n" +
          "Decision: " + (result.access_decision || "-") + "\\n" +
          "Status: " + (result.access_status || "-") + "\\n" +
          "User Type: " + (result.user_type || "-") + "\\n" +
          "Reason: " + (result.reason || result.message || "-")
      } catch (error) {
        statusBox.classList.remove("allowed", "denied", "flagged")
        statusBox.textContent = "Frame processing error: " + error.message
      } finally {
        isProcessing = false
      }
    }

    function startRealtime() {
      stopRealtime()

      statusBox.textContent = "Real-time frame detection started..."
      captureOnce()

      realtimeTimer = setInterval(() => {
        captureOnce()
      }, 2500)
    }

    function stopRealtime() {
      if (realtimeTimer) {
        clearInterval(realtimeTimer)
        realtimeTimer = null
      }
    }

    startCamera()
  </script>
</body>
</html>
    """