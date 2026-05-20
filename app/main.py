# =====================================================
# IMPORTS
# =====================================================

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import settings, validate_settings
from app.routes.anpr_routes import router as anpr_router


# =====================================================
# VALIDATE CONFIG
# =====================================================

validate_settings()


# =====================================================
# FASTAPI APP
# =====================================================

app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    description=(
        "ParkUTeM ANPR API for manual testing, phone camera, webcam, "
        "YOLO/OCR, and ESP32-CAM integration."
    ),
)


# =====================================================
# CORS
# =====================================================

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# =====================================================
# ROUTES
# =====================================================

app.include_router(anpr_router)


# =====================================================
# HEALTH CHECK
# =====================================================

@app.get("/")
def root():
    return {
        "success": True,
        "message": "ParkUTeM ANPR API is running.",
        "version": settings.APP_VERSION,
    }


@app.get("/health")
def health_check():
    return {
        "success": True,
        "status": "healthy",
        "service": settings.APP_NAME,
    }