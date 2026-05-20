# =====================================================
# IMPORTS
# =====================================================

import os

from dotenv import load_dotenv


# =====================================================
# LOAD ENVIRONMENT VARIABLES
# =====================================================

load_dotenv()


# =====================================================
# SETTINGS
# =====================================================

class Settings:
    SUPABASE_URL: str = os.getenv("SUPABASE_URL", "")
    SUPABASE_SERVICE_ROLE_KEY: str = os.getenv("SUPABASE_SERVICE_ROLE_KEY", "")

    ANPR_API_HOST: str = os.getenv("ANPR_API_HOST", "0.0.0.0")
    ANPR_API_PORT: int = int(os.getenv("ANPR_API_PORT", "8000"))

    APP_NAME: str = "ParkUTeM ANPR API"
    APP_VERSION: str = "phase-2a-manual-api"


# =====================================================
# SETTINGS INSTANCE
# =====================================================

settings = Settings()


# =====================================================
# VALIDATE SETTINGS
# =====================================================

def validate_settings() -> None:
    if not settings.SUPABASE_URL:
        raise RuntimeError("Missing SUPABASE_URL in .env")

    if not settings.SUPABASE_SERVICE_ROLE_KEY:
        raise RuntimeError("Missing SUPABASE_SERVICE_ROLE_KEY in .env")