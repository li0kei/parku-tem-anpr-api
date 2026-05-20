# =====================================================
# IMPORTS
# =====================================================

import re


# =====================================================
# NORMALIZE PLATE NUMBER
# =====================================================

def normalize_plate_number(plate_number: str) -> str:
    if not plate_number:
        return ""

    plate = plate_number.upper()
    plate = re.sub(r"[^A-Z0-9]", "", plate)

    return plate