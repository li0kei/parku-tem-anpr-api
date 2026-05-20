# =====================================================
# IMPORTS
# =====================================================

from typing import Any, Dict

import torch


# =====================================================
# GET TORCH DEVICE
# =====================================================

def get_torch_device():
    if torch.cuda.is_available():
        return 0

    return "cpu"


# =====================================================
# GET DEVICE INFO
# =====================================================

def get_device_info() -> Dict[str, Any]:
    cuda_available = torch.cuda.is_available()

    return {
        "cuda_available": cuda_available,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "device": 0 if cuda_available else "cpu",
        "gpu_name": torch.cuda.get_device_name(0) if cuda_available else "CPU only",
    }