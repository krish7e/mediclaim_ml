"""Central configuration for the MediClaim ML backend (Stage 0).

All thresholds, paths, model metadata, and environment-driven switches live
here so every downstream stage consumes one consistent source of truth.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import TypedDict

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PACKAGE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_DIR.parent
ARTIFACT_DIR = PACKAGE_DIR / "artifacts"
MODEL_DIR = ARTIFACT_DIR / "models"
LEDGER_DIR = ARTIFACT_DIR / "ledger"

# ---------------------------------------------------------------------------
# Model metadata
# ---------------------------------------------------------------------------
MODEL_VERSION = "lgbm-v0.1.0"

# ---------------------------------------------------------------------------
# Calibrated HITL routing thresholds
# ---------------------------------------------------------------------------
GREEN_MAX_RISK = 0.15
RED_MIN_RISK = 0.65

# ---------------------------------------------------------------------------
# Coding-system profile switch
# ---------------------------------------------------------------------------
DEFAULT_CODING_PROFILE = "US_BENCHMARK"
VALID_CODING_PROFILES = ("US_BENCHMARK", "INDIA_NHCX")


class CodingSystemMap(TypedDict):
    """Maps semantic coding roles to code systems for a coding profile."""

    diagnosis: str
    procedure: str
    medication: str
    clinical: str


# INDIA_NHCX is a placeholder mapping using the code systems currently present
# in the shared schema (HBP for procedures). It can be refined in later stages.
CODING_PROFILES: dict[str, CodingSystemMap] = {
    "US_BENCHMARK": {
        "diagnosis": "ICD10",
        "procedure": "CPT",
        "medication": "RXNORM",
        "clinical": "SNOMED_CT",
    },
    "INDIA_NHCX": {
        "diagnosis": "ICD10",
        "procedure": "HBP",
        "medication": "RXNORM",
        "clinical": "SNOMED_CT",
    },
}


def _load_coding_profile() -> str:
    """Read CODING_PROFILE, falling back to US_BENCHMARK when invalid."""

    requested = os.getenv("CODING_PROFILE", DEFAULT_CODING_PROFILE).strip().upper()
    if requested not in CODING_PROFILES:
        return DEFAULT_CODING_PROFILE
    return requested


CODING_PROFILE = _load_coding_profile()
CODING_SYSTEM_MAP = CODING_PROFILES[CODING_PROFILE]


# ---------------------------------------------------------------------------
# Device auto-detection
# ---------------------------------------------------------------------------
def _detect_device() -> tuple[str, bool]:
    """Return (device, use_fp16) without making torch a hard dependency."""

    try:
        import torch
    except Exception:
        return "cpu", False

    try:
        if torch.cuda.is_available():
            return "cuda", True
    except Exception:
        pass
    return "cpu", False


DEVICE, USE_FP16 = _detect_device()
CUDA_AVAILABLE = USE_FP16
