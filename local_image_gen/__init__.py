"""Generateur d'images local, sans filtre, sans dependance a un service tiers."""

from .config import PRESETS, DEFAULT_PRESET, detect_hardware  # noqa: F401
from .engine import (  # noqa: F401
    GenerationError,
    GenerationRequest,
    GenerationResult,
    ImageGenerator,
    SCHEDULERS,
)

__version__ = "0.1.0"
__all__ = [
    "PRESETS",
    "DEFAULT_PRESET",
    "detect_hardware",
    "GenerationError",
    "GenerationRequest",
    "GenerationResult",
    "ImageGenerator",
    "SCHEDULERS",
]
