"""AetherUI v3.1 — Fast Apache-2.0 mobile UI detection & 10-role semantic ONNX models for CPU."""

from .detector import AetherDetector, Detection, annotate_image
from .registry import HF_REPO_ID, MODELS, SEMANTIC_ROLES_10, ModelSpec, resolve_model_path

__all__ = [
    "AetherDetector",
    "Detection",
    "HF_REPO_ID",
    "MODELS",
    "ModelSpec",
    "SEMANTIC_ROLES_10",
    "annotate_image",
    "resolve_model_path",
]
__version__ = "3.1.0"
