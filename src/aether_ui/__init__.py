"""AetherUI v6 — Native dynamic aspect-ratio Apache-2.0 cross-OS UI detection & 10-role semantic ONNX models for CPU."""

from .detector import AetherDetector, Detection, annotate_image, compute_dynamic_canvas
from .registry import HF_REPO_ID, MODELS, SEMANTIC_ROLES_10, ModelSpec, resolve_model_path

__all__ = [
    "AetherDetector",
    "Detection",
    "HF_REPO_ID",
    "MODELS",
    "ModelSpec",
    "SEMANTIC_ROLES_10",
    "annotate_image",
    "compute_dynamic_canvas",
    "resolve_model_path",
]
__version__ = "6.0.0"
