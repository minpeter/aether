"""Pure ONNX Runtime CPU detector for AetherUI v5 (and v4 / v3.1) UI detection models."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal, Sequence

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageDraw

from .registry import MODELS, SEMANTIC_ROLES_10, ModelSpec, resolve_model_path

# Dark-mode gamma lift constants.
# Default "ramp" smoothly interpolates gamma from 0.60 (luma <= 70) to 1.00 (luma >= 100)
# to avoid a discontinuous jump at luma=85 while preserving dark-mode small-icon recall.
# Legacy "step" mode matches `agent-iphone/crates/agent-iphone-vision/src/onnx_vision.rs` (< 85 -> 0.60).
DARK_MODE_GAMMA = 0.60
DARK_MODE_LUMA_THRESHOLD = 85.0
DARK_MODE_RAMP_LOW = 70.0
DARK_MODE_RAMP_HIGH = 100.0
LETTERBOX_PAD_RGB = (114, 114, 114)
DarkGammaMode = Literal["ramp", "step", "none"]

_DARK_GAMMA_LUT = np.array(
    [int(round(((i / 255.0) ** DARK_MODE_GAMMA) * 255.0)) for i in range(256)],
    dtype=np.uint8,
)
_DARK_GAMMA_PIL_LUT: list[int] = _DARK_GAMMA_LUT.tolist() * 3
_U8_TO_F32 = np.arange(256, dtype=np.float32) / 255.0


@dataclass(frozen=True)
class Detection:
    x1: float
    y1: float
    x2: float
    y2: float
    score: float
    class_id: int = 0
    role: str = "ui_element"

    @property
    def width(self) -> float:
        return max(0.0, self.x2 - self.x1)

    @property
    def height(self) -> float:
        return max(0.0, self.y2 - self.y1)

    @property
    def center(self) -> tuple[float, float]:
        return ((self.x1 + self.x2) * 0.5, (self.y1 + self.y2) * 0.5)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_subsampled_mean_luma(rgb_np: np.ndarray) -> float:
    sub = rgb_np[::8, ::8, :].astype(np.float64)
    luma = 0.299 * sub[:, :, 0] + 0.587 * sub[:, :, 1] + 0.114 * sub[:, :, 2]
    return float(luma.mean())


def compute_dark_mode_gamma(luma: float, *, mode: DarkGammaMode = "ramp") -> float:
    """Return the gamma exponent for a given mean screen luma (`1.0` means no-op)."""
    if mode == "none":
        return 1.0
    if mode == "step":
        return DARK_MODE_GAMMA if luma < DARK_MODE_LUMA_THRESHOLD else 1.0
    if mode == "ramp":
        if luma <= DARK_MODE_RAMP_LOW:
            return DARK_MODE_GAMMA
        if luma >= DARK_MODE_RAMP_HIGH:
            return 1.0
        t = (luma - DARK_MODE_RAMP_LOW) / (DARK_MODE_RAMP_HIGH - DARK_MODE_RAMP_LOW)
        return DARK_MODE_GAMMA + (1.0 - DARK_MODE_GAMMA) * t
    raise ValueError(f"Unsupported dark_gamma_mode: {mode!r}")


def _gamma_lut_u8(gamma: float) -> np.ndarray:
    if abs(gamma - DARK_MODE_GAMMA) < 1e-6:
        return _DARK_GAMMA_LUT
    return np.rint(np.power(_U8_TO_F32, gamma) * 255.0).astype(np.uint8)


def maybe_gamma_lift_dark_mode(
    rgb_np: np.ndarray,
    *,
    mode: DarkGammaMode = "ramp",
) -> tuple[np.ndarray, bool]:
    luma = compute_subsampled_mean_luma(rgb_np)
    gamma = compute_dark_mode_gamma(luma, mode=mode)
    if gamma < 0.999:
        return _gamma_lut_u8(gamma)[rgb_np], True
    return rgb_np, False


def letterbox_image(
    img: Image.Image,
    target_size: int,
    *,
    apply_dark_gamma: bool = True,
    dark_gamma_mode: DarkGammaMode = "ramp",
) -> tuple[np.ndarray, float, int, int, bool]:
    """Resize preserving aspect ratio into a square canvas with 114/255 gray padding."""
    rgb_img = img if img.mode == "RGB" else img.convert("RGB")
    mode: DarkGammaMode = dark_gamma_mode if apply_dark_gamma else "none"
    rgb_np = np.asarray(rgb_img, dtype=np.uint8)
    luma = compute_subsampled_mean_luma(rgb_np)
    gamma = compute_dark_mode_gamma(luma, mode=mode)
    is_dark = gamma < 0.999 if mode != "none" else (luma < DARK_MODE_LUMA_THRESHOLD)
    if gamma < 0.999:
        pil_lut = _DARK_GAMMA_PIL_LUT if abs(gamma - DARK_MODE_GAMMA) < 1e-6 else (_gamma_lut_u8(gamma).tolist() * 3)
        rgb_img = rgb_img.point(pil_lut)
    w, h = rgb_img.size
    scale = min(target_size / max(1, w), target_size / max(1, h))
    nw = max(1, int(round(w * scale)))
    nh = max(1, int(round(h * scale)))
    resized = rgb_img.resize((nw, nh), Image.Resampling.BILINEAR)
    pad_x = (target_size - nw) // 2
    pad_y = (target_size - nh) // 2
    canvas = Image.new("RGB", (target_size, target_size), LETTERBOX_PAD_RGB)
    canvas.paste(resized, (pad_x, pad_y))
    return np.asarray(canvas, dtype=np.uint8), scale, pad_x, pad_y, is_dark


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def nms_xyxy(boxes: np.ndarray, scores: np.ndarray, iou_thresh: float = 0.55) -> list[int]:
    if len(boxes) == 0:
        return []
    order = np.argsort(-scores)
    keep: list[int] = []
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    while len(order) > 0:
        i = int(order[0])
        keep.append(i)
        if len(order) == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(x1[i], x1[rest])
        yy1 = np.maximum(y1[i], y1[rest])
        xx2 = np.minimum(x2[i], x2[rest])
        yy2 = np.minimum(y2[i], y2[rest])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        union = np.maximum(1e-6, areas[i] + areas[rest] - inter)
        order = rest[(inter / union) <= iou_thresh]
    return keep


def _resolve_logits_and_boxes(
    outputs: Sequence[np.ndarray],
    output_names: Sequence[str] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Resolve `(logits, pred_boxes)` by explicit ONNX output name first, with shape fallback."""
    if output_names is not None and len(output_names) == len(outputs):
        by_name = {name.lower(): arr for name, arr in zip(output_names, outputs)}
        logits_arr = next((v for k, v in by_name.items() if "logit" in k or "label" in k or "score" in k), None)
        boxes_arr = next((v for k, v in by_name.items() if "box" in k or "det" in k), None)
        if logits_arr is not None and boxes_arr is not None:
            a, b = logits_arr, boxes_arr
            return (a[0] if a.ndim == 3 else a), (b[0] if b.ndim == 3 else b)

    a, b = outputs[0], outputs[1]
    if a.ndim == 3:
        a = a[0]
    if b.ndim == 3:
        b = b[0]

    if b.shape[-1] == 4 and a.shape[-1] != 4:
        return a, b
    if a.shape[-1] == 4 and b.shape[-1] != 4:
        return b, a
    if float(b.min()) >= -0.05 and float(b.max()) <= 1.05:
        return a, b
    return b, a


def decode_aether_outputs(
    outputs: Sequence[np.ndarray],
    *,
    img_size: int,
    orig_w: int,
    orig_h: int,
    scale: float,
    pad_x: int,
    pad_y: int,
    score_thresh: float = 0.55,
    nms_iou: float | None = 0.55,
    output_names: Sequence[str] | None = None,
) -> list[Detection]:
    """Decode Aether ONNX `(logits, pred_boxes)` tensors into pixel-space `Detection`s."""
    logits, raw_boxes = _resolve_logits_and_boxes(outputs, output_names=output_names)

    probs = sigmoid(logits) if (float(logits.min()) < 0.0 or float(logits.max()) > 1.0) else logits
    if probs.ndim == 2:
        num_classes = probs.shape[-1]
        class_ids = np.argmax(probs, axis=-1)
        scores = probs[np.arange(len(probs)), class_ids]
    else:
        num_classes = 1
        class_ids = np.zeros(len(probs), dtype=np.int64)
        scores = probs

    mask = scores >= score_thresh
    if not np.any(mask):
        return []

    raw_boxes = raw_boxes[mask]
    scores = scores[mask]
    class_ids = class_ids[mask]

    if float(raw_boxes.max()) <= 2.0:
        cx = raw_boxes[:, 0] * img_size
        cy = raw_boxes[:, 1] * img_size
        bw = raw_boxes[:, 2] * img_size
        bh = raw_boxes[:, 3] * img_size
    else:
        cx, cy, bw, bh = raw_boxes[:, 0], raw_boxes[:, 1], raw_boxes[:, 2], raw_boxes[:, 3]

    x1 = np.clip((cx - bw * 0.5 - pad_x) / scale, 0.0, float(orig_w))
    y1 = np.clip((cy - bh * 0.5 - pad_y) / scale, 0.0, float(orig_h))
    x2 = np.clip((cx + bw * 0.5 - pad_x) / scale, 0.0, float(orig_w))
    y2 = np.clip((cy + bh * 0.5 - pad_y) / scale, 0.0, float(orig_h))
    boxes = np.stack([x1, y1, x2, y2], axis=-1)

    valid = (boxes[:, 2] > boxes[:, 0] + 1.0) & (boxes[:, 3] > boxes[:, 1] + 1.0)
    boxes, scores, class_ids = boxes[valid], scores[valid], class_ids[valid]
    if len(boxes) == 0:
        return []

    if nms_iou is not None and 0.0 < nms_iou < 1.0:
        keep = nms_xyxy(boxes, scores, iou_thresh=nms_iou)
    else:
        keep = list(np.argsort(-scores))

    out: list[Detection] = []
    for i in keep:
        cid = int(class_ids[i])
        role = (
            SEMANTIC_ROLES_10[cid]
            if num_classes == len(SEMANTIC_ROLES_10) and 0 <= cid < len(SEMANTIC_ROLES_10)
            else "ui_element"
        )
        out.append(
            Detection(
                x1=float(boxes[i, 0]),
                y1=float(boxes[i, 1]),
                x2=float(boxes[i, 2]),
                y2=float(boxes[i, 3]),
                score=float(scores[i]),
                class_id=cid,
                role=role,
            )
        )
    return out


class AetherDetector:
    """CPU-first ONNX Runtime detector for AetherUI v5 (and v4 / v3.1) models."""

    def __init__(
        self,
        model: str | Path = "aether-v5-m",
        *,
        img_size: int | None = None,
        conf: float | None = None,
        threads: int = 4,
        providers: list[str] | None = None,
        cache_dir: Path | None = None,
        apply_dark_gamma: bool = True,
        dark_gamma_mode: DarkGammaMode = "ramp",
    ) -> None:
        onnx_path, spec = resolve_model_path(model, cache_dir=cache_dir)
        self.onnx_path: Path = onnx_path
        self.spec: ModelSpec | None = spec
        self.apply_dark_gamma = apply_dark_gamma
        self.dark_gamma_mode: DarkGammaMode = dark_gamma_mode

        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(
            str(onnx_path),
            sess_options=so,
            providers=providers or ["CPUExecutionProvider"],
        )
        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        self.output_names = [out.name for out in self.session.get_outputs()]

        inferred_size: int | None = None
        if len(inp.shape) >= 4 and isinstance(inp.shape[2], int):
            inferred_size = int(inp.shape[2])

        self.img_size = img_size or (spec.img_size if spec else inferred_size) or 768
        self.default_conf = conf if conf is not None else (spec.recommended_conf if spec else 0.40)

    def detect(
        self,
        image: Image.Image | str | Path,
        *,
        conf: float | None = None,
        nms_iou: float | None = 0.55,
    ) -> list[Detection]:
        img = Image.open(image).convert("RGB") if not isinstance(image, Image.Image) else image.convert("RGB")
        arr, scale, pad_x, pad_y, _ = letterbox_image(
            img,
            self.img_size,
            apply_dark_gamma=self.apply_dark_gamma,
            dark_gamma_mode=self.dark_gamma_mode,
        )
        tensor = np.ascontiguousarray(_U8_TO_F32[arr].transpose(2, 0, 1)[None])
        outputs = self.session.run(self.output_names, {self.input_name: tensor})
        return decode_aether_outputs(
            outputs,
            img_size=self.img_size,
            orig_w=img.width,
            orig_h=img.height,
            scale=scale,
            pad_x=pad_x,
            pad_y=pad_y,
            score_thresh=self.default_conf if conf is None else conf,
            nms_iou=nms_iou,
            output_names=self.output_names,
        )


def annotate_image(
    image: Image.Image | str | Path,
    detections: list[Detection],
    *,
    show_roles: bool = True,
    line_width: int = 2,
) -> Image.Image:
    """Draw clean teal bounding boxes (and optional role tags for Omega models) on an image."""
    img = (Image.open(image) if not isinstance(image, Image.Image) else image).convert("RGBA")
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    for det in detections:
        draw.rectangle(
            [det.x1, det.y1, det.x2, det.y2],
            fill=(20, 184, 166, 24),
            outline=(15, 118, 110, 245),
            width=line_width,
        )
        if show_roles and det.role != "ui_element":
            draw.text((det.x1 + 3, max(0.0, det.y1 - 12)), det.role, fill=(15, 118, 110, 255))

    return Image.alpha_composite(img, overlay).convert("RGB")


def list_models() -> list[ModelSpec]:
    return list(MODELS.values())
