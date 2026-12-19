"""Pure ONNX Runtime CPU detector for Aether v3.1 UI detection models."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageDraw

from .registry import MODELS, SEMANTIC_ROLES_10, ModelSpec, resolve_model_path

# Exact parity with `agent-iphone/crates/agent-iphone-vision/src/onnx_vision.rs`
DARK_MODE_GAMMA = 0.60
DARK_MODE_LUMA_THRESHOLD = 85.0
LETTERBOX_PAD_RGB = (114, 114, 114)
_DARK_GAMMA_LUT = np.array(
    [int(round(((i / 255.0) ** DARK_MODE_GAMMA) * 255.0)) for i in range(256)],
    dtype=np.uint8,
)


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


def maybe_gamma_lift_dark_mode(rgb_np: np.ndarray) -> tuple[np.ndarray, bool]:
    if compute_subsampled_mean_luma(rgb_np) < DARK_MODE_LUMA_THRESHOLD:
        return _DARK_GAMMA_LUT[rgb_np], True
    return rgb_np, False


def letterbox_image(
    img: Image.Image,
    target_size: int,
    *,
    apply_dark_gamma: bool = True,
) -> tuple[np.ndarray, float, int, int, bool]:
    """Resize preserving aspect ratio into a square canvas with 114/255 gray padding."""
    rgb_np = np.asarray(img.convert("RGB"), dtype=np.uint8)
    if apply_dark_gamma:
        rgb_np, is_dark = maybe_gamma_lift_dark_mode(rgb_np)
    else:
        is_dark = compute_subsampled_mean_luma(rgb_np) < DARK_MODE_LUMA_THRESHOLD
    h, w = rgb_np.shape[:2]
    scale = min(target_size / max(1, w), target_size / max(1, h))
    nw = max(1, int(round(w * scale)))
    nh = max(1, int(round(h * scale)))
    resized = Image.fromarray(rgb_np).resize((nw, nh), Image.Resampling.BILINEAR)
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


def decode_aether_outputs(
    outputs: list[np.ndarray],
    *,
    img_size: int,
    orig_w: int,
    orig_h: int,
    scale: float,
    pad_x: int,
    pad_y: int,
    score_thresh: float = 0.55,
    nms_iou: float | None = 0.55,
) -> list[Detection]:
    """Decode Aether ONNX `(logits, pred_boxes)` tensors into pixel-space `Detection`s."""
    a, b = outputs[0], outputs[1]
    if a.ndim == 3:
        a = a[0]
    if b.ndim == 3:
        b = b[0]

    if b.shape[-1] == 4 and a.shape[-1] != 4:
        logits, raw_boxes = a, b
    elif a.shape[-1] == 4 and b.shape[-1] != 4:
        raw_boxes, logits = a, b
    else:
        if float(b.min()) >= -0.05 and float(b.max()) <= 1.05:
            logits, raw_boxes = a, b
        else:
            raw_boxes, logits = a, b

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
    """CPU-first ONNX Runtime detector for Aether v3.1 models."""

    def __init__(
        self,
        model: str | Path = "aether-s-v1",
        *,
        img_size: int | None = None,
        conf: float | None = None,
        threads: int = 4,
        providers: list[str] | None = None,
        cache_dir: Path | None = None,
        apply_dark_gamma: bool = True,
    ) -> None:
        onnx_path, spec = resolve_model_path(model, cache_dir=cache_dir)
        self.onnx_path: Path = onnx_path
        self.spec: ModelSpec | None = spec
        self.apply_dark_gamma = apply_dark_gamma

        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        self.session = ort.InferenceSession(
            str(onnx_path),
            sess_options=so,
            providers=providers or ["CPUExecutionProvider"],
        )
        inp = self.session.get_inputs()[0]
        self.input_name = inp.name

        inferred_size: int | None = None
        if len(inp.shape) >= 4 and isinstance(inp.shape[2], int):
            inferred_size = int(inp.shape[2])

        self.img_size = img_size or (spec.img_size if spec else inferred_size) or 768
        self.default_conf = conf if conf is not None else (spec.recommended_conf if spec else 0.55)

    def detect(
        self,
        image: Image.Image | str | Path,
        *,
        conf: float | None = None,
        nms_iou: float | None = 0.55,
    ) -> list[Detection]:
        img = Image.open(image).convert("RGB") if not isinstance(image, Image.Image) else image.convert("RGB")
        arr, scale, pad_x, pad_y, _ = letterbox_image(
            img, self.img_size, apply_dark_gamma=self.apply_dark_gamma
        )
        tensor = (arr.astype(np.float32) / 255.0).transpose(2, 0, 1)[None]
        outputs = self.session.run(None, {self.input_name: tensor})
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
