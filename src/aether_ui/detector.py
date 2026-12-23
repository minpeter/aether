"""Pure ONNX Runtime CPU detector for AetherUI v6 Dynamic Aspect-Ratio (and v5 / v4 / v3.1) UI detection models."""

from __future__ import annotations

from collections import OrderedDict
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
DEFAULT_DYNAMIC_STRIDE = 32
DEFAULT_DYNAMIC_MIN_SIDE = 160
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


def compute_dynamic_canvas(
    orig_w: int,
    orig_h: int,
    max_side: int = 768,
    *,
    stride: int = DEFAULT_DYNAMIC_STRIDE,
    min_side: int = DEFAULT_DYNAMIC_MIN_SIDE,
) -> tuple[int, int]:
    """Compute stride-aligned minimal-pad `(canvas_h, canvas_w)` preserving aspect ratio.

    Matches `train_aether_ui_v6.compute_dynamic_canvas` identically: the long side fits
    `max_side` and the short side is rounded up to a multiple of `stride` (clamped to
    `[min_side, max_side]`), eliminating 40–55% wasted gray-padding compute on 16:9
    desktop/web and 9:19.5/9:20 mobile screens.
    """
    scale = float(max_side) / float(max(1, orig_w, orig_h))
    nw = max(1, int(round(orig_w * scale)))
    nh = max(1, int(round(orig_h * scale)))
    cw = max(min_side, min(max_side, ((nw + stride - 1) // stride) * stride))
    ch = max(min_side, min(max_side, ((nh + stride - 1) // stride) * stride))
    return ch, cw


def letterbox_image(
    img: Image.Image,
    target_size: int | tuple[int, int],
    *,
    apply_dark_gamma: bool = True,
    dark_gamma_mode: DarkGammaMode = "ramp",
    dynamic_shape: bool = False,
    stride: int = DEFAULT_DYNAMIC_STRIDE,
    min_side: int = DEFAULT_DYNAMIC_MIN_SIDE,
) -> tuple[np.ndarray, float, int, int, bool]:
    """Resize preserving aspect ratio into a square or stride-aligned dynamic canvas with 114/255 gray padding.

    When `target_size` is an `int` and `dynamic_shape=False`, produces a square `(S, S, 3)` canvas.
    When `target_size` is an `int` and `dynamic_shape=True`, computes a stride-aligned minimal-pad
    `(canvas_h, canvas_w, 3)` canvas via `compute_dynamic_canvas`.
    When `target_size` is a `(canvas_h, canvas_w)` tuple, uses those exact canvas dimensions.
    """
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
    if isinstance(target_size, tuple):
        canvas_h, canvas_w = int(target_size[0]), int(target_size[1])
    elif dynamic_shape:
        canvas_h, canvas_w = compute_dynamic_canvas(
            w, h, int(target_size), stride=stride, min_side=min_side
        )
    else:
        canvas_h = canvas_w = int(target_size)
    scale = min(canvas_w / float(max(1, w)), canvas_h / float(max(1, h)))
    nw = max(1, min(canvas_w, int(round(w * scale))))
    nh = max(1, min(canvas_h, int(round(h * scale))))
    resized = rgb_img.resize((nw, nh), Image.Resampling.BILINEAR)
    pad_x = (canvas_w - nw) // 2
    pad_y = (canvas_h - nh) // 2
    canvas = Image.new("RGB", (canvas_w, canvas_h), LETTERBOX_PAD_RGB)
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
    img_size: int | tuple[int, int],
    orig_w: int,
    orig_h: int,
    scale: float,
    pad_x: int,
    pad_y: int,
    score_thresh: float = 0.55,
    nms_iou: float | None = 0.55,
    output_names: Sequence[str] | None = None,
    canvas_w: int | None = None,
    canvas_h: int | None = None,
) -> list[Detection]:
    """Decode Aether ONNX `(logits, pred_boxes)` tensors into pixel-space `Detection`s.

    Supports both square (`img_size=768`) and dynamic rectangular canvases (`canvas_w`/`canvas_h`
    or `img_size=(canvas_h, canvas_w)`).
    """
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

    if isinstance(img_size, tuple):
        ch, cw = float(img_size[0]), float(img_size[1])
    else:
        cw = float(canvas_w if canvas_w is not None else img_size)
        ch = float(canvas_h if canvas_h is not None else img_size)

    if float(raw_boxes.max()) <= 2.0:
        cx = raw_boxes[:, 0] * cw
        cy = raw_boxes[:, 1] * ch
        bw = raw_boxes[:, 2] * cw
        bh = raw_boxes[:, 3] * ch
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


_MAX_STATIC_SHAPE_SESSIONS = 4


def _build_session_options(
    threads: int,
    dim_overrides: Sequence[tuple[str, int]] = (),
) -> ort.SessionOptions:
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    so.enable_mem_pattern = True
    for key, value in (
        ("session.set_denormal_as_zero", "1"),
        ("optimization.enable_gelu_approximation", "1"),
        ("optimization.enable_cast_chain_elimination", "1"),
    ):
        try:
            so.add_session_config_entry(key, value)
        except Exception:
            pass
    for dim_name, dim_val in dim_overrides:
        so.add_free_dimension_override_by_name(dim_name, int(dim_val))
    return so


class AetherDetector:
    """CPU-first ONNX Runtime detector for AetherUI v6 Dynamic Aspect-Ratio (and v5 / v4 / v3.1) models."""

    def __init__(
        self,
        model: str | Path = "aether-v6-s",
        *,
        img_size: int | None = None,
        conf: float | None = None,
        threads: int = 4,
        providers: list[str] | None = None,
        cache_dir: Path | None = None,
        apply_dark_gamma: bool = True,
        dark_gamma_mode: DarkGammaMode = "ramp",
        static_shape_cache: bool = True,
    ) -> None:
        onnx_path, spec = resolve_model_path(model, cache_dir=cache_dir)
        self.onnx_path: Path = onnx_path
        self.spec: ModelSpec | None = spec
        self.apply_dark_gamma = apply_dark_gamma
        self.dark_gamma_mode: DarkGammaMode = dark_gamma_mode
        self.static_shape_cache: bool = static_shape_cache
        self._threads: int = threads
        self._providers: list[str] = list(providers) if providers else ["CPUExecutionProvider"]

        so = _build_session_options(threads)
        self.session = ort.InferenceSession(
            str(onnx_path),
            sess_options=so,
            providers=self._providers,
        )
        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        self.output_names = [out.name for out in self.session.get_outputs()]

        inferred_size: int | None = None
        inferred_dynamic = False
        self._dynamic_hw_symbols: tuple[str | None, str, str] | None = None
        if len(inp.shape) >= 4:
            b_dim, h_dim, w_dim = inp.shape[0], inp.shape[2], inp.shape[3]
            if isinstance(h_dim, int) and isinstance(w_dim, int):
                inferred_size = int(max(h_dim, w_dim))
                inferred_dynamic = False
            else:
                inferred_dynamic = True
                if isinstance(h_dim, str) and isinstance(w_dim, str) and h_dim and w_dim:
                    b_sym = b_dim if isinstance(b_dim, str) and b_dim else None
                    self._dynamic_hw_symbols = (b_sym, h_dim, w_dim)

        self._static_sessions: OrderedDict[tuple[int, int], ort.InferenceSession] = OrderedDict()

        self.dynamic_shape: bool = (
            spec.dynamic_shape if (spec is not None and hasattr(spec, "dynamic_shape")) else inferred_dynamic
        )
        self.stride: int = spec.stride if (spec is not None and hasattr(spec, "stride")) else DEFAULT_DYNAMIC_STRIDE
        self.min_side: int = (
            spec.min_side if (spec is not None and hasattr(spec, "min_side")) else DEFAULT_DYNAMIC_MIN_SIDE
        )
        self.img_size = img_size or (spec.img_size if spec else inferred_size) or 768
        self.default_conf = conf if conf is not None else (spec.recommended_conf if spec else 0.45)

    def _get_session_for_canvas(self, canvas_h: int, canvas_w: int) -> ort.InferenceSession:
        """Return a static-shape specialized ORT session for `(canvas_h, canvas_w)` when dynamic.

        Binding symbolic spatial dims via `add_free_dimension_override_by_name` lets ORT L3
        constant-fold `Shape`/anchor/pos-embed subgraphs (`~173` fewer nodes on `v6-s`) and
        reuse a static `mem_pattern` arena across frames of the same screen aspect ratio.
        """
        if not self.static_shape_cache or self._dynamic_hw_symbols is None:
            return self.session
        key = (int(canvas_h), int(canvas_w))
        cached = self._static_sessions.get(key)
        if cached is not None:
            self._static_sessions.move_to_end(key)
            return cached
        b_sym, h_sym, w_sym = self._dynamic_hw_symbols
        overrides: list[tuple[str, int]] = []
        if b_sym is not None:
            overrides.append((b_sym, 1))
        overrides.append((h_sym, key[0]))
        overrides.append((w_sym, key[1]))
        try:
            so = _build_session_options(self._threads, overrides)
            specialized = ort.InferenceSession(
                str(self.onnx_path),
                sess_options=so,
                providers=self._providers,
            )
        except Exception:
            return self.session
        while len(self._static_sessions) >= _MAX_STATIC_SHAPE_SESSIONS:
            self._static_sessions.popitem(last=False)
        self._static_sessions[key] = specialized
        return specialized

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
            dynamic_shape=self.dynamic_shape,
            stride=self.stride,
            min_side=self.min_side,
        )
        canvas_h, canvas_w = int(arr.shape[0]), int(arr.shape[1])
        tensor = np.ascontiguousarray(_U8_TO_F32[arr].transpose(2, 0, 1)[None])
        sess = self._get_session_for_canvas(canvas_h, canvas_w)
        outputs = sess.run(self.output_names, {self.input_name: tensor})
        return decode_aether_outputs(
            outputs,
            img_size=self.img_size,
            canvas_w=canvas_w,
            canvas_h=canvas_h,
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
