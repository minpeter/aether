"""Offline unit tests for AetherUI preprocessing, decoding, and annotation."""

from __future__ import annotations

import numpy as np
from PIL import Image

from aether_ui.detector import (
    annotate_image,
    compute_dark_mode_gamma,
    compute_dynamic_canvas,
    decode_aether_outputs,
    letterbox_image,
    maybe_gamma_lift_dark_mode,
)
from aether_ui.registry import MODELS, SEMANTIC_ROLES_10


def test_dark_mode_gamma_ramp_and_step() -> None:
    # Smooth continuous ramp (default): <=70 -> 0.60, 85 -> 0.80, >=100 -> 1.00
    assert abs(compute_dark_mode_gamma(40.0, mode="ramp") - 0.60) < 1e-6
    assert abs(compute_dark_mode_gamma(85.0, mode="ramp") - 0.80) < 1e-6
    assert abs(compute_dark_mode_gamma(110.0, mode="ramp") - 1.00) < 1e-6

    # Legacy step mode: <85 -> 0.60, >=85 -> 1.00
    assert abs(compute_dark_mode_gamma(84.9, mode="step") - 0.60) < 1e-6
    assert abs(compute_dark_mode_gamma(85.0, mode="step") - 1.00) < 1e-6
    assert abs(compute_dark_mode_gamma(20.0, mode="none") - 1.00) < 1e-6

    dark = np.full((64, 64, 3), 40, dtype=np.uint8)
    lifted, is_dark = maybe_gamma_lift_dark_mode(dark)
    assert is_dark is True
    assert int(lifted[0, 0, 0]) > 40

    mid = np.full((64, 64, 3), 85, dtype=np.uint8)
    lifted_mid, is_dark_mid = maybe_gamma_lift_dark_mode(mid, mode="ramp")
    assert is_dark_mid is True
    assert 85 < int(lifted_mid[0, 0, 0]) < int(maybe_gamma_lift_dark_mode(np.full((64, 64, 3), 85, dtype=np.uint8), mode="step")[0][0, 0, 0]) or int(lifted_mid[0, 0, 0]) > 85

    light = np.full((64, 64, 3), 220, dtype=np.uint8)
    untouched, is_dark_light = maybe_gamma_lift_dark_mode(light)
    assert is_dark_light is False
    assert np.array_equal(untouched, light)


def test_letterbox_preserves_aspect_and_inverse_maps() -> None:
    img = Image.new("RGB", (2360, 1640), (30, 30, 30))
    arr, scale, pad_x, pad_y, is_dark = letterbox_image(img, 768)
    assert arr.shape == (768, 768, 3)
    assert is_dark is True
    assert pad_x == 0
    assert pad_y > 0
    assert abs(scale - (768 / 2360)) < 1e-6


def test_decode_single_class_and_omega_10_role() -> None:
    # Single-class logits + normalized cxcywh box in center of 768x768 canvas
    logits_1c = np.array([[[2.5], [-4.0]]], dtype=np.float32)
    boxes = np.array([[[0.5, 0.5, 0.2, 0.1], [0.2, 0.2, 0.1, 0.1]]], dtype=np.float32)
    dets = decode_aether_outputs(
        [logits_1c, boxes],
        img_size=768,
        orig_w=768,
        orig_h=768,
        scale=1.0,
        pad_x=0,
        pad_y=0,
        score_thresh=0.5,
    )
    assert len(dets) == 1
    assert dets[0].role == "ui_element"
    assert abs(dets[0].center[0] - 384.0) < 1.0

    # 10-role Omega decode -> class 7 is `keyboard_key`
    logits_10c = np.full((1, 2, 10), -5.0, dtype=np.float32)
    logits_10c[0, 0, 7] = 3.0
    dets_omega = decode_aether_outputs(
        [logits_10c, boxes],
        img_size=768,
        orig_w=768,
        orig_h=768,
        scale=1.0,
        pad_x=0,
        pad_y=0,
        score_thresh=0.5,
    )
    assert len(dets_omega) == 1
    assert dets_omega[0].class_id == 7
    assert dets_omega[0].role == SEMANTIC_ROLES_10[7] == "keyboard_key"


def test_decode_explicit_output_names_handles_reversed_and_4class() -> None:
    # Reversed output order AND 4-class probabilities in [0, 1] (same shape & range as boxes!)
    probs_4c = np.array([[[0.05, 0.92, 0.10, 0.02]]], dtype=np.float32)
    boxes = np.array([[[0.5, 0.25, 0.2, 0.1]]], dtype=np.float32)
    dets = decode_aether_outputs(
        [boxes, probs_4c],
        img_size=400,
        orig_w=400,
        orig_h=400,
        scale=1.0,
        pad_x=0,
        pad_y=0,
        score_thresh=0.5,
        output_names=["pred_boxes", "logits"],
    )
    assert len(dets) == 1
    assert dets[0].class_id == 1
    assert abs(dets[0].score - 0.92) < 1e-5
    assert abs(dets[0].center[0] - 200.0) < 1.0
    assert abs(dets[0].center[1] - 100.0) < 1.0


def test_dynamic_canvas_and_rectangular_letterbox_decode() -> None:
    # 16:9 Desktop (1920x1080) -> max_side=768 -> 448x768 (H, W) stride-32 aligned
    assert compute_dynamic_canvas(1920, 1080, max_side=768) == (448, 768)
    # 9:19.5 iPhone (1170x2532) -> max_side=768 -> 768x384 (H, W)
    assert compute_dynamic_canvas(1170, 2532, max_side=768) == (768, 384)
    # 16:9 @ 640 -> 384x640
    assert compute_dynamic_canvas(1920, 1080, max_side=640) == (384, 640)
    # 1:1 Square -> 768x768
    assert compute_dynamic_canvas(1024, 1024, max_side=768) == (768, 768)
    # Extreme narrow aspect clamps short side to min_side=160
    assert compute_dynamic_canvas(2000, 100, max_side=768) == (160, 768)

    img = Image.new("RGB", (1920, 1080), (220, 220, 220))
    arr, scale, pad_x, pad_y, is_dark = letterbox_image(img, 768, dynamic_shape=True)
    assert arr.shape == (448, 768, 3)
    assert is_dark is False
    assert pad_x == 0
    assert pad_y == 8  # (448 - 432) // 2
    assert abs(scale - (768 / 1920)) < 1e-6

    # Center normalized box (0.5, 0.5, 0.25, 0.5) on 768x448 canvas -> exact center (960, 540)
    logits = np.array([[[3.0]]], dtype=np.float32)
    boxes = np.array([[[0.5, 0.5, 0.25, 0.5]]], dtype=np.float32)
    dets = decode_aether_outputs(
        [logits, boxes],
        img_size=768,
        canvas_w=768,
        canvas_h=448,
        orig_w=1920,
        orig_h=1080,
        scale=scale,
        pad_x=pad_x,
        pad_y=pad_y,
        score_thresh=0.5,
    )
    assert len(dets) == 1
    assert abs(dets[0].center[0] - 960.0) < 1.5
    assert abs(dets[0].center[1] - 540.0) < 1.5
    assert abs(dets[0].width - 480.0) < 2.0


def test_annotate_and_registry() -> None:
    # v6 native dynamic aspect-ratio lineup (default is aether-v6-s)
    for mid, sz, nc in [
        ("aether-v6-s", 768, 1),
        ("aether-v6-m", 768, 1),
        ("aether-v6-fast", 640, 1),
        ("aether-v6-nano", 640, 1),
        ("aether-v6-omega-s", 768, 10),
    ]:
        assert mid in MODELS
        spec = MODELS[mid]
        assert spec.img_size == sz
        assert spec.num_classes == nc
        assert spec.dynamic_shape is True
        assert spec.stride == 32
        assert spec.min_side == 160
        assert len(spec.sha256) == 64

    # v5 + v4-FastOpt + v4 models preserved
    for mid, sz, nc in [
        ("aether-v5-m", 640, 1),
        ("aether-v5-fast", 640, 1),
        ("aether-v5-nano", 640, 1),
        ("aether-v5-s", 768, 1),
        ("aether-v5-omega-s", 768, 10),
        ("aether-v4-s-fastopt", 768, 1),
        ("aether-v4-turbo-fastopt", 640, 1),
        ("aether-v4-omega-s-fastopt", 768, 10),
        ("aether-v4-s", 768, 1),
        ("aether-v4-turbo", 640, 1),
        ("aether-v4-omega-s", 768, 10),
    ]:
        assert mid in MODELS
        spec = MODELS[mid]
        assert spec.img_size == sz
        assert spec.num_classes == nc
        assert spec.dynamic_shape is False
        assert len(spec.sha256) == 64

    # v3.1 legacy models preserved for backward compatibility
    assert "aether-s-v1" in MODELS
    assert "aether-nano-v1" in MODELS
    assert "aether-omega-s-v2" in MODELS

    img = Image.new("RGB", (200, 120), (20, 20, 20))
    logits = np.array([[[3.0]]], dtype=np.float32)
    boxes = np.array([[[0.5, 0.5, 0.4, 0.4]]], dtype=np.float32)
    dets = decode_aether_outputs(
        [logits, boxes], img_size=200, orig_w=200, orig_h=120, scale=1.0, pad_x=0, pad_y=0
    )
    out = annotate_image(img, dets)
    assert out.size == (200, 120)


def test_v6_default_model_and_zero_interference_decode() -> None:
    import inspect
    from aether_ui import AetherDetector, __version__, compute_dynamic_canvas as pkg_cdc, resolve_model_path
    from aether_ui.registry import HF_RESOLVE_BASE, HF_REVISION

    assert __version__ == "6.0.1"
    assert HF_REVISION == "v6.0.1"
    assert HF_RESOLVE_BASE.endswith("/resolve/v6.0.1")
    assert pkg_cdc is compute_dynamic_canvas
    assert inspect.signature(AetherDetector.__init__).parameters["model"].default == "aether-v6-s"
    assert inspect.signature(resolve_model_path).parameters["model"].default == "aether-v6-s"

    # Verify Omega-S lossless compat_logits = obj + (role - max(role)) mathematical parity:
    # max_c sigmoid(compat_logits) == sigmoid(obj) with 0.0 drift.
    obj = np.array([[[1.75], [-2.00], [0.90]]], dtype=np.float32)
    role = np.array(
        [[[-1.0, 2.3, 0.4, -0.5, -2.0, 0.1, -0.3, -1.5, -0.8, 0.2],
          [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
          [-2.0, -1.0, -0.5, -0.2, -0.1, 0.0, 0.5, 3.1, -0.4, 0.2]]],
        dtype=np.float32,
    )
    compat_logits = obj + (role - role.max(axis=-1, keepdims=True))
    boxes = np.array([[[0.5, 0.5, 0.2, 0.1], [0.2, 0.2, 0.1, 0.1], [0.8, 0.8, 0.15, 0.12]]], dtype=np.float32)

    dets_s = decode_aether_outputs(
        [obj, boxes], img_size=768, orig_w=768, orig_h=768, scale=1.0, pad_x=0, pad_y=0, score_thresh=0.40
    )
    dets_omega = decode_aether_outputs(
        [compat_logits, boxes], img_size=768, orig_w=768, orig_h=768, scale=1.0, pad_x=0, pad_y=0, score_thresh=0.40
    )
    assert len(dets_s) == len(dets_omega) == 2
    for ds, do in zip(dets_s, dets_omega):
        assert abs(ds.score - do.score) < 1e-6
        assert (ds.x1, ds.y1, ds.x2, ds.y2) == (do.x1, do.y1, do.x2, do.y2)
    assert dets_omega[0].role == "icon_button"
    assert dets_omega[1].role == "keyboard_key"


def test_static_shape_session_cache_lru_and_opt_out(tmp_path) -> None:
    from types import SimpleNamespace
    from unittest.mock import patch
    from aether_ui.detector import AetherDetector, _MAX_STATIC_SHAPE_SESSIONS

    dummy_onnx = tmp_path / "dummy_v6.onnx"
    dummy_onnx.write_bytes(b"")

    created_overrides: list[list[tuple[str, int]]] = []

    class FakeSessionOptions:
        def __init__(self) -> None:
            self.intra_op_num_threads = 1
            self.inter_op_num_threads = 1
            self.graph_optimization_level = None
            self.enable_mem_pattern = False
            self.overrides: list[tuple[str, int]] = []
            self.configs: dict[str, str] = {}

        def add_session_config_entry(self, k: str, v: str) -> None:
            self.configs[k] = v

        def add_free_dimension_override_by_name(self, name: str, val: int) -> None:
            self.overrides.append((name, val))

    class FakeSession:
        def __init__(self, path: str, *, sess_options: FakeSessionOptions, providers: list[str]) -> None:
            self.overrides = list(sess_options.overrides)
            created_overrides.append(self.overrides)

        def get_inputs(self):
            return [SimpleNamespace(name="images", shape=["batch", 3, "height", "width"])]

        def get_outputs(self):
            return [SimpleNamespace(name="logits"), SimpleNamespace(name="pred_boxes")]

        def run(self, output_names, feed):
            logits = np.array([[[2.5]]], dtype=np.float32)
            boxes = np.array([[[0.5, 0.5, 0.2, 0.1]]], dtype=np.float32)
            return [logits, boxes]

    with (
        patch("aether_ui.detector.ort.SessionOptions", FakeSessionOptions),
        patch("aether_ui.detector.ort.InferenceSession", FakeSession),
    ):
        det = AetherDetector(dummy_onnx, static_shape_cache=True)
        assert det._dynamic_hw_symbols == ("batch", "height", "width")
        assert len(created_overrides) == 1  # base session

        # First call for (768, 352) specializes; second call hits cache.
        s1 = det._get_session_for_canvas(768, 352)
        s1_again = det._get_session_for_canvas(768, 352)
        assert s1 is s1_again
        assert s1.overrides == [("batch", 1), ("height", 768), ("width", 352)]
        assert len(created_overrides) == 2

        # Exceed LRU capacity -> oldest evicted.
        for idx in range(_MAX_STATIC_SHAPE_SESSIONS):
            det._get_session_for_canvas(448 + idx * 32, 768)
        assert len(det._static_sessions) == _MAX_STATIC_SHAPE_SESSIONS
        assert (768, 352) not in det._static_sessions

        # Opt-out returns base session without building specialized sessions.
        det_no_cache = AetherDetector(dummy_onnx, static_shape_cache=False)
        before = len(created_overrides)
        assert det_no_cache._get_session_for_canvas(768, 352) is det_no_cache.session
        assert len(created_overrides) == before
