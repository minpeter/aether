"""Offline unit tests for AetherUI preprocessing, decoding, and annotation."""

from __future__ import annotations

import numpy as np
from PIL import Image

from aether_ui.detector import (
    annotate_image,
    decode_aether_outputs,
    letterbox_image,
    maybe_gamma_lift_dark_mode,
)
from aether_ui.registry import MODELS, SEMANTIC_ROLES_10


def test_dark_mode_gamma_lift_triggers_below_threshold() -> None:
    dark = np.full((64, 64, 3), 40, dtype=np.uint8)
    lifted, is_dark = maybe_gamma_lift_dark_mode(dark)
    assert is_dark is True
    assert int(lifted[0, 0, 0]) > 40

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


def test_annotate_and_registry() -> None:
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
