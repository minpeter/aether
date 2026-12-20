#!/usr/bin/env python3
"""AetherUI-Det v2: Independent Hybrid Dense-to-Sparse Cardinal-RoI & Relation-Attention UI Detector.

Synthesized from the iOS UI Detection Architecture Arena (130+ runs across 8 detector families)
to unify the crisp Stride-4 small-icon recall of CenterNet-UI v3.5 with the wide-row & 1-to-1 set
reasoning of RT-DETRv2/D-FINE on top of an ImageNet-pretrained `timm` backbone (`hgnetv2_*`,
`starnet_s3`, etc.) in a CPU-fast ONNX drop-in:

  1. Pure-Conv Multi-Scale Backbone (`starnet_s3`, `hgnetv2_b2`, `convnextv2_base`) preserving
     crisp Stride-4 (P2) features, with ImageNet normalization baked inside the ONNX graph and
     automatic structural reparameterization (`timm.utils.reparameterize_model`) on export.
  2. Rectilinear Strip-BiFPN + Coarse Axial Neck:
     - Learnable BiFPN across {P2(s4), P3(s8), P4(s16), P5(s32)}
     - Pure-depthwise StripConv (1x11 + 11x1) on P2 (s4) & StripConv (1x9 + 9x1) on P3 (s8)
     - 2D Row/Column Axial Self-Attention on coarse P4 (s16) & P5 (s32)
  3. Strict 3x3 Peak-Gated Dual-Scale Proposal Seeding (`Q = 180 Micro@P2 + 60 Macro@P4 = 240`):
     - True 3x3 local maxima preserve exact QFL-calibrated logits while 3x3 Gaussian shoulder
       neighbors receive a -10.0 logit gate so every query slot lands on a distinct UI peak.
     - Supervised with full CenterNet-UI v3.5 parity (IoU-QFL + 12x SmoothL1 WH + 1x L1 Offset +
       2x GIoU + 2.5x Small-Box Emphasis).
  4. Cardinal-Edge / 3x3 RoI Explicit Bilinear Sampler + Geometric Box-Relation Set Decoder (Configurable 2–3 Layers; 1-to-1 Set Prediction with Optional Light IoU Dedup):
     - Samples 5 exact box keypoints (Center, Left-Edge, Right-Edge, Top-Edge, Bottom-Edge) on Stride-4 P2
       + 3 horizontal span keypoints on Stride-16 P4 using 100% pure ONNX opset-17 Gather bilinear math.
     - Pairwise Geometric Box-Relation Self-Attention (`[dx, dy, dw, dh, IoU]` -> per-head attention bias)
       suppresses multi-peak wide-row duplicates and resolves nested card/button overlaps without NMS.
     - Cross-Attention over P3 H/W Axis-Strip tokens + P5 Global tokens.
     - Residual 4-edge (`x1, y1, x2, y2`) & residual logit (`init_logits + sum(delta)`) refinement.
  5. Contrastive Box Denoising (CDN, 3-block masked during training, 0.0ms inference) +
     One-to-Many (K=3) Layer-0 Auxiliary Matching + Strict 1-to-1 Final Hungarian VFL/L1/GIoU + EMA (0.996).
  6. Exact 0-Line Rust `onnx_vision.rs` Drop-In Output Contract:
     - Input : `pixel_values` [1, 3, H, W] float32 RGB in [0, 1]
     - Output: `logits` [1, Q, 1], `pred_boxes` [1, Q, 4] normalized (cx, cy, w, h) in [0, 1]
"""

from __future__ import annotations

import argparse
import concurrent.futures
import copy
import io
import json
import math
import random
import shutil
import time
from pathlib import Path
from typing import Any

_HUNGARIAN_POOL = concurrent.futures.ThreadPoolExecutor(max_workers=8)

import numpy as np
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageEnhance
from scipy.optimize import linear_sum_assignment
from torch.utils.data import DataLoader, Dataset

from aether_2026_modules import (
    AttnResMHCRouter,
    LoopedMiMiMoPassNormGate,
    ModelCarvingGates,
    PixelSpatialAdaLNStem,
    RepaDinoV2Aligner,
    StableGDN2AxisBlock,
    drifting_distribution_loss,
)

# Exact parity with `crates/agent-iphone-vision/src/onnx_vision.rs`
DARK_MODE_GAMMA = 0.60
DARK_MODE_LUMA_THRESHOLD = 85.0
LETTERBOX_PAD_RGB = 114
_DARK_GAMMA_LUT_NP = np.array(
    [int(round(((i / 255.0) ** DARK_MODE_GAMMA) * 255.0)) for i in range(256)],
    dtype=np.uint8,
)


def maybe_gamma_lift_dark_mode(rgb_np: np.ndarray) -> np.ndarray:
    sub = rgb_np[::8, ::8, :].astype(np.float64)
    luma = 0.299 * sub[:, :, 0] + 0.587 * sub[:, :, 1] + 0.114 * sub[:, :, 2]
    if float(luma.mean()) < DARK_MODE_LUMA_THRESHOLD:
        return _DARK_GAMMA_LUT_NP[rgb_np]
    return rgb_np


def _cxcywh_to_xyxy(boxes: torch.Tensor) -> torch.Tensor:
    cx, cy, w, h = boxes.unbind(-1)
    x1 = (cx - 0.5 * w).clamp(1e-4, 1.0 - 2e-3)
    y1 = (cy - 0.5 * h).clamp(1e-4, 1.0 - 2e-3)
    x2 = torch.maximum((cx + 0.5 * w).clamp(2e-3, 1.0 - 1e-4), x1 + 1.5e-3)
    y2 = torch.maximum((cy + 0.5 * h).clamp(2e-3, 1.0 - 1e-4), y1 + 1.5e-3)
    return torch.stack([x1, y1, x2, y2], dim=-1)


def _xyxy_to_cxcywh(boxes: torch.Tensor) -> torch.Tensor:
    x1, y1, x2, y2 = boxes.unbind(-1)
    return torch.stack(
        [(x1 + x2) * 0.5, (y1 + y2) * 0.5, (x2 - x1).clamp(min=1e-4), (y2 - y1).clamp(min=1e-4)],
        dim=-1,
    )


def _box_iou_giou_matrix(boxes1_xyxy: torch.Tensor, boxes2_xyxy: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Pairwise IoU and GIoU between [N, 4] and [M, 4] xyxy tensors."""
    area1 = (boxes1_xyxy[:, 2] - boxes1_xyxy[:, 0]).clamp(min=0.0) * (boxes1_xyxy[:, 3] - boxes1_xyxy[:, 1]).clamp(min=0.0)
    area2 = (boxes2_xyxy[:, 2] - boxes2_xyxy[:, 0]).clamp(min=0.0) * (boxes2_xyxy[:, 3] - boxes2_xyxy[:, 1]).clamp(min=0.0)

    lt = torch.maximum(boxes1_xyxy[:, None, :2], boxes2_xyxy[None, :, :2])
    rb = torch.minimum(boxes1_xyxy[:, None, 2:], boxes2_xyxy[None, :, 2:])
    wh = (rb - lt).clamp(min=0.0)
    inter = wh[:, :, 0] * wh[:, :, 1]
    union = (area1[:, None] + area2[None, :] - inter).clamp(min=1e-6)
    iou = inter / union

    clt = torch.minimum(boxes1_xyxy[:, None, :2], boxes2_xyxy[None, :, :2])
    crb = torch.maximum(boxes1_xyxy[:, None, 2:], boxes2_xyxy[None, :, 2:])
    cwh = (crb - clt).clamp(min=1e-6)
    c_area = cwh[:, :, 0] * cwh[:, :, 1]
    giou = iou - (c_area - union) / c_area
    return iou, giou


def _box_iou_giou_paired(b1_xyxy: torch.Tensor, b2_xyxy: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Elementwise IoU and GIoU for matched [K, 4] pairs."""
    a1 = (b1_xyxy[:, 2] - b1_xyxy[:, 0]).clamp(min=1e-6) * (b1_xyxy[:, 3] - b1_xyxy[:, 1]).clamp(min=1e-6)
    a2 = (b2_xyxy[:, 2] - b2_xyxy[:, 0]).clamp(min=1e-6) * (b2_xyxy[:, 3] - b2_xyxy[:, 1]).clamp(min=1e-6)
    lt = torch.maximum(b1_xyxy[:, :2], b2_xyxy[:, :2])
    rb = torch.minimum(b1_xyxy[:, 2:], b2_xyxy[:, 2:])
    wh = (rb - lt).clamp(min=0.0)
    inter = wh[:, 0] * wh[:, 1]
    union = (a1 + a2 - inter).clamp(min=1e-6)
    iou = (inter / union).clamp(0.0, 1.0)
    clt = torch.minimum(b1_xyxy[:, :2], b2_xyxy[:, :2])
    crb = torch.maximum(b1_xyxy[:, 2:], b2_xyxy[:, 2:])
    cwh = (crb - clt).clamp(min=1e-6)
    c_area = cwh[:, 0] * cwh[:, 1]
    giou = iou - (c_area - union) / c_area
    return iou, giou


def _inverse_sigmoid(x: torch.Tensor, eps: float = 1e-4) -> torch.Tensor:
    x = x.clamp(eps, 1.0 - eps)
    return torch.log(x / (1.0 - x))


def _refine_xyxy(cur_xyxy: torch.Tensor, delta_4: torch.Tensor) -> torch.Tensor:
    """Differentiable 4-edge boundary update enforcing valid (x2 > x1, y2 > y1) in [0, 1]."""
    raw = torch.sigmoid(_inverse_sigmoid(cur_xyxy) + delta_4)
    rx1, ry1, rx2, ry2 = raw.unbind(-1)
    nx1 = torch.minimum(rx1, rx2).clamp(1e-4, 1.0 - 2.5e-3)
    nx2 = torch.maximum(torch.maximum(rx1, rx2), nx1 + 2e-3).clamp(2e-3, 1.0 - 1e-4)
    ny1 = torch.minimum(ry1, ry2).clamp(1e-4, 1.0 - 2.5e-3)
    ny2 = torch.maximum(torch.maximum(ry1, ry2), ny1 + 2e-3).clamp(2e-3, 1.0 - 1e-4)
    return torch.stack([nx1, ny1, nx2, ny2], dim=-1)


def _bilinear_sample_points(feat: torch.Tensor, sx: torch.Tensor, sy: torch.Tensor) -> torch.Tensor:
    """100% pure ONNX opset-17 analytical bilinear feature sampling at [B, Q, K] coords in [0, 1]."""
    B, C = feat.shape[0], int(feat.shape[1])
    H, W = int(feat.shape[2]), int(feat.shape[3])
    Q, K = int(sx.shape[1]), int(sx.shape[2])
    gx = sx.clamp(0.0, 1.0) * float(W - 1)
    gy = sy.clamp(0.0, 1.0) * float(H - 1)
    x0 = torch.floor(gx)
    y0 = torch.floor(gy)
    wx = (gx - x0).unsqueeze(-1)  # [B, Q, K, 1]
    wy = (gy - y0).unsqueeze(-1)  # [B, Q, K, 1]

    x0i = x0.to(torch.long).clamp(0, W - 1)
    y0i = y0.to(torch.long).clamp(0, H - 1)
    x1i = (x0i + 1).clamp(0, W - 1)
    y1i = (y0i + 1).clamp(0, H - 1)

    n_pts = Q * K
    idx00 = (y0i * W + x0i).reshape(B, n_pts, 1).expand(-1, -1, C)
    idx01 = (y0i * W + x1i).reshape(B, n_pts, 1).expand(-1, -1, C)
    idx10 = (y1i * W + x0i).reshape(B, n_pts, 1).expand(-1, -1, C)
    idx11 = (y1i * W + x1i).reshape(B, n_pts, 1).expand(-1, -1, C)

    flat = feat.flatten(2).transpose(1, 2).contiguous()  # [B, H*W, C]
    f00 = torch.gather(flat, 1, idx00).reshape(B, Q, K, C)
    f01 = torch.gather(flat, 1, idx01).reshape(B, Q, K, C)
    f10 = torch.gather(flat, 1, idx10).reshape(B, Q, K, C)
    f11 = torch.gather(flat, 1, idx11).reshape(B, Q, K, C)

    top = (1.0 - wx) * f00 + wx * f01
    bot = (1.0 - wx) * f10 + wx * f11
    return ((1.0 - wy) * top + wy * bot).reshape(B, Q, K * C)


def _gaussian_radius(h: float, w: float, min_overlap: float = 0.7) -> float:
    a1 = 1.0
    b1 = h + w
    c1 = w * h * (1.0 - min_overlap) / (1.0 + min_overlap)
    sq1 = math.sqrt(max(0.0, b1 * b1 - 4.0 * a1 * c1))
    r1 = (b1 + sq1) / 2.0
    a2 = 4.0
    b2 = 2.0 * (h + w)
    c2 = (1.0 - min_overlap) * w * h
    sq2 = math.sqrt(max(0.0, b2 * b2 - 4.0 * a2 * c2))
    r2 = (b2 + sq2) / 2.0
    a3 = 4.0 * min_overlap
    b3 = -2.0 * min_overlap * (h + w)
    c3 = (min_overlap - 1.0) * w * h
    sq3 = math.sqrt(max(0.0, b3 * b3 - 4.0 * a3 * c3))
    r3 = (b3 + sq3) / (2.0 * a3)
    return max(1.0, min(r1, r2, r3))


def _draw_gaussian(hm: np.ndarray, cx: int, cy: int, radius: int) -> None:
    diameter = 2 * radius + 1
    sigma = diameter / 6.0
    x = np.arange(-radius, radius + 1, dtype=np.float32)
    y = x[:, None]
    g = np.exp(-(x * x + y * y) / max(1e-6, 2.0 * sigma * sigma))
    h, w = hm.shape
    left, right = min(cx, radius), min(w - cx, radius + 1)
    top, bottom = min(cy, radius), min(h - cy, radius + 1)
    if left + right <= 0 or top + bottom <= 0:
        return
    np.maximum(
        hm[cy - top : cy + bottom, cx - left : cx + right],
        g[radius - top : radius + bottom, radius - left : radius + right],
        out=hm[cy - top : cy + bottom, cx - left : cx + right],
    )


class AetherUIDataset(Dataset):
    """Rust-parity dark-gamma + letterbox dataset providing set-matching boxes + small-box-weighted dense targets."""

    def __init__(
        self,
        img_dir: Path,
        ann_path: Path,
        img_size: int = 768,
        augment: bool = False,
        small_box_boost: float = 1.5,
        num_classes: int = 1,
        extra_ann_paths: list[Path] | None = None,
    ) -> None:
        self.img_dir = img_dir
        self.img_size = img_size
        self.augment = augment
        self.small_box_boost = small_box_boost
        self.num_classes = num_classes
        self.s4_size = img_size // 4
        self.s16_size = img_size // 16

        coco = json.loads(ann_path.read_text(encoding="utf-8"))
        self.images = list(coco["images"])
        self.anns_by_img: dict[int, list[tuple[list[float], int]]] = {}
        for a in coco["annotations"]:
            cid = int(a.get("category_id", 0)) if num_classes > 1 else 0
            cid = max(0, min(num_classes - 1, cid))
            self.anns_by_img.setdefault(a["image_id"], []).append((a["bbox"], cid))

        if extra_ann_paths:
            seen_ids = {im["id"] for im in self.images}
            for ep in extra_ann_paths:
                if not ep.exists():
                    continue
                ec = json.loads(ep.read_text(encoding="utf-8"))
                valid_eids: set[int] = set()
                for im in ec["images"]:
                    if (img_dir / im["file_name"]).exists() and im["id"] not in seen_ids:
                        self.images.append(im)
                        seen_ids.add(im["id"])
                        valid_eids.add(im["id"])
                for a in ec["annotations"]:
                    if a["image_id"] in valid_eids:
                        cid = int(a.get("category_id", 0)) if num_classes > 1 else 0
                        cid = max(0, min(num_classes - 1, cid))
                        self.anns_by_img.setdefault(a["image_id"], []).append((a["bbox"], cid))

        # Pre-load raw image bytes into RAM (~380 MB total) to eliminate disk I/O stalls across workers
        self._img_bytes: dict[str, bytes] = {}
        for im in self.images:
            fn = im["file_name"]
            if fn not in self._img_bytes:
                p = img_dir / fn
                if p.exists():
                    self._img_bytes[fn] = p.read_bytes()

    def __len__(self) -> int:
        return len(self.images)

    def _fill_dense(
        self,
        boxes_norm: list[list[float]],
        grid_size: int,
        hm: np.ndarray,
        wh: np.ndarray,
        off: np.ndarray,
        mask: np.ndarray,
        wgt: np.ndarray,
    ) -> None:
        # Sort largest-to-smallest so tiny inner icons overwrite overlapping container centers cleanly
        sorted_boxes = sorted(boxes_norm, key=lambda b: -(b[2] * b[3]))
        for cx_n, cy_n, w_n, h_n in sorted_boxes:
            cx_f = cx_n * grid_size
            cy_f = cy_n * grid_size
            cxi = min(grid_size - 1, max(0, int(cx_f)))
            cyi = min(grid_size - 1, max(0, int(cy_f)))
            rad = max(1, min(12, int(_gaussian_radius(h_n * grid_size, w_n * grid_size))))
            _draw_gaussian(hm, cxi, cyi, rad)
            wh[0, cyi, cxi] = w_n
            wh[1, cyi, cxi] = h_n
            off[0, cyi, cxi] = cx_f - cxi
            off[1, cyi, cxi] = cy_f - cyi
            mask[cyi, cxi] = 1.0
            sz = math.sqrt(max(1e-6, w_n * h_n))
            boost = 1.0 + self.small_box_boost * max(0.0, min(1.0, (0.06 - sz) / 0.06))
            wgt[cyi, cxi] = boost

    def __getitem__(self, idx: int) -> dict[str, Any]:
        info = self.images[idx]
        raw = self._img_bytes.get(info["file_name"])
        img = (Image.open(io.BytesIO(raw)) if raw is not None else Image.open(self.img_dir / info["file_name"])).convert("RGB")
        rgb_np = maybe_gamma_lift_dark_mode(np.asarray(img, dtype=np.uint8))
        h, w = rgb_np.shape[:2]

        base_scale = min(self.img_size / max(1, w), self.img_size / max(1, h))
        if self.augment:
            scale = min(base_scale * random.uniform(0.86, 1.04), base_scale)
            nw = max(1, min(self.img_size, int(round(w * scale))))
            nh = max(1, min(self.img_size, int(round(h * scale))))
            pad_x = random.randint(0, self.img_size - nw) if self.img_size > nw else 0
            pad_y = random.randint(0, self.img_size - nh) if self.img_size > nh else 0
        else:
            nw = max(1, min(self.img_size, int(round(w * base_scale))))
            nh = max(1, min(self.img_size, int(round(h * base_scale))))
            pad_x = (self.img_size - nw) // 2
            pad_y = (self.img_size - nh) // 2

        pil_rz = Image.fromarray(rgb_np, mode="RGB").resize((nw, nh), Image.Resampling.BILINEAR)
        if self.augment and random.random() < 0.5:
            pil_rz = ImageEnhance.Brightness(pil_rz).enhance(random.uniform(0.86, 1.14))
            pil_rz = ImageEnhance.Contrast(pil_rz).enhance(random.uniform(0.86, 1.14))

        canvas = np.full((self.img_size, self.img_size, 3), LETTERBOX_PAD_RGB, dtype=np.uint8)
        canvas[pad_y : pad_y + nh, pad_x : pad_x + nw] = np.asarray(pil_rz, dtype=np.uint8)
        tensor = torch.from_numpy(canvas.transpose(2, 0, 1)).float() / 255.0

        sx = nw / float(max(1, w))
        sy = nh / float(max(1, h))
        gt_cxcywh: list[list[float]] = []
        gt_labels: list[int] = []
        gt_xyxy_px: list[list[float]] = []
        macro_cxcywh: list[list[float]] = []
        for (bx, by, bw, bh), cid in self.anns_by_img.get(info["id"], []):
            nx1 = max(0.0, min(float(self.img_size), bx * sx + pad_x))
            ny1 = max(0.0, min(float(self.img_size), by * sy + pad_y))
            nx2 = max(0.0, min(float(self.img_size), (bx + bw) * sx + pad_x))
            ny2 = max(0.0, min(float(self.img_size), (by + bh) * sy + pad_y))
            nbw, nbh = nx2 - nx1, ny2 - ny1
            if nbw < 3.0 or nbh < 3.0:
                continue
            cx_n = (nx1 + nx2) * 0.5 / float(self.img_size)
            cy_n = (ny1 + ny2) * 0.5 / float(self.img_size)
            w_n = nbw / float(self.img_size)
            h_n = nbh / float(self.img_size)
            gt_cxcywh.append([cx_n, cy_n, w_n, h_n])
            gt_labels.append(cid)
            gt_xyxy_px.append([nx1, ny1, nx2, ny2])
            aspect = max(nbw / max(1.0, nbh), nbh / max(1.0, nbw))
            if (w_n * h_n) >= 0.0025 or aspect >= 2.0 or w_n >= 0.12:
                macro_cxcywh.append([cx_n, cy_n, w_n, h_n])

        hm_s4 = np.zeros((self.s4_size, self.s4_size), dtype=np.float32)
        wh_s4 = np.zeros((2, self.s4_size, self.s4_size), dtype=np.float32)
        off_s4 = np.zeros((2, self.s4_size, self.s4_size), dtype=np.float32)
        msk_s4 = np.zeros((self.s4_size, self.s4_size), dtype=np.float32)
        wgt_s4 = np.ones((self.s4_size, self.s4_size), dtype=np.float32)
        self._fill_dense(gt_cxcywh, self.s4_size, hm_s4, wh_s4, off_s4, msk_s4, wgt_s4)

        hm_s16 = np.zeros((self.s16_size, self.s16_size), dtype=np.float32)
        wh_s16 = np.zeros((2, self.s16_size, self.s16_size), dtype=np.float32)
        off_s16 = np.zeros((2, self.s16_size, self.s16_size), dtype=np.float32)
        msk_s16 = np.zeros((self.s16_size, self.s16_size), dtype=np.float32)
        wgt_s16 = np.ones((self.s16_size, self.s16_size), dtype=np.float32)
        self._fill_dense(macro_cxcywh if macro_cxcywh else gt_cxcywh, self.s16_size, hm_s16, wh_s16, off_s16, msk_s16, wgt_s16)

        return {
            "image": tensor,
            "gt_cxcywh": torch.tensor(gt_cxcywh, dtype=torch.float32).reshape(-1, 4),
            "gt_labels": torch.tensor(gt_labels, dtype=torch.long),
            "gt_xyxy_px": gt_xyxy_px,
            "hm_s4": torch.from_numpy(hm_s4),
            "wh_s4": torch.from_numpy(wh_s4),
            "off_s4": torch.from_numpy(off_s4),
            "msk_s4": torch.from_numpy(msk_s4),
            "wgt_s4": torch.from_numpy(wgt_s4),
            "hm_s16": torch.from_numpy(hm_s16),
            "wh_s16": torch.from_numpy(wh_s16),
            "off_s16": torch.from_numpy(off_s16),
            "msk_s16": torch.from_numpy(msk_s16),
            "wgt_s16": torch.from_numpy(wgt_s16),
        }


def collate_fn(batch: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {
        "image": torch.stack([b["image"] for b in batch]),
        "gt_cxcywh": [b["gt_cxcywh"] for b in batch],
        "gt_labels": [b["gt_labels"] for b in batch],
        "gt_xyxy_px": [b["gt_xyxy_px"] for b in batch],
    }
    for k in ("hm_s4", "wh_s4", "off_s4", "msk_s4", "wgt_s4", "hm_s16", "wh_s16", "off_s16", "msk_s16", "wgt_s16"):
        out[k] = torch.stack([b[k] for b in batch])
    return out


class DSConvBNAct(nn.Module):
    def __init__(self, c_in: int, c_out: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(c_in, c_in, 3, padding=1, groups=c_in, bias=False),
            nn.BatchNorm2d(c_in),
            nn.SiLU(inplace=True),
            nn.Conv2d(c_in, c_out, 1, bias=False),
            nn.BatchNorm2d(c_out),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class StripConvBlock(nn.Module):
    """Pure-depthwise Horizontal (1xk) + Vertical (kx1) Strip Conv for rectilinear UI edges."""

    def __init__(self, dim: int, k: int = 11) -> None:
        super().__init__()
        p = k // 2
        self.h_conv = nn.Conv2d(dim, dim, (1, k), padding=(0, p), groups=dim, bias=False)
        self.v_conv = nn.Conv2d(dim, dim, (k, 1), padding=(p, 0), groups=dim, bias=False)
        self.bn = nn.BatchNorm2d(dim)
        self.proj = nn.Sequential(nn.Conv2d(dim, dim, 1, bias=False), nn.BatchNorm2d(dim))
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s = self.act(self.bn(self.h_conv(x) + self.v_conv(x)))
        return self.act(x + self.proj(s))


class AxialAttention2D(nn.Module):
    """ONNX-safe O(HW(H+W)) Row + Column Axial Self-Attention on coarse P4/P5 levels."""

    def __init__(self, dim: int, num_heads: int = 4) -> None:
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.norm_h = nn.GroupNorm(8, dim)
        self.qkv_h = nn.Conv2d(dim, dim * 3, 1, bias=False)
        self.proj_h = nn.Conv2d(dim, dim, 1, bias=False)
        self.norm_w = nn.GroupNorm(8, dim)
        self.qkv_w = nn.Conv2d(dim, dim * 3, 1, bias=False)
        self.proj_w = nn.Conv2d(dim, dim, 1, bias=False)

    def _row_attn(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        qkv = self.qkv_h(self.norm_h(x)).reshape(B, 3, self.num_heads, self.head_dim, H, W)
        q = qkv[:, 0].permute(0, 3, 1, 4, 2).reshape(B * H, self.num_heads, W, self.head_dim)
        k = qkv[:, 1].permute(0, 3, 1, 4, 2).reshape(B * H, self.num_heads, W, self.head_dim)
        v = qkv[:, 2].permute(0, 3, 1, 4, 2).reshape(B * H, self.num_heads, W, self.head_dim)
        attn = torch.softmax(torch.matmul(q, k.transpose(-2, -1)) * self.scale, dim=-1)
        out = torch.matmul(attn, v).reshape(B, H, self.num_heads, W, self.head_dim).permute(0, 2, 4, 1, 3).reshape(B, C, H, W)
        return x + self.proj_h(out)

    def _col_attn(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        qkv = self.qkv_w(self.norm_w(x)).reshape(B, 3, self.num_heads, self.head_dim, H, W)
        q = qkv[:, 0].permute(0, 4, 1, 3, 2).reshape(B * W, self.num_heads, H, self.head_dim)
        k = qkv[:, 1].permute(0, 4, 1, 3, 2).reshape(B * W, self.num_heads, H, self.head_dim)
        v = qkv[:, 2].permute(0, 4, 1, 3, 2).reshape(B * W, self.num_heads, H, self.head_dim)
        attn = torch.softmax(torch.matmul(q, k.transpose(-2, -1)) * self.scale, dim=-1)
        out = torch.matmul(attn, v).reshape(B, W, self.num_heads, H, self.head_dim).permute(0, 2, 4, 3, 1).reshape(B, C, H, W)
        return x + self.proj_w(out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._col_attn(self._row_attn(x))


class DenseProposalHead(nn.Module):
    """CenterNet-UI v3.5 parity 2-block DSConv dense head + query feature projection."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.hm = nn.Sequential(
            DSConvBNAct(dim, dim),
            DSConvBNAct(dim, dim // 2),
            nn.Conv2d(dim // 2, 1, 1),
        )
        nn.init.constant_(self.hm[-1].bias, -2.19)
        self.box = nn.Sequential(
            DSConvBNAct(dim, dim),
            DSConvBNAct(dim, dim // 2),
            nn.Conv2d(dim // 2, 4, 1),
        )
        self.feat_proj = nn.Sequential(
            nn.Conv2d(dim, dim, 1, bias=False),
            nn.BatchNorm2d(dim),
            nn.SiLU(inplace=True),
        )

    def forward(self, feat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        hm_logit = self.hm(feat)
        box_raw = torch.sigmoid(self.box(feat))
        dense_5 = torch.cat([hm_logit, box_raw], dim=1)
        q_feat = self.feat_proj(feat)
        return dense_5, q_feat


class CardinalEdgeSampler(nn.Module):
    """Samples cardinal (5+3) or v3 3x3-grid+cross (9+5) bilinear RoI features on Stride-4 P2 & Stride-16 P4."""

    def __init__(self, fpn_dim: int, p2_roi_dim: int = 64, p4_roi_dim: int = 32, grid_3x3: bool = False) -> None:
        super().__init__()
        self.grid_3x3 = grid_3x3
        self.p2_proj = nn.Sequential(
            nn.Conv2d(fpn_dim, p2_roi_dim, 1, bias=False),
            nn.BatchNorm2d(p2_roi_dim),
            nn.SiLU(inplace=True),
        )
        self.p4_proj = nn.Sequential(
            nn.Conv2d(fpn_dim, p4_roi_dim, 1, bias=False),
            nn.BatchNorm2d(p4_roi_dim),
            nn.SiLU(inplace=True),
        )
        in_dim = (9 * p2_roi_dim + 5 * p4_roi_dim) if grid_3x3 else (5 * p2_roi_dim + 3 * p4_roi_dim)
        self.fuse = nn.Sequential(
            nn.Linear(in_dim, fpn_dim),
            nn.LayerNorm(fpn_dim),
            nn.SiLU(inplace=True),
        )

    def prep_maps(self, p2: torch.Tensor, p4: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.p2_proj(p2), self.p4_proj(p4)

    def sample(self, p2_roi: torch.Tensor, p4_roi: torch.Tensor, boxes_xyxy: torch.Tensor) -> torch.Tensor:
        x1, y1, x2, y2 = boxes_xyxy.unbind(-1)
        cx = (x1 + x2) * 0.5
        cy = (y1 + y2) * 0.5

        if self.grid_3x3:
            # v3: 9-point 3x3 grid (4 corners + 4 cardinal edges + center) on Stride-4 P2
            sx_p2 = torch.stack([cx, x1, x2, cx, cx, x1, x2, x1, x2], dim=-1)
            sy_p2 = torch.stack([cy, cy, cy, y1, y2, y1, y1, y2, y2], dim=-1)
            f_p2 = _bilinear_sample_points(p2_roi, sx_p2, sy_p2)
            # v3: 5-point cardinal cross (wide rows + tall cards) on Stride-16 P4
            sx_p4 = torch.stack([cx, x1, x2, cx, cx], dim=-1)
            sy_p4 = torch.stack([cy, cy, cy, y1, y2], dim=-1)
            f_p4 = _bilinear_sample_points(p4_roi, sx_p4, sy_p4)
            return self.fuse(torch.cat([f_p2, f_p4], dim=-1))

        # v2: 5 cardinal keypoints on Stride-4 P2 + 3 horizontal span keypoints on Stride-16 P4
        sx_p2 = torch.stack([cx, x1, x2, cx, cx], dim=-1)
        sy_p2 = torch.stack([cy, cy, cy, y1, y2], dim=-1)
        f_p2 = _bilinear_sample_points(p2_roi, sx_p2, sy_p2)

        sx_p4 = torch.stack([cx, x1, x2], dim=-1)
        sy_p4 = torch.stack([cy, cy, cy], dim=-1)
        f_p4 = _bilinear_sample_points(p4_roi, sx_p4, sy_p4)

        return self.fuse(torch.cat([f_p2, f_p4], dim=-1))


class AetherV2DecoderLayer(nn.Module):
    """Cardinal/3x3-Grid RoI Fusion + Dense or Sparse O(Q*K)+Hub Box-Relation Self-Attention + Multi-Scale Cross-Attention."""

    def __init__(self, d_model: int, n_heads: int = 4, ffn_mult: int = 2, sparse_sa_k: int = 0, num_hubs: int = 32) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.scale = self.head_dim ** -0.5
        self.sparse_sa_k = sparse_sa_k
        self.num_hubs = num_hubs

        # 0) Cardinal/Grid RoI local feature injection
        self.roi_gate = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(inplace=True),
        )

        # 1) Geometric Box-Relation Query Self-Attention (dense O(Q^2) or v3 sparse O(Q*K) + Global Hub O(Q*H))
        self.norm1 = nn.LayerNorm(d_model)
        self.sa_qkv = nn.Linear(d_model, d_model * 3, bias=False)
        self.sa_proj = nn.Linear(d_model, d_model, bias=False)
        self.rel_mlp = nn.Sequential(
            nn.Linear(5, 16),
            nn.SiLU(inplace=True),
            nn.Linear(16, n_heads),
        )
        if sparse_sa_k > 0:
            self.hub_tokens = nn.Parameter(torch.randn(1, num_hubs, d_model) * 0.02)
            self.hub_in_proj = nn.Linear(d_model, d_model, bias=False)
            self.hub_out_proj = nn.Linear(d_model, d_model, bias=False)
            self.hub_gate = nn.Parameter(torch.tensor(0.25))

        # 2) Query-to-Axis/2D Multi-Scale Memory Cross-Attention
        self.norm2 = nn.LayerNorm(d_model)
        self.ca_q = nn.Linear(d_model, d_model, bias=False)
        self.ca_kv = nn.Linear(d_model, d_model * 2, bias=False)
        self.ca_proj = nn.Linear(d_model, d_model, bias=False)

        # 3) FFN
        self.norm3 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * ffn_mult),
            nn.SiLU(inplace=True),
            nn.Linear(d_model * ffn_mult, d_model),
        )

    def _compute_box_rel_bias(self, boxes_xyxy: torch.Tensor) -> torch.Tensor:
        """Pairwise [dx, dy, dw, dh, IoU] geometric bias [B, n_heads, Q, Q], 100% pure ONNX opset-17."""
        x1, y1, x2, y2 = boxes_xyxy.unbind(-1)
        cx = (x1 + x2) * 0.5
        cy = (y1 + y2) * 0.5
        w = (x2 - x1).clamp(min=1e-3)
        h = (y2 - y1).clamp(min=1e-3)

        dx = (cx.unsqueeze(2) - cx.unsqueeze(1)) / w.unsqueeze(2)
        dy = (cy.unsqueeze(2) - cy.unsqueeze(1)) / h.unsqueeze(2)
        sdx = torch.sign(dx) * torch.log1p(dx.abs())
        sdy = torch.sign(dy) * torch.log1p(dy.abs())
        dw = torch.log((w.unsqueeze(1) / w.unsqueeze(2)).clamp(1e-2, 1e2))
        dh = torch.log((h.unsqueeze(1) / h.unsqueeze(2)).clamp(1e-2, 1e2))

        ix1 = torch.maximum(x1.unsqueeze(2), x1.unsqueeze(1))
        iy1 = torch.maximum(y1.unsqueeze(2), y1.unsqueeze(1))
        ix2 = torch.minimum(x2.unsqueeze(2), x2.unsqueeze(1))
        iy2 = torch.minimum(y2.unsqueeze(2), y2.unsqueeze(1))
        inter = (ix2 - ix1).clamp(min=0.0) * (iy2 - iy1).clamp(min=0.0)
        area = w * h
        union = (area.unsqueeze(2) + area.unsqueeze(1) - inter).clamp(min=1e-6)
        iou = inter / union

        rel_feat = torch.stack([sdx, sdy, dw, dh, iou], dim=-1)  # [B, Q, Q, 5]
        return self.rel_mlp(rel_feat).permute(0, 3, 1, 2)  # [B, n_heads, Q, Q]

    def _sparse_local_and_hub_sa(
        self,
        sq: torch.Tensor,
        sk: torch.Tensor,
        sv: torch.Tensor,
        x1_in: torch.Tensor,
        boxes_xyxy: torch.Tensor,
        attn_mask: torch.Tensor | None,
        n_dn: int,
    ) -> torch.Tensor:
        """v3 O(Q*K) Spatial Top-K Geometric Neighbor Attention + O(Q*H) Global Hub Attention (pure ONNX opset-17)."""
        B, H, Q, D = sq.shape
        K = min(self.sparse_sa_k, Q)

        # 1) Fast L1 center+size spatial proximity (no MLP over Q^2!)
        x1, y1, x2, y2 = boxes_xyxy.unbind(-1)
        cx = (x1 + x2) * 0.5
        cy = (y1 + y2) * 0.5
        w = (x2 - x1).clamp(min=1e-3)
        h = (y2 - y1).clamp(min=1e-3)
        neg_dist = -(
            (cx.unsqueeze(2) - cx.unsqueeze(1)).abs()
            + (cy.unsqueeze(2) - cy.unsqueeze(1)).abs()
            + 0.25 * ((w.unsqueeze(2) - w.unsqueeze(1)).abs() + (h.unsqueeze(2) - h.unsqueeze(1)).abs())
        )  # [B, Q, Q]
        if attn_mask is not None:
            neg_dist = neg_dist + attn_mask.squeeze(1)

        _, nbr_idx = torch.topk(neg_dist, k=K, dim=-1)  # [B, Q, K]

        # 2) Gather K neighbor boxes & compute exact geometric [dx,dy,dw,dh,IoU] ONLY on [B, Q, K, 5]
        flat_idx = nbr_idx.reshape(B, Q * K)
        bx_nbr = torch.gather(boxes_xyxy, 1, flat_idx.unsqueeze(-1).expand(-1, -1, 4)).reshape(B, Q, K, 4)
        nx1, ny1, nx2, ny2 = bx_nbr.unbind(-1)
        ncx = (nx1 + nx2) * 0.5
        ncy = (ny1 + ny2) * 0.5
        nw = (nx2 - nx1).clamp(min=1e-3)
        nh = (ny2 - ny1).clamp(min=1e-3)

        dx = (cx.unsqueeze(2) - ncx) / w.unsqueeze(2)
        dy = (cy.unsqueeze(2) - ncy) / h.unsqueeze(2)
        sdx = torch.sign(dx) * torch.log1p(dx.abs())
        sdy = torch.sign(dy) * torch.log1p(dy.abs())
        dw = torch.log((nw / w.unsqueeze(2)).clamp(1e-2, 1e2))
        dh = torch.log((nh / h.unsqueeze(2)).clamp(1e-2, 1e2))

        ix1 = torch.maximum(x1.unsqueeze(2), nx1)
        iy1 = torch.maximum(y1.unsqueeze(2), ny1)
        ix2 = torch.minimum(x2.unsqueeze(2), nx2)
        iy2 = torch.minimum(y2.unsqueeze(2), ny2)
        inter = (ix2 - ix1).clamp(min=0.0) * (iy2 - iy1).clamp(min=0.0)
        area_i = w * h
        area_j = nw * nh
        iou = inter / (area_i.unsqueeze(2) + area_j - inter).clamp(min=1e-6)

        rel_bias = self.rel_mlp(torch.stack([sdx, sdy, dw, dh, iou], dim=-1)).permute(0, 3, 1, 2)  # [B, H, Q, K]

        # 3) Gather K neighbor keys & values: [B, H, Q, K, D]
        idx_hd = flat_idx.unsqueeze(1).unsqueeze(-1).expand(B, H, Q * K, D)
        sk_nbr = torch.gather(sk, 2, idx_hd).reshape(B, H, Q, K, D)
        sv_nbr = torch.gather(sv, 2, idx_hd).reshape(B, H, Q, K, D)

        local_logits = (sq.unsqueeze(3) * sk_nbr).sum(dim=-1) * self.scale + rel_bias  # [B, H, Q, K]
        if attn_mask is not None:
            m_nbr = torch.gather(attn_mask.squeeze(1).expand(B, Q, Q), 2, nbr_idx).unsqueeze(1)
            local_logits = local_logits + m_nbr
        local_attn = torch.softmax(local_logits, dim=-1)
        local_out = (local_attn.unsqueeze(-1) * sv_nbr).sum(dim=3).transpose(1, 2).reshape(B, Q, H * D)

        # 4) Global Hub Context O(Q * num_hubs): summarize main queries into 32 screen-layout hubs & broadcast back
        hubs = self.hub_tokens.expand(B, -1, -1)  # [B, M_h, C]
        kv_src = x1_in[:, n_dn:] if n_dn > 0 else x1_in
        h_attn = torch.softmax(torch.matmul(hubs, kv_src.transpose(-2, -1)) * (self.d_model ** -0.5), dim=-1)
        h_ctx = self.hub_in_proj(torch.matmul(h_attn, kv_src))  # [B, M_h, C]
        q_to_h = torch.softmax(torch.matmul(x1_in, h_ctx.transpose(-2, -1)) * (self.d_model ** -0.5), dim=-1)
        glob_out = self.hub_out_proj(torch.matmul(q_to_h, h_ctx))
        return self.sa_proj(local_out) + torch.tanh(self.hub_gate) * glob_out

    def forward(
        self,
        q: torch.Tensor,
        roi_feat: torch.Tensor,
        q_pos: torch.Tensor,
        boxes_xyxy: torch.Tensor,
        mem: torch.Tensor,
        mem_pos: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
        n_dn: int = 0,
    ) -> torch.Tensor:
        B, Q, C = q.shape
        M = mem.shape[1]

        # Fuse crisp Stride-4 cardinal/3x3-grid boundary features into query content
        q = q + self.roi_gate(torch.cat([q, roi_feat], dim=-1))

        # Geometric Box-Relation Self-Attention (dense or v3 sparse O(Q*K) + Global Hubs)
        x1 = self.norm1(q + q_pos)
        qkv = self.sa_qkv(x1).reshape(B, Q, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        sq, sk, sv = qkv[0], qkv[1], qkv[2]
        if self.sparse_sa_k > 0:
            q = q + self._sparse_local_and_hub_sa(sq, sk, sv, x1, boxes_xyxy, attn_mask, n_dn)
        else:
            rel_bias = self._compute_box_rel_bias(boxes_xyxy)
            sa_logits = torch.matmul(sq, sk.transpose(-2, -1)) * self.scale + rel_bias
            if attn_mask is not None:
                sa_logits = sa_logits + attn_mask
            s_attn = torch.softmax(sa_logits, dim=-1)
            s_out = torch.matmul(s_attn, sv).transpose(1, 2).reshape(B, Q, C)
            q = q + self.sa_proj(s_out)

        # Cross-Attention over P3 Axis-Strips + P4/P5 2D Memory
        x2 = self.norm2(q + q_pos)
        cq = self.ca_q(x2).reshape(B, Q, self.n_heads, self.head_dim).transpose(1, 2)
        ckv = self.ca_kv(mem + mem_pos).reshape(B, M, 2, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        ck, cv = ckv[0], ckv[1]
        c_attn = torch.softmax(torch.matmul(cq, ck.transpose(-2, -1)) * self.scale, dim=-1)
        c_out = torch.matmul(c_attn, cv).transpose(1, 2).reshape(B, Q, C)
        q = q + self.ca_proj(c_out)

        # FFN
        q = q + self.ffn(self.norm3(q))
        return q


class AetherUIDet(nn.Module):
    """AetherUI-Det v2 + Dec-2026 Frontier Modules (Looped-MiMiMo, AttnRes/mHC, PixelAdaLN, GDN-2, Carving, 10-Role)."""

    def __init__(
        self,
        backbone_name: str = "starnet_s3.in1k",
        fpn_dim: int = 128,
        img_size: int = 768,
        num_micro_queries: int = 180,
        num_macro_queries: int = 60,
        num_dec_layers: int = 2,
        num_classes: int = 1,
        looped_passes: int = 1,
        use_pixel_adaln: bool = False,
        use_attn_res: bool = False,
        use_gdn2: bool = False,
        use_model_carving: bool = False,
        use_v3_roi_grid: bool = False,
        use_v3_p4_mem: bool = False,
        sparse_sa_k: int = 0,
        use_v3_role_init: bool = False,
        pretrained: bool = True,
    ) -> None:
        super().__init__()
        self.img_size = img_size
        self.fpn_dim = fpn_dim
        self.num_micro = num_micro_queries
        self.num_macro = num_macro_queries
        self.num_queries = num_micro_queries + num_macro_queries
        self.num_classes = num_classes
        self.looped_passes = max(1, looped_passes)
        self.use_pixel_adaln = use_pixel_adaln
        self.use_attn_res = use_attn_res
        self.use_gdn2 = use_gdn2
        self.use_model_carving = use_model_carving
        self.use_v3_roi_grid = use_v3_roi_grid
        self.use_v3_p4_mem = use_v3_p4_mem
        self.sparse_sa_k = sparse_sa_k
        self.use_v3_role_init = use_v3_role_init

        kw: dict[str, Any] = {"pretrained": pretrained, "features_only": True}
        try:
            self.backbone = timm.create_model(backbone_name, img_size=img_size, **kw)
        except TypeError:
            self.backbone = timm.create_model(backbone_name, **kw)

        all_ch = self.backbone.feature_info.channels()
        all_red = self.backbone.feature_info.reduction()
        idxs = [i for i, r in enumerate(all_red) if r >= 4][:4]
        self.stage_idxs = idxs
        chs = [all_ch[i] for i in idxs]

        # Bake ImageNet normalization inside ONNX graph so Rust runtime sends raw [0,1] RGB
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

        # 1) Strip-BiFPN + Coarse Axial / Stable GDN-2 Neck
        self.laterals = nn.ModuleList([nn.Conv2d(c, fpn_dim, 1, bias=False) for c in chs])
        self.smooths = nn.ModuleList([DSConvBNAct(fpn_dim, fpn_dim) for _ in chs])
        self.axial_p5 = AxialAttention2D(fpn_dim, num_heads=4)
        self.axial_p4 = StableGDN2AxisBlock(fpn_dim, num_heads=4, max_len=max(64, img_size // 16 + 4)) if use_gdn2 else AxialAttention2D(fpn_dim, num_heads=4)
        self.bu_downs = nn.ModuleList([
            nn.Conv2d(fpn_dim, fpn_dim, 3, stride=2, padding=1, groups=fpn_dim, bias=False)
            for _ in range(len(chs) - 1)
        ])
        self.bu_smooths = nn.ModuleList([DSConvBNAct(fpn_dim, fpn_dim) for _ in range(len(chs) - 1)])
        self.bu_w = nn.ParameterList([nn.Parameter(torch.ones(3, dtype=torch.float32)) for _ in range(len(chs) - 1)])
        self.td2_smooths = nn.ModuleList([DSConvBNAct(fpn_dim, fpn_dim) for _ in range(len(chs) - 1)])
        self.td2_w = nn.ParameterList([nn.Parameter(torch.ones(2, dtype=torch.float32)) for _ in range(len(chs) - 1)])
        self.strip_p2 = StripConvBlock(fpn_dim, k=11)
        self.strip_p3 = StripConvBlock(fpn_dim, k=9)

        # Optional Dec-2026 Frontier Neck Modules
        self.pixel_adaln = PixelSpatialAdaLNStem(fpn_dim) if use_pixel_adaln else None
        self.p2_mhc_router = AttnResMHCRouter(num_streams=4, dim=fpn_dim, spatial=True) if use_attn_res else None

        # 2) Dual-Scale Hybrid Proposal Heads (P2 Stride-4 micro + P4 Stride-16 macro)
        self.micro_head = DenseProposalHead(fpn_dim)
        self.macro_head = DenseProposalHead(fpn_dim)
        self.scale_embed = nn.Embedding(3, fpn_dim)  # 0=micro(s4), 1=macro(s16), 2=cdn(train-only)
        # v3 Dedicated Multi-Class Role Prior Head on Proposal Embeddings (Omega 10-role!)
        if use_v3_role_init and num_classes > 1:
            self.role_init_head = nn.Sequential(
                nn.Linear(fpn_dim, fpn_dim // 2),
                nn.SiLU(inplace=True),
                nn.Linear(fpn_dim // 2, num_classes),
            )
            nn.init.zeros_(self.role_init_head[-1].weight)
            nn.init.zeros_(self.role_init_head[-1].bias)
        else:
            self.role_init_head = None

        # 3) Cardinal/3x3-Grid Bilinear RoI Sampler + Compact Axis/2D Multi-Scale Memory
        p2_roi_dim = max(64, fpn_dim // 2)
        p4_roi_dim = max(32, fpn_dim // 4)
        self.roi_sampler = CardinalEdgeSampler(fpn_dim, p2_roi_dim=p2_roi_dim, p4_roi_dim=p4_roi_dim, grid_3x3=use_v3_roi_grid)
        self.row_mem_proj = nn.Linear(fpn_dim * 2, fpn_dim, bias=False)
        self.col_mem_proj = nn.Linear(fpn_dim * 2, fpn_dim, bias=False)
        self.p5_mem_proj = nn.Linear(fpn_dim, fpn_dim, bias=False)
        if use_v3_p4_mem:
            # v3 Multi-Scale 2D P4 Spatial Context Memory (2x2 Avg+Max pooled onto crisp g32x32 2D grid)
            self.p4_ctx_conv = DSConvBNAct(fpn_dim, fpn_dim)
            self.p4_mem_proj = nn.Linear(fpn_dim * 2, fpn_dim, bias=False)
            self.p4_mem_scale = nn.Parameter(torch.zeros(1, 1, fpn_dim))
        else:
            self.p4_ctx_conv = None
            self.p4_mem_proj = None
            self.p4_mem_scale = None
        self.mem_pos_mlp = nn.Sequential(nn.Linear(4, fpn_dim), nn.SiLU(inplace=True), nn.Linear(fpn_dim, fpn_dim))

        # 4) Set Decoder (supports Looped-MiMiMo shared recurrent passes + AttnRes query depth routing + Carving + v3 Sparse SA)
        total_logical_layers = num_dec_layers * self.looped_passes
        self.total_logical_layers = total_logical_layers
        self.box_pos_mlp = nn.Sequential(nn.Linear(4, fpn_dim), nn.SiLU(inplace=True), nn.Linear(fpn_dim, fpn_dim))
        n_heads = 8 if (fpn_dim >= 192 and fpn_dim % 8 == 0) else 4
        ffn_mult = 3 if fpn_dim >= 192 else 2
        self.dec_layers = nn.ModuleList([
            AetherV2DecoderLayer(fpn_dim, n_heads=n_heads, ffn_mult=ffn_mult, sparse_sa_k=sparse_sa_k)
            for _ in range(num_dec_layers)
        ])
        self.loop_adapters = (
            nn.ModuleList([LoopedMiMiMoPassNormGate(fpn_dim, self.looped_passes) for _ in range(num_dec_layers)])
            if self.looped_passes > 1
            else None
        )
        self.dec_attn_res = (
            nn.ModuleList([AttnResMHCRouter(num_streams=idx + 2, dim=fpn_dim, spatial=False) for idx in range(total_logical_layers)])
            if use_attn_res
            else None
        )
        self.carving_gates = ModelCarvingGates(total_logical_layers) if use_model_carving else None

        self.cls_heads = nn.ModuleList([
            nn.Sequential(nn.Linear(fpn_dim, fpn_dim // 2), nn.SiLU(inplace=True), nn.Linear(fpn_dim // 2, num_classes))
            for _ in range(total_logical_layers)
        ])
        self.box_heads = nn.ModuleList([
            nn.Sequential(nn.Linear(fpn_dim, fpn_dim), nn.SiLU(inplace=True), nn.Linear(fpn_dim, 4))
            for _ in range(total_logical_layers)
        ])
        for ch, bh in zip(self.cls_heads, self.box_heads):
            nn.init.zeros_(ch[-1].weight)
            nn.init.zeros_(ch[-1].bias)
            nn.init.zeros_(bh[-1].weight)
            nn.init.zeros_(bh[-1].bias)

        self._register_grids(img_size)

    def _register_grids(self, img_size: int) -> None:
        for name, stride in (("s4", 4), ("s8", 8), ("s16", 16), ("s32", 32)):
            g = img_size // stride
            self.register_buffer(f"cell_x_{name}", torch.arange(g, dtype=torch.float32).repeat(g).reshape(1, g * g), persistent=False)
            self.register_buffer(f"cell_y_{name}", torch.arange(g, dtype=torch.float32).repeat_interleave(g).reshape(1, g * g), persistent=False)

        g8 = img_size // 8
        r_cy = (torch.arange(g8, dtype=torch.float32) + 0.5) / float(g8)
        row_pos = torch.stack([torch.full((g8,), 0.5), r_cy, torch.ones(g8), torch.full((g8,), 1.0 / g8)], dim=-1)
        c_cx = (torch.arange(g8, dtype=torch.float32) + 0.5) / float(g8)
        col_pos = torch.stack([c_cx, torch.full((g8,), 0.5), torch.full((g8,), 1.0 / g8), torch.ones(g8)], dim=-1)

        g32 = img_size // 32
        ys32 = (torch.arange(g32, dtype=torch.float32) + 0.5) / float(g32)
        xs32 = (torch.arange(g32, dtype=torch.float32) + 0.5) / float(g32)
        gy32, gx32 = torch.meshgrid(ys32, xs32, indexing="ij")
        p5_pos = torch.stack(
            [gx32.reshape(-1), gy32.reshape(-1), torch.full((g32 * g32,), 1.0 / g32), torch.full((g32 * g32,), 1.0 / g32)],
            dim=-1,
        )
        if self.use_v3_p4_mem:
            p4_pos = torch.stack(
                [gx32.reshape(-1), gy32.reshape(-1), torch.full((g32 * g32,), 0.5 / g32), torch.full((g32 * g32,), 0.5 / g32)],
                dim=-1,
            )
            self.register_buffer("mem_coords", torch.cat([row_pos, col_pos, p4_pos, p5_pos], dim=0).unsqueeze(0), persistent=False)
        else:
            self.register_buffer("mem_coords", torch.cat([row_pos, col_pos, p5_pos], dim=0).unsqueeze(0), persistent=False)

    def _select_topk_proposals(
        self,
        dense_5: torch.Tensor,
        q_feat: torch.Tensor,
        k: int,
        cell_x: torch.Tensor,
        cell_y: torch.Tensor,
        grid_n: int,
        scale_id: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, C, H, W = q_feat.shape
        N = H * W
        hm_logit = dense_5[:, 0].reshape(B, N)
        hm_prob = torch.sigmoid(dense_5[:, 0:1])
        local_max = F.max_pool2d(hm_prob, kernel_size=3, stride=1, padding=1)
        # Continuous relative 3x3 peak gate: 0.0 at true local maxima (exact bit-for-bit),
        # ~4-10 logit suppression on 3x3 Gaussian shoulders, and Lipschitz-continuous for exact PyTorch/ORT TopK parity!
        rel_gap = ((local_max - hm_prob).clamp_min(0.0) / local_max.clamp(min=0.05)).reshape(B, N)
        peak_logit = hm_logit - 28.0 * rel_gap

        _, top_idx = torch.topk(peak_logit, k=k, dim=1)
        feat_flat = q_feat.flatten(2).transpose(1, 2)
        q_emb = torch.gather(feat_flat, 1, top_idx.unsqueeze(-1).expand(-1, -1, C))
        q_emb = q_emb + self.scale_embed.weight[scale_id].view(1, 1, C)

        box_flat = dense_5[:, 1:5].flatten(2).transpose(1, 2)
        b_sel = torch.gather(box_flat, 1, top_idx.unsqueeze(-1).expand(-1, -1, 4))
        cx_cell = torch.gather(cell_x.expand(B, -1), 1, top_idx)
        cy_cell = torch.gather(cell_y.expand(B, -1), 1, top_idx)
        cx = ((cx_cell + b_sel[:, :, 2]) / float(grid_n)).clamp(1e-3, 1.0 - 1e-3)
        cy = ((cy_cell + b_sel[:, :, 3]) / float(grid_n)).clamp(1e-3, 1.0 - 1e-3)
        bw = b_sel[:, :, 0].clamp(2e-3, 1.0)
        bh = b_sel[:, :, 1].clamp(2e-3, 1.0)
        init_xyxy = _cxcywh_to_xyxy(torch.stack([cx, cy, bw, bh], dim=-1))
        init_logits = torch.gather(peak_logit, 1, top_idx).unsqueeze(-1)
        if self.num_classes > 1:
            init_logits = init_logits.expand(-1, -1, self.num_classes).contiguous()
            if self.role_init_head is not None:
                init_logits = init_logits + self.role_init_head(q_emb)
        return q_emb, init_xyxy, init_logits

    def _build_cdn_queries(
        self,
        gt_list: list[torch.Tensor],
        gt_labels: list[torch.Tensor] | None,
        p2_roi: torch.Tensor,
        p4_roi: torch.Tensor,
        max_dn_gt: int = 48,
    ) -> dict[str, Any] | None:
        """Build 3-block masked Contrastive Box Denoising queries (pos + neg) for training only (0ms inference)."""
        B = p2_roi.shape[0]
        device = p2_roi.device
        g_counts = [min(len(g), max_dn_gt) for g in gt_list]
        G = max(g_counts) if g_counts else 0
        if G == 0:
            return None

        pos_xyxy = torch.full((B, G, 4), 0.5, device=device)
        neg_xyxy = torch.full((B, G, 4), 0.5, device=device)
        dn_valid = torch.zeros((B, G), dtype=torch.bool, device=device)
        dn_target_cxcywh = torch.zeros((B, G, 4), device=device)
        dn_target_cls = torch.zeros((B, G), dtype=torch.long, device=device)

        for b in range(B):
            cnt = g_counts[b]
            if cnt == 0:
                pos_xyxy[b] = torch.tensor([0.45, 0.45, 0.55, 0.55], device=device)
                neg_xyxy[b] = torch.tensor([0.45, 0.45, 0.55, 0.55], device=device)
                continue
            gt_b = gt_list[b][:cnt].to(device)
            dn_valid[b, :cnt] = True
            dn_target_cxcywh[b, :cnt] = gt_b
            if gt_labels is not None and len(gt_labels[b]) >= cnt:
                dn_target_cls[b, :cnt] = gt_labels[b][:cnt].to(device)
            g_xyxy = _cxcywh_to_xyxy(gt_b)
            gw = (g_xyxy[:, 2] - g_xyxy[:, 0]).clamp(min=4e-3)
            gh = (g_xyxy[:, 3] - g_xyxy[:, 1]).clamp(min=4e-3)
            span = torch.stack([gw, gh, gw, gh], dim=-1)

            p_noise = (torch.rand_like(g_xyxy) * 2.0 - 1.0) * 0.16 * span
            px1 = (g_xyxy[:, 0] + p_noise[:, 0]).clamp(1e-4, 1.0 - 3e-3)
            py1 = (g_xyxy[:, 1] + p_noise[:, 1]).clamp(1e-4, 1.0 - 3e-3)
            px2 = torch.maximum((g_xyxy[:, 2] + p_noise[:, 2]).clamp(2e-3, 1.0 - 1e-4), px1 + 2e-3)
            py2 = torch.maximum((g_xyxy[:, 3] + p_noise[:, 3]).clamp(2e-3, 1.0 - 1e-4), py1 + 2e-3)
            pos_xyxy[b, :cnt] = torch.stack([px1, py1, px2, py2], dim=-1)
            if cnt < G:
                pos_xyxy[b, cnt:] = torch.tensor([0.45, 0.45, 0.55, 0.55], device=device)

            signs = torch.where(torch.rand_like(g_xyxy) > 0.5, 1.0, -1.0)
            n_shift = signs * (0.40 + 0.55 * torch.rand_like(g_xyxy)) * span
            nx1 = (g_xyxy[:, 0] + n_shift[:, 0]).clamp(1e-4, 1.0 - 3e-3)
            ny1 = (g_xyxy[:, 1] + n_shift[:, 1]).clamp(1e-4, 1.0 - 3e-3)
            nx2 = torch.maximum((g_xyxy[:, 2] + n_shift[:, 2]).clamp(2e-3, 1.0 - 1e-4), nx1 + 2e-3)
            ny2 = torch.maximum((g_xyxy[:, 3] + n_shift[:, 3]).clamp(2e-3, 1.0 - 1e-4), ny1 + 2e-3)
            neg_xyxy[b, :cnt] = torch.stack([nx1, ny1, nx2, ny2], dim=-1)
            if cnt < G:
                neg_xyxy[b, cnt:] = torch.tensor([0.45, 0.45, 0.55, 0.55], device=device)

        dn_xyxy = torch.cat([pos_xyxy, neg_xyxy], dim=1)
        dn_q = self.roi_sampler.sample(p2_roi, p4_roi, dn_xyxy) + self.scale_embed.weight[2].view(1, 1, -1)
        pos_init_logit = torch.full((B, G, self.num_classes), -1.5 if self.num_classes > 1 else 0.5, device=device)
        if self.num_classes > 1:
            pos_init_logit.scatter_(2, dn_target_cls.unsqueeze(-1), 0.5)
        neg_init_logit = torch.full((B, G, self.num_classes), -1.5 if self.num_classes > 1 else -0.5, device=device)
        dn_logits = torch.cat([pos_init_logit, neg_init_logit], dim=1)
        return {
            "G": G,
            "dn_q": dn_q,
            "dn_xyxy": dn_xyxy,
            "dn_logits": dn_logits,
            "dn_valid": dn_valid,
            "dn_target_cxcywh": dn_target_cxcywh,
            "dn_target_cls": dn_target_cls,
        }

    def forward_full(
        self,
        x: torch.Tensor,
        gt_list: list[torch.Tensor] | None = None,
        gt_labels: list[torch.Tensor] | None = None,
    ) -> dict[str, Any]:
        x_norm = ((x - self.mean) / self.std).contiguous()
        feats_all = self.backbone(x_norm)
        feats = []
        for i in self.stage_idxs:
            f = feats_all[i]
            if f.ndim == 4 and f.shape[1] != self.backbone.feature_info.channels()[i] and f.shape[-1] == self.backbone.feature_info.channels()[i]:
                f = f.permute(0, 3, 1, 2).contiguous()
            feats.append(f)

        lats = [lat(f) for lat, f in zip(self.laterals, feats)]
        td: list[torch.Tensor] = [None] * len(lats)  # type: ignore[list-item]
        p = self.axial_p5(self.smooths[-1](lats[-1]))
        td[-1] = p
        for i in range(len(lats) - 2, -1, -1):
            p = lats[i] + F.interpolate(p, size=lats[i].shape[-2:], mode="bilinear", align_corners=False)
            p = self.smooths[i](p)
            if i == len(lats) - 2:
                p = self.axial_p4(p)
            td[i] = p

        bu: list[torch.Tensor] = [td[0]]
        for i in range(len(lats) - 1):
            w = F.relu(self.bu_w[i])
            w = w / (w.sum() + 1e-4)
            down = self.bu_downs[i](bu[-1])
            if down.shape[-2:] != td[i + 1].shape[-2:]:
                down = F.interpolate(down, size=td[i + 1].shape[-2:], mode="bilinear", align_corners=False)
            bu.append(self.bu_smooths[i](w[0] * lats[i + 1] + w[1] * td[i + 1] + w[2] * down))

        pyr: list[torch.Tensor] = [None] * len(lats)  # type: ignore[list-item]
        pyr[-1] = bu[-1]
        for i in range(len(lats) - 2, -1, -1):
            w = F.relu(self.td2_w[i])
            w = w / (w.sum() + 1e-4)
            up = F.interpolate(pyr[i + 1], size=bu[i].shape[-2:], mode="bilinear", align_corners=False)
            pyr[i] = self.td2_smooths[i](w[0] * bu[i] + w[1] * up)

        p2_strip = self.strip_p2(pyr[0])
        p3 = self.strip_p3(pyr[1])
        p4 = pyr[2]
        p5 = pyr[3]

        # Optional DeepSeek mHC + AttnRes 4-Stream Spatial Routing on Stride-4 P2
        if self.p2_mhc_router is not None:
            p2 = self.p2_mhc_router([lats[0], td[0], pyr[0], p2_strip])
        else:
            p2 = p2_strip

        # Optional PixelDiT Dual-Level Raw-Pixel Spatial AdaLN modulation
        if self.pixel_adaln is not None:
            p2 = self.pixel_adaln(x, p2, p4)

        dense_s4, qf_s4 = self.micro_head(p2)
        dense_s16, qf_s16 = self.macro_head(p4)

        q_micro, b_micro, l_micro = self._select_topk_proposals(
            dense_s4, qf_s4, self.num_micro, self.cell_x_s4, self.cell_y_s4, self.img_size // 4, 0
        )
        q_macro, b_macro, l_macro = self._select_topk_proposals(
            dense_s16, qf_s16, self.num_macro, self.cell_x_s16, self.cell_y_s16, self.img_size // 16, 1
        )

        q_main = torch.cat([q_micro, q_macro], dim=1)
        xyxy_main = torch.cat([b_micro, b_macro], dim=1)
        logits_main = torch.cat([l_micro, l_macro], dim=1)

        p2_roi, p4_roi = self.roi_sampler.prep_maps(p2, p4)

        cdn_info = None
        attn_mask = None
        n_dn = 0
        if self.training and gt_list is not None:
            cdn_info = self._build_cdn_queries(gt_list, gt_labels, p2_roi, p4_roi)
            if cdn_info is not None:
                G = cdn_info["G"]
                n_dn = 2 * G
                q_all = torch.cat([cdn_info["dn_q"], q_main], dim=1)
                cur_xyxy = torch.cat([cdn_info["dn_xyxy"], xyxy_main], dim=1)
                cur_logits = torch.cat([cdn_info["dn_logits"], logits_main], dim=1)
                n_tot = n_dn + self.num_queries
                mask = torch.full((n_tot, n_tot), -1e4, device=x.device, dtype=q_all.dtype)
                mask[0:G, 0:G] = 0.0
                mask[G : 2 * G, G : 2 * G] = 0.0
                mask[2 * G :, 2 * G :] = 0.0
                attn_mask = mask.view(1, 1, n_tot, n_tot)
            else:
                q_all, cur_xyxy, cur_logits = q_main, xyxy_main, logits_main
        else:
            q_all, cur_xyxy, cur_logits = q_main, xyxy_main, logits_main

        r_tok = torch.cat([p3.mean(dim=3), p3.amax(dim=3)], dim=1).transpose(1, 2)
        c_tok = torch.cat([p3.mean(dim=2), p3.amax(dim=2)], dim=1).transpose(1, 2)
        p5_tok = p5.flatten(2).transpose(1, 2)
        if self.use_v3_p4_mem and self.p4_ctx_conv is not None and self.p4_mem_proj is not None:
            p4c = self.p4_ctx_conv(p4)
            p4_2d = torch.cat([F.avg_pool2d(p4c, 2, 2), F.max_pool2d(p4c, 2, 2)], dim=1)
            if p4_2d.shape[-2:] != p5.shape[-2:]:
                p4_2d = F.interpolate(p4_2d, size=p5.shape[-2:], mode="bilinear", align_corners=False)
            p4_tok = self.p4_mem_proj(p4_2d.flatten(2).transpose(1, 2)) + self.p4_mem_scale
            mem = torch.cat([self.row_mem_proj(r_tok), self.col_mem_proj(c_tok), p4_tok, self.p5_mem_proj(p5_tok)], dim=1)
        else:
            mem = torch.cat([self.row_mem_proj(r_tok), self.col_mem_proj(c_tok), self.p5_mem_proj(p5_tok)], dim=1)
        mem_pos = self.mem_pos_mlp(self.mem_coords)

        layer_logits: list[torch.Tensor] = []
        layer_boxes: list[torch.Tensor] = []
        dn_layer_logits: list[torch.Tensor] = []
        dn_layer_boxes: list[torch.Tensor] = []
        q_history: list[torch.Tensor] = [q_all]

        step_idx = 0
        for p_idx in range(self.looped_passes):
            for l_idx, dec in enumerate(self.dec_layers):
                roi_feat = self.roi_sampler.sample(p2_roi, p4_roi, cur_xyxy)
                q_pos = self.box_pos_mlp(_xyxy_to_cxcywh(cur_xyxy))
                q_next = dec(q_all, roi_feat, q_pos, cur_xyxy, mem, mem_pos, attn_mask=attn_mask, n_dn=n_dn)
                if self.loop_adapters is not None:
                    q_next = self.loop_adapters[l_idx].modulate(q_all, q_next, p_idx)
                if self.carving_gates is not None:
                    g_val = self.carving_gates.gate(step_idx)
                    q_next = q_all + g_val * (q_next - q_all)
                q_history.append(q_next)
                if self.dec_attn_res is not None:
                    q_all = self.dec_attn_res[step_idx](q_history)
                else:
                    q_all = q_next

                ch = self.cls_heads[step_idx]
                bh = self.box_heads[step_idx]
                cur_xyxy = _refine_xyxy(cur_xyxy, bh(q_all))
                cur_logits = cur_logits + ch(q_all)
                cur_cxcywh = _xyxy_to_cxcywh(cur_xyxy)
                if n_dn > 0:
                    dn_layer_logits.append(cur_logits[:, :n_dn])
                    dn_layer_boxes.append(cur_cxcywh[:, :n_dn])
                    layer_logits.append(cur_logits[:, n_dn:])
                    layer_boxes.append(cur_cxcywh[:, n_dn:])
                else:
                    layer_logits.append(cur_logits)
                    layer_boxes.append(cur_cxcywh)
                step_idx += 1

        return {
            "logits": layer_logits[-1],
            "pred_boxes": layer_boxes[-1],
            "layer_logits": layer_logits,
            "layer_boxes": layer_boxes,
            "init_logits": logits_main,
            "init_boxes": _xyxy_to_cxcywh(xyxy_main),
            "dense_s4": dense_s4,
            "dense_s16": dense_s16,
            "cdn_info": cdn_info,
            "dn_layer_logits": dn_layer_logits,
            "dn_layer_boxes": dn_layer_boxes,
            "x_norm": x_norm,
            "p4_feat": p4,
            "p5_feat": p5,
            "q_final": q_all[:, n_dn:] if n_dn > 0 else q_all,
        }

    def forward(self, pixel_values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact Rust `onnx_vision.rs` drop-in signature: returns (logits [1,Q,1], pred_boxes [1,Q,4])."""
        out = self.forward_full(pixel_values, gt_list=None)
        return out["logits"], out["pred_boxes"]


def dense_aux_loss(
    dense_5: torch.Tensor,
    hm_gt: torch.Tensor,
    wh_gt: torch.Tensor,
    off_gt: torch.Tensor,
    mask: torch.Tensor,
    wgt: torch.Tensor,
    grid_n: int,
) -> torch.Tensor:
    """Full CenterNet-UI v3.5 parity Dense QFL + 12x SmoothL1 WH + 1x L1 Offset + 2x GIoU + Small-Box Weight."""
    hm_logit = dense_5[:, 0]
    hm_prob = torch.sigmoid(hm_logit).clamp(1e-4, 1.0 - 1e-4)
    wh_p = dense_5[:, 1:3]
    off_p = dense_5[:, 3:5]

    scale = 1.0 / float(grid_n)
    px1 = off_p[:, 0] * scale - 0.5 * wh_p[:, 0]
    py1 = off_p[:, 1] * scale - 0.5 * wh_p[:, 1]
    px2 = off_p[:, 0] * scale + 0.5 * wh_p[:, 0]
    py2 = off_p[:, 1] * scale + 0.5 * wh_p[:, 1]

    gx1 = off_gt[:, 0] * scale - 0.5 * wh_gt[:, 0]
    gy1 = off_gt[:, 1] * scale - 0.5 * wh_gt[:, 1]
    gx2 = off_gt[:, 0] * scale + 0.5 * wh_gt[:, 0]
    gy2 = off_gt[:, 1] * scale + 0.5 * wh_gt[:, 1]

    ix1, iy1 = torch.maximum(px1, gx1), torch.maximum(py1, gy1)
    ix2, iy2 = torch.minimum(px2, gx2), torch.minimum(py2, gy2)
    inter = (ix2 - ix1).clamp(min=0.0) * (iy2 - iy1).clamp(min=0.0)
    pa = (px2 - px1).clamp(min=1e-6) * (py2 - py1).clamp(min=1e-6)
    ga = (gx2 - gx1).clamp(min=1e-6) * (gy2 - gy1).clamp(min=1e-6)
    union = (pa + ga - inter).clamp(min=1e-6)
    iou = (inter / union).clamp(0.0, 1.0)
    cx1, cy1 = torch.minimum(px1, gx1), torch.minimum(py1, gy1)
    cx2, cy2 = torch.maximum(px2, gx2), torch.maximum(py2, gy2)
    c_area = (cx2 - cx1).clamp(min=1e-6) * (cy2 - cy1).clamp(min=1e-6)
    giou = iou - (c_area - union) / c_area

    mw = mask * wgt
    denom = mw.sum().clamp(min=1.0)
    giou_l = ((1.0 - giou) * mw).sum() / denom

    pos_mask = (hm_gt >= 0.999).float()
    neg_mask = 1.0 - pos_mask
    neg_w = torch.pow((1.0 - hm_gt).clamp(0.0, 1.0), 4.0)
    q_target = iou.detach().clamp(0.30, 1.0)
    pos_l = F.binary_cross_entropy_with_logits(hm_logit, q_target, reduction="none") * torch.pow((q_target - hm_prob).abs(), 2.0) * pos_mask
    neg_l = -torch.log(1.0 - hm_prob) * torch.pow(hm_prob, 2.0) * neg_w * neg_mask
    hm_l = (pos_l.sum() + neg_l.sum()) / pos_mask.sum().clamp(min=1.0)

    mw2 = mw.unsqueeze(1)
    wh_l = (F.smooth_l1_loss(wh_p, wh_gt, beta=0.02, reduction="none") * mw2).sum() / denom
    off_l = (F.l1_loss(off_p, off_gt, reduction="none") * mw2).sum() / denom
    return hm_l + 12.0 * wh_l + 1.0 * off_l + 2.0 * giou_l


def hungarian_set_loss(
    logits: torch.Tensor,
    pred_boxes: torch.Tensor,
    gt_list: list[torch.Tensor],
    gt_labels: list[torch.Tensor] | None = None,
    o2m_k: int = 1,
) -> torch.Tensor:
    """Fast Batched Single-Sync Multi-Threaded Hungarian Matching + IoU-Aware VFL + L1 + GIoU."""
    B, Q, C_cls = logits.shape
    device = logits.device
    total_vfl = torch.tensor(0.0, device=device)
    total_l1 = torch.tensor(0.0, device=device)
    total_giou = torch.tensor(0.0, device=device)
    total_gt = 0

    # Phase 1: Prepare all B cost matrices on GPU with ZERO mid-loop GPU->CPU syncs
    prep: list[tuple[int, torch.Tensor, torch.Tensor] | None] = [None] * B
    cost_slices: list[tuple[int, int, int]] = []  # (b, Q, M)
    cost_flat_gpu: list[torch.Tensor] = []
    alpha, gamma = 0.25, 2.0

    with torch.no_grad():
        p_probs_all = torch.sigmoid(logits)
        for b in range(B):
            gt_b = gt_list[b].to(device, non_blocking=True)
            if len(gt_b) == 0:
                continue
            lbl_b = (
                gt_labels[b].to(device, non_blocking=True)
                if (gt_labels is not None and len(gt_labels[b]) == len(gt_b))
                else torch.zeros(len(gt_b), dtype=torch.long, device=device)
            )
            if o2m_k > 1:
                rep = min(o2m_k, max(1, Q // max(1, len(gt_b))))
                if rep > 1:
                    gt_b = gt_b.repeat(rep, 1)
                    lbl_b = lbl_b.repeat(rep)
            prep[b] = (b, gt_b, lbl_b)
            p_box = pred_boxes[b]
            p_xyxy = _cxcywh_to_xyxy(p_box)
            gt_xyxy = _cxcywh_to_xyxy(gt_b)
            cost_l1 = torch.cdist(p_box, gt_b, p=1)
            _, giou_m = _box_iou_giou_matrix(p_xyxy, gt_xyxy)
            prob_for_gt = p_probs_all[b, :, lbl_b]
            neg_cost = (1.0 - alpha) * (prob_for_gt ** gamma) * (-torch.log((1.0 - prob_for_gt).clamp(min=1e-6)))
            pos_cost = alpha * ((1.0 - prob_for_gt) ** gamma) * (-torch.log(prob_for_gt.clamp(min=1e-6)))
            C = torch.nan_to_num(2.0 * (pos_cost - neg_cost) + 5.0 * cost_l1 - 2.0 * giou_m, nan=1e5, posinf=1e5, neginf=-1e5)
            cost_slices.append((b, Q, int(gt_b.shape[0])))
            cost_flat_gpu.append(C.reshape(-1))

    # Phase 2: ONE single GPU->CPU sync for the whole batch + multi-threaded C++ linear_sum_assignment (releases GIL!)
    matched_map: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    if cost_flat_gpu:
        packed_cpu = torch.cat(cost_flat_gpu, dim=0).cpu().numpy()
        mats: list[tuple[int, np.ndarray]] = []
        off = 0
        for b, qn, mn in cost_slices:
            sz = qn * mn
            mats.append((b, packed_cpu[off : off + sz].reshape(qn, mn)))
            off += sz
        if len(mats) >= 4:
            sols = list(_HUNGARIAN_POOL.map(lambda item: (item[0], linear_sum_assignment(item[1])), mats))
        else:
            sols = [(b, linear_sum_assignment(m)) for b, m in mats]
        for b, (ri, ci) in sols:
            matched_map[b] = (ri, ci)

    # Phase 3: Compute differentiable VFL + L1 + GIoU on GPU
    for b in range(B):
        p_log = logits[b]
        p_prob = p_probs_all[b]
        p_box = pred_boxes[b]
        target_score = torch.zeros((Q, C_cls), device=device)
        if b in matched_map and prep[b] is not None:
            _, gt_b, lbl_b = prep[b]
            row_ind, col_ind = matched_map[b]
            r_t = torch.as_tensor(row_ind, dtype=torch.long, device=device)
            c_t = torch.as_tensor(col_ind, dtype=torch.long, device=device)
            mp_box = p_box[r_t]
            mg_box = gt_b[c_t]
            mc_lbl = lbl_b[c_t]
            iou_pair, giou_pair = _box_iou_giou_paired(_cxcywh_to_xyxy(mp_box), _cxcywh_to_xyxy(mg_box))
            total_l1 = total_l1 + F.l1_loss(mp_box, mg_box, reduction="sum")
            total_giou = total_giou + (1.0 - giou_pair).sum()
            target_score[r_t, mc_lbl] = iou_pair.detach().clamp(0.30, 1.0)
            total_gt += len(r_t)

        is_pos = (target_score > 0.0).float()
        w = target_score * is_pos + 0.75 * (p_prob.detach() ** 2.0) * (1.0 - is_pos)
        bce = F.binary_cross_entropy_with_logits(p_log, target_score, reduction="none")
        total_vfl = total_vfl + (bce * w).sum()

    denom = float(max(1, total_gt))
    return (2.0 * total_vfl + 5.0 * total_l1 + 2.0 * total_giou) / denom


def cdn_denoising_loss(
    dn_logits: torch.Tensor,
    dn_boxes: torch.Tensor,
    cdn_info: dict[str, Any],
) -> torch.Tensor:
    """Direct 1-to-1 supervision on positive noisy GT boxes + background suppression on negative noisy boxes."""
    G = cdn_info["G"]
    valid = cdn_info["dn_valid"]               # [B, G]
    tgt_box = cdn_info["dn_target_cxcywh"]     # [B, G, 4]
    tgt_cls = cdn_info["dn_target_cls"]        # [B, G]
    C_cls = dn_logits.shape[-1]

    pos_log = dn_logits[:, :G]                 # [B, G, C_cls]
    neg_log = dn_logits[:, G : 2 * G]          # [B, G, C_cls]
    pos_box = dn_boxes[:, :G]

    if not bool(valid.any()):
        return dn_logits.sum() * 0.0

    mp = pos_box[valid]
    mg = tgt_box[valid]
    mc = tgt_cls[valid]
    iou_pair, giou_pair = _box_iou_giou_paired(_cxcywh_to_xyxy(mp), _cxcywh_to_xyxy(mg))
    l1_l = F.l1_loss(mp, mg, reduction="sum")
    giou_l = (1.0 - giou_pair).sum()

    pos_plog = pos_log[valid]                  # [K, C_cls]
    pos_tmat = torch.zeros_like(pos_plog)
    pos_tmat[torch.arange(len(mc), device=mc.device), mc.clamp(0, C_cls - 1)] = iou_pair.detach().clamp(0.30, 1.0)
    is_p = (pos_tmat > 0.0).float()
    pos_pprob = torch.sigmoid(pos_plog).detach()
    pos_w = pos_tmat * is_p + 0.75 * (pos_pprob ** 2.0) * (1.0 - is_p)
    pos_vfl = (F.binary_cross_entropy_with_logits(pos_plog, pos_tmat, reduction="none") * pos_w).sum()

    neg_plog = neg_log[valid]
    neg_prob = torch.sigmoid(neg_plog).detach()
    neg_vfl = (F.binary_cross_entropy_with_logits(neg_plog, torch.zeros_like(neg_plog), reduction="none") * 0.75 * (neg_prob ** 2.0)).sum()

    denom = float(max(1, int(valid.sum().item())))
    return (1.5 * (pos_vfl + neg_vfl) + 5.0 * l1_l + 2.0 * giou_l) / denom


def _iou_np(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0])
    iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2])
    iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    ba = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(1e-6, aa[:, None] + ba[None, :] - inter)


@torch.no_grad()
def evaluate_aether(model: AetherUIDet, val_loader: DataLoader, img_size: int, device: torch.device) -> dict[str, float]:
    model.eval()
    all_preds: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    all_gts: list[tuple[np.ndarray, np.ndarray]] = []
    for batch in val_loader:
        imgs = batch["image"].to(device, non_blocking=True)
        logits, boxes = model(imgs)
        prob_mat = torch.sigmoid(logits).cpu().numpy()
        probs = prob_mat.max(axis=-1)
        pcls = prob_mat.argmax(axis=-1)
        b_xyxy = (_cxcywh_to_xyxy(boxes) * float(img_size)).cpu().numpy()
        for bi in range(imgs.shape[0]):
            all_preds.append((b_xyxy[bi], probs[bi], pcls[bi]))
            gt = batch["gt_xyxy_px"][bi]
            gl = batch["gt_labels"][bi].numpy()
            all_gts.append((np.array(gt, dtype=np.float32).reshape(-1, 4), gl))

    best = {"val_f1": 0.0, "val_rec": 0.0, "val_prec": 0.0, "role_acc": 0.0, "thr": 0.35}
    for thr in (0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75):
        tp, fp, gt_tot, cls_ok = 0, 0, 0, 0
        for (pb, ps, pc), (gt, gl) in zip(all_preds, all_gts):
            m = ps >= thr
            sel, sel_c = pb[m], pc[m]
            gt_tot += len(gt)
            if len(gt) == 0 or len(sel) == 0:
                fp += len(sel)
                continue
            ious = _iou_np(gt, sel)
            used = np.zeros(len(sel), dtype=bool)
            hits = 0
            for gi in range(len(gt)):
                row = ious[gi].copy()
                row[used] = -1.0
                j = int(np.argmax(row))
                if row[j] >= 0.50:
                    used[j] = True
                    hits += 1
                    if gi < len(gl) and int(sel_c[j]) == int(gl[gi]):
                        cls_ok += 1
            tp += hits
            fp += len(sel) - hits
        rec = tp / max(1, gt_tot)
        prec = tp / max(1, tp + fp)
        f1 = 2.0 * rec * prec / max(1e-9, rec + prec)
        r_acc = cls_ok / max(1, tp)
        if f1 > best["val_f1"]:
            best = {"val_f1": round(f1, 4), "val_rec": round(rec, 4), "val_prec": round(prec, 4), "role_acc": round(r_acc, 4), "thr": thr}
    return best


class _SizeCalExportWrapper(nn.Module):
    """Bakes proven zero-cost Size-Aware Calibration (`area^-alpha` logit shift, +0.42%p F1) into drop-in ONNX."""

    def __init__(self, det: AetherUIDet, alpha: float = 0.08) -> None:
        super().__init__()
        self.det = det
        self.alpha = float(alpha)

    def forward(self, pixel_values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        logits, pred_boxes = self.det(pixel_values)
        area = (pred_boxes[..., 2] * pred_boxes[..., 3]).clamp(min=1e-4, max=1.0)
        cal_shift = (-self.alpha * torch.log(area / 0.01)).clamp(-0.35, 0.35).unsqueeze(-1)
        return logits + cal_shift, pred_boxes


def export_onnx(model: AetherUIDet, out_onnx: Path, img_size: int, size_cal_alpha: float = 0.0) -> None:
    model_cpu = copy.deepcopy(model).cpu().eval()
    try:
        from timm.utils import reparameterize_model

        model_cpu = reparameterize_model(model_cpu).eval()
    except Exception:
        pass
    export_mod: nn.Module = _SizeCalExportWrapper(model_cpu, size_cal_alpha).eval() if size_cal_alpha > 0.0 else model_cpu
    dummy = torch.randn(1, 3, img_size, img_size, dtype=torch.float32)
    out_onnx.parent.mkdir(parents=True, exist_ok=True)
    try:
        torch.onnx.export(
            export_mod,
            (dummy,),
            str(out_onnx),
            input_names=["pixel_values"],
            output_names=["logits", "pred_boxes"],
            opset_version=17,
            do_constant_folding=True,
            dynamo=False,
        )
    except TypeError:
        torch.onnx.export(
            export_mod,
            (dummy,),
            str(out_onnx),
            input_names=["pixel_values"],
            output_names=["logits", "pred_boxes"],
            opset_version=17,
            do_constant_folding=True,
        )
    try:
        import onnx, onnxslim
        slim_m = onnxslim.slim(str(out_onnx))
        onnx.save(slim_m, str(out_onnx))
        print(f"Applied onnxslim graph optimization -> {out_onnx.name}", flush=True)
    except Exception:
        pass
    exports_root = Path("/content/exports")
    if exports_root.exists() and out_onnx.parent != exports_root:
        shutil.copy2(out_onnx, exports_root / out_onnx.name)
    cal_tag = f" [SizeCal a={size_cal_alpha}]" if size_cal_alpha > 0.0 else ""
    print(f"Exported AetherUI ONNX{cal_tag} -> {out_onnx} ({out_onnx.stat().st_size / 1e6:.2f} MB)", flush=True)


def run_stage(
    model: AetherUIDet,
    coco_dir: Path,
    train_ann: Path,
    val_ann: Path,
    out_dir: Path,
    *,
    stage_name: str,
    img_size: int,
    epochs: int,
    batch_size: int,
    grad_accum: int,
    lr: float,
    backbone_lr_mult: float,
    swa_top_k: int,
    num_workers: int,
    device: torch.device,
    extra_anns: list[Path] | None = None,
    repa_aligner: RepaDinoV2Aligner | None = None,
    use_drifting: bool = False,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    train_ds = AetherUIDataset(
        coco_dir / "images/train",
        train_ann,
        img_size=img_size,
        augment=True,
        num_classes=model.num_classes,
        extra_ann_paths=extra_anns,
    )
    val_ds = AetherUIDataset(
        coco_dir / "images/val",
        val_ann,
        img_size=img_size,
        augment=False,
        num_classes=model.num_classes,
    )
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers,
        pin_memory=True, collate_fn=collate_fn, drop_last=True,
        persistent_workers=(num_workers > 0), prefetch_factor=(4 if num_workers > 0 else None),
    )
    val_loader = DataLoader(
        val_ds, batch_size=max(4, batch_size), shuffle=False,
        num_workers=min(4, num_workers), pin_memory=True, collate_fn=collate_fn,
        persistent_workers=(min(4, num_workers) > 0),
    )

    bb_params = list(model.backbone.parameters())
    bb_ids = {id(p) for p in bb_params}
    head_params = [p for p in model.parameters() if id(p) not in bb_ids]
    if repa_aligner is not None:
        head_params = head_params + [p for p in repa_aligner.proj.parameters() if p.requires_grad]
    try:
        opt = torch.optim.AdamW(
            [{"params": bb_params, "lr": lr * backbone_lr_mult}, {"params": head_params, "lr": lr}],
            weight_decay=1e-4,
            fused=(device.type == "cuda"),
        )
    except Exception:
        opt = torch.optim.AdamW(
            [{"params": bb_params, "lr": lr * backbone_lr_mult}, {"params": head_params, "lr": lr}],
            weight_decay=1e-4,
        )
    total_steps = max(1, (len(train_loader) // max(1, grad_accum)) * epochs)
    warmup_steps = max(1, int(0.08 * total_steps))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    ema = copy.deepcopy(model).eval()
    ema_params = [p.data for p in ema.parameters() if p.is_floating_point()]
    model_params = [p.data for p in model.parameters() if p.is_floating_point()]
    ema_buffers = list(ema.buffers())
    model_buffers = list(model.buffers())
    ema_decay = 0.996
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and not use_bf16))

    best_f1 = -1.0
    best_path = out_dir / "best.pt"
    top_ckpts: list[tuple[float, Path]] = []
    step = 0

    for ep in range(1, epochs + 1):
        model.train()
        t0 = time.time()
        loss_accum = torch.zeros((), device=device)
        opt.zero_grad(set_to_none=True)
        for b_idx, batch in enumerate(train_loader, start=1):
            imgs = batch["image"].to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=device.type == "cuda"):
                out = model.forward_full(imgs, gt_list=batch["gt_cxcywh"], gt_labels=batch["gt_labels"])

            n_layers = len(out["layer_logits"])
            loss_dec = sum(
                hungarian_set_loss(lg.float(), bx.float(), batch["gt_cxcywh"], batch["gt_labels"], o2m_k=1)
                for lg, bx in zip(out["layer_logits"], out["layer_boxes"])
            ) / float(max(1, n_layers))
            loss_o2m = hungarian_set_loss(
                out["layer_logits"][0].float(), out["layer_boxes"][0].float(), batch["gt_cxcywh"], batch["gt_labels"], o2m_k=3
            )

            loss_cdn = torch.tensor(0.0, device=device)
            if out["cdn_info"] is not None and out["dn_layer_logits"]:
                loss_cdn = sum(
                    cdn_denoising_loss(dlg.float(), dbx.float(), out["cdn_info"])
                    for dlg, dbx in zip(out["dn_layer_logits"], out["dn_layer_boxes"])
                ) / float(len(out["dn_layer_logits"]))

            loss_s4 = dense_aux_loss(
                out["dense_s4"].float(),
                batch["hm_s4"].to(device, non_blocking=True),
                batch["wh_s4"].to(device, non_blocking=True),
                batch["off_s4"].to(device, non_blocking=True),
                batch["msk_s4"].to(device, non_blocking=True),
                batch["wgt_s4"].to(device, non_blocking=True),
                img_size // 4,
            )
            loss_s16 = dense_aux_loss(
                out["dense_s16"].float(),
                batch["hm_s16"].to(device, non_blocking=True),
                batch["wh_s16"].to(device, non_blocking=True),
                batch["off_s16"].to(device, non_blocking=True),
                batch["msk_s16"].to(device, non_blocking=True),
                batch["wgt_s16"].to(device, non_blocking=True),
                img_size // 16,
            )

            loss = loss_dec + 0.30 * loss_o2m + 0.50 * loss_cdn + 0.85 * loss_s4 + 0.40 * loss_s16
            if model.use_v3_role_init and model.num_classes > 1:
                loss = loss + 0.25 * hungarian_set_loss(
                    out["init_logits"].float(), out["init_boxes"].float(), batch["gt_cxcywh"], batch["gt_labels"], o2m_k=1
                )
            if repa_aligner is not None:
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=device.type == "cuda"):
                    loss = loss + 0.50 * repa_aligner.alignment_loss(out["x_norm"], out["p4_feat"])
            if use_drifting:
                loss = loss + 0.35 * drifting_distribution_loss(out["pred_boxes"], out["logits"], batch["gt_cxcywh"])
            if model.carving_gates is not None:
                loss = loss + 0.015 * model.carving_gates.l1_penalty()

            loss_scaled = loss / float(max(1, grad_accum))
            if scaler.is_enabled():
                scaler.scale(loss_scaled).backward()
            else:
                loss_scaled.backward()
            loss_accum += loss.detach()

            if b_idx % grad_accum == 0 or b_idx == len(train_loader):
                if scaler.is_enabled():
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
                    scaler.step(opt)
                    scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
                    opt.step()
                opt.zero_grad(set_to_none=True)
                sched.step()
                step += 1
                d_ema = min(ema_decay, (1.0 + step) / (10.0 + step))
                with torch.no_grad():
                    torch._foreach_lerp_(ema_params, model_params, 1.0 - d_ema)
                    for ep_b, b in zip(ema_buffers, model_buffers):
                        ep_b.copy_(b)

        m = evaluate_aether(ema, val_loader, img_size, device)
        dt = time.time() - t0
        loss_sum = float(loss_accum.item())
        role_str = f" role_acc={m['role_acc']:.4f}" if model.num_classes > 1 else ""
        print(
            f"[{stage_name}] ep={ep:02d}/{epochs} loss={loss_sum/max(1,len(train_loader)):.3f} "
            f"val_f1={m['val_f1']:.4f} rec={m['val_rec']:.4f} prec={m['val_prec']:.4f}{role_str} thr={m['thr']} ({dt:.1f}s)",
            flush=True,
        )
        if m["val_f1"] > best_f1:
            best_f1 = m["val_f1"]
            torch.save(ema.state_dict(), best_path)
        if swa_top_k > 1:
            ep_p = out_dir / f"ep_{ep:02d}.pt"
            torch.save(ema.state_dict(), ep_p)
            top_ckpts.append((m["val_f1"], ep_p))
            top_ckpts.sort(key=lambda x: -x[0])
            while len(top_ckpts) > swa_top_k:
                _, drop_p = top_ckpts.pop()
                if drop_p.exists():
                    drop_p.unlink()

    if swa_top_k > 1 and len(top_ckpts) >= 2:
        sds = [torch.load(p, map_location="cpu") for _, p in top_ckpts]
        avg_sd: dict[str, torch.Tensor] = {}
        for k in sds[0]:
            if sds[0][k].is_floating_point():
                avg_sd[k] = sum(sd[k].float() for sd in sds).div(len(sds)).to(sds[0][k].dtype)
            else:
                avg_sd[k] = sds[0][k]
        model.load_state_dict(avg_sd)
        sm = evaluate_aether(model, val_loader, img_size, device)
        print(f"[{stage_name}] MODEL SOUP (top-{len(top_ckpts)}): val_f1={sm['val_f1']:.4f} vs best_single={best_f1:.4f}", flush=True)
        if sm["val_f1"] >= best_f1:
            torch.save(model.state_dict(), best_path)
        else:
            model.load_state_dict(torch.load(best_path, map_location=device))
    else:
        model.load_state_dict(torch.load(best_path, map_location=device))
    return best_path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", default="starnet_s3.in1k")
    ap.add_argument("--fpn-dim", type=int, default=128)
    ap.add_argument("--img-size", type=int, default=768)
    ap.add_argument("--num-micro-queries", type=int, default=180)
    ap.add_argument("--num-macro-queries", type=int, default=60)
    ap.add_argument("--num-dec-layers", type=int, default=2)
    ap.add_argument("--num-classes", type=int, default=1)
    ap.add_argument("--looped-mimimo", type=int, default=1, help="Inkling-2/MiMiMo recurrent shared decoder passes")
    ap.add_argument("--pixel-adaln", action="store_true", help="PixelDiT raw-pixel stem + Spatial AdaLN modulation")
    ap.add_argument("--attn-res", action="store_true", help="Kimi/Inkling-2 AttnRes + DeepSeek 4-Stream mHC routing")
    ap.add_argument("--gdn2-scan", action="store_true", help="NVIDIA Stable GDN-2 4-direction Erase/Write axis scan")
    ap.add_argument("--model-carving", action="store_true", help="Harvard Model Carving sublayer sparsity gates")
    ap.add_argument("--repa-dinov2", action="store_true", help="PixelDiT2/REPA frozen DINOv2 brain grounding (0ms inference)")
    ap.add_argument("--drifting-1step", action="store_true", help="Kaiming He NeurIPS'26 Drifting distribution loss")
    ap.add_argument("--v3-roi-grid", action="store_true", help="AetherUI-v3: 3x3 Corner+Edge+Center P2 RoI + 5-pt P4 cross")
    ap.add_argument("--v3-p4-mem", action="store_true", help="AetherUI-v3: Rich 2D multi-scale P4 spatial memory in Cross-Attn")
    ap.add_argument("--v3-sparse-sa-k", type=int, default=0, help="AetherUI-v3: O(Q*K) Top-K geometric neighbor SA + 32 global hubs (e.g. 24)")
    ap.add_argument("--v3-role-init", action="store_true", help="AetherUI-v3: Dedicated 10-role proposal prior head + aux loss")
    ap.add_argument("--v3-all", action="store_true", help="Enable full AetherUI-v3 suite (roi-grid + p4-mem + sparse-sa-k=24 + role-init)")
    ap.add_argument("--coco-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--onnx-name", default="aether_ui_v2_det.onnx")
    ap.add_argument("--train-ann-s1", default="stage1_train.json")
    ap.add_argument("--train-ann-s2", default="stage2_wbf_distill_v2.json")
    ap.add_argument("--extra-ann-s2", nargs="*", default=[], help="Optional extra COCO JSONs (e.g. synth_weakspot, android)")
    ap.add_argument("--val-ann", default="val_ios_real.json")
    ap.add_argument("--stage1-epochs", type=int, default=12)
    ap.add_argument("--stage2-epochs", type=int, default=16)
    ap.add_argument("--stage1-lr", type=float, default=4e-4)
    ap.add_argument("--stage2-lr", type=float, default=1.2e-4)
    ap.add_argument("--backbone-lr-mult", type=float, default=0.75)
    ap.add_argument("--batch-size", type=int, default=12)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--swa-top-k", type=int, default=3)
    ap.add_argument("--num-workers", type=int, default=6)
    ap.add_argument("--size-cal-alpha", type=float, default=0.0, help="Bake zero-cost Size-Aware Calibration (e.g. 0.08) into ONNX export")
    ap.add_argument("--init-ckpt", type=Path, default=None)
    args = ap.parse_args()

    if args.v3_all:
        args.v3_roi_grid = True
        args.v3_p4_mem = True
        if args.v3_sparse_sa_k <= 0:
            args.v3_sparse_sa_k = 24
        args.v3_role_init = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        # Avoid 15+ min MIOpen exhaustive autotune stall on AMD ROCm grouped StripConv kernels
        torch.backends.cudnn.benchmark = (getattr(torch.version, "hip", None) is None)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

    model = AetherUIDet(
        backbone_name=args.backbone,
        fpn_dim=args.fpn_dim,
        img_size=args.img_size,
        num_micro_queries=args.num_micro_queries,
        num_macro_queries=args.num_macro_queries,
        num_dec_layers=args.num_dec_layers,
        num_classes=args.num_classes,
        looped_passes=args.looped_mimimo,
        use_pixel_adaln=args.pixel_adaln,
        use_attn_res=args.attn_res,
        use_gdn2=args.gdn2_scan,
        use_model_carving=args.model_carving,
        use_v3_roi_grid=args.v3_roi_grid,
        use_v3_p4_mem=args.v3_p4_mem,
        sparse_sa_k=args.v3_sparse_sa_k,
        use_v3_role_init=args.v3_role_init,
        pretrained=(args.init_ckpt is None),
    ).to(device)
    if args.init_ckpt is not None and args.init_ckpt.exists():
        raw_sd = torch.load(args.init_ckpt, map_location=device)
        cur_sd = model.state_dict()
        compat_sd = {k: v for k, v in raw_sd.items() if k in cur_sd and v.shape == cur_sd[k].shape}
        skipped = [k for k in raw_sd if k not in compat_sd]
        model.load_state_dict(compat_sd, strict=False)
        print(
            f"[init_ckpt] loaded {len(compat_sd)}/{len(cur_sd)} compatible tensors from {args.init_ckpt.name} "
            f"(skipped {len(skipped)} mismatched/extra: {skipped[:6]})",
            flush=True,
        )

    repa_aligner = RepaDinoV2Aligner(args.fpn_dim).to(device) if args.repa_dinov2 else None
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    flags = [
        f"cls={args.num_classes}",
        f"loop={args.looped_mimimo}",
        *(["v3-RoI3x3"] if args.v3_roi_grid else []),
        *(["v3-P4Mem2D"] if args.v3_p4_mem else []),
        *([f"v3-SparseSA(k={args.v3_sparse_sa_k})"] if args.v3_sparse_sa_k > 0 else []),
        *(["v3-RoleInit"] if (args.v3_role_init and args.num_classes > 1) else []),
        *(["PixelAdaLN"] if args.pixel_adaln else []),
        *(["AttnRes+mHC"] if args.attn_res else []),
        *(["GDN2"] if args.gdn2_scan else []),
        *(["Carving"] if args.model_carving else []),
        *(["REPA-DINOv2"] if args.repa_dinov2 else []),
        *(["Drifting"] if args.drifting_1step else []),
    ]
    print(
        f"=== AetherUI-2026 [{args.backbone}] params={n_params:.2f}M img={args.img_size} "
        f"Q={args.num_micro_queries}+{args.num_macro_queries} dec={args.num_dec_layers} ({','.join(flags)}) device={device} ===",
        flush=True,
    )

    ann_dir = args.coco_dir / "annotations"
    val_ann = ann_dir / args.val_ann
    extra_s2 = [ann_dir / x for x in args.extra_ann_s2]
    if args.stage1_epochs > 0:
        run_stage(
            model, args.coco_dir, ann_dir / args.train_ann_s1, val_ann, args.out_dir / "stage1",
            stage_name="stage1", img_size=args.img_size, epochs=args.stage1_epochs,
            batch_size=args.batch_size, grad_accum=args.grad_accum, lr=args.stage1_lr,
            backbone_lr_mult=args.backbone_lr_mult, swa_top_k=1, num_workers=args.num_workers, device=device,
            repa_aligner=repa_aligner, use_drifting=args.drifting_1step,
        )
    if args.stage2_epochs > 0:
        run_stage(
            model, args.coco_dir, ann_dir / args.train_ann_s2, val_ann, args.out_dir / "stage2",
            stage_name="stage2", img_size=args.img_size, epochs=args.stage2_epochs,
            batch_size=args.batch_size, grad_accum=args.grad_accum, lr=args.stage2_lr,
            backbone_lr_mult=args.backbone_lr_mult, swa_top_k=args.swa_top_k, num_workers=args.num_workers, device=device,
            extra_anns=extra_s2, repa_aligner=repa_aligner, use_drifting=args.drifting_1step,
        )
    if model.carving_gates is not None:
        gates = [round(float(torch.sigmoid(g).item()), 3) for g in model.carving_gates.logits]
        print(f"[ModelCarving] Final learned layer survival gates: {gates}", flush=True)

    export_onnx(model, args.out_dir / args.onnx_name, args.img_size, size_cal_alpha=args.size_cal_alpha)


if __name__ == "__main__":
    main()
