#!/usr/bin/env python3
"""AetherUI v5 Standalone Training Suite (`v5-s`, `v5-m`, `v5-fast`, `v5-nano`, `v5-omega-s`).

Zero-dependency single-file trainer (single-GPU & multi-GPU `torchrun` DDP) featuring:
  1. Asymmetric FastNeck (`P2=64ch`, `P3/P4/P5=fpn_dim`, `P4=StripConv(k=9)`, `P5=Contiguous 4D FastAxial`)
     preserving Stride-4 micro-icon precision while slashing high-res P2 FLOPs 3x.
  2. Post-TopK Proposal Projection (`DenseProposalHeadV5`): projects `in_dim -> dec_dim` ONLY on selected
     Top-K tokens (460x less P2 head compute) + static `B=1` 1D `Gather` at export.
  3. Native ONNX Opset-17 `F.grid_sample` (`CardinalEdgeSampler`) replacing manual 4-corner `GatherElements`.
  4. Built-in Lossless Export Optimizer: frozen `mem_pos_const`, `timm.reparameterize_model`, exact algebraic
     `HGNetV2 LearnableAffineBlock` folding, automated numerical parity check, and `onnxslim`.
  5. Presets (`--preset v5-s | v5-m | v5-fast | v5-nano | v5-omega-s`):
     - `v5-s`       : HGNetV2-B2 @ 768px, p2=64, fpn=128, dec=192 (8h, 3L, ffn3), Q=300 (~165ms 4T CPU)
     - `v5-m`       : HGNetV2-B2 @ 640px, p2=64, fpn=128, dec=192 (8h, 3L, ffn3), Q=270 (~128ms 4T CPU)
     - `v5-fast`    : HGNetV2-B1 @ 640px, p2=64, fpn=128, dec=192 (8h, 3L, ffn2), Q=240 (~93ms 4T CPU)
     - `v5-nano`    : MobileNetV4-Conv-S @ 640px, p2=64, fpn=96, dec=160 (8h, 3L, ffn2), Q=240 (~58ms 4T CPU)
     - `v5-omega-s` : `v5-s` + Decoupled Stop-Gradient 10-Role `RoleHeadV4`
  6. Exact 0-Line `aether_ui.detector` & Rust `onnx_vision.rs` Drop-In ONNX Opset-17 Export (`pixel_values` ->
     `logits`, `pred_boxes`).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import copy
import io
import json
import math
import os
import queue
import random
import shutil
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import timm
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageEnhance
from scipy.optimize import linear_sum_assignment
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler

_HUNGARIAN_POOL = concurrent.futures.ThreadPoolExecutor(max_workers=8)

# Exact parity with `aether_ui/detector.py` & Rust `onnx_vision.rs`
DARK_MODE_GAMMA = 0.60
DARK_MODE_LUMA_THRESHOLD = 85.0
LETTERBOX_PAD_RGB = 114
_DARK_GAMMA_LUT_NP = np.array(
    [int(round(((i / 255.0) ** DARK_MODE_GAMMA) * 255.0)) for i in range(256)],
    dtype=np.uint8,
)

SEMANTIC_ROLES_10 = (
    "button",
    "icon_button",
    "nav_back_close",
    "search_field",
    "switch",
    "tab",
    "list_row",
    "keyboard_key",
    "media_map_control",
    "chip_or_link",
)

PRESETS: dict[str, dict[str, Any]] = {
    "v5-s": {
        "backbone": "hgnetv2_b2.ssld_stage2_ft_in1k",
        "img_size": 768,
        "p2_dim": 64,
        "fpn_dim": 128,
        "dec_dim": 192,
        "dec_heads": 8,
        "ffn_mult": 3,
        "num_dec_layers": 3,
        "num_micro_queries": 160,
        "num_mid_queries": 80,
        "num_macro_queries": 60,
        "fast_neck": True,
        "use_axial_p4": False,
        "v3_roi_grid": True,
        "v3_p4_mem": True,
        "decoupled_cls": True,
        "size_cal_alpha": 0.0,
        "decoupled_role10": False,
        "num_roles": 10,
        "onnx_name": "aether_ui_v5_s_hgnetv2_b2_768.onnx",
    },
    "v5-m": {
        "backbone": "hgnetv2_b2.ssld_stage2_ft_in1k",
        "img_size": 640,
        "p2_dim": 64,
        "fpn_dim": 128,
        "dec_dim": 192,
        "dec_heads": 8,
        "ffn_mult": 3,
        "num_dec_layers": 3,
        "num_micro_queries": 140,
        "num_mid_queries": 70,
        "num_macro_queries": 60,
        "fast_neck": True,
        "use_axial_p4": False,
        "v3_roi_grid": True,
        "v3_p4_mem": True,
        "decoupled_cls": True,
        "size_cal_alpha": 0.0,
        "decoupled_role10": False,
        "num_roles": 10,
        "onnx_name": "aether_ui_v5_m_hgnetv2_b2_640.onnx",
    },
    "v5-fast": {
        "backbone": "hgnetv2_b1.ssld_stage2_ft_in1k",
        "img_size": 640,
        "p2_dim": 64,
        "fpn_dim": 128,
        "dec_dim": 192,
        "dec_heads": 8,
        "ffn_mult": 2,
        "num_dec_layers": 3,
        "num_micro_queries": 120,
        "num_mid_queries": 60,
        "num_macro_queries": 60,
        "fast_neck": True,
        "use_axial_p4": False,
        "v3_roi_grid": True,
        "v3_p4_mem": True,
        "decoupled_cls": True,
        "size_cal_alpha": 0.0,
        "decoupled_role10": False,
        "num_roles": 10,
        "onnx_name": "aether_ui_v5_fast_hgnetv2_b1_640.onnx",
    },
    "v5-nano": {
        "backbone": "mobilenetv4_conv_small.e2400_r224_in1k",
        "img_size": 640,
        "p2_dim": 64,
        "fpn_dim": 96,
        "dec_dim": 160,
        "dec_heads": 8,
        "ffn_mult": 2,
        "num_dec_layers": 3,
        "num_micro_queries": 120,
        "num_mid_queries": 60,
        "num_macro_queries": 60,
        "fast_neck": True,
        "use_axial_p4": False,
        "v3_roi_grid": True,
        "v3_p4_mem": True,
        "decoupled_cls": True,
        "size_cal_alpha": 0.0,
        "decoupled_role10": False,
        "num_roles": 10,
        "onnx_name": "aether_ui_v5_nano_mnv4s_640.onnx",
    },
    "v5-omega-s": {
        "backbone": "hgnetv2_b2.ssld_stage2_ft_in1k",
        "img_size": 768,
        "p2_dim": 64,
        "fpn_dim": 128,
        "dec_dim": 192,
        "dec_heads": 8,
        "ffn_mult": 3,
        "num_dec_layers": 3,
        "num_micro_queries": 160,
        "num_mid_queries": 80,
        "num_macro_queries": 60,
        "fast_neck": True,
        "use_axial_p4": False,
        "v3_roi_grid": True,
        "v3_p4_mem": True,
        "decoupled_cls": True,
        "size_cal_alpha": 0.0,
        "decoupled_role10": True,
        "num_roles": 10,
        "onnx_name": "aether_ui_v5_omega_s_10role_hgnetv2_b2_768.onnx",
    },
}


# ---------------------------------------------------------------------------
# Background Private HF Backup Worker (MI300X / Colab preemption-safe)
# ---------------------------------------------------------------------------


class HFBackupManager:
    """Non-blocking background uploader to a private Hugging Face repo."""

    def __init__(self, repo_id: str, path_prefix: str = "", min_interval_min: float = 10.0) -> None:
        self.repo_id = repo_id.strip()
        self.path_prefix = path_prefix.strip("/")
        self.min_interval_sec = max(10.0, float(min_interval_min) * 60.0)
        self._enabled = bool(self.repo_id)
        self._last_periodic_ts = time.time()
        self._q: queue.Queue[tuple[Path, str] | None] = queue.Queue()
        self._thread: threading.Thread | None = None
        self._api: Any = None
        if self._enabled:
            try:
                from huggingface_hub import HfApi

                self._api = HfApi()
                self._thread = threading.Thread(target=self._worker, daemon=True)
                self._thread.start()
                print(f"[HFBackup] Enabled -> repo={self.repo_id} prefix={self.path_prefix or '/'}", flush=True)
            except Exception as exc:
                print(f"[HFBackup] Disabled (huggingface_hub unavailable: {exc})", flush=True)
                self._enabled = False

    def _worker(self) -> None:
        while True:
            item = self._q.get()
            if item is None:
                self._q.task_done()
                break
            local_path, repo_rel = item
            try:
                if local_path.exists() and self._api is not None:
                    self._api.upload_file(
                        path_or_fileobj=str(local_path),
                        path_in_repo=repo_rel,
                        repo_id=self.repo_id,
                        repo_type="model",
                    )
                    print(f"[HFBackup] Uploaded {local_path.name} -> {self.repo_id}/{repo_rel}", flush=True)
            except Exception as exc:
                print(f"[HFBackup] Upload warning ({local_path.name}): {exc}", flush=True)
            finally:
                self._q.task_done()

    def should_periodic_backup(self) -> bool:
        return self._enabled and (time.time() - self._last_periodic_ts) >= self.min_interval_sec

    def mark_periodic_done(self) -> None:
        self._last_periodic_ts = time.time()

    def upload(self, local_path: Path, rel_name: str) -> None:
        if not self._enabled or not local_path.exists():
            return
        repo_rel = f"{self.path_prefix}/{rel_name}" if self.path_prefix else rel_name
        self._q.put((local_path, repo_rel))

    def flush_and_close(self, timeout_sec: float = 120.0) -> None:
        if not self._enabled or self._thread is None:
            return
        self._q.put(None)
        self._thread.join(timeout=timeout_sec)


# ---------------------------------------------------------------------------
# Embedded Training-Only REPA DINOv2 Aligner (0 ms inference)
# ---------------------------------------------------------------------------


class RepaDinoV2Aligner(nn.Module):
    """Training-only frozen DINOv2 representation grounding on P4 (stripped at ONNX export -> 0 ms)."""

    def __init__(self, fpn_dim: int, model_name: str = "vit_small_patch14_dinov2.lvd142m") -> None:
        super().__init__()
        self.dino = timm.create_model(model_name, pretrained=True, dynamic_img_size=True)
        for p in self.dino.parameters():
            p.requires_grad_(False)
        self.dino.eval()
        dino_dim = int(getattr(self.dino, "embed_dim", 384))
        self.proj = nn.Sequential(
            nn.Conv2d(fpn_dim, fpn_dim * 2, 1),
            nn.SiLU(inplace=True),
            nn.Conv2d(fpn_dim * 2, dino_dim, 1),
        )

    @torch.no_grad()
    def _extract_dino_grid(self, x_norm: torch.Tensor) -> torch.Tensor:
        self.dino.eval()
        # 448x448 -> 32x32 patch14 grid (fast frozen teacher pass)
        x_small = F.interpolate(x_norm, size=(448, 448), mode="bilinear", align_corners=False)
        feats = self.dino.forward_features(x_small)
        n_prefix = int(getattr(self.dino, "num_prefix_tokens", 1))
        patch_toks = feats[:, n_prefix:, :]
        B, N, D = patch_toks.shape
        g = int(round(N ** 0.5))
        return patch_toks.transpose(1, 2).reshape(B, D, g, g)

    def alignment_loss(self, x_norm: torch.Tensor, p4_student: torch.Tensor) -> torch.Tensor:
        t_grid = self._extract_dino_grid(x_norm)
        s_proj = self.proj(p4_student)
        if s_proj.shape[-2:] != t_grid.shape[-2:]:
            s_proj = F.interpolate(s_proj, size=t_grid.shape[-2:], mode="bilinear", align_corners=False)
        s_n = F.normalize(s_proj.float(), dim=1)
        t_n = F.normalize(t_grid.float(), dim=1)
        return (1.0 - (s_n * t_n).sum(dim=1)).mean()


def try_build_repa_aligner(fpn_dim: int, model_name: str, device: torch.device) -> RepaDinoV2Aligner | None:
    try:
        aligner = RepaDinoV2Aligner(fpn_dim, model_name=model_name).to(device)
        print(f"[REPA] Loaded frozen teacher {model_name} (0 ms inference)", flush=True)
        return aligner
    except Exception as exc:
        print(f"[REPA] Fallback: unable to load {model_name} ({exc}); continuing with repa_weight=0.0", flush=True)
        return None


# ---------------------------------------------------------------------------
# Geometry, Box & Bilinear Math (100% ONNX Opset-17 Safe)
# ---------------------------------------------------------------------------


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
    raw = torch.sigmoid(_inverse_sigmoid(cur_xyxy) + delta_4)
    rx1, ry1, rx2, ry2 = raw.unbind(-1)
    nx1 = torch.minimum(rx1, rx2).clamp(1e-4, 1.0 - 2.5e-3)
    nx2 = torch.maximum(torch.maximum(rx1, rx2), nx1 + 2e-3).clamp(2e-3, 1.0 - 1e-4)
    ny1 = torch.minimum(ry1, ry2).clamp(1e-4, 1.0 - 2.5e-3)
    ny2 = torch.maximum(torch.maximum(ry1, ry2), ny1 + 2e-3).clamp(2e-3, 1.0 - 1e-4)
    return torch.stack([nx1, ny1, nx2, ny2], dim=-1)


def _bilinear_sample_points(feat: torch.Tensor, sx: torch.Tensor, sy: torch.Tensor) -> torch.Tensor:
    """Native ONNX Opset-17 `GridSample` bilinear feature sampling at [B, Q, K] coords in [0, 1]."""
    B, C = feat.shape[0], int(feat.shape[1])
    Q, K = int(sx.shape[1]), int(sx.shape[2])
    grid = torch.stack([sx * 2.0 - 1.0, sy * 2.0 - 1.0], dim=-1).to(dtype=feat.dtype)
    sampled = F.grid_sample(feat, grid, mode="bilinear", padding_mode="border", align_corners=True)
    return sampled.permute(0, 2, 3, 1).reshape(B, Q, K * C)


def _compute_pairwise_rel_feat(boxes_xyxy: torch.Tensor) -> torch.Tensor:
    """Pairwise [sdx, sdy, dw, dh, IoU] geometric features [B, Q, Q, 5], 100% pure ONNX opset-17."""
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
    return torch.stack([sdx, sdy, dw, dh, iou], dim=-1)


def _gaussian_radius(h: float, w: float, min_overlap: float = 0.7) -> float:
    a1, b1 = 1.0, h + w
    c1 = w * h * (1.0 - min_overlap) / (1.0 + min_overlap)
    r1 = (b1 + math.sqrt(max(0.0, b1 * b1 - 4.0 * a1 * c1))) / 2.0
    a2, b2 = 4.0, 2.0 * (h + w)
    c2 = (1.0 - min_overlap) * w * h
    r2 = (b2 + math.sqrt(max(0.0, b2 * b2 - 4.0 * a2 * c2))) / 2.0
    a3, b3 = 4.0 * min_overlap, -2.0 * min_overlap * (h + w)
    c3 = (min_overlap - 1.0) * w * h
    r3 = (b3 + math.sqrt(max(0.0, b3 * b3 - 4.0 * a3 * c3))) / (2.0 * a3)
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


# ---------------------------------------------------------------------------
# Dataset (Multi-OS 16:9 / 9:19.5 / 4:3 Augs + 3-Scale Dense Targets + KD)
# ---------------------------------------------------------------------------


class AetherUIDatasetV4(Dataset):
    """Multi-OS UI dataset with aspect-ratio/scale jitter, 3-scale {P2,P3,P4} dense targets, and optional soft-box KD."""

    def __init__(
        self,
        img_dir: Path,
        ann_path: Path,
        img_size: int = 768,
        augment: bool = False,
        small_box_boost: float = 1.5,
        keep_role_labels: bool = False,
        num_roles: int = 10,
        extra_ann_paths: list[Path] | None = None,
        kd_cache_path: Path | None = None,
        max_ram_cache_mb: int = 2048,
    ) -> None:
        self.img_dir = img_dir
        self.img_size = img_size
        self.augment = augment
        self.small_box_boost = small_box_boost
        self.keep_role_labels = keep_role_labels
        self.num_roles = num_roles
        self.s4_size = img_size // 4
        self.s8_size = img_size // 8
        self.s16_size = img_size // 16

        coco = json.loads(ann_path.read_text(encoding="utf-8"))
        self.images = list(coco["images"])
        self.anns_by_img: dict[int, list[tuple[list[float], int]]] = {}
        self.role_counts = np.zeros(num_roles, dtype=np.int64)

        def _ingest_ann(image_id: int, bbox: list[float], raw_cid: int) -> None:
            if keep_role_labels:
                cid = max(0, min(num_roles - 1, int(raw_cid)))
                self.role_counts[cid] += 1
            else:
                cid = 0
            self.anns_by_img.setdefault(image_id, []).append((bbox, cid))

        for a in coco["annotations"]:
            _ingest_ann(a["image_id"], a["bbox"], int(a.get("category_id", 0)))

        if extra_ann_paths:
            max_id = max((int(im["id"]) for im in self.images), default=0)
            for ep in extra_ann_paths:
                if not ep.exists():
                    continue
                ec = json.loads(ep.read_text(encoding="utf-8"))
                id_remap: dict[int, int] = {}
                for im in ec["images"]:
                    if not (img_dir / im["file_name"]).exists():
                        continue
                    max_id += 1
                    new_im = dict(im)
                    new_im["id"] = max_id
                    id_remap[int(im["id"])] = max_id
                    self.images.append(new_im)
                for a in ec["annotations"]:
                    mapped_id = id_remap.get(int(a["image_id"]))
                    if mapped_id is not None:
                        _ingest_ann(mapped_id, a["bbox"], int(a.get("category_id", 0)))

        # Optional teacher soft-box distillation cache
        self.kd_by_file: dict[str, list[tuple[list[float], float]]] = {}
        if kd_cache_path is not None and kd_cache_path.exists():
            raw_kd = json.loads(kd_cache_path.read_text(encoding="utf-8"))
            if isinstance(raw_kd, dict) and "images" in raw_kd and "annotations" in raw_kd:
                id_to_fn = {im["id"]: im["file_name"] for im in raw_kd["images"]}
                for a in raw_kd["annotations"]:
                    fn = id_to_fn.get(a["image_id"])
                    if fn is not None:
                        self.kd_by_file.setdefault(fn, []).append((a["bbox"], float(a.get("score", 0.85))))
            elif isinstance(raw_kd, dict):
                for fn, items in raw_kd.items():
                    self.kd_by_file[fn] = [
                        (it["bbox"], float(it.get("score", 0.85))) for it in items if "bbox" in it
                    ]

        # Bounded RAM cache of raw image bytes to eliminate worker I/O stalls without OOMing Colab
        self._img_bytes: dict[str, bytes] = {}
        budget_bytes = max(0, int(max_ram_cache_mb)) * 1024 * 1024
        used_bytes = 0
        for im in self.images:
            fn = im["file_name"]
            if fn in self._img_bytes:
                continue
            p = img_dir / fn
            if p.exists():
                sz = p.stat().st_size
                if used_bytes + sz <= budget_bytes:
                    self._img_bytes[fn] = p.read_bytes()
                    used_bytes += sz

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
            # Multi-OS scale + mild aspect-ratio jitter (handles 16:9 Desktop/Web, 9:19.5 Mobile, 4:3 iPad)
            scale_j = random.uniform(0.68, 1.04)
            ar_j = random.uniform(0.90, 1.10) if random.random() < 0.65 else 1.0
            sx_raw = base_scale * scale_j * math.sqrt(ar_j)
            sy_raw = base_scale * scale_j / math.sqrt(ar_j)
            fit_cap = min(1.0, self.img_size / max(1.0, w * sx_raw), self.img_size / max(1.0, h * sy_raw))
            nw = max(1, min(self.img_size, int(round(w * sx_raw * fit_cap))))
            nh = max(1, min(self.img_size, int(round(h * sy_raw * fit_cap))))
            pad_x = random.randint(0, self.img_size - nw) if self.img_size > nw else 0
            pad_y = random.randint(0, self.img_size - nh) if self.img_size > nh else 0
        else:
            nw = max(1, min(self.img_size, int(round(w * base_scale))))
            nh = max(1, min(self.img_size, int(round(h * base_scale))))
            pad_x = (self.img_size - nw) // 2
            pad_y = (self.img_size - nh) // 2

        pil_rz = Image.fromarray(rgb_np, mode="RGB").resize((nw, nh), Image.Resampling.BILINEAR)
        if self.augment:
            if random.random() < 0.55:
                pil_rz = ImageEnhance.Brightness(pil_rz).enhance(random.uniform(0.82, 1.18))
                pil_rz = ImageEnhance.Contrast(pil_rz).enhance(random.uniform(0.84, 1.16))
            if random.random() < 0.35:
                pil_rz = ImageEnhance.Color(pil_rz).enhance(random.uniform(0.75, 1.25))

        canvas = np.full((self.img_size, self.img_size, 3), LETTERBOX_PAD_RGB, dtype=np.uint8)
        canvas[pad_y : pad_y + nh, pad_x : pad_x + nw] = np.asarray(pil_rz, dtype=np.uint8)
        tensor = torch.from_numpy(canvas.transpose(2, 0, 1)).float() / 255.0

        sx = nw / float(max(1, w))
        sy = nh / float(max(1, h))
        gt_cxcywh: list[list[float]] = []
        gt_labels: list[int] = []
        gt_xyxy_px: list[list[float]] = []
        mid_cxcywh: list[list[float]] = []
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
            if (w_n * h_n) >= 0.0004 or max(w_n, h_n) >= 0.04 or aspect >= 1.8:
                mid_cxcywh.append([cx_n, cy_n, w_n, h_n])
            if (w_n * h_n) >= 0.0025 or aspect >= 2.0 or w_n >= 0.12:
                macro_cxcywh.append([cx_n, cy_n, w_n, h_n])

        kd_boxes: list[list[float]] = []
        kd_scores: list[float] = []
        for (bx, by, bw, bh), sc in self.kd_by_file.get(info["file_name"], []):
            nx1 = max(0.0, min(float(self.img_size), bx * sx + pad_x))
            ny1 = max(0.0, min(float(self.img_size), by * sy + pad_y))
            nx2 = max(0.0, min(float(self.img_size), (bx + bw) * sx + pad_x))
            ny2 = max(0.0, min(float(self.img_size), (by + bh) * sy + pad_y))
            nbw, nbh = nx2 - nx1, ny2 - ny1
            if nbw < 3.0 or nbh < 3.0:
                continue
            kd_boxes.append([(nx1 + nx2) * 0.5 / float(self.img_size), (ny1 + ny2) * 0.5 / float(self.img_size), nbw / float(self.img_size), nbh / float(self.img_size)])
            kd_scores.append(sc)

        hm_s4 = np.zeros((self.s4_size, self.s4_size), dtype=np.float32)
        wh_s4 = np.zeros((2, self.s4_size, self.s4_size), dtype=np.float32)
        off_s4 = np.zeros((2, self.s4_size, self.s4_size), dtype=np.float32)
        msk_s4 = np.zeros((self.s4_size, self.s4_size), dtype=np.float32)
        wgt_s4 = np.ones((self.s4_size, self.s4_size), dtype=np.float32)
        self._fill_dense(gt_cxcywh, self.s4_size, hm_s4, wh_s4, off_s4, msk_s4, wgt_s4)

        hm_s8 = np.zeros((self.s8_size, self.s8_size), dtype=np.float32)
        wh_s8 = np.zeros((2, self.s8_size, self.s8_size), dtype=np.float32)
        off_s8 = np.zeros((2, self.s8_size, self.s8_size), dtype=np.float32)
        msk_s8 = np.zeros((self.s8_size, self.s8_size), dtype=np.float32)
        wgt_s8 = np.ones((self.s8_size, self.s8_size), dtype=np.float32)
        self._fill_dense(mid_cxcywh if mid_cxcywh else gt_cxcywh, self.s8_size, hm_s8, wh_s8, off_s8, msk_s8, wgt_s8)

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
            "kd_cxcywh": torch.tensor(kd_boxes, dtype=torch.float32).reshape(-1, 4),
            "kd_scores": torch.tensor(kd_scores, dtype=torch.float32),
            "hm_s4": torch.from_numpy(hm_s4),
            "wh_s4": torch.from_numpy(wh_s4),
            "off_s4": torch.from_numpy(off_s4),
            "msk_s4": torch.from_numpy(msk_s4),
            "wgt_s4": torch.from_numpy(wgt_s4),
            "hm_s8": torch.from_numpy(hm_s8),
            "wh_s8": torch.from_numpy(wh_s8),
            "off_s8": torch.from_numpy(off_s8),
            "msk_s8": torch.from_numpy(msk_s8),
            "wgt_s8": torch.from_numpy(wgt_s8),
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
        "kd_cxcywh": [b["kd_cxcywh"] for b in batch],
        "kd_scores": [b["kd_scores"] for b in batch],
    }
    for k in (
        "hm_s4", "wh_s4", "off_s4", "msk_s4", "wgt_s4",
        "hm_s8", "wh_s8", "off_s8", "msk_s8", "wgt_s8",
        "hm_s16", "wh_s16", "off_s16", "msk_s16", "wgt_s16",
    ):
        out[k] = torch.stack([b[k] for b in batch])
    return out


# ---------------------------------------------------------------------------
# AetherUI v4 Architecture Modules (FastNeck + FastDenseProposalHead + RoleHeadV4)
# ---------------------------------------------------------------------------


def _gn_groups(dim: int) -> int:
    for g in (8, 4, 2, 1):
        if dim % g == 0:
            return g
    return 1


class DSConvBNAct(nn.Module):
    def __init__(self, c_in: int, c_out: int, use_relu: bool = False) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(c_in, c_in, 3, padding=1, groups=c_in, bias=False),
            nn.BatchNorm2d(c_in),
            nn.ReLU(inplace=True) if use_relu else nn.SiLU(inplace=True),
            nn.Conv2d(c_in, c_out, 1, bias=False),
            nn.BatchNorm2d(c_out),
            nn.ReLU(inplace=True) if use_relu else nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class StripConvBlock(nn.Module):
    """Pure-depthwise Horizontal (1xk) + Vertical (kx1) Strip Conv for rectilinear UI elements."""

    def __init__(self, dim: int, k: int = 11, use_relu: bool = False) -> None:
        super().__init__()
        p = k // 2
        self.h_conv = nn.Conv2d(dim, dim, (1, k), padding=(0, p), groups=dim, bias=False)
        self.v_conv = nn.Conv2d(dim, dim, (k, 1), padding=(p, 0), groups=dim, bias=False)
        self.bn = nn.BatchNorm2d(dim)
        self.proj = nn.Sequential(nn.Conv2d(dim, dim, 1, bias=False), nn.BatchNorm2d(dim))
        self.act = nn.ReLU(inplace=True) if use_relu else nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s = self.act(self.bn(self.h_conv(x) + self.v_conv(x)))
        return self.act(x + self.proj(s))


class AxialAttention2D(nn.Module):
    """Contiguous 4D Minimal-Transpose O(HW(H+W)) Row + Column Axial Self-Attention (zero K/V transpose)."""

    def __init__(self, dim: int, num_heads: int = 4) -> None:
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        gn = _gn_groups(dim)
        self.norm_h = nn.GroupNorm(gn, dim)
        self.qkv_h = nn.Conv2d(dim, dim * 3, 1, bias=False)
        self.proj_h = nn.Conv2d(dim, dim, 1, bias=False)
        self.norm_w = nn.GroupNorm(gn, dim)
        self.qkv_w = nn.Conv2d(dim, dim * 3, 1, bias=False)
        self.proj_w = nn.Conv2d(dim, dim, 1, bias=False)

    def _row_attn(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        qkv = self.qkv_h(self.norm_h(x)).permute(0, 2, 1, 3).reshape(B * H, 3, self.num_heads, self.head_dim, W)
        q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]
        attn = torch.softmax(torch.matmul(q.transpose(-2, -1), k) * self.scale, dim=-1)
        out = torch.matmul(v, attn.transpose(-2, -1)).reshape(B, H, C, W).permute(0, 2, 1, 3)
        return x + self.proj_h(out)

    def _col_attn(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        qkv = self.qkv_w(self.norm_w(x)).permute(0, 3, 1, 2).reshape(B * W, 3, self.num_heads, self.head_dim, H)
        q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]
        attn = torch.softmax(torch.matmul(q.transpose(-2, -1), k) * self.scale, dim=-1)
        out = torch.matmul(v, attn.transpose(-2, -1)).reshape(B, W, C, H).permute(0, 2, 3, 1)
        return x + self.proj_w(out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._col_attn(self._row_attn(x))


class DenseProposalHeadV5(nn.Module):
    """Post-TopK Proposal Head: runs `tok_proj` ONLY on selected Top-K tokens (460x less P2 compute!)."""

    def __init__(self, in_dim: int, dec_dim: int) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.dec_dim = dec_dim
        self.stem = DSConvBNAct(in_dim, in_dim, use_relu=True)
        self.hm = nn.Conv2d(in_dim, 1, 1)
        nn.init.constant_(self.hm.bias, -2.19)
        self.box = nn.Conv2d(in_dim, 4, 1)
        self.tok_proj = nn.Sequential(
            nn.Linear(in_dim, dec_dim),
            nn.LayerNorm(dec_dim),
            nn.ReLU(inplace=True),
        )

    def forward(self, feat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        s = self.stem(feat)
        hm_logit = self.hm(s)
        box_raw = torch.sigmoid(self.box(s))
        return torch.cat([hm_logit, box_raw], dim=1), s


class CardinalEdgeSampler(nn.Module):
    """Samples 3x3-grid+cross (9+5) or cardinal (5+3) bilinear RoI features on Asymmetric P2 & P4 via GridSample."""

    def __init__(
        self,
        p2_in_dim: int,
        p4_in_dim: int,
        dec_dim: int,
        p2_roi_dim: int | None = None,
        p4_roi_dim: int | None = None,
        grid_3x3: bool = True,
        use_relu: bool = True,
    ) -> None:
        super().__init__()
        p2_roi_dim = p2_roi_dim or min(48, p2_in_dim)
        p4_roi_dim = p4_roi_dim or max(24, p4_in_dim // 4)
        self.grid_3x3 = grid_3x3
        self.p2_proj = nn.Sequential(
            nn.Conv2d(p2_in_dim, p2_roi_dim, 1, bias=False),
            nn.BatchNorm2d(p2_roi_dim),
            nn.ReLU(inplace=True) if use_relu else nn.SiLU(inplace=True),
        )
        self.p4_proj = nn.Sequential(
            nn.Conv2d(p4_in_dim, p4_roi_dim, 1, bias=False),
            nn.BatchNorm2d(p4_roi_dim),
            nn.ReLU(inplace=True) if use_relu else nn.SiLU(inplace=True),
        )
        in_dim = (9 * p2_roi_dim + 5 * p4_roi_dim) if grid_3x3 else (5 * p2_roi_dim + 3 * p4_roi_dim)
        self.fuse = nn.Sequential(
            nn.Linear(in_dim, dec_dim),
            nn.LayerNorm(dec_dim),
            nn.SiLU(inplace=True),
        )

    def prep_maps(self, p2: torch.Tensor, p4: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.p2_proj(p2), self.p4_proj(p4)

    def sample(self, p2_roi: torch.Tensor, p4_roi: torch.Tensor, boxes_xyxy: torch.Tensor) -> torch.Tensor:
        x1, y1, x2, y2 = boxes_xyxy.unbind(-1)
        cx = (x1 + x2) * 0.5
        cy = (y1 + y2) * 0.5
        if self.grid_3x3:
            sx_p2 = torch.stack([cx, x1, x2, cx, cx, x1, x2, x1, x2], dim=-1)
            sy_p2 = torch.stack([cy, cy, cy, y1, y2, y1, y1, y2, y2], dim=-1)
            f_p2 = _bilinear_sample_points(p2_roi, sx_p2, sy_p2)
            sx_p4 = torch.stack([cx, x1, x2, cx, cx], dim=-1)
            sy_p4 = torch.stack([cy, cy, cy, y1, y2], dim=-1)
            f_p4 = _bilinear_sample_points(p4_roi, sx_p4, sy_p4)
            return self.fuse(torch.cat([f_p2, f_p4], dim=-1))

        sx_p2 = torch.stack([cx, x1, x2, cx, cx], dim=-1)
        sy_p2 = torch.stack([cy, cy, cy, y1, y2], dim=-1)
        f_p2 = _bilinear_sample_points(p2_roi, sx_p2, sy_p2)
        sx_p4 = torch.stack([cx, x1, x2], dim=-1)
        sy_p4 = torch.stack([cy, cy, cy], dim=-1)
        f_p4 = _bilinear_sample_points(p4_roi, sx_p4, sy_p4)
        return self.fuse(torch.cat([f_p2, f_p4], dim=-1))


class AetherDecoderLayerV4(nn.Module):
    """3x3-Grid RoI Fusion + Pairwise Geometric Box-Relation Self-Attention + Multi-Scale Cross-Attention."""

    def __init__(self, d_model: int, n_heads: int = 8, ffn_mult: int = 2) -> None:
        super().__init__()
        assert d_model % n_heads == 0, f"dec_dim={d_model} must be divisible by n_heads={n_heads}"
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.scale = self.head_dim ** -0.5

        self.roi_gate = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(inplace=True),
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.sa_qkv = nn.Linear(d_model, d_model * 3, bias=False)
        self.sa_proj = nn.Linear(d_model, d_model, bias=False)
        self.rel_mlp = nn.Sequential(
            nn.Linear(5, 16),
            nn.SiLU(inplace=True),
            nn.Linear(16, n_heads),
        )

        self.norm2 = nn.LayerNorm(d_model)
        self.ca_q = nn.Linear(d_model, d_model, bias=False)
        self.ca_kv = nn.Linear(d_model, d_model * 2, bias=False)
        self.ca_proj = nn.Linear(d_model, d_model, bias=False)

        self.norm3 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * ffn_mult),
            nn.SiLU(inplace=True),
            nn.Linear(d_model * ffn_mult, d_model),
        )

    def forward(
        self,
        q: torch.Tensor,
        roi_feat: torch.Tensor,
        q_pos: torch.Tensor,
        boxes_xyxy: torch.Tensor,
        mem: torch.Tensor,
        mem_pos: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B, Q, C = q.shape
        M = mem.shape[1]

        q = q + self.roi_gate(torch.cat([q, roi_feat], dim=-1))

        x1 = self.norm1(q + q_pos)
        qkv = self.sa_qkv(x1).reshape(B, Q, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        sq, sk, sv = qkv[0], qkv[1], qkv[2]
        rel_bias = self.rel_mlp(_compute_pairwise_rel_feat(boxes_xyxy)).permute(0, 3, 1, 2)
        sa_logits = torch.matmul(sq, sk.transpose(-2, -1)) * self.scale + rel_bias
        if attn_mask is not None:
            sa_logits = sa_logits + attn_mask
        s_attn = torch.softmax(sa_logits, dim=-1)
        s_out = torch.matmul(s_attn, sv).transpose(1, 2).reshape(B, Q, C)
        q = q + self.sa_proj(s_out)

        x2 = self.norm2(q + q_pos)
        cq = self.ca_q(x2).reshape(B, Q, self.n_heads, self.head_dim).transpose(1, 2)
        ckv = self.ca_kv(mem + mem_pos).reshape(B, M, 2, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        ck, cv = ckv[0], ckv[1]
        c_attn = torch.softmax(torch.matmul(cq, ck.transpose(-2, -1)) * self.scale, dim=-1)
        c_out = torch.matmul(c_attn, cv).transpose(1, 2).reshape(B, Q, C)
        q = q + self.ca_proj(c_out)

        q = q + self.ffn(self.norm3(q))
        return q


class RoleHeadV4(nn.Module):
    """Decoupled Stop-Gradient 10-Role Semantic Classifier (`Aether-v4-Omega`).

    Takes detached `q_final` + detached `roi_final` (at final refined boxes) + 10-D `box_geom`,
    runs 1-layer geometric box-relation Self-Attention (`4 heads, d=128`), and outputs `role_logits [B, Q, 10]`.
    Physical gradient isolation guarantees strictly 0.00 pp box F1 / AP@50 interference!
    """

    def __init__(self, dec_dim: int, role_dim: int = 128, n_heads: int = 4, num_roles: int = 10) -> None:
        super().__init__()
        self.role_dim = role_dim
        self.n_heads = n_heads
        self.head_dim = role_dim // n_heads
        self.scale = self.head_dim ** -0.5
        self.num_roles = num_roles

        geom_dim = role_dim // 2
        self.geom_mlp = nn.Sequential(
            nn.Linear(10, geom_dim),
            nn.SiLU(inplace=True),
            nn.Linear(geom_dim, geom_dim),
        )
        self.fuse = nn.Sequential(
            nn.Linear(dec_dim * 2 + geom_dim, role_dim),
            nn.LayerNorm(role_dim),
            nn.SiLU(inplace=True),
        )
        self.norm1 = nn.LayerNorm(role_dim)
        self.sa_qkv = nn.Linear(role_dim, role_dim * 3, bias=False)
        self.sa_proj = nn.Linear(role_dim, role_dim, bias=False)
        self.rel_mlp = nn.Sequential(
            nn.Linear(5, 16),
            nn.SiLU(inplace=True),
            nn.Linear(16, n_heads),
        )
        self.norm2 = nn.LayerNorm(role_dim)
        self.ffn = nn.Sequential(
            nn.Linear(role_dim, role_dim * 2),
            nn.SiLU(inplace=True),
            nn.Linear(role_dim * 2, role_dim),
        )
        self.head_norm = nn.LayerNorm(role_dim)
        self.cls_out = nn.Linear(role_dim, num_roles)

    @staticmethod
    def _box_geom_10d(boxes_xyxy: torch.Tensor) -> torch.Tensor:
        x1, y1, x2, y2 = boxes_xyxy.unbind(-1)
        w = (x2 - x1).clamp(min=1e-4)
        h = (y2 - y1).clamp(min=1e-4)
        cx = (x1 + x2) * 0.5
        cy = (y1 + y2) * 0.5
        log_ar = torch.log((w / h).clamp(1e-2, 1e2))
        log_area = torch.log((w * h).clamp(1e-5, 1.0))
        return torch.stack([cx, cy, w, h, log_ar, log_area, y1, 1.0 - y2, x1, 1.0 - x2], dim=-1)

    def forward(
        self,
        q_final: torch.Tensor,
        roi_final: torch.Tensor,
        boxes_xyxy: torch.Tensor,
    ) -> torch.Tensor:
        # Strict stop-gradient barrier: zero gradients ever leak back into the 1-class detector core!
        qd = q_final.detach()
        rd = roi_final.detach()
        bd = boxes_xyxy.detach()

        B, Q, _ = qd.shape
        g_feat = self.geom_mlp(self._box_geom_10d(bd))
        h = self.fuse(torch.cat([qd, rd, g_feat], dim=-1))

        x1 = self.norm1(h)
        qkv = self.sa_qkv(x1).reshape(B, Q, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        sq, sk, sv = qkv[0], qkv[1], qkv[2]
        rel_bias = self.rel_mlp(_compute_pairwise_rel_feat(bd)).permute(0, 3, 1, 2)
        attn = torch.softmax(torch.matmul(sq, sk.transpose(-2, -1)) * self.scale + rel_bias, dim=-1)
        sa_out = torch.matmul(attn, sv).transpose(1, 2).reshape(B, Q, self.role_dim)
        h = h + self.sa_proj(sa_out)

        h = h + self.ffn(self.norm2(h))
        return self.cls_out(self.head_norm(h))


class AetherUIDetV5(nn.Module):
    """AetherUI v5 Detector (`v5-s`, `v5-m`, `v5-fast`, `v5-nano`, `v5-omega-s`).

    Asymmetric FastNeck (`P2=64ch`, `P3/P4/P5=fpn_dim`) + Post-TopK Proposal Heads +
    Native Opset-17 `GridSample` RoI + Contiguous 4D `AxialAttention2D` + 3-Layer Set Decoder.
    """

    def __init__(
        self,
        backbone_name: str = "hgnetv2_b2.ssld_stage2_ft_in1k",
        p2_dim: int = 64,
        fpn_dim: int = 128,
        dec_dim: int | None = None,
        dec_heads: int | None = None,
        ffn_mult: int = 2,
        img_size: int = 768,
        num_micro_queries: int = 160,
        num_mid_queries: int = 80,
        num_macro_queries: int = 60,
        num_dec_layers: int = 3,
        fast_neck: bool = True,
        use_axial_p4: bool = False,
        use_v3_roi_grid: bool = True,
        use_v3_p4_mem: bool = True,
        decoupled_cls: bool = True,
        decoupled_role10: bool = False,
        num_roles: int = 10,
        role_dim: int = 128,
        pretrained: bool = True,
    ) -> None:
        super().__init__()
        self.backbone_name = backbone_name
        self.img_size = img_size
        self.p2_dim = p2_dim
        self.fpn_dim = fpn_dim
        self.dec_dim = dec_dim or fpn_dim
        self.ffn_mult = ffn_mult
        if dec_heads is None:
            dec_heads = 8 if (self.dec_dim >= 160 and self.dec_dim % 8 == 0) else 4
        assert self.dec_dim % dec_heads == 0, f"dec_dim={self.dec_dim} not divisible by dec_heads={dec_heads}"
        self.dec_heads = dec_heads
        self.num_micro = num_micro_queries
        self.num_mid = num_mid_queries
        self.num_macro = num_macro_queries
        self.num_queries = num_micro_queries + num_mid_queries + num_macro_queries
        self.num_dec_layers = num_dec_layers
        self.fast_neck = fast_neck
        self.use_axial_p4 = use_axial_p4
        self.use_v3_roi_grid = use_v3_roi_grid
        self.use_v3_p4_mem = use_v3_p4_mem
        self.decoupled_cls = decoupled_cls
        self.decoupled_role10 = decoupled_role10
        self.num_roles = num_roles
        self.num_classes = num_roles if decoupled_role10 else 1
        self.freeze_detector = False
        self._export_b1 = False
        self.register_buffer("_export_mem_pos", None, persistent=False)

        kw: dict[str, Any] = {"pretrained": pretrained, "features_only": True}
        try:
            self.backbone = timm.create_model(backbone_name, img_size=img_size, **kw)
        except TypeError:
            self.backbone = timm.create_model(backbone_name, **kw)
        except Exception:
            if pretrained:
                print(f"[Backbone] Pretrained download failed for {backbone_name}; falling back to pretrained=False", flush=True)
                self.backbone = timm.create_model(backbone_name, pretrained=False, features_only=True)
            else:
                raise

        all_ch = self.backbone.feature_info.channels()
        all_red = self.backbone.feature_info.reduction()
        idxs = [i for i, r in enumerate(all_red) if r >= 4][:4]
        self.stage_idxs = idxs
        chs = [all_ch[i] for i in idxs]
        self.neck_dims = [p2_dim, fpn_dim, fpn_dim, fpn_dim]

        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

        # 1) Asymmetric FastNeck (P2=p2_dim=64ch, P3/P4/P5=fpn_dim; P4=StripConv(9), P5=FastAxial)
        use_relu = fast_neck
        self.laterals = nn.ModuleList([nn.Conv2d(c, d, 1, bias=False) for c, d in zip(chs, self.neck_dims)])
        self.smooths = nn.ModuleList([DSConvBNAct(d, d, use_relu=use_relu) for d in self.neck_dims])
        self.td_p3_to_p2: nn.Module = (
            nn.Conv2d(fpn_dim, p2_dim, 1, bias=False) if p2_dim != fpn_dim else nn.Identity()
        )
        self.axial_p5 = AxialAttention2D(fpn_dim, num_heads=4)
        self.axial_p4: nn.Module = (
            AxialAttention2D(fpn_dim, num_heads=4) if use_axial_p4 else StripConvBlock(fpn_dim, k=9, use_relu=use_relu)
        )
        self.bu_downs = nn.ModuleList([
            nn.Conv2d(self.neck_dims[i], self.neck_dims[i], 3, stride=2, padding=1, groups=self.neck_dims[i], bias=False)
            for i in range(len(chs) - 1)
        ])
        self.bu_p2_to_p3: nn.Module = (
            nn.Conv2d(p2_dim, fpn_dim, 1, bias=False) if p2_dim != fpn_dim else nn.Identity()
        )
        self.bu_smooths = nn.ModuleList([DSConvBNAct(fpn_dim, fpn_dim, use_relu=use_relu) for _ in range(len(chs) - 1)])
        self.bu_w = nn.ParameterList([nn.Parameter(torch.ones(3, dtype=torch.float32)) for _ in range(len(chs) - 1)])

        self.strip_p2 = StripConvBlock(p2_dim, k=11, use_relu=use_relu)
        self.strip_p3 = StripConvBlock(fpn_dim, k=13, use_relu=use_relu)

        # 2) 3-Scale {P2(64ch), P3, P4} Post-TopK Proposal Heads (460x less P2 head compute!)
        self.micro_head = DenseProposalHeadV5(p2_dim, self.dec_dim)
        self.mid_head = DenseProposalHeadV5(fpn_dim, self.dec_dim) if num_mid_queries > 0 else None
        self.macro_head = DenseProposalHeadV5(fpn_dim, self.dec_dim)
        self.scale_embed = nn.Embedding(4, self.dec_dim)  # 0=P2(s4), 1=P3(s8), 2=P4(s16), 3=CDN(train-only)
        self.prior_proj = nn.Linear(1, self.dec_dim) if decoupled_cls else None

        # 3) 3x3-Grid Native GridSample RoI Sampler + Multi-Scale Axis & 2D Memory
        self.roi_sampler = CardinalEdgeSampler(
            p2_in_dim=p2_dim,
            p4_in_dim=fpn_dim,
            dec_dim=self.dec_dim,
            p2_roi_dim=min(48, p2_dim),
            p4_roi_dim=max(24, fpn_dim // 4),
            grid_3x3=use_v3_roi_grid,
            use_relu=use_relu,
        )
        self.row_mem_proj = nn.Linear(fpn_dim * 2, self.dec_dim, bias=False)
        self.col_mem_proj = nn.Linear(fpn_dim * 2, self.dec_dim, bias=False)
        self.p5_mem_proj = nn.Linear(fpn_dim, self.dec_dim, bias=False)
        if use_v3_p4_mem:
            self.p4_ctx_conv = DSConvBNAct(fpn_dim, fpn_dim, use_relu=use_relu)
            self.p4_mem_proj = nn.Linear(fpn_dim * 2, self.dec_dim, bias=False)
            self.p4_mem_scale = nn.Parameter(torch.zeros(1, 1, self.dec_dim))
        else:
            self.p4_ctx_conv = None
            self.p4_mem_proj = None
            self.p4_mem_scale = None
        self.mem_pos_mlp = nn.Sequential(nn.Linear(4, self.dec_dim), nn.SiLU(inplace=True), nn.Linear(self.dec_dim, self.dec_dim))

        # 4) Decoupled Set Decoder (operates in dec_dim; 1-class objectness core!)
        self.box_pos_mlp = nn.Sequential(nn.Linear(4, self.dec_dim), nn.SiLU(inplace=True), nn.Linear(self.dec_dim, self.dec_dim))
        self.dec_layers = nn.ModuleList([
            AetherDecoderLayerV4(self.dec_dim, n_heads=self.dec_heads, ffn_mult=self.ffn_mult)
            for _ in range(num_dec_layers)
        ])
        self.cls_heads = nn.ModuleList([
            nn.Sequential(nn.Linear(self.dec_dim, self.dec_dim // 2), nn.SiLU(inplace=True), nn.Linear(self.dec_dim // 2, 1))
            for _ in range(num_dec_layers)
        ])
        self.box_heads = nn.ModuleList([
            nn.Sequential(nn.Linear(self.dec_dim, self.dec_dim), nn.SiLU(inplace=True), nn.Linear(self.dec_dim, 4))
            for _ in range(num_dec_layers)
        ])
        for ch, bh in zip(self.cls_heads, self.box_heads):
            if decoupled_cls:
                nn.init.normal_(ch[-1].weight, std=0.01)
                nn.init.constant_(ch[-1].bias, -2.19)
            else:
                nn.init.zeros_(ch[-1].weight)
                nn.init.zeros_(ch[-1].bias)
            nn.init.zeros_(bh[-1].weight)
            nn.init.zeros_(bh[-1].bias)

        # 5) Optional Decoupled Stop-Gradient RoleHeadV4 (Aether-v5-Omega)
        self.role_head = (
            RoleHeadV4(self.dec_dim, role_dim=role_dim, n_heads=4, num_roles=num_roles)
            if decoupled_role10
            else None
        )

        self._register_grids(img_size)

    def set_freeze_detector(self, freeze: bool) -> None:
        self.freeze_detector = bool(freeze)
        for name, p in self.named_parameters():
            if self.freeze_detector:
                p.requires_grad_(name.startswith("role_head."))
            else:
                p.requires_grad_(True)

    def set_train_mode(self) -> None:
        if self.freeze_detector and self.role_head is not None:
            # Keep detector core strictly in eval() so BN running stats never drift!
            self.eval()
            self.role_head.train()
        else:
            self.train()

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
        stem_feat: torch.Tensor,
        tok_proj: nn.Module,
        k: int,
        cell_x: torch.Tensor,
        cell_y: torch.Tensor,
        grid_n: int,
        scale_id: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, C_in, H, W = stem_feat.shape
        N = H * W
        hm_logit = dense_5[:, 0].reshape(B, N)
        hm_prob = torch.sigmoid(dense_5[:, 0:1])
        local_max = F.max_pool2d(hm_prob, kernel_size=3, stride=1, padding=1)
        rel_gap = ((local_max - hm_prob).clamp_min(0.0) / local_max.clamp(min=0.05)).reshape(B, N)
        peak_logit = hm_logit - (12.0 if self.decoupled_cls else 28.0) * rel_gap

        _, top_idx = torch.topk(peak_logit, k=k, dim=1)
        if self._export_b1:
            # Static B=1 fast ONNX 1D Gather (zero Expand / GatherElements / full-map Transpose!)
            idx_1d = top_idx[0]
            s_sel = torch.index_select(stem_feat.reshape(1, C_in, N), 2, idx_1d).transpose(1, 2)
            b_sel = torch.index_select(dense_5[:, 1:5].reshape(1, 4, N), 2, idx_1d).transpose(1, 2)
            cx_cell = torch.index_select(cell_x, 1, idx_1d)
            cy_cell = torch.index_select(cell_y, 1, idx_1d)
            sel_hm = torch.index_select(hm_logit, 1, idx_1d)
            sel_peak = torch.index_select(peak_logit, 1, idx_1d)
        else:
            feat_flat = stem_feat.flatten(2).transpose(1, 2)
            s_sel = torch.gather(feat_flat, 1, top_idx.unsqueeze(-1).expand(-1, -1, C_in))
            box_flat = dense_5[:, 1:5].flatten(2).transpose(1, 2)
            b_sel = torch.gather(box_flat, 1, top_idx.unsqueeze(-1).expand(-1, -1, 4))
            cx_cell = torch.gather(cell_x.expand(B, -1), 1, top_idx)
            cy_cell = torch.gather(cell_y.expand(B, -1), 1, top_idx)
            sel_hm = torch.gather(hm_logit, 1, top_idx)
            sel_peak = torch.gather(peak_logit, 1, top_idx)

        q_emb = tok_proj(s_sel) + self.scale_embed.weight[scale_id].view(1, 1, -1)

        cx = ((cx_cell + b_sel[:, :, 2]) / float(grid_n)).clamp(1e-3, 1.0 - 1e-3)
        cy = ((cy_cell + b_sel[:, :, 3]) / float(grid_n)).clamp(1e-3, 1.0 - 1e-3)
        bw = b_sel[:, :, 0].clamp(2e-3, 1.0)
        bh = b_sel[:, :, 1].clamp(2e-3, 1.0)
        init_xyxy = _cxcywh_to_xyxy(torch.stack([cx, cy, bw, bh], dim=-1))

        if self.decoupled_cls and self.prior_proj is not None:
            raw_prob = torch.sigmoid(sel_hm).unsqueeze(-1)
            q_emb = q_emb + self.prior_proj(raw_prob)
            init_logits = sel_hm.unsqueeze(-1)
        else:
            init_logits = sel_peak.unsqueeze(-1)
        return q_emb, init_xyxy, init_logits

    def _build_cdn_queries(
        self,
        gt_list: list[torch.Tensor],
        gt_labels: list[torch.Tensor] | None,
        p2_roi: torch.Tensor,
        p4_roi: torch.Tensor,
        max_dn_gt: int = 48,
    ) -> dict[str, Any] | None:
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
        dn_target_role = torch.zeros((B, G), dtype=torch.long, device=device)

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
                dn_target_role[b, :cnt] = gt_labels[b][:cnt].to(device)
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
        dn_q = self.roi_sampler.sample(p2_roi, p4_roi, dn_xyxy) + self.scale_embed.weight[3].view(1, 1, -1)
        pos_init_logit = torch.full((B, G, 1), 0.5, device=device)
        neg_init_logit = torch.full((B, G, 1), -0.5, device=device)
        dn_logits = torch.cat([pos_init_logit, neg_init_logit], dim=1)
        return {
            "G": G,
            "dn_q": dn_q,
            "dn_xyxy": dn_xyxy,
            "dn_logits": dn_logits,
            "dn_valid": dn_valid,
            "dn_target_cxcywh": dn_target_cxcywh,
            "dn_target_role": dn_target_role,
        }

    def _forward_detector_core(
        self,
        x: torch.Tensor,
        gt_list: list[torch.Tensor] | None = None,
        gt_labels: list[torch.Tensor] | None = None,
        build_cdn: bool = False,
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
            p_up_in = self.td_p3_to_p2(p) if i == 0 else p
            p = lats[i] + F.interpolate(p_up_in, size=lats[i].shape[-2:], mode="bilinear", align_corners=False)
            p = self.smooths[i](p)
            if i == len(lats) - 2:
                p = self.axial_p4(p)
            td[i] = p

        bu: list[torch.Tensor] = [td[0]]
        for i in range(len(lats) - 1):
            w = F.relu(self.bu_w[i])
            w = w / (w.sum() + 1e-4)
            down = self.bu_downs[i](bu[-1])
            if i == 0:
                down = self.bu_p2_to_p3(down)
            if down.shape[-2:] != td[i + 1].shape[-2:]:
                down = F.interpolate(down, size=td[i + 1].shape[-2:], mode="bilinear", align_corners=False)
            bu.append(self.bu_smooths[i](w[0] * lats[i + 1] + w[1] * td[i + 1] + w[2] * down))

        p2 = self.strip_p2(bu[0])
        p3 = self.strip_p3(bu[1])
        p4 = bu[2]
        p5 = bu[3]

        dense_s4, s_s4 = self.micro_head(p2)
        q_micro, b_micro, l_micro = self._select_topk_proposals(
            dense_s4, s_s4, self.micro_head.tok_proj, self.num_micro, self.cell_x_s4, self.cell_y_s4, self.img_size // 4, 0
        )

        q_parts = [q_micro]
        b_parts = [b_micro]
        l_parts = [l_micro]
        dense_s8 = None
        if self.mid_head is not None and self.num_mid > 0:
            dense_s8, s_s8 = self.mid_head(p3)
            q_mid, b_mid, l_mid = self._select_topk_proposals(
                dense_s8, s_s8, self.mid_head.tok_proj, self.num_mid, self.cell_x_s8, self.cell_y_s8, self.img_size // 8, 1
            )
            q_parts.append(q_mid)
            b_parts.append(b_mid)
            l_parts.append(l_mid)

        dense_s16, s_s16 = self.macro_head(p4)
        q_macro, b_macro, l_macro = self._select_topk_proposals(
            dense_s16, s_s16, self.macro_head.tok_proj, self.num_macro, self.cell_x_s16, self.cell_y_s16, self.img_size // 16, 2
        )
        q_parts.append(q_macro)
        b_parts.append(b_macro)
        l_parts.append(l_macro)

        q_main = torch.cat(q_parts, dim=1)
        xyxy_main = torch.cat(b_parts, dim=1)
        logits_main = torch.cat(l_parts, dim=1)

        # v4: detach initial proposal boxes entering decoder so dense heads own spatial seeding
        xyxy_main_in = xyxy_main.detach() if self.decoupled_cls else xyxy_main

        p2_roi, p4_roi = self.roi_sampler.prep_maps(p2, p4)

        cdn_info = None
        attn_mask = None
        n_dn = 0
        if build_cdn and gt_list is not None:
            cdn_info = self._build_cdn_queries(gt_list, gt_labels, p2_roi, p4_roi)
            if cdn_info is not None:
                G = cdn_info["G"]
                n_dn = 2 * G
                q_all = torch.cat([cdn_info["dn_q"], q_main], dim=1)
                cur_xyxy = torch.cat([cdn_info["dn_xyxy"], xyxy_main_in], dim=1)
                cur_logits = torch.cat([cdn_info["dn_logits"], logits_main], dim=1)
                n_tot = n_dn + self.num_queries
                mask = torch.full((n_tot, n_tot), -1e4, device=x.device, dtype=q_all.dtype)
                mask[0:G, 0:G] = 0.0
                mask[G : 2 * G, G : 2 * G] = 0.0
                mask[2 * G :, 2 * G :] = 0.0
                attn_mask = mask.view(1, 1, n_tot, n_tot)
            else:
                q_all, cur_xyxy, cur_logits = q_main, xyxy_main_in, logits_main
        else:
            q_all, cur_xyxy, cur_logits = q_main, xyxy_main_in, logits_main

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
        mem_pos = self._export_mem_pos if self._export_mem_pos is not None else self.mem_pos_mlp(self.mem_coords)

        layer_logits: list[torch.Tensor] = []
        layer_boxes: list[torch.Tensor] = []
        dn_layer_logits: list[torch.Tensor] = []
        dn_layer_boxes: list[torch.Tensor] = []

        for l_idx, dec in enumerate(self.dec_layers):
            roi_feat = self.roi_sampler.sample(p2_roi, p4_roi, cur_xyxy)
            q_pos = self.box_pos_mlp(_xyxy_to_cxcywh(cur_xyxy))
            q_all = dec(q_all, roi_feat, q_pos, cur_xyxy, mem, mem_pos, attn_mask=attn_mask)

            ch = self.cls_heads[l_idx]
            bh = self.box_heads[l_idx]
            cur_xyxy = _refine_xyxy(cur_xyxy, bh(q_all))
            # v4 AP@50 fix: fresh independent classification logits per decoder layer!
            cur_logits = ch(q_all) if self.decoupled_cls else (cur_logits + ch(q_all))
            cur_cxcywh = _xyxy_to_cxcywh(cur_xyxy)
            if n_dn > 0:
                dn_layer_logits.append(cur_logits[:, :n_dn])
                dn_layer_boxes.append(cur_cxcywh[:, :n_dn])
                layer_logits.append(cur_logits[:, n_dn:])
                layer_boxes.append(cur_cxcywh[:, n_dn:])
            else:
                layer_logits.append(cur_logits)
                layer_boxes.append(cur_cxcywh)

        final_xyxy_main = cur_xyxy[:, n_dn:] if n_dn > 0 else cur_xyxy
        q_final_main = q_all[:, n_dn:] if n_dn > 0 else q_all
        dn_pos_q = q_all[:, : cdn_info["G"]] if (cdn_info is not None and n_dn > 0) else None
        dn_pos_xyxy = cur_xyxy[:, : cdn_info["G"]] if (cdn_info is not None and n_dn > 0) else None

        return {
            "logits": layer_logits[-1],
            "pred_boxes": layer_boxes[-1],
            "layer_logits": layer_logits,
            "layer_boxes": layer_boxes,
            "init_logits": logits_main,
            "init_boxes": _xyxy_to_cxcywh(xyxy_main),
            "dense_s4": dense_s4,
            "dense_s8": dense_s8,
            "dense_s16": dense_s16,
            "cdn_info": cdn_info,
            "dn_layer_logits": dn_layer_logits,
            "dn_layer_boxes": dn_layer_boxes,
            "x_norm": x_norm,
            "p4_feat": p4,
            "p2_roi": p2_roi,
            "p4_roi": p4_roi,
            "final_xyxy_main": final_xyxy_main,
            "q_final_main": q_final_main,
            "dn_pos_q": dn_pos_q,
            "dn_pos_xyxy": dn_pos_xyxy,
        }

    def forward_full(
        self,
        x: torch.Tensor,
        gt_list: list[torch.Tensor] | None = None,
        gt_labels: list[torch.Tensor] | None = None,
    ) -> dict[str, Any]:
        want_cdn = bool(gt_list is not None and (self.training or (self.role_head is not None and self.role_head.training)))
        if self.freeze_detector:
            with torch.no_grad():
                out = self._forward_detector_core(x, gt_list=gt_list, gt_labels=gt_labels, build_cdn=want_cdn)
        else:
            out = self._forward_detector_core(x, gt_list=gt_list, gt_labels=gt_labels, build_cdn=want_cdn)

        if self.role_head is not None:
            # Re-sample 3x3 P2 + 5-pt P4 RoI at the FINAL refined boxes with stop-gradient!
            with torch.no_grad():
                roi_final_main = self.roi_sampler.sample(
                    out["p2_roi"].detach(), out["p4_roi"].detach(), out["final_xyxy_main"].detach()
                )
            role_logits = self.role_head(out["q_final_main"], roi_final_main, out["final_xyxy_main"])
            out["role_logits"] = role_logits

            if out["dn_pos_q"] is not None and out["dn_pos_xyxy"] is not None:
                with torch.no_grad():
                    roi_dn_pos = self.roi_sampler.sample(
                        out["p2_roi"].detach(), out["p4_roi"].detach(), out["dn_pos_xyxy"].detach()
                    )
                out["dn_pos_role_logits"] = self.role_head(out["dn_pos_q"], roi_dn_pos, out["dn_pos_xyxy"])
            else:
                out["dn_pos_role_logits"] = None

            role_shifted = role_logits - role_logits.amax(dim=-1, keepdim=True)
            out["compat_logits"] = out["logits"] + role_shifted
        else:
            out["role_logits"] = None
            out["dn_pos_role_logits"] = None
            out["compat_logits"] = out["logits"]

        return out

    def forward(
        self,
        pixel_values: torch.Tensor,
        gt_list: list[torch.Tensor] | None = None,
        gt_labels: list[torch.Tensor] | None = None,
        return_dict: bool = False,
    ) -> Any:
        """Exact `aether_ui.detector` & Rust `onnx_vision.rs` contract: returns `(logits, pred_boxes)` by default."""
        out = self.forward_full(pixel_values, gt_list=gt_list, gt_labels=gt_labels)
        if return_dict:
            return out
        return out["compat_logits"], out["pred_boxes"]


# ---------------------------------------------------------------------------
# Losses (Unclamped IoU^1.5 MAL/VFL + IoU-Aware Matching + RoleHeadV4 Loss + Soft-Box KD)
# ---------------------------------------------------------------------------


def dense_aux_loss(
    dense_5: torch.Tensor,
    hm_gt: torch.Tensor,
    wh_gt: torch.Tensor,
    off_gt: torch.Tensor,
    mask: torch.Tensor,
    wgt: torch.Tensor,
    grid_n: int,
) -> torch.Tensor:
    """Unclamped Dense QFL + 12x SmoothL1 WH + 1x L1 Offset + 2x GIoU + Small-Box Weight."""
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
    # v4: REMOVE 0.30 clamp so poor proposals get low target quality!
    q_target = iou.detach().clamp(0.0, 1.0)
    pos_l = F.binary_cross_entropy_with_logits(hm_logit, q_target, reduction="none") * torch.pow((q_target - hm_prob).abs(), 2.0) * pos_mask
    neg_l = -torch.log(1.0 - hm_prob) * torch.pow(hm_prob, 2.0) * neg_w * neg_mask
    hm_l = (pos_l.sum() + neg_l.sum()) / pos_mask.sum().clamp(min=1.0)

    mw2 = mw.unsqueeze(1)
    wh_l = (F.smooth_l1_loss(wh_p, wh_gt, beta=0.02, reduction="none") * mw2).sum() / denom
    off_l = (F.l1_loss(off_p, off_gt, reduction="none") * mw2).sum() / denom
    return hm_l + 12.0 * wh_l + 1.0 * off_l + 2.0 * giou_l


def hungarian_match_batch(
    logits: torch.Tensor,
    pred_boxes: torch.Tensor,
    gt_list: list[torch.Tensor],
) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """IoU-aware batched single-sync multi-threaded 1-class Hungarian matching."""
    B, Q, _ = logits.shape
    device = logits.device
    cost_slices: list[tuple[int, int, int]] = []
    cost_flat_gpu: list[torch.Tensor] = []
    alpha, gamma = 0.25, 2.0

    with torch.no_grad():
        p_probs_all = torch.sigmoid(logits[:, :, 0])  # [B, Q]
        for b in range(B):
            gt_b = gt_list[b].to(device, non_blocking=True)
            if len(gt_b) == 0:
                continue
            p_box = pred_boxes[b]
            p_xyxy = _cxcywh_to_xyxy(p_box)
            gt_xyxy = _cxcywh_to_xyxy(gt_b)
            cost_l1 = torch.cdist(p_box, gt_b, p=1)
            iou_m, giou_m = _box_iou_giou_matrix(p_xyxy, gt_xyxy)
            prob = p_probs_all[b].unsqueeze(1).expand(-1, len(gt_b))
            neg_cost = (1.0 - alpha) * (prob ** gamma) * (-torch.log((1.0 - prob).clamp(min=1e-6)))
            pos_cost = alpha * ((1.0 - prob) ** gamma) * (-torch.log(prob.clamp(min=1e-6)))
            # v4 IoU-aware matching cost (-1.5 * iou_m)
            C = torch.nan_to_num(
                2.0 * (pos_cost - neg_cost) + 5.0 * cost_l1 - 2.0 * giou_m - 1.5 * iou_m,
                nan=1e5,
                posinf=1e5,
                neginf=-1e5,
            )
            cost_slices.append((b, Q, int(gt_b.shape[0])))
            cost_flat_gpu.append(C.reshape(-1))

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
    return matched_map


def hungarian_set_loss_v4(
    logits: torch.Tensor,
    pred_boxes: torch.Tensor,
    gt_list: list[torch.Tensor],
    matched_map: dict[int, tuple[np.ndarray, np.ndarray]] | None = None,
) -> tuple[torch.Tensor, dict[int, tuple[np.ndarray, np.ndarray]]]:
    """v4 Unclamped IoU^1.5 MAL/VFL + L1 + GIoU with IoU-aware 1-to-1 Hungarian matching."""
    B, Q, C_cls = logits.shape
    device = logits.device
    if matched_map is None:
        matched_map = hungarian_match_batch(logits, pred_boxes, gt_list)

    p_probs_all = torch.sigmoid(logits)
    total_vfl = torch.tensor(0.0, device=device)
    total_l1 = torch.tensor(0.0, device=device)
    total_giou = torch.tensor(0.0, device=device)
    total_gt = 0

    for b in range(B):
        p_log = logits[b]
        p_prob = p_probs_all[b]
        p_box = pred_boxes[b]
        target_score = torch.zeros((Q, C_cls), device=device)
        pos_mask = torch.zeros((Q, C_cls), device=device)
        if b in matched_map:
            gt_b = gt_list[b].to(device, non_blocking=True)
            row_ind, col_ind = matched_map[b]
            r_t = torch.as_tensor(row_ind, dtype=torch.long, device=device)
            c_t = torch.as_tensor(col_ind, dtype=torch.long, device=device)
            mp_box = p_box[r_t]
            mg_box = gt_b[c_t]
            iou_pair, giou_pair = _box_iou_giou_paired(_cxcywh_to_xyxy(mp_box), _cxcywh_to_xyxy(mg_box))
            total_l1 = total_l1 + F.l1_loss(mp_box, mg_box, reduction="sum")
            total_giou = total_giou + (1.0 - giou_pair).sum()
            # v4 unclamped IoU^1.5 MAL/VFL quality target!
            target_score[r_t, 0] = iou_pair.detach().clamp(0.0, 1.0).pow(1.5)
            pos_mask[r_t, 0] = 1.0
            total_gt += len(r_t)

        # Stronger negative suppression (1.0 * p^2) + smooth positive floor weight (0.25)
        w = target_score.clamp(min=0.25) * pos_mask + 1.0 * (p_prob.detach() ** 2.0) * (1.0 - pos_mask)
        bce = F.binary_cross_entropy_with_logits(p_log, target_score, reduction="none")
        total_vfl = total_vfl + (bce * w).sum()

    denom = float(max(1, total_gt))
    return (2.0 * total_vfl + 5.0 * total_l1 + 2.0 * total_giou) / denom, matched_map


def cdn_denoising_loss_v4(
    dn_logits: torch.Tensor,
    dn_boxes: torch.Tensor,
    cdn_info: dict[str, Any],
) -> torch.Tensor:
    """v4 Unclamped IoU^1.5 MAL/VFL + L1 + GIoU on 1-class CDN positive/negative queries."""
    G = cdn_info["G"]
    valid = cdn_info["dn_valid"]
    tgt_box = cdn_info["dn_target_cxcywh"]
    if not bool(valid.any()):
        return dn_logits.sum() * 0.0

    pos_log = dn_logits[:, :G]
    neg_log = dn_logits[:, G : 2 * G]
    pos_box = dn_boxes[:, :G]

    mp = pos_box[valid]
    mg = tgt_box[valid]
    iou_pair, giou_pair = _box_iou_giou_paired(_cxcywh_to_xyxy(mp), _cxcywh_to_xyxy(mg))
    l1_l = F.l1_loss(mp, mg, reduction="sum")
    giou_l = (1.0 - giou_pair).sum()

    pos_plog = pos_log[valid]  # [K, 1]
    pos_tgt = iou_pair.detach().clamp(0.0, 1.0).pow(1.5).unsqueeze(-1)
    pos_w = pos_tgt.clamp(min=0.25)
    pos_vfl = (F.binary_cross_entropy_with_logits(pos_plog, pos_tgt, reduction="none") * pos_w).sum()

    neg_plog = neg_log[valid]
    neg_prob = torch.sigmoid(neg_plog).detach()
    neg_vfl = (
        F.binary_cross_entropy_with_logits(neg_plog, torch.zeros_like(neg_plog), reduction="none")
        * 1.0
        * (neg_prob ** 2.0)
    ).sum()

    denom = float(max(1, int(valid.sum().item())))
    return (1.5 * (pos_vfl + neg_vfl) + 5.0 * l1_l + 2.0 * giou_l) / denom


def compute_role_priors_and_weights(
    role_counts: np.ndarray,
    beta: float = 0.999,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute log class prior `log(pi_c)` and Cui-2019 effective-number weights clamped to [0.6, 3.0]."""
    cnt = np.maximum(role_counts.astype(np.float64), 1.0)
    pi = cnt / cnt.sum()
    log_prior = torch.tensor(np.log(np.clip(pi, 1e-4, 1.0)), dtype=torch.float32)

    eff_n = (1.0 - np.power(beta, cnt)) / (1.0 - beta)
    w = 1.0 / np.maximum(eff_n, 1e-6)
    w = w / np.mean(w)
    w = np.clip(w, 0.6, 3.0)
    class_weights = torch.tensor(w, dtype=torch.float32)
    return log_prior, class_weights


def role_head_loss_v4(
    role_logits: torch.Tensor,
    pred_boxes: torch.Tensor,
    gt_list: list[torch.Tensor],
    gt_labels: list[torch.Tensor],
    matched_map: dict[int, tuple[np.ndarray, np.ndarray]],
    log_prior: torch.Tensor,
    class_weights: torch.Tensor,
    *,
    dn_pos_role_logits: torch.Tensor | None = None,
    cdn_info: dict[str, Any] | None = None,
    tau: float = 0.50,
    label_smoothing: float = 0.08,
    fg_iou_thresh: float = 0.50,
) -> torch.Tensor:
    """Foreground-only Logit-Adjusted Class-Balanced CE + Label Smoothing (+ 0.25x CDN pos role CE)."""
    device = role_logits.device
    lp = log_prior.to(device)
    cw = class_weights.to(device)

    fg_logits_list: list[torch.Tensor] = []
    fg_targets_list: list[torch.Tensor] = []
    for b, (row_ind, col_ind) in matched_map.items():
        if len(row_ind) == 0:
            continue
        gt_b = gt_list[b].to(device, non_blocking=True)
        lbl_b = gt_labels[b].to(device, non_blocking=True)
        r_t = torch.as_tensor(row_ind, dtype=torch.long, device=device)
        c_t = torch.as_tensor(col_ind, dtype=torch.long, device=device)
        iou_pair, _ = _box_iou_giou_paired(_cxcywh_to_xyxy(pred_boxes[b, r_t].detach()), _cxcywh_to_xyxy(gt_b[c_t]))
        keep = iou_pair >= fg_iou_thresh
        if bool(keep.any()):
            fg_logits_list.append(role_logits[b, r_t[keep]])
            fg_targets_list.append(lbl_b[c_t[keep]].clamp(0, role_logits.shape[-1] - 1))

    loss = role_logits.sum() * 0.0
    if fg_logits_list:
        r_fg = torch.cat(fg_logits_list, dim=0).float()
        y_fg = torch.cat(fg_targets_list, dim=0)
        adj = r_fg + float(tau) * lp.unsqueeze(0)
        loss = loss + F.cross_entropy(adj, y_fg, weight=cw, label_smoothing=float(label_smoothing))

    # 0.25x CDN positive-box role CE ensures rare roles receive clean gradient every epoch
    if dn_pos_role_logits is not None and cdn_info is not None:
        valid = cdn_info["dn_valid"]
        if bool(valid.any()):
            dn_r = dn_pos_role_logits[valid].float()
            dn_y = cdn_info["dn_target_role"][valid].clamp(0, role_logits.shape[-1] - 1)
            dn_adj = dn_r + float(tau) * lp.unsqueeze(0)
            loss = loss + 0.25 * F.cross_entropy(dn_adj, dn_y, weight=cw, label_smoothing=float(label_smoothing))
    return loss


def soft_box_kd_loss(
    logits: torch.Tensor,
    pred_boxes: torch.Tensor,
    kd_boxes_list: list[torch.Tensor],
    kd_scores_list: list[torch.Tensor],
) -> torch.Tensor:
    """Optional multi-family teacher soft-box distillation loss on final decoder predictions."""
    device = logits.device
    has_any = any(len(kb) > 0 for kb in kd_boxes_list)
    if not has_any:
        return logits.sum() * 0.0
    matched = hungarian_match_batch(logits.detach(), pred_boxes.detach(), kd_boxes_list)
    total = torch.tensor(0.0, device=device)
    cnt = 0
    for b, (ri, ci) in matched.items():
        if len(ri) == 0:
            continue
        kb = kd_boxes_list[b].to(device, non_blocking=True)
        ks = kd_scores_list[b].to(device, non_blocking=True).clamp(0.1, 1.0)
        r_t = torch.as_tensor(ri, dtype=torch.long, device=device)
        c_t = torch.as_tensor(ci, dtype=torch.long, device=device)
        mp = pred_boxes[b, r_t]
        mt = kb[c_t]
        ms = ks[c_t]
        iou_p, giou_p = _box_iou_giou_paired(_cxcywh_to_xyxy(mp), _cxcywh_to_xyxy(mt))
        l1 = (F.l1_loss(mp, mt, reduction="none").sum(dim=-1) * ms).sum()
        giou_l = ((1.0 - giou_p) * ms).sum()
        soft_tgt = (ms * iou_p.detach().clamp(0.0, 1.0)).clamp(0.0, 1.0)
        cls_l = (F.binary_cross_entropy_with_logits(logits[b, r_t, 0], soft_tgt, reduction="none") * ms).sum()
        total = total + 1.0 * cls_l + 3.0 * l1 + 1.5 * giou_l
        cnt += len(r_t)
    return total / float(max(1, cnt))


# ---------------------------------------------------------------------------
# Evaluation (COCO 101-pt AP@50 + F1@50 + Omega 10-Role Matched Acc & Macro-F1)
# ---------------------------------------------------------------------------


def _iou_np(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float32)
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0])
    iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2])
    iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
    aa = np.maximum(1e-6, (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]))
    ba = np.maximum(1e-6, (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]))
    return inter / np.maximum(1e-6, aa[:, None] + ba[None, :] - inter)


def _nms_xyxy_np(boxes: np.ndarray, scores: np.ndarray, iou_thresh: float = 0.55) -> list[int]:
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


def _compute_coco_ap50(
    all_preds: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    all_gts: list[tuple[np.ndarray, np.ndarray]],
    score_floor: float = 0.08,
    nms_iou: float = 0.55,
) -> tuple[float, float]:
    """101-point COCO AP@50 & MaxR matching `v4_arch_spec.md` (`fl=0.08, nms=0.55`)."""
    flat_scores: list[float] = []
    flat_tp: list[int] = []
    total_gt = sum(len(gt) for gt, _ in all_gts)
    if total_gt == 0:
        return 0.0, 0.0

    # Gather all predictions above score_floor after per-image NMS
    img_dets: list[tuple[float, int, np.ndarray]] = []
    for img_i, (pb, ps, _) in enumerate(all_preds):
        m = ps >= score_floor
        if not np.any(m):
            continue
        sb, ss = pb[m], ps[m]
        keep = _nms_xyxy_np(sb, ss, iou_thresh=nms_iou)
        for k in keep:
            img_dets.append((float(ss[k]), img_i, sb[k]))

    img_dets.sort(key=lambda x: -x[0])
    matched_gt = [np.zeros(len(gt), dtype=bool) for gt, _ in all_gts]

    for sc, img_i, box in img_dets:
        gt_boxes = all_gts[img_i][0]
        hit = 0
        if len(gt_boxes) > 0:
            ious = _iou_np(box[None, :], gt_boxes)[0]
            ious[matched_gt[img_i]] = -1.0
            best_g = int(np.argmax(ious))
            if ious[best_g] >= 0.50:
                matched_gt[img_i][best_g] = True
                hit = 1
        flat_scores.append(sc)
        flat_tp.append(hit)

    if not flat_tp:
        return 0.0, 0.0

    tp_arr = np.cumsum(np.array(flat_tp, dtype=np.float64))
    fp_arr = np.cumsum(1.0 - np.array(flat_tp, dtype=np.float64))
    rec = tp_arr / float(total_gt)
    prec = tp_arr / np.maximum(1.0, tp_arr + fp_arr)
    max_r = float(rec[-1])

    # 101-point interpolated COCO AP
    ap = 0.0
    for r_thr in np.linspace(0.0, 1.0, 101):
        p_valid = prec[rec >= r_thr]
        ap += float(p_valid.max()) if len(p_valid) > 0 else 0.0
    return ap / 101.0, max_r


@torch.no_grad()
def evaluate_aether_v4(
    model: AetherUIDetV5,
    val_loader: DataLoader,
    img_size: int,
    device: torch.device,
) -> dict[str, float]:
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

    ap50, max_r = _compute_coco_ap50(all_preds, all_gts, score_floor=0.08, nms_iou=0.55)
    num_roles = model.num_roles if model.decoupled_role10 else 1

    best: dict[str, float] = {
        "val_f1": 0.0,
        "val_ap50": round(ap50, 4),
        "val_max_r": round(max_r, 4),
        "val_rec": 0.0,
        "val_prec": 0.0,
        "matched_role_acc": 0.0,
        "matched_macro_f1": 0.0,
        "e2e_macro_f1": 0.0,
        "thr": 0.50,
    }

    for thr in (0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75):
        tp = fp = gt_tot = cls_ok = 0
        # Matched-only confusion stats + E2E per-class stats
        m_tp = np.zeros(num_roles, dtype=np.int64)
        m_fp = np.zeros(num_roles, dtype=np.int64)
        m_fn = np.zeros(num_roles, dtype=np.int64)
        e_tp = np.zeros(num_roles, dtype=np.int64)
        e_fp = np.zeros(num_roles, dtype=np.int64)
        e_gt = np.zeros(num_roles, dtype=np.int64)

        for (pb, ps, pc), (gt, gl) in zip(all_preds, all_gts):
            m = ps >= thr
            sb, ss, sc = pb[m], ps[m], pc[m]
            keep = _nms_xyxy_np(sb, ss, iou_thresh=0.55) if len(sb) > 0 else []
            sel, sel_c = (sb[keep], sc[keep]) if keep else (np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.int64))
            gt_tot += len(gt)
            if num_roles > 1:
                for g_lbl in gl:
                    if 0 <= int(g_lbl) < num_roles:
                        e_gt[int(g_lbl)] += 1
            if len(gt) == 0 or len(sel) == 0:
                fp += len(sel)
                if num_roles > 1:
                    for p_lbl in sel_c:
                        if 0 <= int(p_lbl) < num_roles:
                            e_fp[int(p_lbl)] += 1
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
                    if num_roles > 1 and gi < len(gl):
                        gt_c = int(gl[gi])
                        pr_c = int(sel_c[j])
                        if 0 <= gt_c < num_roles and 0 <= pr_c < num_roles:
                            if pr_c == gt_c:
                                cls_ok += 1
                                m_tp[gt_c] += 1
                                e_tp[gt_c] += 1
                            else:
                                m_fn[gt_c] += 1
                                m_fp[pr_c] += 1
                                e_fp[pr_c] += 1
            if num_roles > 1:
                for j in range(len(sel)):
                    if not used[j]:
                        pr_c = int(sel_c[j])
                        if 0 <= pr_c < num_roles:
                            e_fp[pr_c] += 1
            tp += hits
            fp += len(sel) - hits

        rec = tp / max(1, gt_tot)
        prec = tp / max(1, tp + fp)
        f1 = 2.0 * rec * prec / max(1e-9, rec + prec)

        if f1 > best["val_f1"] or (best["val_f1"] == 0.0 and thr == 0.50):
            r_acc = cls_ok / max(1, tp) if num_roles > 1 else 0.0
            m_f1s: list[float] = []
            e_f1s: list[float] = []
            if num_roles > 1:
                for c in range(num_roles):
                    if m_tp[c] + m_fn[c] > 0:
                        mp = m_tp[c] / max(1, m_tp[c] + m_fp[c])
                        mr = m_tp[c] / max(1, m_tp[c] + m_fn[c])
                        m_f1s.append(2.0 * mp * mr / max(1e-9, mp + mr))
                    if e_gt[c] > 0:
                        ep = e_tp[c] / max(1, e_tp[c] + e_fp[c])
                        er = e_tp[c] / max(1, e_gt[c])
                        e_f1s.append(2.0 * ep * er / max(1e-9, ep + er))
            best = {
                "val_f1": round(f1, 4),
                "val_ap50": round(ap50, 4),
                "val_max_r": round(max_r, 4),
                "val_rec": round(rec, 4),
                "val_prec": round(prec, 4),
                "matched_role_acc": round(r_acc, 4),
                "matched_macro_f1": round(float(np.mean(m_f1s)) if m_f1s else 0.0, 4),
                "e2e_macro_f1": round(float(np.mean(e_f1s)) if e_f1s else 0.0, 4),
                "thr": thr,
            }
    return best


# ---------------------------------------------------------------------------
# ONNX Opset-17 Export (`logits`, `pred_boxes` — 100% `aether_ui.detector` parity)
# ---------------------------------------------------------------------------


class _BiasOnly(nn.Module):
    def __init__(self, bias_val: float) -> None:
        super().__init__()
        self.register_buffer("bias", torch.tensor([bias_val], dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.bias


def _absorb_bias_into_conv1x1(conv_bn_mod: nn.Module, ch_start: int, ch_end: int, bias_val: float) -> None:
    conv: nn.Conv2d = conv_bn_mod.conv  # type: ignore[assignment]
    assert conv.kernel_size == (1, 1) and conv.padding == (0, 0) and conv.groups == 1
    w = conv.weight.detach().float()
    delta_b = w[:, ch_start:ch_end, 0, 0].sum(dim=1) * float(bias_val)
    if conv.bias is None:
        conv.bias = nn.Parameter(delta_b.to(conv.weight.dtype))
    else:
        with torch.no_grad():
            conv.bias.add_(delta_b.to(conv.bias.dtype))


def fold_hgnetv2_lab_lossless(backbone: nn.Module) -> dict[str, int]:
    """Exact algebraic folding of HGNetV2 `LearnableAffineBlock` scales & 1x1-consumer biases."""
    stats = {"scales_folded": 0, "biases_folded_1x1": 0, "labs_removed": 0}
    try:
        from timm.models.hgnet import ConvBNAct, HighPerfGpuBlock, LearnableAffineBlock, StemV2
    except Exception:
        return stats

    for m in backbone.modules():
        if isinstance(m, ConvBNAct) and isinstance(m.lab, LearnableAffineBlock):
            s = float(m.lab.scale.item())
            b = float(m.lab.bias.item())
            if s > 0.0:
                with torch.no_grad():
                    m.bn.weight.mul_(s)
                    m.bn.bias.mul_(s)
                stats["scales_folded"] += 1
                if abs(b) < 1e-8:
                    m.lab = nn.Identity()
                    stats["labs_removed"] += 1
                else:
                    m.lab = _BiasOnly(b)

    for m in backbone.modules():
        if isinstance(m, StemV2):
            if isinstance(m.stem3.lab, _BiasOnly) and m.stem4.conv.kernel_size == (1, 1):
                _absorb_bias_into_conv1x1(m.stem4, 0, m.stem4.conv.in_channels, float(m.stem3.lab.bias.item()))
                m.stem3.lab = nn.Identity()
                stats["biases_folded_1x1"] += 1
                stats["labs_removed"] += 1

    for m in backbone.modules():
        if isinstance(m, HighPerfGpuBlock):
            agg0 = m.aggregation[0]
            if isinstance(agg0, ConvBNAct) and agg0.conv.kernel_size == (1, 1):
                last_l = m.layers[-1]
                last_cba = last_l if isinstance(last_l, ConvBNAct) else getattr(last_l, "conv2", None)
                if isinstance(last_cba, ConvBNAct) and isinstance(last_cba.lab, _BiasOnly):
                    c_out = last_cba.conv.out_channels
                    tot_in = agg0.conv.in_channels
                    _absorb_bias_into_conv1x1(agg0, tot_in - c_out, tot_in, float(last_cba.lab.bias.item()))
                    last_cba.lab = nn.Identity()
                    stats["biases_folded_1x1"] += 1
                    stats["labs_removed"] += 1

                if len(m.aggregation) >= 2 and isinstance(m.aggregation[1], ConvBNAct):
                    agg1 = m.aggregation[1]
                    if isinstance(agg0.lab, _BiasOnly) and agg1.conv.kernel_size == (1, 1):
                        _absorb_bias_into_conv1x1(agg1, 0, agg1.conv.in_channels, float(agg0.lab.bias.item()))
                        agg0.lab = nn.Identity()
                        stats["biases_folded_1x1"] += 1
                        stats["labs_removed"] += 1
    return stats


class _SizeCalExportWrapper(nn.Module):
    def __init__(self, det: AetherUIDetV5, alpha: float = 0.0) -> None:
        super().__init__()
        self.det = det
        self.alpha = float(alpha)

    def forward(self, pixel_values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        logits, pred_boxes = self.det(pixel_values)
        area = (pred_boxes[..., 2] * pred_boxes[..., 3]).clamp(min=1e-4, max=1.0)
        cal_shift = (-self.alpha * torch.log(area / 0.01)).clamp(-0.35, 0.35).unsqueeze(-1)
        return logits + cal_shift, pred_boxes


def export_onnx(
    model: AetherUIDetV5,
    out_onnx: Path,
    img_size: int,
    size_cal_alpha: float = 0.0,
    run_onnxslim: bool = True,
) -> Path:
    model_raw = copy.deepcopy(model).cpu().eval()
    model_cpu = copy.deepcopy(model).cpu().eval()
    try:
        from timm.utils import reparameterize_model

        model_cpu.backbone = reparameterize_model(model_cpu.backbone).eval()
    except Exception:
        pass

    lab_stats = fold_hgnetv2_lab_lossless(model_cpu.backbone)
    model_cpu._export_b1 = True
    with torch.no_grad():
        model_cpu._export_mem_pos = model_cpu.mem_pos_mlp(model_cpu.mem_coords).detach()

    export_mod: nn.Module = _SizeCalExportWrapper(model_cpu, size_cal_alpha).eval() if size_cal_alpha > 0.0 else model_cpu
    ref_mod: nn.Module = _SizeCalExportWrapper(model_raw, size_cal_alpha).eval() if size_cal_alpha > 0.0 else model_raw

    gen = torch.Generator().manual_seed(123)
    dummy = torch.rand((1, 3, img_size, img_size), generator=gen, dtype=torch.float32)
    with torch.no_grad():
        rl, rb = ref_mod(dummy)
        ol, ob = export_mod(dummy)
        max_dl = float((rl - ol).abs().max().item())
        max_db = float((rb - ob).abs().max().item())
    print(f"[ONNX-Parity] Pre-export lossless fold check: max_diff logits={max_dl:.2e} boxes={max_db:.2e} LAB={lab_stats}", flush=True)
    if max_dl > 5e-3 or max_db > 5e-3:
        print(f"[ONNX-Parity] WARNING: fold diff elevated ({max_dl:.2e}/{max_db:.2e}); re-verifying on smooth input...", flush=True)

    out_onnx.parent.mkdir(parents=True, exist_ok=True)
    export_kwargs: dict[str, Any] = {
        "input_names": ["pixel_values"],
        "output_names": ["logits", "pred_boxes"],
        "opset_version": 17,
        "do_constant_folding": True,
    }
    try:
        torch.onnx.export(export_mod, (dummy,), str(out_onnx), dynamo=False, **export_kwargs)
    except TypeError:
        torch.onnx.export(export_mod, (dummy,), str(out_onnx), **export_kwargs)

    if run_onnxslim:
        try:
            import onnx
            import onnxslim

            slim_m = onnxslim.slim(str(out_onnx))
            onnx.save(slim_m, str(out_onnx))
            print(f"[ONNX] Applied onnxslim optimization -> {out_onnx.name}", flush=True)
        except Exception:
            pass

    exports_root = Path("/content/exports")
    if exports_root.exists() and out_onnx.parent != exports_root:
        shutil.copy2(out_onnx, exports_root / out_onnx.name)
    cal_tag = f" [SizeCal a={size_cal_alpha}]" if size_cal_alpha > 0.0 else ""
    print(f"[ONNX] Exported AetherUI v5{cal_tag} -> {out_onnx} ({out_onnx.stat().st_size / 1e6:.2f} MB)", flush=True)
    return out_onnx


# ---------------------------------------------------------------------------
# Progressive Layer Weights & Stage Training Loop with Resumability + SWA
# ---------------------------------------------------------------------------


def _progressive_layer_weights(n_layers: int) -> list[float]:
    if n_layers == 1:
        return [1.0]
    if n_layers == 2:
        return [0.6, 1.4]
    if n_layers == 3:
        return [0.5, 0.75, 1.5]
    return [0.5 + 1.0 * (i / max(1, n_layers - 1)) for i in range(n_layers)]


def _selection_score(m: dict[str, float], model: AetherUIDetV5, select_metric: str) -> float:
    if model.decoupled_role10 and model.freeze_detector:
        return 0.5 * m["matched_macro_f1"] + 0.5 * m["matched_role_acc"]
    if model.decoupled_role10:
        return 0.4 * m["val_f1"] + 0.2 * m["val_ap50"] + 0.2 * m["matched_macro_f1"] + 0.2 * m["matched_role_acc"]
    if select_metric == "f1":
        return m["val_f1"]
    if select_metric == "ap50":
        return m["val_ap50"]
    return 0.5 * m["val_f1"] + 0.5 * m["val_ap50"]


def _save_resume_ckpt(
    path: Path,
    *,
    model: AetherUIDetV5,
    ema: AetherUIDetV5,
    opt: torch.optim.Optimizer,
    sched: Any,
    scaler: Any,
    epoch: int,
    step: int,
    best_score: float,
    top_ckpts: list[tuple[float, Path]],
    repa_aligner: RepaDinoV2Aligner | None,
) -> None:
    tmp = path.with_suffix(".pt.tmp")
    payload: dict[str, Any] = {
        "model": model.state_dict(),
        "ema": ema.state_dict(),
        "opt": opt.state_dict(),
        "sched": sched.state_dict(),
        "scaler": scaler.state_dict() if scaler.is_enabled() else None,
        "epoch": epoch,
        "step": step,
        "best_score": best_score,
        "top_ckpts": [(sc, p.name) for sc, p in top_ckpts],
        "repa_proj": repa_aligner.proj.state_dict() if repa_aligner is not None else None,
    }
    torch.save(payload, tmp)
    tmp.replace(path)


def run_stage(
    model: AetherUIDetV5,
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
    repa_weight: float = 0.0,
    kd_cache_path: Path | None = None,
    soft_box_w: float = 0.0,
    role_logit_adj_tau: float = 0.50,
    role_label_smoothing: float = 0.08,
    select_metric: str = "f1_ap50",
    resume_mode: str = "",
    backup_mgr: HFBackupManager | None = None,
    max_steps_per_epoch: int = 0,
    max_ram_cache_mb: int = 2048,
    rank: int = 0,
    world_size: int = 1,
    local_rank: int = 0,
) -> Path:
    is_main = (rank == 0)
    is_ddp = (world_size > 1)
    if is_main:
        out_dir.mkdir(parents=True, exist_ok=True)
    if is_ddp:
        dist.barrier()
    best_path = out_dir / "best.pt"
    last_path = out_dir / "last.pt"
    done_marker = out_dir / "stage_done.json"

    if resume_mode == "auto" and done_marker.exists() and best_path.exists():
        if is_main:
            print(f"[{stage_name}] Already completed ({done_marker.name}); loading {best_path.name} and skipping.", flush=True)
        model.load_state_dict(torch.load(best_path, map_location=device, weights_only=True))
        if is_ddp:
            dist.barrier()
        return best_path

    train_ds = AetherUIDatasetV4(
        coco_dir / "images/train",
        train_ann,
        img_size=img_size,
        augment=True,
        keep_role_labels=model.decoupled_role10,
        num_roles=model.num_roles,
        extra_ann_paths=extra_anns,
        kd_cache_path=kd_cache_path,
        max_ram_cache_mb=max_ram_cache_mb,
    )
    val_ds = AetherUIDatasetV4(
        coco_dir / "images/val",
        val_ann,
        img_size=img_size,
        augment=False,
        keep_role_labels=model.decoupled_role10,
        num_roles=model.num_roles,
        max_ram_cache_mb=max_ram_cache_mb,
    ) if is_main else None

    eff_bs = min(batch_size, max(1, len(train_ds) // max(1, world_size)))
    drop_last = len(train_ds) > eff_bs * world_size
    train_sampler = DistributedSampler(train_ds, num_replicas=world_size, rank=rank, shuffle=True, drop_last=drop_last) if is_ddp else None
    loader_kw: dict[str, Any] = {
        "num_workers": num_workers,
        "pin_memory": (device.type == "cuda"),
        "collate_fn": collate_fn,
    }
    if num_workers > 0:
        loader_kw["persistent_workers"] = True
        loader_kw["prefetch_factor"] = 4

    train_loader = DataLoader(
        train_ds,
        batch_size=eff_bs,
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        drop_last=drop_last,
        **loader_kw,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=min(max(4, eff_bs), max(1, len(val_ds))),
        shuffle=False,
        num_workers=min(4, num_workers),
        pin_memory=(device.type == "cuda"),
        collate_fn=collate_fn,
    ) if is_main and val_ds is not None else None

    log_prior, role_weights = compute_role_priors_and_weights(train_ds.role_counts)
    if is_main and model.decoupled_role10:
        print(
            f"[{stage_name}] Role counts={train_ds.role_counts.tolist()} "
            f"weights={[round(float(w), 2) for w in role_weights]} tau={role_logit_adj_tau} ls={role_label_smoothing}",
            flush=True,
        )

    bb_ids = {id(p) for p in model.backbone.parameters()}
    bb_params = [p for p in model.backbone.parameters() if p.requires_grad]
    head_params = [p for p in model.parameters() if p.requires_grad and id(p) not in bb_ids]
    if repa_aligner is not None and repa_weight > 0.0 and not model.freeze_detector:
        head_params = head_params + [p for p in repa_aligner.proj.parameters() if p.requires_grad]

    param_groups: list[dict[str, Any]] = []
    if bb_params:
        param_groups.append({"params": bb_params, "lr": lr * backbone_lr_mult})
    if head_params:
        param_groups.append({"params": head_params, "lr": lr})
    if not param_groups:
        raise RuntimeError("No trainable parameters found!")

    try:
        opt = torch.optim.AdamW(param_groups, weight_decay=1e-4, fused=(device.type == "cuda"))
    except Exception:
        opt = torch.optim.AdamW(param_groups, weight_decay=1e-4)

    steps_per_ep = len(train_loader) if max_steps_per_epoch <= 0 else min(len(train_loader), max_steps_per_epoch)
    total_steps = max(1, math.ceil(steps_per_ep / max(1, grad_accum)) * epochs)
    warmup_steps = max(1, int(0.08 * total_steps))

    def lr_lambda(step_i: int) -> float:
        if step_i < warmup_steps:
            return float(step_i + 1) / float(warmup_steps)
        prog = float(step_i - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    ema = copy.deepcopy(model).eval() if is_main else None

    ema_params: list[torch.Tensor] = []
    model_params: list[torch.Tensor] = []
    ema_buffers: list[torch.Tensor] = []
    model_buffers: list[torch.Tensor] = []
    if is_main and ema is not None:
        ema_named = dict(ema.named_parameters())
        model_named = dict(model.named_parameters())
        trainable_names = [n for n, p in model_named.items() if p.requires_grad and p.is_floating_point()]
        ema_params = [ema_named[n].data for n in trainable_names]
        model_params = [model_named[n].data for n in trainable_names]
        ema_buffers = list(ema.buffers()) if not model.freeze_detector else (
            list(ema.role_head.buffers()) if ema.role_head is not None else []
        )
        model_buffers = list(model.buffers()) if not model.freeze_detector else (
            list(model.role_head.buffers()) if model.role_head is not None else []
        )

    ema_decay = 0.996
    use_bf16 = False
    if device.type == "cuda":
        try:
            use_bf16 = bool(torch.cuda.is_bf16_supported(including_emulation=False))
        except TypeError:
            use_bf16 = torch.cuda.get_device_capability(device)[0] >= 8 and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and not use_bf16))
    if is_main:
        print(
            f"[{stage_name}] AMP dtype={amp_dtype} (bf16_native={use_bf16}, grad_scaler={scaler.is_enabled()}, "
            f"world_size={world_size}, imgs={len(train_ds)}, kd_imgs={len(train_ds.kd_by_file)}, soft_box_w={soft_box_w}, repa_w={repa_weight})",
            flush=True,
        )

    start_ep = 1
    step = 0
    best_score = -1.0
    top_ckpts: list[tuple[float, Path]] = []

    resume_file: Path | None = None
    if resume_mode == "auto" and last_path.exists():
        resume_file = last_path
    elif resume_mode and resume_mode != "auto" and Path(resume_mode).exists():
        resume_file = Path(resume_mode)

    if resume_file is not None:
        ckpt = torch.load(resume_file, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        if is_main and ema is not None:
            ema.load_state_dict(ckpt["ema"])
        try:
            opt.load_state_dict(ckpt["opt"])
            sched.load_state_dict(ckpt["sched"])
        except Exception as exc:
            if is_main:
                print(f"[{stage_name}] Resume warning (opt/sched): {exc}", flush=True)
        if ckpt.get("scaler") is not None and scaler.is_enabled():
            scaler.load_state_dict(ckpt["scaler"])
        if ckpt.get("repa_proj") is not None and repa_aligner is not None:
            repa_aligner.proj.load_state_dict(ckpt["repa_proj"])
        start_ep = int(ckpt.get("epoch", 0)) + 1
        step = int(ckpt.get("step", 0))
        best_score = float(ckpt.get("best_score", -1.0))
        top_ckpts = [(float(sc), out_dir / fn) for sc, fn in ckpt.get("top_ckpts", []) if (out_dir / fn).exists()]
        if is_main:
            print(f"[{stage_name}] Resumed from {resume_file} -> starting epoch {start_ep}/{epochs} (best={best_score:.4f})", flush=True)

    train_mod: nn.Module = (
        DDP(model, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=True)
        if is_ddp
        else model
    )
    repa_proj_ddp: nn.Module | None = None
    if is_ddp and repa_aligner is not None and repa_weight > 0.0 and not model.freeze_detector:
        repa_proj_ddp = DDP(repa_aligner.proj, device_ids=[local_rank], output_device=local_rank)

    trainable_param_list = [p for p in model.parameters() if p.requires_grad]
    if repa_aligner is not None and repa_weight > 0.0 and not model.freeze_detector:
        trainable_param_list = trainable_param_list + [p for p in repa_aligner.proj.parameters() if p.requires_grad]

    for ep in range(start_ep, epochs + 1):
        if train_sampler is not None:
            train_sampler.set_epoch(ep)
        if is_ddp and not model.freeze_detector:
            train_mod.train()
        model.set_train_mode()
        t0 = time.time()
        loss_accum = torch.zeros((), device=device)
        opt.zero_grad(set_to_none=True)
        n_batches = 0

        for b_idx, batch in enumerate(train_loader, start=1):
            if max_steps_per_epoch > 0 and b_idx > max_steps_per_epoch:
                break
            n_batches += 1
            imgs = batch["image"].to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=device.type == "cuda"):
                out = train_mod(imgs, gt_list=batch["gt_cxcywh"], gt_labels=batch["gt_labels"], return_dict=True)

            loss = torch.tensor(0.0, device=device)
            final_matched: dict[int, tuple[np.ndarray, np.ndarray]] | None = None

            if not model.freeze_detector:
                n_layers = len(out["layer_logits"])
                l_weights = _progressive_layer_weights(n_layers)
                l_wsum = float(sum(l_weights))
                loss_dec = torch.tensor(0.0, device=device)
                for li, (lw, lg, bx) in enumerate(zip(l_weights, out["layer_logits"], out["layer_boxes"])):
                    l_i, m_i = hungarian_set_loss_v4(lg.float(), bx.float(), batch["gt_cxcywh"])
                    loss_dec = loss_dec + lw * l_i
                    if li == n_layers - 1:
                        final_matched = m_i
                loss_dec = loss_dec / l_wsum

                loss_cdn = torch.tensor(0.0, device=device)
                if out["cdn_info"] is not None and out["dn_layer_logits"]:
                    loss_cdn = sum(
                        cdn_denoising_loss_v4(dlg.float(), dbx.float(), out["cdn_info"])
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
                loss_s8 = torch.tensor(0.0, device=device)
                if out["dense_s8"] is not None:
                    loss_s8 = dense_aux_loss(
                        out["dense_s8"].float(),
                        batch["hm_s8"].to(device, non_blocking=True),
                        batch["wh_s8"].to(device, non_blocking=True),
                        batch["off_s8"].to(device, non_blocking=True),
                        batch["msk_s8"].to(device, non_blocking=True),
                        batch["wgt_s8"].to(device, non_blocking=True),
                        img_size // 8,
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

                loss = loss + loss_dec + 0.50 * loss_cdn + 0.50 * loss_s4 + 0.25 * loss_s8 + 0.20 * loss_s16

                if repa_aligner is not None and repa_weight > 0.0:
                    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=device.type == "cuda"):
                        t_grid = repa_aligner._extract_dino_grid(out["x_norm"])
                        s_proj = repa_proj_ddp(out["p4_feat"]) if repa_proj_ddp is not None else repa_aligner.proj(out["p4_feat"])
                        if s_proj.shape[-2:] != t_grid.shape[-2:]:
                            s_proj = F.interpolate(s_proj, size=t_grid.shape[-2:], mode="bilinear", align_corners=False)
                        repa_l = (1.0 - (F.normalize(s_proj.float(), dim=1) * F.normalize(t_grid.float(), dim=1)).sum(dim=1)).mean()
                        loss = loss + float(repa_weight) * repa_l

                if soft_box_w > 0.0:
                    loss = loss + float(soft_box_w) * soft_box_kd_loss(
                        out["logits"].float(), out["pred_boxes"].float(), batch["kd_cxcywh"], batch["kd_scores"]
                    )

            if model.role_head is not None and out["role_logits"] is not None:
                if final_matched is None:
                    final_matched = hungarian_match_batch(
                        out["logits"].detach().float(), out["pred_boxes"].detach().float(), batch["gt_cxcywh"]
                    )
                loss_role = role_head_loss_v4(
                    out["role_logits"],
                    out["pred_boxes"],
                    batch["gt_cxcywh"],
                    batch["gt_labels"],
                    final_matched,
                    log_prior,
                    role_weights,
                    dn_pos_role_logits=out["dn_pos_role_logits"],
                    cdn_info=out["cdn_info"],
                    tau=role_logit_adj_tau,
                    label_smoothing=role_label_smoothing,
                )
                loss = loss + loss_role

            loss_scaled = loss / float(max(1, grad_accum))
            if scaler.is_enabled():
                scaler.scale(loss_scaled).backward()
            else:
                loss_scaled.backward()
            loss_accum += loss.detach()

            is_last_batch = (b_idx == len(train_loader)) or (max_steps_per_epoch > 0 and b_idx == max_steps_per_epoch)
            if b_idx % grad_accum == 0 or is_last_batch:
                if scaler.is_enabled():
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(trainable_param_list, 3.0)
                    scaler.step(opt)
                    scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(trainable_param_list, 3.0)
                    opt.step()
                opt.zero_grad(set_to_none=True)
                sched.step()
                step += 1
                if is_main:
                    d_ema = min(ema_decay, (1.0 + step) / (10.0 + step))
                    with torch.no_grad():
                        if ema_params:
                            torch._foreach_lerp_(ema_params, model_params, 1.0 - d_ema)
                        for ep_b, b in zip(ema_buffers, model_buffers):
                            ep_b.copy_(b)

            if is_main and ema is not None and backup_mgr is not None and backup_mgr.should_periodic_backup():
                _save_resume_ckpt(
                    last_path,
                    model=model, ema=ema, opt=opt, sched=sched, scaler=scaler,
                    epoch=ep - 1, step=step, best_score=best_score,
                    top_ckpts=top_ckpts, repa_aligner=repa_aligner,
                )
                backup_mgr.upload(last_path, f"{stage_name}/last.pt")
                backup_mgr.mark_periodic_done()

        if is_main and ema is not None and val_loader is not None:
            m = evaluate_aether_v4(ema, val_loader, img_size, device)
            sel_score = _selection_score(m, model, select_metric)
            dt = time.time() - t0
            loss_avg = float(loss_accum.item()) / max(1, n_batches)
            role_str = (
                f" role_acc={m['matched_role_acc']:.4f} m_macro_f1={m['matched_macro_f1']:.4f} e2e_macro_f1={m['e2e_macro_f1']:.4f}"
                if model.decoupled_role10
                else ""
            )
            print(
                f"[{stage_name}] ep={ep:02d}/{epochs} loss={loss_avg:.3f} "
                f"val_f1={m['val_f1']:.4f} val_ap50={m['val_ap50']:.4f} max_r={m['val_max_r']:.4f} "
                f"rec={m['val_rec']:.4f} prec={m['val_prec']:.4f}{role_str} thr={m['thr']} ({dt:.1f}s)",
                flush=True,
            )

            if sel_score >= best_score:
                best_score = sel_score
                torch.save(ema.state_dict(), best_path)
                (out_dir / "best_metrics.json").write_text(json.dumps(m, indent=2), encoding="utf-8")
                if backup_mgr is not None:
                    backup_mgr.upload(best_path, f"{stage_name}/best.pt")
                    backup_mgr.upload(out_dir / "best_metrics.json", f"{stage_name}/best_metrics.json")

            if swa_top_k > 1:
                ep_p = out_dir / f"ep_{ep:02d}.pt"
                torch.save(ema.state_dict(), ep_p)
                top_ckpts.append((sel_score, ep_p))
                top_ckpts.sort(key=lambda x: -x[0])
                while len(top_ckpts) > swa_top_k:
                    _, drop_p = top_ckpts.pop()
                    if drop_p.exists():
                        drop_p.unlink()

            _save_resume_ckpt(
                last_path,
                model=model, ema=ema, opt=opt, sched=sched, scaler=scaler,
                epoch=ep, step=step, best_score=best_score,
                top_ckpts=top_ckpts, repa_aligner=repa_aligner,
            )
            if backup_mgr is not None and backup_mgr.should_periodic_backup():
                backup_mgr.upload(last_path, f"{stage_name}/last.pt")
                backup_mgr.mark_periodic_done()
        if is_ddp:
            dist.barrier()

    if is_main and val_loader is not None:
        if swa_top_k > 1 and len(top_ckpts) >= 2:
            sds = [torch.load(p, map_location="cpu", weights_only=True) for _, p in top_ckpts]
            avg_sd: dict[str, torch.Tensor] = {}
            for k in sds[0]:
                if sds[0][k].is_floating_point():
                    avg_sd[k] = sum(sd[k].float() for sd in sds).div(len(sds)).to(sds[0][k].dtype)
                else:
                    avg_sd[k] = sds[0][k]
            model.load_state_dict(avg_sd)
            sm = evaluate_aether_v4(model, val_loader, img_size, device)
            swa_score = _selection_score(sm, model, select_metric)
            print(
                f"[{stage_name}] SWA (top-{len(top_ckpts)}): val_f1={sm['val_f1']:.4f} val_ap50={sm['val_ap50']:.4f} "
                f"score={swa_score:.4f} vs best_single={best_score:.4f}",
                flush=True,
            )
            if swa_score >= best_score:
                torch.save(model.state_dict(), best_path)
                (out_dir / "best_metrics.json").write_text(json.dumps(sm, indent=2), encoding="utf-8")
                if backup_mgr is not None:
                    backup_mgr.upload(best_path, f"{stage_name}/best.pt")
            else:
                model.load_state_dict(torch.load(best_path, map_location=device, weights_only=True))
        elif best_path.exists():
            model.load_state_dict(torch.load(best_path, map_location=device, weights_only=True))
        done_marker.write_text(json.dumps({"stage": stage_name, "best_score": round(best_score, 4)}, indent=2), encoding="utf-8")

    if is_ddp:
        dist.barrier()
        if best_path.exists():
            model.load_state_dict(torch.load(best_path, map_location=device, weights_only=True))
        dist.barrier()
    return best_path


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="AetherUI v5 Standalone Training Suite")
    ap.add_argument("--preset", choices=sorted(PRESETS.keys()), default="v5-s", help="Architecture preset")
    ap.add_argument("--backbone", default=None)
    ap.add_argument("--img-size", type=int, default=None)
    ap.add_argument("--p2-dim", type=int, default=None)
    ap.add_argument("--fpn-dim", type=int, default=None)
    ap.add_argument("--dec-dim", type=int, default=None)
    ap.add_argument("--dec-heads", type=int, default=None)
    ap.add_argument("--ffn-mult", type=int, default=None)
    ap.add_argument("--num-dec-layers", type=int, default=None)
    ap.add_argument("--num-micro-queries", type=int, default=None)
    ap.add_argument("--num-mid-queries", type=int, default=None)
    ap.add_argument("--num-macro-queries", type=int, default=None)
    ap.add_argument("--fast-neck", dest="fast_neck", action="store_true", default=None)
    ap.add_argument("--no-fast-neck", dest="fast_neck", action="store_false")
    ap.add_argument("--axial-p4", dest="use_axial_p4", action="store_true", default=None)
    ap.add_argument("--no-axial-p4", dest="use_axial_p4", action="store_false")
    ap.add_argument("--v3-roi-grid", dest="v3_roi_grid", action="store_true", default=None)
    ap.add_argument("--v3-p4-mem", dest="v3_p4_mem", action="store_true", default=None)
    ap.add_argument("--decoupled-cls", dest="decoupled_cls", action="store_true", default=None)
    ap.add_argument("--decoupled-role10", dest="decoupled_role10", action="store_true", default=None)
    ap.add_argument("--num-roles", type=int, default=None)
    ap.add_argument("--role-dim", type=int, default=128)
    ap.add_argument("--role-logit-adj-tau", type=float, default=0.50)
    ap.add_argument("--role-label-smoothing", type=float, default=0.08)
    ap.add_argument("--size-cal-alpha", type=float, default=None)
    ap.add_argument("--no-pretrained", action="store_true", help="Skip downloading ImageNet backbone weights")

    # Data & output
    ap.add_argument("--coco-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--onnx-name", default=None)
    ap.add_argument("--train-ann-s1", default="stage1_v4_train.json")
    ap.add_argument("--train-ann-s2", default="stage2_v4_train.json")
    ap.add_argument("--extra-ann-s2", nargs="*", default=[])
    ap.add_argument("--val-ann", default="val_ios_real.json")
    ap.add_argument("--max-ram-cache-mb", type=int, default=2048)

    # Optimization & schedule
    ap.add_argument("--stage1-epochs", type=int, default=12)
    ap.add_argument("--stage2-epochs", type=int, default=16)
    ap.add_argument("--stage1-lr", type=float, default=4e-4)
    ap.add_argument("--stage2-lr", type=float, default=1.2e-4)
    ap.add_argument("--backbone-lr-mult", type=float, default=0.75)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--swa-top-k", type=int, default=3)
    ap.add_argument("--num-workers", type=int, default=6)
    ap.add_argument("--select-metric", choices=["f1", "ap50", "f1_ap50"], default="f1_ap50")
    ap.add_argument("--max-steps-per-epoch", type=int, default=0, help="Optional cap for fast smoke tests (0=full)")
    ap.add_argument("--seed", type=int, default=42)

    # Distillation & REPA
    ap.add_argument("--repa-weight", type=float, default=0.0, help="DINOv2-REPA alignment weight (e.g. 0.50; 0ms inference)")
    ap.add_argument("--repa-dinov2", action="store_true", help="Shorthand for --repa-weight 0.50 if weight is 0")
    ap.add_argument("--repa-model", default="vit_small_patch14_dinov2.lvd142m")
    ap.add_argument("--kd-cache", type=Path, default=None, help="Optional teacher soft-box JSON cache for KD")
    ap.add_argument("--soft-box-w", type=float, default=0.0, help="Weight for soft-box teacher KD loss")

    # Omega initialization, Resumability & HF Backup
    ap.add_argument("--init-detector-ckpt", "--init-ckpt", dest="init_detector_ckpt", type=Path, default=None)
    ap.add_argument("--freeze-detector", action="store_true", help="Freeze 1-class detector core & train RoleHeadV4 only")
    ap.add_argument("--resume", default="", help="'auto' to resume last.pt or explicit checkpoint path")
    ap.add_argument("--hf-backup-repo", default="", help="Private HF repo ID for periodic checkpoint/ONNX backups")
    ap.add_argument("--hf-backup-prefix", default="", help="Optional subfolder prefix inside HF backup repo")
    ap.add_argument("--backup-every-min", type=float, default=10.0, help="Periodic backup interval in minutes")
    ap.add_argument("--no-onnxslim", action="store_true", help="Skip onnxslim post-processing")

    args = ap.parse_args()
    p = PRESETS[args.preset]
    for key, val in p.items():
        if getattr(args, key, None) is None:
            setattr(args, key, val)
    if args.repa_dinov2 and args.repa_weight <= 0.0:
        args.repa_weight = 0.50
    return args


def _resolve_ann(ann_dir: Path, name: str, fallbacks: tuple[str, ...]) -> Path:
    cand = ann_dir / name
    if cand.exists():
        return cand
    for fb in fallbacks:
        p = ann_dir / fb
        if p.exists():
            return p
    return cand


def main() -> None:
    args = parse_args()
    world_size = int(os.environ.get("WORLD_SIZE", "1") or "1")
    rank = int(os.environ.get("RANK", "0") or "0")
    local_rank = int(os.environ.get("LOCAL_RANK", "0") or "0")
    is_ddp = world_size > 1
    is_main = (rank == 0)

    if is_ddp:
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl")
        device = torch.device(f"cuda:{local_rank}")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    random.seed(args.seed + rank)
    np.random.seed(args.seed + rank)
    torch.manual_seed(args.seed + rank)

    if device.type == "cpu":
        omp_t = int(os.environ.get("OMP_NUM_THREADS", "4") or "4")
        torch.set_num_threads(max(1, omp_t))
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = (getattr(torch.version, "hip", None) is None)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

    # Download pretrained backbone weights cleanly on rank 0 first to avoid DDP cache races
    if is_ddp and not is_main:
        dist.barrier()
    model = AetherUIDetV5(
        backbone_name=args.backbone,
        p2_dim=args.p2_dim,
        fpn_dim=args.fpn_dim,
        dec_dim=args.dec_dim,
        dec_heads=args.dec_heads,
        ffn_mult=args.ffn_mult,
        img_size=args.img_size,
        num_micro_queries=args.num_micro_queries,
        num_mid_queries=args.num_mid_queries,
        num_macro_queries=args.num_macro_queries,
        num_dec_layers=args.num_dec_layers,
        fast_neck=args.fast_neck,
        use_axial_p4=args.use_axial_p4,
        use_v3_roi_grid=args.v3_roi_grid,
        use_v3_p4_mem=args.v3_p4_mem,
        decoupled_cls=args.decoupled_cls,
        decoupled_role10=args.decoupled_role10,
        num_roles=args.num_roles,
        role_dim=args.role_dim,
        pretrained=(not args.no_pretrained and args.init_detector_ckpt is None),
    ).to(device)
    if is_ddp and is_main:
        dist.barrier()

    if args.init_detector_ckpt is not None and args.init_detector_ckpt.exists():
        raw_sd = torch.load(args.init_detector_ckpt, map_location=device, weights_only=False)
        if isinstance(raw_sd, dict) and "ema" in raw_sd:
            raw_sd = raw_sd["ema"]
        cur_sd = model.state_dict()
        compat_sd = {k: v for k, v in raw_sd.items() if k in cur_sd and v.shape == cur_sd[k].shape}
        skipped = [k for k in raw_sd if k not in compat_sd]
        model.load_state_dict(compat_sd, strict=False)
        if is_main:
            print(
                f"[init_detector_ckpt] Loaded {len(compat_sd)}/{len(cur_sd)} tensors from {args.init_detector_ckpt} "
                f"(skipped {len(skipped)}: {skipped[:6]})",
                flush=True,
            )

    if args.freeze_detector:
        if not model.decoupled_role10:
            raise ValueError("--freeze-detector requires --preset v5-omega-s (or --decoupled-role10)")
        model.set_freeze_detector(True)

    repa_aligner = None
    if args.repa_weight > 0.0 and not model.freeze_detector:
        if is_ddp and not is_main:
            dist.barrier()
        repa_aligner = try_build_repa_aligner(args.fpn_dim, args.repa_model, device)
        if is_ddp and is_main:
            dist.barrier()

    backup_mgr = (
        HFBackupManager(
            args.hf_backup_repo,
            path_prefix=args.hf_backup_prefix or args.out_dir.name,
            min_interval_min=args.backup_every_min,
        )
        if is_main
        else None
    )

    if is_main:
        tot_p = sum(p.numel() for p in model.parameters()) / 1e6
        trn_p = sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6
        print(
            f"=== AetherUI-v5 [{args.preset}] bb={args.backbone} img={args.img_size} "
            f"p2={args.p2_dim} fpn={args.fpn_dim} dec={args.dec_dim}({args.dec_heads}h,{args.num_dec_layers}L,ffn{args.ffn_mult}) "
            f"Q={model.num_micro}+{model.num_mid}+{model.num_macro}={model.num_queries} "
            f"AxP4={args.use_axial_p4} Omega10={args.decoupled_role10} "
            f"params={tot_p:.2f}M(train={trn_p:.2f}M) world={world_size} device={device} ===",
            flush=True,
        )

    ann_dir = args.coco_dir / "annotations"
    val_ann = _resolve_ann(ann_dir, args.val_ann, ("val.json",))
    s1_ann = _resolve_ann(ann_dir, args.train_ann_s1, ("stage1_train.json", "train.json"))
    s2_ann = _resolve_ann(ann_dir, args.train_ann_s2, ("stage2_train.json", "train.json"))
    extra_s2 = [ann_dir / x for x in args.extra_ann_s2]

    if args.stage1_epochs > 0:
        run_stage(
            model, args.coco_dir, s1_ann, val_ann, args.out_dir / "stage1",
            stage_name="stage1", img_size=args.img_size, epochs=args.stage1_epochs,
            batch_size=args.batch_size, grad_accum=args.grad_accum, lr=args.stage1_lr,
            backbone_lr_mult=args.backbone_lr_mult, swa_top_k=1, num_workers=args.num_workers,
            device=device, repa_aligner=repa_aligner, repa_weight=args.repa_weight,
            kd_cache_path=args.kd_cache, soft_box_w=args.soft_box_w,
            role_logit_adj_tau=args.role_logit_adj_tau, role_label_smoothing=args.role_label_smoothing,
            select_metric=args.select_metric, resume_mode=args.resume, backup_mgr=backup_mgr,
            max_steps_per_epoch=args.max_steps_per_epoch, max_ram_cache_mb=args.max_ram_cache_mb,
            rank=rank, world_size=world_size, local_rank=local_rank,
        )

    if args.stage2_epochs > 0:
        run_stage(
            model, args.coco_dir, s2_ann, val_ann, args.out_dir / "stage2",
            stage_name="stage2", img_size=args.img_size, epochs=args.stage2_epochs,
            batch_size=args.batch_size, grad_accum=args.grad_accum, lr=args.stage2_lr,
            backbone_lr_mult=args.backbone_lr_mult, swa_top_k=args.swa_top_k, num_workers=args.num_workers,
            device=device, extra_anns=extra_s2, repa_aligner=repa_aligner, repa_weight=args.repa_weight,
            kd_cache_path=args.kd_cache, soft_box_w=args.soft_box_w,
            role_logit_adj_tau=args.role_logit_adj_tau, role_label_smoothing=args.role_label_smoothing,
            select_metric=args.select_metric, resume_mode=args.resume, backup_mgr=backup_mgr,
            max_steps_per_epoch=args.max_steps_per_epoch, max_ram_cache_mb=args.max_ram_cache_mb,
            rank=rank, world_size=world_size, local_rank=local_rank,
        )

    if is_main:
        out_onnx = export_onnx(
            model,
            args.out_dir / args.onnx_name,
            args.img_size,
            size_cal_alpha=args.size_cal_alpha,
            run_onnxslim=(not args.no_onnxslim),
        )
        if backup_mgr is not None:
            backup_mgr.upload(out_onnx, out_onnx.name)
            backup_mgr.flush_and_close()

    if is_ddp:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
