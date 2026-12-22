# AetherUI v6 (and v5 / v4 / v3.1) Training & Architecture Code

- `train_aether_ui_v6.py` — Standalone **AetherUI v6** Native Dynamic Aspect-Ratio (`stride=32`, `min_side=160`) training & dynamic-axis ONNX opset-17 export suite (`--preset v6-s | v6-m | v6-fast | v6-nano | v6-omega-s`):
  - **Native Dynamic Aspect-Ratio Canvas (`compute_dynamic_canvas`)**: Replaces square letterbox padding (`40–55%` wasted gray pixels on `16:9` desktop/web and `9:19.5` / `9:20` mobile screens) with stride-32 aspect-preserving canvases (`768×448` for `16:9`, `384×768` for `9:19.5`, `640×384` for `16:9 @ 640`), using dynamic runtime 2D SinCos positional embeddings and native dynamic-axis ONNX export (`height`, `width`).
  - **Bucketed Multi-Aspect Training + WBF-Completed 16:9 Exhaustive Stage 2**: Buckets training batches by quantized stride-32 aspect ratio and adds exhaustive high-recall 16:9 desktop/web supervision without any AGPL weights or AGPL teacher distillation (pure **Apache-2.0**).
  - **Asymmetric FastNeck + Post-TopK Projection + Opset-17 `GridSample` + Lossless LAB-Fold**: Retains all v5 CPU speed breakthroughs and exports dynamic `(1, 3, H, W)` FP32 ONNX graphs with zero padding waste.
  - **Zero-Interference `v6-omega-s`**: Freezes `aether-v6-s` detector weights (`771/771` tensors), trains stop-gradient `RoleHeadV4` with SWA, and exports losslessly via `compat_logits = obj + (role - max(role))` (`0.0000 pp` F1/AP50/MaxR drift).
- `train_aether_ui_v5.py` — Standalone **AetherUI v5** CPU-speed training & ONNX export suite (`--preset v5-m | v5-fast | v5-nano | v5-s | v5-omega-s`).
- `train_aether_ui_v4.py` — Standalone **AetherUI v4** training & ONNX export suite (`--preset v4-s | v4-turbo | v4-omega-s | v4-turbo-512 | v4-nano`).
- `train_aether_ui.py` — Legacy **AetherUI v3.1 (`AetherUIDet`)** training and ONNX export code.
- `aether_2026_modules.py` — Supporting research modules (`PixelSpatialAdaLNStem`, training-only `RepaDinoV2Aligner`, routing/gating blocks).
- `aether_ui_apex.py` — Experimental multi-head research prototype (`AetherUIApex`, not included in release ONNX weights).

Install training dependencies:
```bash
pip install -e ".[train]"
```

### Example v6 Training Commands

```bash
# Aether-v6-S (HGNetV2-B2, dynamic max_side=768, new universal flagship; warm-started from v4-S)
python training/train_aether_ui_v6.py \
  --preset v6-s-warm \
  --init-v4-ckpt runs/v4_s/best.pt \
  --coco-dir /path/to/coco_data \
  --train-ann-s2 stage2_16x9_exhaustive_cal.json \
  --stage1-epochs 0 --stage2-epochs 6 --stage2-lr 4e-5 \
  --out-dir runs/v6_s

# Aether-v6-M (HGNetV2-B2 O365+COCO, dynamic max_side=768, Desktop/Web & Top-30 #1)
python training/train_aether_ui_v6.py \
  --preset v6-s \
  --coco-dir /path/to/coco_data \
  --stage1-epochs 14 --stage2-epochs 14 \
  --out-dir runs/v6_m

# Aether-v6-Fast (HGNetV2-B1, dynamic max_side=640; warm-started from v5-Fast)
python training/train_aether_ui_v6.py \
  --preset v6-nano \
  --backbone hgnetv2_b1.ssld_stage2_ft_in1k --img-size 640 \
  --p2-dim 64 --fpn-dim 128 --dec-dim 192 --ffn-mult 2 --axial-p4 \
  --init-ckpt runs/v5_fast/best.pt \
  --coco-dir /path/to/coco_data \
  --stage1-epochs 0 --stage2-epochs 14 --stage2-lr 8e-5 \
  --out-dir runs/v6_fast

# Aether-v6-Nano (MobileNetV4-Conv-S, dynamic max_side=640; warm-started from v5-Nano)
python training/train_aether_ui_v6.py \
  --preset v6-nano \
  --init-ckpt runs/v5_nano/best.pt \
  --coco-dir /path/to/coco_data \
  --stage1-epochs 0 --stage2-epochs 14 --stage2-lr 8e-5 \
  --out-dir runs/v6_nano

# Aether-v6-Omega-S (Zero-Interference 10-Role Semantic Head on frozen v6-S)
python training/train_aether_ui_v6.py \
  --preset v6-s-warm --decoupled-role10 --freeze-detector \
  --init-ckpt runs/v6_s/best.pt \
  --coco-dir /path/to/coco_data \
  --train-ann-s2 role10_train.json --val-ann val_ios_real_semantic10.json \
  --stage1-epochs 0 --stage2-epochs 14 --stage2-lr 1.5e-3 \
  --out-dir runs/v6_omega_s
```
