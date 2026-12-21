# AetherUI v4 (and v3.1) Training & Architecture Code

- `train_aether_ui_v4.py` — Standalone **AetherUI v4** training & ONNX export suite (`--preset v4-s | v4-turbo | v4-omega-s | v4-turbo-512 | v4-nano`):
  - **FastNeck P2/P3/P4 + AxP4**: Depthwise-separable HardSwish multi-scale pyramid with stride-4 P2 high-resolution detail, 3-pool Micro/Mid/Macro query seeding, `3×3` RoI grid sampling, and 2–3 layer full self-attention decoder.
  - **AP@50 Calibration & Tail Fix**: `peak_logit` strictly inside TopK proposal selection, detached `init_xyxy`, fresh independent `cls_heads` per decoder layer, unclamped `IoU^1.5` MAL/VFL, IoU-aware Hungarian matching, progressive layer weights, and balanced `{P2, P3, P4}` dense aux supervision.
  - **Zero-Interference 10-Role Semantic Head (`v4-omega-s`)**: Frozen 1-class `v4-s` backbone/neck/decoder + stop-gradient `RoleHeadV4`, exported losslessly via `compat_logits = obj + (role - max(role))` so `max_c sigmoid(compat_logits) == sigmoid(obj)` with `0.0000` float32 box or objectness drift.
  - **2-Stage Universal Training Recipe**: Stage 1 universal 7-OS pretraining (iOS, Android, macOS, Windows, Linux, Web, Tablet) → Stage 2 Exhaustive-Cal fine-tuning (removing partial-annotation negative bias) → Stage 3 frozen-detector 10-role semantic head distillation (`v4-omega-s`).
  - **ONNX Opset-17 Export**: Drop-in compatible (`pixel_values` → `logits`, `pred_boxes`). *(Note: always keep `onnxruntime` installed when running `onnxslim` so `HGNetV2` stem padding is preserved.)*
- `train_aether_ui.py` — Legacy **AetherUI v3.1 (`AetherUIDet`)** training and ONNX export code.
- `aether_2026_modules.py` — Supporting research modules (`PixelSpatialAdaLNStem`, training-only `RepaDinoV2Aligner`, routing/gating blocks).
- `aether_ui_apex.py` — Experimental multi-head research prototype (`AetherUIApex`, not included in release ONNX weights).

Install training dependencies:
```bash
pip install -e ".[train]"
```

### Example v4 Training Commands

```bash
# Stage 1: Universal 7-OS pretraining (Aether-v4-S)
python training/train_aether_ui_v4.py \
  --preset v4-s \
  --train-json /path/to/stage1_universal_train.json \
  --val-json /path/to/val.json \
  --epochs 20 --batch-size 12 --out-dir runs/v4_s_stage1

# Stage 2: Exhaustive-Cal fine-tuning (fixes partial-annotation negative bias)
python training/train_aether_ui_v4.py \
  --preset v4-s \
  --init-ckpt runs/v4_s_stage1/best.pt \
  --train-json /path/to/stage2_exhaustive_cal.json \
  --val-json /path/to/val.json \
  --epochs 10 --lr 5e-5 --out-dir runs/v4_s_stage2

# Stage 3: Zero-Interference 10-Role Semantic Head (Aether-v4-Omega-S)
python training/train_aether_ui_v4.py \
  --preset v4-omega-s \
  --init-ckpt runs/v4_s_stage2/best.pt \
  --train-json /path/to/role10_train.json \
  --val-json /path/to/val_semantic10.json \
  --epochs 12 --out-dir runs/v4_omega_s
```
