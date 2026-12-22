# AetherUI v5 (and v4 / v3.1) Training & Architecture Code

- `train_aether_ui_v5.py` — Standalone **AetherUI v5** CPU-speed training & ONNX export suite (`--preset v5-m | v5-fast | v5-nano | v5-s | v5-omega-s`):
  - **Asymmetric FastNeck (`P2=64ch`, `P3/P4/P5=fpn_dim`) + StripConv (`k=9`) + Contiguous 4D FastAxial**: Preserves Stride-4 micro-icon precision while slashing high-res P2 FLOPs `3×`.
  - **Post-TopK Proposal Projection (`DenseProposalHeadV5`)**: Projects `in_dim → dec_dim` only on selected Top-K tokens (`460×` less P2 projection compute) with static `B=1` 1D `Gather` export.
  - **Native ONNX Opset-17 `F.grid_sample` (`CardinalEdgeSampler`)**: Replaces manual 4-corner `GatherElements` with fused `GridSample`.
  - **Built-in Lossless Export Optimizer**: Frozen `mem_pos_const`, `timm.reparameterize_model`, exact algebraic `HGNetV2 LearnableAffineBlock` folding, automated numerical parity verification (`0.00 pp` drift), and `onnxslim`.
  - **Teacher Soft-KD + REPA Distillation & Zero-Interference `v5-omega-s`**: Distills `v5` models from the `v4-S` teacher; freezes `v5-s` and trains stop-gradient `RoleHeadV4` exported losslessly via `compat_logits = obj + (role - max(role))`.
- `train_aether_ui_v4.py` — Standalone **AetherUI v4** training & ONNX export suite (`--preset v4-s | v4-turbo | v4-omega-s | v4-turbo-512 | v4-nano`).
- `train_aether_ui.py` — Legacy **AetherUI v3.1 (`AetherUIDet`)** training and ONNX export code.
- `aether_2026_modules.py` — Supporting research modules (`PixelSpatialAdaLNStem`, training-only `RepaDinoV2Aligner`, routing/gating blocks).
- `aether_ui_apex.py` — Experimental multi-head research prototype (`AetherUIApex`, not included in release ONNX weights).

Install training dependencies:
```bash
pip install -e ".[train]"
```

### Example v5 Training Commands

```bash
# Aether-v5-Nano (MobileNetV4-Conv-S @ 640px, ~58ms 4T CPU)
python training/train_aether_ui_v5.py \
  --preset v5-nano \
  --train-json /path/to/stage1_universal_train.json \
  --val-json /path/to/val.json \
  --epochs 20 --batch-size 16 --out-dir runs/v5_nano_stage1

# Aether-v5-Fast (HGNetV2-B1 @ 640px, ~108ms 4T CPU)
python training/train_aether_ui_v5.py \
  --preset v5-fast \
  --train-json /path/to/stage1_universal_train.json \
  --val-json /path/to/val.json \
  --epochs 20 --batch-size 16 --out-dir runs/v5_fast_stage1

# Aether-v5-S (HGNetV2-B2 @ 768px) -> warm-start Aether-v5-M (640px, ~155ms 4T CPU)
python training/train_aether_ui_v5.py \
  --preset v5-m \
  --init-ckpt runs/v5_s_stage2/best.pt \
  --train-json /path/to/stage2_exhaustive_cal.json \
  --val-json /path/to/val.json \
  --epochs 10 --lr 5e-5 --out-dir runs/v5_m_stage2

# Aether-v5-Omega-S (Zero-Interference 10-Role Semantic Head on frozen v5-S)
python training/train_aether_ui_v5.py \
  --preset v5-omega-s \
  --init-ckpt runs/v5_s_stage2/best.pt \
  --train-json /path/to/role10_train.json \
  --val-json /path/to/val_semantic10.json \
  --epochs 12 --out-dir runs/v5_omega_s
```
