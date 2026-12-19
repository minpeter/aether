# AetherUI v3.1 Training & Architecture Code

- `aether_ui_apex.py` — AetherUI v3.1 PyTorch architecture (Stride-4 P2/P3/P4 pyramid, dual Micro+Macro queries, 3×3 RoI grid sampling, full self-attention decoder, baked SizeCal).
- `aether_2026_modules.py` — Supporting spatial AdaLN, DINOv2-REPA alignment, and auxiliary modules.
- `train_aether_ui.py` — End-to-end training, Hungarian set-matching loss, evaluation, and opset-17 ONNX export script.

Install training dependencies:
```bash
pip install -e ".[train]"
```
