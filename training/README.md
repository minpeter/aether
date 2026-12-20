# AetherUI v3.1 Training & Architecture Code

- `train_aether_ui.py` — Released **AetherUI v3.1 (`AetherUIDet`)** PyTorch architecture (ImageNet-pretrained `timm` backbone, Stride-4 P2/P3/P4 Strip-BiFPN + coarse P4/P5 axial neck, dual Micro+Macro query seeding, explicit RoI sampling, configurable 2–3 layer full self-attention decoder, baked `_SizeCalExportWrapper`), end-to-end training loop, Hungarian set-matching loss, evaluation, and opset-17 ONNX export.
- `aether_2026_modules.py` — Supporting research modules used during training/ablation (`PixelSpatialAdaLNStem`, training-only `RepaDinoV2Aligner`, routing/gating blocks).
- `aether_ui_apex.py` — Experimental multi-head research prototype (`AetherUIApex`) extending `AetherUIDet` with auxiliary text spotting (`ApexTextV3Head`), element-state, and screen-guard heads (not included in the v3.1 release ONNX weights).

Install training dependencies:
```bash
pip install -e ".[train]"
```
