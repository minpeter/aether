# AetherUI (v3.1)

**Fast, Apache-2.0, NMS-free mobile UI element detection & 10-role semantic ONNX models for CPU GUI agents.**

Built for [agent-iphone](https://github.com/minpeter/agent-iphone) to replace OmniParser YOLOv8 on real iOS/iPadOS screens. Engineered over 130 arena experiments across 4 days to dominate the 72–330 ms 4-thread CPU Pareto frontier — outperforming RF-DETR-L and RT-DETRv2-R34 while running 2× faster at 1/4 the model size.

![AetherUI v3.1 CPU Pareto Frontier & Real iPad Evaluation](assets/pareto_frontier.png)

- **Weights (Apache-2.0 ONNX)**: [huggingface.co/minpeter/aether](https://huggingface.co/minpeter/aether)
- **iOS Agent Runtime**: [github.com/minpeter/agent-iphone](https://github.com/minpeter/agent-iphone)

---

## Benchmark

Evaluated on 4-thread CPU ONNX Runtime (FP32) across two unseen real-screen test splits:
- **`val_ios_real`** (149 unseen real iOS + physical iPad screens, 3,141 UI elements, EN + KO)
- **`val_real_device`** (66 unseen physical iPad screens across Calculator, Maps, NAVER Map, Netflix, Weather)

| Model | Backbone | Size | Input | 4T CPU | AllReal F1@50 | RealDev F1@50 | Dense-Small R@50 | Classes | Conf |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Aether-Nano v1** | HGNetv2-B0 | **12.3 MB** | 768 | **136 ms** | **68.8%** | 63.8% | 60.2% | 1 | `0.60` |
| **Aether-S v1** *(Default)* | HGNetv2-B2 | **32.8 MB** | 768 | **231 ms** | **70.3%** | **68.1%** | 64.3% | 1 | `0.55` |
| **Aether-Pro v2** | HGNetv2-B5 | 160.3 MB | 960 | — | **70.7%** | **69.5%** | 62.5% | 1 | `0.65` |
| **Aether-Omega-S v2** | HGNetv2-B2 | **31.5 MB** | 768 | **223 ms** | 67.8% | 65.7% | 65.0% | **10 roles** | `0.45` |
| **Aether-Omega-Pro v1** | HGNetv2-B5 | 162.2 MB | 960 | — | 69.8% | — | **65.6%** | **10 roles** | `0.50` |
| *Baseline: OmniParser YOLOv8* | *YOLOv8* | *11.6 MB* | *640* | *139 ms* | *48.5%* | *48.9%* | *40.1%* | *1* | — |
| *Baseline: RT-DETRv2-R34* | *ResNet-34* | *120.0 MB* | *640* | *271 ms* | — | *67.6%* | — | *1* | — |
| *Baseline: RF-DETR-L* | *DINOv2* | *122.0 MB* | *768* | *666 ms* | — | *68.3%* | — | *1* | — |

---

## Quickstart (Pure CPU ONNX, No PyTorch Required)

```bash
pip install git+https://github.com/minpeter/aether.git
```

### Python API

```python
from aether_ui import AetherDetector, annotate_image

# Auto-downloads SHA-256 verified ONNX weights from huggingface.co/minpeter/aether
detector = AetherDetector("aether-s-v1")  # or "aether-nano-v1", "aether-omega-s-v2"
detections = detector.detect("screenshot.png")

for d in detections[:5]:
    print(d.role, round(d.score, 3), (round(d.x1), round(d.y1), round(d.x2), round(d.y2)))

annotate_image("screenshot.png", detections).save("annotated.png")
```

### CLI

```bash
aether-detect screenshot.png --model aether-s-v1 --out annotated.png
aether-detect screenshot.png --model aether-omega-s-v2 --json
```

---

## 10-Role Semantic Classification (`Omega`)

`aether-omega-s-v2` and `aether-omega-pro-v1` predict one of 10 interactive UI roles alongside every bounding box:

```
0: button             5: tab
1: icon_button        6: list_row
2: nav_back_close     7: keyboard_key
3: search_field       8: media_map_control
4: switch             9: chip_or_link
```

---

## Architecture (`Aether-v3.1`)

- **Stride-4 P2 High-Resolution Feature Pyramid + Dual Micro/Macro Queries**: Dedicated query pools for tiny dense UI controls (keyboard keys, close buttons, toolbar icons) alongside wide banners and list rows.
- **3×3 RoI Grid Sampling + 2D P4 Memory + Full Self-Attention**: Eliminates sparse-attention light-mode regressions while preserving 64–66% dense-small recall.
- **Zero-Cost Baked `SizeCal (α=0.08)` + DINOv2-REPA Alignment**: Improved small/large box calibration and semantic grounding with 0 ms inference overhead.
- **Dark-Mode Gamma Lift (`γ=0.60`, luma `< 85`)**: Deterministic preprocessing matching the Rust runtime in `agent-iphone` so low-contrast dark-mode UI keys stay crisp.

### ONNX Input / Output Contract

- **Input**: `pixel_values` `[1, 3, S, S]` (`float32`, RGB `[0, 1]`, letterbox padded with `114/255`, optional dark-mode gamma lift when mean luma `< 85`).
- **Outputs**:
  - `logits`: `[1, Q, C]` (`C=1` for Nano/S/Pro, `C=10` for Omega; apply `sigmoid`).
  - `pred_boxes`: `[1, Q, 4]` normalized `(cx, cy, w, h)` in `[0, 1]` letterbox space.

---

## Training Code

PyTorch architecture definitions and training / ONNX export scripts live in [`training/`](training/README.md).

## License

Apache License 2.0 — see [LICENSE](LICENSE).
