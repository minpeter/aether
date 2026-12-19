# AetherUI (v3.1)

**Fast, Apache-2.0 mobile UI element detection & 10-role semantic ONNX models for CPU GUI agents.**

Built for [agent-iphone](https://github.com/minpeter/agent-iphone) to replace OmniParser YOLOv8 on real iOS/iPadOS screens. Rather than designing a custom detector from scratch on Day 1, I benchmarked **130 models across 8 detector families** (OmniParser YOLOv8, YOLO v10/11/12, D-FINE, DEIMv2, DocLayout-YOLO, CenterNet-UI, RT-DETRv2, and RF-DETR), diagnosed where each family succeeded or broke on real mobile UIs, and synthesized their winning traits into **`AetherUI-Det`**:

- **From CenterNet-UI (Stride-4 P2)** → crisp recall on tiny, dense controls (50-key Calculator, close icons, toolbars).
- **From RT-DETRv2 (1-to-1 Set Decoder)** → global set reasoning & wide aspect-ratio rows (`AR ≥ 3`), cut to a fast 3-layer decoder with Dual Micro/Macro queries.
- **From RF-DETR (DINOv2 Semantics)** → **training-only DINOv2-REPA alignment** (0 ms inference overhead on CPU).

![AetherUI v3.1 Single-Machine CPU Pareto Frontier & Real iPad Evaluation](assets/pareto_frontier.png)

- **Weights (Apache-2.0 ONNX)**: [huggingface.co/minpeter/aether](https://huggingface.co/minpeter/aether)
- **iOS Agent Runtime**: [github.com/minpeter/agent-iphone](https://github.com/minpeter/agent-iphone)

---

## Benchmark (Single-Machine Controlled CPU)

All latencies below were measured on the **exact same machine** (**AMD Ryzen Threadripper PRO 3945WX**, 4 intra-op threads, `onnxruntime 1.32.0`, FP32) via interleaved 12-round benchmarking (`sess.run` median / full end-to-end median including letterbox + dark-mode gamma lift + decode).

Evaluated across two unseen real-screen test splits:
- **`val_ios_real` (`AllReal`)**: 149 unseen real iOS + physical iPad screens (3,141 UI elements, 12 apps, EN + KO, 81% dark / 19% light).
- **`val_real_device` (`RealDev`)**: 66-screen physical Korean iPad subset of `val_ios_real` (1,756 elements, 5 apps: Calculator, Maps, NAVER Map, Netflix, Weather; 89% dark / 11% light).

| Model | Backbone | Size | Input | 4T CPU (`sess` / `e2e`) | AllReal F1@50 (`nms` / `no-NMS`) | RealDev F1@50 (`nms` / `no-NMS`) | Dense-Small R@50 (`AR` / `RD`) | Light F1 (`AR`) | Classes | Conf |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Aether-Nano v1** | HGNetv2-B0 | **12.3 MB** | 768 | **177** / 234 ms | **68.5%** / 66.8% | 63.6% / 61.7% | 61.4% / 53.7% | 63.8% | 1 | `0.55` |
| **Aether-S v1** *(Default)* | HGNetv2-B2 | **32.8 MB** | 768 | **315** / 371 ms | **70.5%** / 69.1% | **68.4%** / 66.9% | **65.7%** / **62.2%** | **69.1%** | 1 | `0.55` |
| **Aether-Pro v2** | HGNetv2-B5 | 160.3 MB | 960 | 1309 / 1367 ms | **70.8%** / 70.2% | **70.2%** / 69.7% | 62.5% / 58.4% | 67.5% | 1 | `0.70` |
| **Aether-Omega-S v2** | HGNetv2-B2 | **31.5 MB** | 768 | **314** / 374 ms | 67.9% / 65.2% | 64.9% / 62.1% | 65.2% / 61.2% | 65.5% | **10 roles** | `0.45` |
| **Aether-Omega-Pro v1** | HGNetv2-B5 | 162.2 MB | 960 | 1359 / 1427 ms | 69.8% / 68.1% | 68.3% / 67.1% | 64.1% / **63.2%** | 67.6% | **10 roles** | `0.55` |
| *Baseline: OmniParser YOLOv8* | *YOLOv8* | *11.6 MB* | *640* | *57 / 108 ms* | *48.5% / 16.4%* | *48.9% / 17.4%* | *40.0% / 33.1%* | *49.1%* | *1* | *`0.15`* |
| *Baseline: RT-DETRv2-R34* | *ResNet-34* | *119.9 MB* | *640* | *337 / 391 ms* | *69.9% / 69.7%* | *67.6% / 67.5%* | *65.5% / 61.7%* | *67.8%* | *1* | *`0.55`* |
| *Baseline: RF-DETR-L*¹ | *DINOv2* | *122.3 MB* | *768* | *738 / 804 ms* | *71.3% (68.5%) / 68.5%* | *68.4% (65.3%) / 65.2%* | *63.8% (57.4%) / 60.3%* | *71.6%* | *1* | *`0.55`* |

¹ *RF-DETR-L shows its original arena evaluation (`71.3%` AllReal / `68.4%` RealDev) alongside the local ORT 1.32.0 re-run in parentheses (`68.5%` / `65.3%`). Even against RF-DETR-L's stronger original score, **Aether-S v1** matches RealDev F1 (`68.4%`) while running **2.3× faster** on CPU (`315 ms` vs `738 ms`) at **3.7× smaller size** (`32.8 MB` vs `122.3 MB`).*

### Key Takeaways & Honest Comparisons

- **vs. Off-the-Shelf DETRs (`RT-DETRv2-R34`, `RF-DETR-L`)**: `Aether-S v1` (`32.8 MB`, `315 ms`) outperforms `RT-DETRv2-R34-640` (`119.9 MB`, `337 ms`) on both `AllReal` (`70.5%` vs `69.9%`) and `RealDev` (`68.4%` vs `67.6%`) at **3.7× smaller size**, runs **1.6× faster** than `RT-DETRv2-R34-768` (`500 ms`), and runs **2.3× faster** than `RF-DETR-L-768` (`738 ms`).
- **vs. OmniParser v2 (Detector-Only vs. Full Pipeline & Licensing)**:
  - *Box detector only*: OmniParser's 11.6 MB YOLOv8 box detector (AGPL-3.0) runs faster at 640px (`57 ms` vs `177–315 ms`), but trails `Aether-Nano v1` / `Aether-S v1` by **+20.0 to +22.0 pp AllReal F1** (`48.5% → 68.5–70.5%`) and misses nearly half of dense small mobile controls (`33.1% → 62.2%` RealDev Dense-Small R@50). Microsoft's July 2026 MIT-licensed `icon_detect_v3` replacement is a **281 MB** YOLOv9-E TorchScript checkpoint; Aether provides **12–33 MB pure Apache-2.0 ONNX** weights for lightweight CPU runtimes.
  - *Full CPU agent pipeline*: OmniParser v2 pairs YOLOv8 with a Florence-2 VLM captioner that decodes every cropped icon autoregressively (~8–15 s/screen on CPU). Pairing `AetherUI` (`177–315 ms` CPU) with fast local OCR (and optional `Omega` coarse UI roles) gives a **~25× faster CPU perception pipeline** (~350–400 ms total) when open-vocabulary icon captions are not needed.
- **1-to-1 Set Prediction & Optional Light IoU Dedup**: Because Aether uses a 1-to-1 Hungarian-matched 3-layer DETR decoder with Dual Micro/Macro queries, passing `nms_iou=None` works cleanly (`69.1%` AllReal / `66.9%` RealDev on `Aether-S v1`, `-1.4 pp`), unlike YOLOv8 which collapses from `48.9%` to `17.4%` without NMS. The default `nms_iou=0.55` removes occasional overlaps between micro and macro query pools for `+1.4–2.8 pp` extra F1.
- **Benchmark Caveats**: `val_ios_real` and `val_real_device` are private mobile iOS/iPadOS splits skewed toward dark mode (81% / 89% dark). `Aether v2/v3.1` models were trained with VLM-cleaned annotations, weakspot synthetic augmentation, and DINOv2-REPA beyond the earlier baseline recipe; cross-platform desktop/Android generalization and public benchmark evaluations (e.g., ScreenSpot) are not claimed here. The *"2.8× boxes"* note in the chart inset refers specifically to detected UI elements (`113` vs `40` of `153` GT boxes) across 4 sample unseen iPad screens.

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
detections = detector.detect("screenshot.png")  # pass nms_iou=None for strict zero-NMS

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

## 10-Role Semantic Classification (`Omega`, Experimental Prior)

`aether-omega-s-v2` and `aether-omega-pro-v1` predict one of 10 coarse interactive UI roles alongside every bounding box in the same single forward pass:

```
0: button             5: tab
1: icon_button        6: list_row
2: nav_back_close     7: keyboard_key
3: search_field       8: media_map_control
4: switch             9: chip_or_link
```

Evaluated on VLM-distilled 10-role annotations (`val_ios_real_semantic10`, 149 screens, matched boxes at IoU ≥ 0.5):
- **`aether-omega-s-v2`**: `50.0%` matched-box role accuracy (`29.1%` macro-F1; strongest on `keyboard_key` `68.2%`, `search_field` `40.5%`, `nav_back_close` `36.8%`, `icon_button` `34.1%`).
- **`aether-omega-pro-v1`**: `48.4%` matched-box role accuracy (`29.2%` macro-F1; `keyboard_key` `70.8%`, `search_field` `46.3%`, `icon_button` `37.4%`).

*Note: `Omega` provides a fast zero-overhead coarse UI-role prior for downstream agent heuristics (e.g., separating keyboard keys, search inputs, and back/close controls); it is not a replacement for open-vocabulary icon captioning on ambiguous icons (`button` / `media_map_control`).*

---

## Architecture (`Aether-v3.1`)

- **Stride-4 P2 High-Resolution Feature Pyramid + Dual Micro/Macro Queries**: Dedicated query pools (micro for tiny dense UI controls like keyboard keys and close buttons; macro for wide banners and list rows).
- **3×3 RoI Grid Sampling + 2D P4 Memory + 3-Layer Full Self-Attention**: Eliminates sparse-attention light-mode regressions while preserving 61–66% dense-small recall at 3× fewer decoder layers than standard DETRs.
- **Zero-Cost Baked `SizeCal (α=0.08)` + Training-Only DINOv2-REPA Alignment**: Improved small/large box calibration and semantic grounding with 0 ms inference overhead.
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
