# AetherUI (v3.1)

**Fast, Apache-2.0 mobile UI element detection & 10-role semantic ONNX models for CPU GUI agents.**

Built for [agent-iphone](https://github.com/minpeter/agent-iphone) so a local AI agent can reliably tap real physical iPhones and iPads when iOS Accessibility Trees are missing, incomplete, or obstructed (SwiftUI custom canvases, webviews, media players, maps, keyboards).

Rather than tuning a single off-the-shelf YOLO checkpoint, I benchmarked **130 models across 8 detector families** (OmniParser YOLOv8, YOLO v10/11/12, D-FINE, DEIMv2, DocLayout-YOLO, CenterNet-UI, RT-DETRv2, and RF-DETR), diagnosed where each family succeeded or broke on real mobile UIs, and synthesized their winning traits into **`AetherUI-Det`** on top of an ImageNet-pretrained `HGNetv2` backbone:

- **From CenterNet-UI (Stride-4 P2)** → crisp recall on tiny, dense controls (50-key Calculator, close icons, toolbars).
- **From RT-DETRv2 (1-to-1 Set Decoder)** → global set reasoning & wide aspect-ratio rows (`AR ≥ 3`), cut to a fast 3-layer decoder with Dual Micro/Macro queries.
- **From RF-DETR (DINOv2 Semantics)** → **training-only DINOv2-REPA alignment** (0 ms inference overhead on CPU).

![AetherUI v3.1 Single-Machine CPU Pareto Frontier & Real iPad Evaluation](assets/pareto_frontier.png)

- **Weights (Apache-2.0 ONNX)**: [huggingface.co/minpeter/aether](https://huggingface.co/minpeter/aether)
- **iOS Agent Runtime**: [github.com/minpeter/agent-iphone](https://github.com/minpeter/agent-iphone)

---

## 1. Benchmark — Unseen Real iOS / Physical iPad Screens (Single-Machine CPU)

All latencies below were measured on the **exact same machine** (**AMD Ryzen Threadripper PRO 3945WX**, 4 intra-op / 1 inter-op threads, `onnxruntime 1.32.0`, FP32) via interleaved 12-round benchmarking (`sess.run` median / full end-to-end median including letterbox + dark-mode gamma lift + decode).

Evaluated across two unseen real-screen test splits:
- **`val_ios_real` (`AllReal`)**: 149 unseen real iOS + physical iPad screens (3,141 UI elements, 12 apps, EN + KO, 81% dark / 19% light).
- **`val_real_device` (`RealDev`)**: 66-screen physical Korean iPad subset of `val_ios_real` (1,756 elements, 5 apps: Calculator, Maps, NAVER Map, Netflix, Weather; 89% dark / 11% light).

| Model | Backbone | Size | Input | 4T CPU (`sess` / `e2e`) | AllReal F1@50 (`nms` / `no-NMS`) | AllReal AP@50 | RealDev F1@50 (`nms` / `no-NMS`) | RealDev AP@50 | Dense-Small R@50 (`AR` / `RD`) | Light F1 (`AR`) | Classes | Conf |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Aether-Nano v1** | HGNetv2-B0 | **12.3 MB** | 768 | **177** / 234 ms | **68.5%** / 66.8% | 67.7% | 63.6% / 61.7% | 61.1% | 61.4% / 53.6% | 63.8% | 1 | `0.55` |
| **Aether-S v1** *(Default)* | HGNetv2-B2 | **32.8 MB** | 768 | **315** / 371 ms | **70.5%** / 69.1% | 69.1% | **68.4%** / 66.9% | 63.9% | **65.7%** / **62.2%** | **69.0%** | 1 | `0.55` |
| **Aether-Pro v2**¹ | HGNetv2-B5 | 160.3 MB | 960 | 1309 / 1367 ms | **70.8%** / 70.2% | 67.9% | **70.2%** / 69.7% | 66.0% | 62.5% / 58.4% | 67.5% | 1 | `0.70` |
| **Aether-Omega-S v2** | HGNetv2-B2 | **31.4 MB** | 768 | **314** / 374 ms | 67.9% / 65.1% | 62.3% | 64.9% / 62.1% | 56.8% | 65.2% / 61.2% | 65.5% | **10 roles** | `0.45` |
| **Aether-Omega-Pro v1** | HGNetv2-B5 | 162.2 MB | 960 | 1359 / 1427 ms | 69.8% / 68.1% | 63.2% | 68.3% / 67.1% | 60.8% | 64.1% / **63.2%** | 67.6% | **10 roles** | `0.55` |
| *Baseline: OmniParser YOLOv8 (raw)*² | *YOLOv8* | *11.6 MB* | *640* | *57 / 108 ms* | *49.0% / 16.7%* | *43.5%* | *48.7% / 17.5%* | *42.8%* | *42.9% / 30.9%* | *49.3%* | *1* | *`0.10`* |
| *Baseline: RT-DETRv2-R34* | *ResNet-34* | *119.9 MB* | *640* | *337 / 391 ms* | *69.9% / 69.7%* | *70.8%* | *67.6% / 67.5%* | *67.5%* | *65.5% / 61.7%* | *67.8%* | *1* | *`0.55`* |
| *Baseline: RF-DETR-L*³ | *DINOv2* | *122.3 MB* | *768* | *738 / 804 ms* | *71.3% / —* | *73.6%* | *68.4% / —* | *68.1%* | *63.8% / 60.3%* | *71.6%* | *1* | *`0.55`* |

¹ *`Aether-Pro v2` peaks in overall RealDev F1 at `Conf=0.70–0.75` (`70.2%`, precision `78.8%`), which trades small-element recall (`58.4%`) for precision. At `Conf=0.55` (matching `Aether-S v1`), `Aether-Pro v2` achieves **64.9% RealDev Dense-Small R@50** (`+2.7 pp` over `Aether-S v1`) and `68.9%` RealDev F1.*
² *OmniParser YOLOv8 is evaluated **raw (no dark-mode gamma lift)** so it is never distorted by Aether's preprocessing (`49.0%` AllReal / `48.7%` RealDev; enabling gamma lift gives `48.5%` / `48.9%`).*
³ *RF-DETR-L is reported with its native direct-resize (`768×768` stretch) + ImageNet normalization preprocessing (`71.3%` AllReal / `68.4%` RealDev). Passing letterboxed inputs instead drops RF-DETR-L to `68.5%` / `65.3%`.*

---

## 2. Zero-Shot Public Benchmark — `ScreenSpot-v2` Mobile (Cross-OS: iOS + Android)

To verify generalization beyond our private iOS/iPadOS splits — including unseen **Android** UIs — we evaluated the released weights **zero-shot** on the public [`OS-Copilot/ScreenSpot-v2`](https://huggingface.co/datasets/OS-Copilot/ScreenSpot-v2) Mobile split (**248 unique screens, 501 target UI elements**: 238 iOS, 211 Android, 52 Shop; 211 Icon, 290 Text).

Because `ScreenSpot-v2` annotates 1–3 target elements per screen (not exhaustive screen layouts), we report **Proposal Recall** at **both** each model's default operating point (~16.6–18.2 boxes/screen) **and** a strict **budget-matched `Top-30` proposals/screen** cap so box count cannot bias recall. `Center-Hit` checks whether any proposed box's tap center `(cx, cy)` falls inside the ground-truth target box.

| Model | Default `Conf` (Boxes/Scr) | Default `Center-Hit` | Default `R@30` | Default `R@50` (`iOS` / `Android` / `Icon`) | Top-30 `Center-Hit` | Top-30 `R@50` |
|---|---:|---:|---:|---:|---:|---:|
| **Aether-Nano v1** (`12.3 MB`) | `0.55` (`16.7`) | **86.4%** | 75.4% | 61.7% (`70.2 / 50.7 / 47.4%`) | **93.4%** | 70.1% |
| **Aether-S v1** (`32.8 MB`) | `0.55` (`16.6`) | **89.2%** | **79.0%** | 64.9% (`67.7 / 59.7 / 47.9%`) | **93.6%** | 73.0% |
| **Aether-Omega-S v2** (`31.4 MB`) | `0.45` (`17.7`) | **89.4%** | 78.0% | 65.9% (`70.6 / 58.3 / 51.7%`) | **93.2%** | 71.1% |
| *Baseline: RT-DETRv2-R34* (`119.9 MB`) | *`0.55` (`18.2`)* | *86.2%* | *78.0%* | ***66.7%** (`71.4 / 59.7 / 53.1%`)* | *91.2%* | *73.7%* |
| *Baseline: OmniParser YOLOv8 raw* (`11.6 MB`) | *`0.15` (`18.1`)* | *71.1%* | *65.9%* | *58.5% (`64.7 / 51.2 / 42.2%`)* | *88.4%* | ***74.1%*** |

- At matching operating-point box density (~17–18 boxes/screen), **`Aether-S v1` beats `OmniParser` by `+18.1 pp` Center-Hit (`89.2%` vs `71.1%`) and `+6.4 pp` R@50 (`64.9%` vs `58.5%`)**, and beats **`RT-DETRv2-R34` by `+3.0 pp` Center-Hit (`89.2%` vs `86.2%`)** at **3.7× smaller size** — including `+8.5 pp` R@50 over OmniParser on unseen **Android** screens (`59.7%` vs `51.2%`).
- At high proposal budgets (`Top-30`), Aether leads tap-critical **`Center-Hit` (`93.6%` vs `91.2%` RT-DETRv2 / `88.4%` OmniParser)**, while OmniParser slightly edges out strict `IoU@50` (`74.1%` vs `73.0%`) because `ScreenSpot-v2` often labels tight inner icon glyphs whereas Aether is trained on iOS accessibility-tree control containers.

---

## 3. INT8 Quantization Ablation (Why FP32 Is Default on x86 CPU)

Post-training ONNX Runtime quantization (`quantize_dynamic` and `quantize_static` QDQ calibrated on 16 non-RealDev screens) was benchmarked on the same 4-thread CPU (`AMD Threadripper PRO 3945WX`, Zen 3 AVX2 without AVX-512 VNNI):

| Model & Precision | Size | 4T CPU `sess.run` (med / p90) | RealDev F1@50 | RealDev AP@50 | RealDev DS R@50 |
|---|---:|---:|---:|---:|---:|
| **Aether-Nano v1 FP32** *(Default)* | 12.3 MB | **212** / 250 ms | **63.6%** | **61.1%** | **53.7%** |
| Aether-Nano v1 Dynamic INT8 | **4.2 MB** | 419 / 535 ms (`1.98× slower`) | 62.3% (`-1.2 pp`) | 60.5% | 52.3% |
| Aether-Nano v1 Static QDQ INT8 | **4.3 MB** | 288 / 379 ms (`1.36× slower`) | 61.6% (`-1.9 pp`) | 59.8% | 50.2% |
| **Aether-S v1 FP32** *(Default)* | 32.8 MB | **344** / 385 ms | **68.4%** | **63.9%** | **62.2%** |
| Aether-S v1 Dynamic INT8 | **9.6 MB** | 678 / 842 ms (`1.97× slower`) | 65.4% (`-3.0 pp`) | 61.7% | 57.7% |
| Aether-S v1 Static QDQ INT8 | **9.7 MB** | 475 / 590 ms (`1.38× slower`) | 66.4% (`-2.1 pp`) | 61.0% | 58.1% |

On non-VNNI x86 CPUs, INT8 cuts disk footprint by ~3× but incurs `1.36–1.98×` higher ORT inference latency and `-1.2 to -3.0 pp` F1 loss (the same regression appeared on `OmniParser INT8` and `RT-DETRv2 QDQ INT8`). We therefore ship **FP32 ONNX** as the CPU default; INT8 is only recommended for strict binary-size budgets or hardware with native INT8 acceleration (AVX-512 VNNI / ARM NEON dotprod / CoreML ANE).

---

## 4. Key Takeaways & Honest Scope

- **vs. Off-the-Shelf DETRs (`RT-DETRv2-R34`, `RF-DETR-L`)**: `Aether-S v1` (`32.8 MB`, `315 ms`) beats `RT-DETRv2-R34-640` (`119.9 MB`, `337 ms`) on operating-point `F1@50` (`70.5%` / `68.4%` vs `69.9%` / `67.6%`) and `ScreenSpot-v2` Center-Hit (`89.2%` vs `86.2%`) at **3.7× smaller size**, while running **2.3× faster** than `RF-DETR-L-768` (`738 ms`). Note that heavier ResNet-34 / DINOv2 DETRs retain higher threshold-free `AP@50` (`70.8%` / `73.6%` vs `69.1%` AllReal) due to denser low-confidence recall tails.
- **vs. OmniParser v2 (Detector-Only & Licensing)**:
  - *Box detector only*: OmniParser's 11.6 MB YOLOv8 box detector (AGPL-3.0) is faster at 640px (`57 ms` vs `177–315 ms`), but trails `Aether-Nano v1` / `Aether-S v1` by **+19.5 to +21.5 pp AllReal F1** (`49.0% → 68.5–70.5%`), **+24.2 to +25.6 pp AllReal AP@50** (`43.5% → 67.7–69.1%`), and misses over two-thirds of dense small physical-iPad controls (`30.9% → 62.2%` RealDev Dense-Small R@50). Microsoft's MIT-licensed `icon_detect_v3` replacement is a **281 MB** YOLOv9-E TorchScript checkpoint; Aether ships **12–33 MB pure Apache-2.0 ONNX** weights.
  - *Perception pipeline role*: Aether is a pure **box (+ optional coarse 10-role prior)** detector, not a Florence-2 icon captioner. In `agent-iphone`, pairing Aether (`177–315 ms` CPU) with fast local OCR avoids running an autoregressive VLM captioner on every cropped icon when open-vocabulary captions are unnecessary.
- **1-to-1 Set Prediction & Optional Light IoU Dedup**: Passing `nms_iou=None` works cleanly (`69.1%` AllReal / `66.9%` RealDev on `Aether-S v1`, `-1.4 pp`), unlike YOLOv8 which collapses from `48.7%` to `17.5%` without NMS. The default `nms_iou=0.55` removes occasional micro/macro query overlaps for `+1.4–2.8 pp` F1.
- **Methodology & Benchmark Caveats**:
  - **Pretrained backbone + training-only teacher**: `AetherUI-Det` initializes from ImageNet-pretrained `timm` `HGNetv2` weights (`ssld_stage2_ft_in1k`) and uses a frozen `DINOv2` teacher during training only (`RepaDinoV2Aligner`, dropped before ONNX export).
  - **Arena data/recipe evolution**: Later Aether v2/v3.1 runs incorporated VLM-cleaned labels, weakspot synthetic data, and DINOv2-REPA beyond the earlier baseline training recipe; the 130-run arena chart combines **22 interleaved single-machine measurements** with **108 family-calibrated exploratory runs**.
  - **Private splits & downstream tasks**: `val_ios_real` and `val_real_device` are private dark-skewed iOS/iPadOS splits; end-to-end multi-step `agent-iphone` task success benchmarks are tracked separately from standalone detector evaluation. The *"2.8× boxes"* inset in the chart refers specifically to detected UI elements (`113` vs `40` of `153` GT boxes) on 4 sample unseen iPad screens.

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

`aether-omega-s-v2` and `aether-omega-pro-v1` predict one of 10 coarse interactive UI roles alongside every bounding box in the same single forward pass (`0 ms` extra latency):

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

*Note: `Omega` provides a fast zero-overhead coarse UI-role prior for downstream agent heuristics (e.g., separating keyboard keys, search inputs, and back/close controls) at a `-2.6 to -3.5 pp` box-F1 tradeoff vs `Aether-S v1`; it is not a replacement for open-vocabulary icon captioning on ambiguous icons.*

---

## Architecture (`Aether-v3.1`)

- **Stride-4 P2 High-Resolution Feature Pyramid + Dual Micro/Macro Queries**: Dedicated query pools (micro for tiny dense UI controls like keyboard keys and close buttons; macro for wide banners and list rows).
- **3×3 RoI Grid Sampling + 2D P4 Memory + 3-Layer Full Self-Attention**: Eliminates sparse-attention light-mode regressions while preserving 61–66% dense-small recall at half the decoder depth of standard DETRs.
- **Zero-Cost Baked `SizeCal (α=0.08)` + Training-Only DINOv2-REPA Alignment**: Improved small/large box calibration and semantic grounding with 0 ms inference overhead.
- **Smooth Dark-Mode Gamma Lift (`luma 70..100` ramp to `γ=0.60`)**: Smoothly boosts dark-mode contrast without a hard brightness threshold cliff (`dark_gamma_mode="step"` is also available for legacy `< 85` Rust parity).

### ONNX Input / Output Contract

- **Input**: `pixel_values` `[1, 3, S, S]` (`float32`, RGB `[0, 1]`, letterbox padded with `114/255`).
- **Outputs** (resolved explicitly by ONNX output name):
  - `logits`: `[1, Q, C]` (`C=1` for Nano/S/Pro, `C=10` for Omega; apply `sigmoid`).
  - `pred_boxes`: `[1, Q, 4]` normalized `(cx, cy, w, h)` in `[0, 1]` letterbox space.

---

## Training Code

PyTorch architecture definitions (`AetherUIDet` in `train_aether_ui.py`), supporting modules, and ONNX export scripts live in [`training/`](training/README.md).

## License

Apache License 2.0 — see [LICENSE](LICENSE).
