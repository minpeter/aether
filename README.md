# AetherUI (v5)

**Fast, pure Apache-2.0 CPU-first universal cross-OS UI element detection & zero-interference 10-role semantic ONNX models for GUI agents.**

Built for [agent-iphone](https://github.com/minpeter/agent-iphone) and cross-platform GUI agents (**iOS, Android, macOS, Windows, Linux, Web, Tablet**) when OS Accessibility Trees are missing, incomplete, or obstructed (custom canvases, webviews, media players, maps, keyboards, remote desktops).

![AetherUI v5 Speed & Accuracy Frontier and 4-OS Live Showcase](assets/pareto_frontier.png)

### What's New in v5 (+ v4-FastOpt)
- **Breaks the Sub-60 ms CPU Barrier (`Aether-v5-Nano`)**: `13.6 MiB` (`14.2 MB`) `MobileNetV4-Conv-S @ 640px` runs in **`58.4 ms`** on 4-thread CPU — **faster than OmniParser YOLOv8 (`64.1 ms`, AGPL-3.0)** while scoring **`+3.0 pp` higher Top-50 Center-Hit (`91.8%` vs `88.8%`)** under pure **Apache-2.0**.
- **Beats Same-Dataset `YOLO11s` in Both Speed and Accuracy (`Aether-v5-Fast`)**: `21.0 MiB` (`22.0 MB`) `HGNetV2-B1 @ 640px` hits **`107.5 ms`** CPU and **`79.1% R@50 / 93.5% Ctr`** zero-shot on `ScreenSpot-v2` ALL-1,272 — faster, smaller, and higher recall than same-dataset `YOLO11s-640` (`109.2 ms`, `36.1 MB`, `78.8%`, AGPL) and `D-FINE-s-640` (`184.8 ms`, `78.3%`).
- **`1.84×` Faster Universal Flagship (`Aether-v5-M`, New Default)**: `36.9 MiB` (`38.7 MB`) `HGNetV2-B2 @ 640px` runs in **`154.7 ms`** (`1.84×` faster than `Aether-v4-S`'s `284.6 ms`) while delivering **`79.4% R@50 / 92.8% Ctr`** (`98.8%` Mobile Ctr, `92.2%` Desktop Ctr), matching `v4-S` on unseen 37-app `OpenMobbin` (`83.7% F1`) and surpassing it on `val_web` (`67.6% F1`).
- **Zero-Retrain Lossless ONNX Graph Surgery (`v4-FastOpt`)**: Algebraic `HGNetV2 LearnableAffineBlock` folding + static `mem_pos_const` freezing + `onnxslim` cuts **`Aether-v4-S` from `284.6 → 243.2 ms` (`-41.4 ms` / `-14.5%`)**, **`Aether-v4-Turbo` from `102.1 → 86.9 ms`**, and **`Aether-v4-Omega-S` from `315.7 → 230.8 ms`** with **`0.00 pp` accuracy drift** — preserving `#1` overall `80.3% R@50 / 93.9% Ctr`.
- **Zero-Interference 10-Role Semantics (`Aether-v5-Omega-S` & `Aether-v4-Omega-S-FastOpt`)**: Frozen-detector stop-gradient `RoleHeadV4` exported via lossless `compat_logits = obj + (role - max(role))` achieves **`0.0000` float32 max box/score drift** against the 1-class base detector (`210.5 ms` on `v5-Omega-S`, `230.8 ms` on `v4-Omega-S-FastOpt`).

- **Weights (Apache-2.0 ONNX)**: [huggingface.co/minpeter/aether](https://huggingface.co/minpeter/aether)
- **iOS Agent Runtime**: [github.com/minpeter/agent-iphone](https://github.com/minpeter/agent-iphone)

---

## Release Lineup (Pure Apache-2.0 CPU ONNX)

All latencies were measured on the **exact same machine** (**AMD Ryzen Threadripper PRO 3945WX**, 4 intra-op / 1 inter-op threads, `OMP_WAIT_POLICY=PASSIVE`, `onnxruntime 1.32.0`, FP32) via 16-round interleaved zero-load calibrated benchmarking (`sess.run` median). File sizes in `registry.py` and the table below are in **MiB (`bytes / 1024²`)**.

| Model | Backbone | Size (MiB) | Input | 4T CPU `sess` | Classes | Default `Conf`¹ | Best For |
|---|---|---:|---:|---:|---:|---:|---|
| **`aether-v5-m`** *(Default)* | `HGNetV2-B2` | **36.9** | `640` | **155 ms** | `1` | `0.50` | Universal default (`#1` v5 `79.4% R@50`, `1.84×` faster than `v4-s`) |
| **`aether-v5-fast`** | `HGNetV2-B1` | **21.0** | `640` | **108 ms** | `1` | `0.50` | Best speed/accuracy balance (`79.1% R@50 / 93.5% Ctr`, beats `YOLO11s`) |
| **`aether-v5-nano`** | `MobileNetV4-Conv-S` | **13.6** | `640` | **58 ms** | `1` | `0.45` | Ultra-fast CPU / edge (`58.4 ms`, faster than OmniParser, zero AGPL) |
| **`aether-v5-s`** | `HGNetV2-B2` | **37.3** | `768` | **197 ms** | `1` | `0.50` | High-res `768px` dense mobile screens (`87.4%` `val_ios_real` MaxR) |
| **`aether-v5-omega-s`** | `HGNetV2-B2` | **38.5** | `768` | **211 ms** | **`10 roles`** | `0.50` | Fast 10-role UI semantics (`0.0000` max box/score drift vs `v5-s`) |
| **`aether-v4-s-fastopt`** | `HGNetV2-B2` | **38.2** | `768` | **243 ms** | `1` | `0.40` | Peak overall accuracy (`#1` `80.3% R@50 / 93.9% Ctr`, lossless `-41 ms`) |
| **`aether-v4-turbo-fastopt`** | `HGNetV2-B0` | **14.2** | `640` | **87 ms** | `1` | `0.40` | Lossless fastopt drop-in upgrade for `aether-v4-turbo` (`-15 ms`) |
| **`aether-v4-omega-s-fastopt`** | `HGNetV2-B2` | **39.6** | `768` | **231 ms** | **`10 roles`** | `0.40` | Peak-accuracy 10-role semantics (`80.3% R@50`, `70.7%` role acc, `0.0000` drift) |

¹ *For `v5-*`, `conf=0.45–0.50` yields ~19–21 crisp boxes/screen on `ScreenSpot-v2` and matches peak F1 on dense mobile screens; lower to `conf=0.40` if you prefer denser (~25 boxes/screen) universal recall.*

---

## 1. Zero-Shot Public Benchmark — `ScreenSpot-v2` ALL-1,272 (Mobile + Desktop + Web)

Evaluated **zero-shot** (zero ScreenSpot-v2 images in training) across all **612 unique screens / 1,272 ground-truth targets** in [`OS-Copilot/ScreenSpot-v2`](https://huggingface.co/datasets/OS-Copilot/ScreenSpot-v2) (`501` Mobile: iOS + Android + Shop; `334` Desktop: Windows + macOS; `437` Web: GitLab + Forum + Shop + Tool).

Because `ScreenSpot-v2` annotates 1–3 target elements per screen rather than exhaustive layouts, we report **both** each model's default operating point **and** strict budget-matched `Top-30` / `Top-50` proposal caps. `Ctr` checks whether any proposed box's tap center `(cx, cy)` falls inside the target; `R@50` requires strict `IoU ≥ 0.50`.

| Model | License | Size (MiB) | 4T CPU `sess` | Default `Conf` (`bx/img`) | Default `Ctr` / `R@50` | Top-30 `Ctr` / `R@50` | Top-50 `Ctr` / `R@50` | Top-50 `R@50` (`Mobile` / `Desktop` / `Web`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`Aether-v5-Nano`** | **Apache-2.0** | **13.6** | **58.4 ms** | `0.45` (`20.5`) | 75.2% / 59.9% | 83.2% / 69.0% | 91.8% / 77.6% | 83.6% / 74.6% / 73.0% |
| **`Aether-v5-Fast`** | **Apache-2.0** | **21.0** | **107.5 ms** | `0.50` (`18.5`) | 72.6% / 56.2% | **84.0%** / 68.7% | **93.5%** / 79.1% | **84.8%** / 76.6% / 74.4% |
| **`Aether-v5-M`** *(Default)* | **Apache-2.0** | **36.9** | **154.7 ms** | `0.50` (`19.7`) | 75.6% / 58.7% | 83.7% / 69.2% | 92.8% / **79.4%** | 84.6% / **77.8%** / 74.6% |
| **`Aether-v5-S`** | **Apache-2.0** | **37.3** | **196.8 ms** | `0.50` (`20.8`) | 77.6% / 60.8% | 83.4% / 68.5% | 93.1% / 78.8% | 84.2% / 76.3% / 74.4% |
| **`Aether-v5-Omega-S`** *(10-Role)* | **Apache-2.0** | **38.5** | **210.5 ms** | `0.50` (`20.8`) | 77.6% / 60.8% | 83.4% / 68.5% | 93.1% / 78.8% | 84.2% / 76.3% / 74.4% |
| **`Aether-v4-S-FastOpt`** | **Apache-2.0** | **38.2** | **243.2 ms** | `0.40` (`26.2`) | **85.2%** / **69.3%** | **84.0%** / **70.3%** | **93.9%** / **80.3%** | **84.8%** / **78.1%** / **76.7%** |
| **`Aether-v4-Omega-S-FastOpt`** | **Apache-2.0** | **39.6** | **230.8 ms** | `0.40` (`26.2`) | **85.2%** / **69.3%** | **84.0%** / **70.3%** | **93.9%** / **80.3%** | **84.8%** / **78.1%** / **76.7%** |
| **`Aether-v4-Turbo-FastOpt`** | **Apache-2.0** | **14.2** | **86.9 ms** | `0.40` (`23.6`) | 78.5% / 59.3% | 81.0% / 64.8% | 91.4% / 75.9% | 81.4% / 74.6% / 70.5% |
| *Aether-v4-S (original)* | *Apache-2.0* | *38.3* | *284.6 ms* | *`0.40` (`26.2`)* | *85.2% / 69.3%* | *84.0% / 70.3%* | *93.9% / 80.3%* | *84.8% / 78.1% / 76.7%* |
| *OmniParser YOLOv8 (raw)*¹ | *AGPL-3.0* | *11.6* | *64.1 ms* | *`0.15` (`26.3`)* | *72.9% / 60.5%* | *79.6% / 67.5%* | *88.8% / 77.7%* | *83.0% / 72.5% / 75.5%* |

¹ *OmniParser YOLOv8 is evaluated raw (no dark-mode gamma lift) at `conf=0.15` (`26.3 bx/img`). Top-50 Mobile / Desktop / Web Center-Hit for `Aether-v5-M`: **98.8% Mobile**, **92.2% Desktop**, **86.5% Web**; for `Aether-v4-S-FastOpt`: **98.8% Mobile**, **91.3% Desktop**, **90.2% Web**.*

---

## 2. Unified Cross-OS & Same-Dataset Controlled Proof (6 Architectures, Identical v4/v5 Data)

Every model below was trained on the **100% identical v4 2-Stage dataset** (Stage 1 Universal `18,568` images across 7 OSes → Stage 2 Exhaustive-Cal `6,786` images with `0%` partial A11y annotations; `v5` additionally applies training-time `v4-S` Soft-KD + REPA distillation) and benchmarked in the exact same 4T CPU ONNX Runtime session.

| Model (All on Identical Training Data) | Backbone & Pretrain | License | Size | Input | 4T CPU `sess` | `SS-v2` Top-50 `Ctr` / `R@50` | `OpenMobbin` Unseen `F1` / `AP` / `DS`¹ | `val_ios_real` `F1` / `AP` / `MaxR` | `val_real_dev` `F1` / `AP` | `val_web` `F1` / `AP` |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Aether-v5-Nano`** | `MobileNetV4-S` (IN-1k) | **Apache-2.0** | **13.6 MiB** | 640 | **58 ms** | 91.8% / 77.6% | 80.5% / 87.0% / 77.3% | 64.5% / 64.4% / 82.3% | 59.0% / 55.1% | 62.8% / 64.0% |
| **`Aether-v5-Fast`** | `HGNetV2-B1` (IN-1k) | **Apache-2.0** | **21.0 MiB** | 640 | **108 ms** | 93.5% / 79.1% | 82.0% / 87.7% / 80.6% | 66.9% / 68.2% / 83.7% | 62.5% / 60.9% | 64.1% / 66.1% |
| **`Aether-v5-M`** *(Default)* | `HGNetV2-B2` (IN-1k) | **Apache-2.0** | **36.9 MiB** | 640 | **155 ms** | 92.8% / **79.4%** | **83.7%** / 89.7% / 81.1% | 67.2% / 69.3% / 85.7% | 62.6% / 61.8% | **67.6%** / 69.6% |
| **`Aether-v5-S`** | `HGNetV2-B2` (IN-1k) | **Apache-2.0** | **37.3 MiB** | 768 | **197 ms** | 93.1% / 78.8% | 83.5% / 89.5% / 81.0% | 67.3% / 69.1% / 87.4% | 62.2% / 61.4% | 65.9% / 68.6% |
| **`Aether-v4-S-FastOpt`** | `HGNetV2-B2` (IN-1k) | **Apache-2.0** | **38.2 MiB** | 768 | **243 ms** | **93.9%** / **80.3%** | **83.7%** / 90.5% / **82.2%** | 68.5% / 70.4% / 88.8% | 64.6% / 63.3% | 67.2% / 70.1% |
| `Aether-S v3.1-arch` *(Control)* | `HGNetV2-B2` (IN-1k) | Apache-2.0 | 32.9 MiB | 768 | 323 ms | 93.3% / 76.7% | 83.5% / 89.1% / 80.3% | 67.3% / 66.5% / 82.9% | 63.3% / 60.4% | **69.7%** / **72.5%** |
| `CenterNet-UI` *(Control)* | `HGNetV2-B2` (IN-1k) | Apache-2.0 | 26.4 MiB | 768 | 260 ms | 92.5% / 72.5% | 80.7% / 84.0% / 76.0% | 67.1% / 63.0% / 80.3% | 63.6% / 60.7% | 69.2% / 69.7% |
| `YOLO11s-640` *(Control, 50ep)* | `CSPDarknet` (COCO) | AGPL-3.0 | 36.1 MiB | 640 | 109 ms | 92.5% / 78.8% | 82.3% / 87.9% / 76.9% | **70.2%** / **72.2%** / 85.3% | **68.3%** / **67.2%** | 64.6% / 65.2% |
| `RT-DETRv2-R34-640` *(Control)* | `ResNet-34` (COCO) | Apache-2.0 | 119.9 MiB | 640 | 385 ms | 92.7% / 78.1% | 83.1% / **90.8%** / 81.9% | 70.2% / 70.8% / **89.6%** | 67.1% / 65.0% | 68.9% / 71.8% |
| `D-FINE-s-640` *(Control)* | `HGNetV2-B2` (O365+COCO) | Apache-2.0 | 39.5 MiB | 640 | 185 ms | 92.5% / 78.3% | 80.2% / 88.9% / 75.2% | 66.5% / 68.6% / 89.1% | 63.4% / 63.6% | 64.9% / 67.8% |

¹ *`OpenMobbin Unseen`: 37 held-out real iOS/iPadOS apps (zero app overlap with training); `DS` = Dense-Small R@50. `val_ios_real` (149 screens) & `val_real_device` (66 Korean physical iPad screens) are private dark-skewed splits; `val_web` (474 web screens).*

### Honest Speed vs. Accuracy Guide
- **Need `< 65 ms` CPU (faster than OmniParser, zero AGPL)**: **`aether-v5-nano`** (`58.4 ms`, `13.6 MiB`).
- **Need `~100 ms` CPU (faster & higher recall than `YOLO11s` & `D-FINE-s`)**: **`aether-v5-fast`** (`107.5 ms`, `21.0 MiB`, `79.1% R@50 / 93.5% Ctr`).
- **Best default all-rounder across Mobile, Desktop & Web**: **`aether-v5-m`** (`154.7 ms`, `36.9 MiB`, `79.4% R@50`, `1.84×` faster than `v4-s`).
- **Need absolute peak cross-OS accuracy (`#1` overall)**: **`aether-v4-s-fastopt`** (`243.2 ms`, `38.2 MiB`, `80.3% R@50 / 93.9% Ctr`, lossless `-41.4 ms` speedup over `v4-s`).
- **Where external baselines still excel**: On dark-skewed private mobile-only splits (`val_ios_real` / `val_real_device`), COCO-pretrained `YOLO11s-640` (AGPL-3.0) and `3.1×`-larger `RT-DETRv2-R34` (`120 MiB`, `385 ms`) retain `+1.7–3.7 pp` higher peak F1. Conversely, AetherUI v5 & v4-FastOpt lead **unseen cross-OS zero-shot generalization** (`ScreenSpot-v2` & `OpenMobbin` Dense-Small) across the entire `58–243 ms` CPU Pareto frontier under pure **Apache-2.0**.

---

## 3. Zero-Interference 10-Role Semantic Heads (`v5-Omega-S` & `v4-Omega-S-FastOpt`)

Joint 10-role training in v3.1 caused `-2.6 pp` box-F1 degradation vs. the 1-class base detector. Both **`Aether-v5-Omega-S`** and **`Aether-v4-Omega-S-FastOpt`** freeze the 1-class backbone/neck/decoder, train a stop-gradient **`RoleHeadV4`** on contradiction-cleaned 10-role supervision, and export losslessly in the exact same 2-tensor ONNX format via:

```text
compat_logits[q, c] = obj_logit[q] + (role_logit[q, c] - max_k role_logit[q, k])
  => max_c sigmoid(compat_logits[q, c]) == sigmoid(obj_logit[q])   (exact 0.0000 float32 diff!)
```

| Model (`val_ios_real_semantic10`, 149 screens) | 4T CPU `sess` | Box F1@50 vs Base | Matched Role Acc | Matched Macro-F1 | `val_real_dev` Role Acc | Strongest Roles (Matched F1) |
|---|---:|---:|---:|---:|---:|---|
| *Aether-Omega-S v2 (v3.1)* | *314 ms* | *-2.60 pp* | *50.0%* | *29.1%* | *—* | *`keyboard_key` 68.2%, `search_field` 40.5%* |
| **`Aether-v5-Omega-S`** *(v5)* | **`211 ms`** | **`0.0000 pp`** *(0.0 diff)* | **`69.1%`** | **`58.1%`** | **`66.6%`** | **`keyboard_key` 91.1%, `list_row` 82.9%, `search_field` 70.4%, `tab` 62.8%, `chip_or_link` 61.6%** |
| **`Aether-v4-Omega-S-FastOpt`** *(v4)* | **`231 ms`** | **`0.0000 pp`** *(0.0 diff)* | **`70.7%`** | **`60.6%`** | **`63.6%`** | **`keyboard_key` 87.1%, `list_row` 84.0%, `tab` 69.1%, `chip_or_link` 67.1%, `search_field` 66.1%** |

The 10 semantic role IDs (unchanged since v3.1, drop-in compatible):
```text
0: button             5: tab
1: icon_button        6: list_row
2: nav_back_close     7: keyboard_key
3: search_field       8: media_map_control
4: switch             9: chip_or_link
```

---

## Quickstart (Pure CPU ONNX, No PyTorch Required)

```bash
pip install git+https://github.com/minpeter/aether.git
```

### Python API

```python
from aether_ui import AetherDetector, annotate_image

# Auto-downloads SHA-256 verified ONNX weights from huggingface.co/minpeter/aether
detector = AetherDetector("aether-v5-m")  # default (155 ms CPU); or "aether-v5-nano", "aether-v5-fast", "aether-v4-s-fastopt", "aether-v5-omega-s"
detections = detector.detect("screenshot.png")  # pass nms_iou=None for strict zero-NMS

for d in detections[:5]:
    print(d.role, round(d.score, 3), (round(d.x1), round(d.y1), round(d.x2), round(d.y2)))

annotate_image("screenshot.png", detections).save("annotated.png")
```

### CLI

```bash
aether-detect screenshot.png --out annotated.png                                # uses aether-v5-m (155 ms) by default
aether-detect screenshot.png --model aether-v5-nano --out nano.png              # 58 ms 4T CPU (13.6 MiB)
aether-detect screenshot.png --model aether-v5-fast --out fast.png              # 108 ms 4T CPU (21.0 MiB)
aether-detect screenshot.png --model aether-v4-s-fastopt --out peak.png         # 243 ms 4T CPU (80.3% R@50)
aether-detect screenshot.png --model aether-v5-omega-s --json                   # 10-role semantic JSON (211 ms)
```

---

## Architecture & Speed Breakthroughs (`AetherUI v5`)

1. **Asymmetric FastNeck (`P2=64ch`, `P3/P4/P5=fpn_dim`) + StripConv + FastAxial**: Keeps Stride-4 P2 high-resolution detail for tiny mobile icons/keys while cutting high-resolution P2 FLOPs `3×` via a compact `64`-channel P2 branch, wide `k=9` horizontal StripConv at P4, and contiguous 4D FastAxial context at P5.
2. **Post-TopK Proposal Projection (`DenseProposalHeadV5`)**: Projects `in_dim → dec_dim` **only** on selected Top-K query tokens (`460×` less P2 projection compute) and exports static `B=1` 1D `Gather` ops for fast x86 CPU execution.
3. **Native ONNX Opset-17 `GridSample` (`CardinalEdgeSampler`)**: Replaces manual 4-corner `GatherElements` interpolation with fused ONNX `GridSample`, eliminating CPU memory-gather bottlenecks during iterative decoder refinement.
4. **Built-In Lossless Export Optimizer (`LAB-Fold` + `mem_pos_const` + `onnxslim`)**: Algebraically folds `HGNetV2 LearnableAffineBlock` scaling into adjacent ops, freezes constant positional buffers, reparameterizes `timm` blocks, and validates numerical parity (`0.00 pp` drift) — the same graph surgery powers zero-retrain **`v4-FastOpt`**.
5. **`v4-S` Soft-KD + REPA Distillation & `768 → 640` Warm-Start (`v5-M`)**: Distilling `v5` speed architectures from the `80.3%` `v4-S` teacher (plus warm-starting `v5-M` from `v5-S` `768 → 640`) transfers cross-OS recall into `58–155 ms` CPU models.
6. **Zero-Change ONNX Drop-In Contract**: Unchanged across v3.1 → v4 → v5 (`pixel_values` `[1, 3, S, S]` FP32 RGB `[0, 1]` letterboxed with `114/255` + smooth dark-mode gamma ramp → `logits` `[1, Q, C]`, `pred_boxes` `[1, Q, 4]` normalized `cxcywh`). Zero runtime code changes required for Python `aether_ui` or Rust `agent-iphone`.

---

## Methodology, INT8 Caveat & Legacy Archive

- **Why FP32 Is Default on x86 CPU**: As established in our v3.1 INT8 quantization ablation on non-VNNI x86 CPUs (AMD Zen 3 AVX2), Dynamic/Static QDQ INT8 reduces disk size ~3× but incurs `1.36–1.98×` higher ORT inference latency and `-1.2 to -3.0 pp` F1 loss. We ship FP32 ONNX as the CPU default.
- **Training Code**: Full standalone PyTorch trainers and ONNX opset-17 exporters live in [`training/train_aether_ui_v5.py`](training/train_aether_ui_v5.py) and [`training/train_aether_ui_v4.py`](training/train_aether_ui_v4.py) (see [`training/README.md`](training/README.md)).
- **Backward Compatibility**: All v4 (`aether-v4-s`, `aether-v4-turbo`, `aether-v4-omega-s`) and v3.1 (`aether-nano-v1`, `aether-s-v1`, `aether-pro-v2`, `aether-omega-s-v2`, `aether-omega-pro-v1`) model IDs and original SHA-256 ONNX files remain untouched on Hugging Face and supported in `aether_ui.registry.MODELS`.

<details>
<summary><b>Legacy AetherUI v4 (Original) & v3.1 Mobile-First Models (Single-Machine 4T CPU Reference)</b></summary>

| Model | Version | Backbone | Size (MiB) | Input | 4T CPU `sess` | `SS-v2` Top-50 `R@50` | `val_ios_real` F1@50 | Classes | Conf |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `aether-v4-s` | v4 | `HGNetV2-B2` | 38.3 | 768 | 285 ms | 80.3% | 68.5% | 1 | `0.40` |
| `aether-v4-turbo` | v4 | `HGNetV2-B0` | 14.2 | 640 | 102 ms | 75.9% | 63.9% | 1 | `0.40` |
| `aether-v4-omega-s` | v4 | `HGNetV2-B2` | 39.7 | 768 | 316 ms | 80.3% | 68.5% | 10 roles | `0.40` |
| `aether-nano-v1` | v3.1 | `HGNetV2-B0` | 12.3 | 768 | 194 ms | — | 68.5% | 1 | `0.55` |
| `aether-s-v1` | v3.1 | `HGNetV2-B2` | 32.8 | 768 | 323 ms | 74.9% | 70.5% | 1 | `0.55` |
| `aether-pro-v2` | v3.1 | `HGNetV2-B5` | 160.3 | 960 | 1309 ms | — | 70.8% | 1 | `0.70` |
| `aether-omega-s-v2` | v3.1 | `HGNetV2-B2` | 31.5 | 768 | 314 ms | — | 67.9% | 10 roles | `0.45` |
| `aether-omega-pro-v1` | v3.1 | `HGNetV2-B5` | 162.2 | 960 | 1359 ms | — | 69.8% | 10 roles | `0.55` |

</details>

## License

Apache License 2.0 — see [LICENSE](LICENSE).
