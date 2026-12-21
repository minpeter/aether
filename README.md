# AetherUI (v4)

**Fast, Apache-2.0 universal cross-OS UI element detection & zero-interference 10-role semantic ONNX models for CPU GUI agents.**

Built for [agent-iphone](https://github.com/minpeter/agent-iphone) and cross-platform GUI agents (**iOS, Android, macOS, Windows, Linux, Web, Tablet**) when OS Accessibility Trees are missing, incomplete, or obstructed (custom canvases, webviews, media players, maps, keyboards, remote desktops).

![AetherUI v4 Single-Machine 4T CPU Pareto Frontier & 6-Architecture Same-Dataset Controlled Proof](assets/pareto_frontier.png)

### What's New in v4
- **Universal 7-OS Generalization (`#1` Across Mobile, Desktop & Web)**: Zero-shot on public [`ScreenSpot-v2`](https://huggingface.co/datasets/OS-Copilot/ScreenSpot-v2) ALL-1,272 targets, **`Aether-v4-S`** (`38.3 MB`, `285 ms` 4T CPU) hits **`85.2%` Default Center-Hit / `69.3%` R@50** (`+12.3 pp` Ctr over OmniParser at matching ~26 boxes/screen) and **`93.9%` Top-50 Center-Hit / `80.3%` R@50 (`#1` on Mobile, Desktop, AND Web)** — surpassing `OmniParser` on strict `IoU@50` (`+2.6 pp`).
- **6-Architecture Same-Dataset Controlled Proof**: Trained on the **100% identical v4 2-Stage dataset**, `Aether-v4-S` beats `Aether-S v3.1-arch`, `CenterNet-UI`, `D-FINE-s` (Objects365+COCO), `RT-DETRv2-R34` (`3.1×` larger), and `YOLO11s` (AGPL) on both unseen cross-OS `ScreenSpot-v2` and unseen 37-app `OpenMobbin` dense-small recall. Comparing exact same-backbone `HGNetv2-B2 @ 768px` (`v3.1-arch` → `v4-S`) isolates **`-11.9%` faster CPU latency (`323 → 285 ms`)**, **`+3.6 pp` ScreenSpot-v2 R@50**, and **`+3.83 pp` `val_ios_real` AP@50** from pure architecture alone.
- **Sub-105 ms Edge Model (`Aether-v4-Turbo`)**: `14.2 MB` pure Apache-2.0 (`102 ms` 4T CPU) — `1.90×` faster than `Aether-Nano v1`, faster and `2.5×` smaller than `YOLO11s-640` (`109 ms`, `36.1 MB`), and `+5.6 pp` Default Center-Hit over `OmniParser`.
- **Zero-Interference 10-Role Semantics (`Aether-v4-Omega-S`)**: Frozen-detector stop-gradient `RoleHeadV4` exported via lossless `compat_logits = obj + (role - max(role))` achieves **`0.0000` float32 max box/score drift** vs `Aether-v4-S` while doubling 10-role Macro-F1 (**`29.1% → 60.6%`**, `2.08×`) and raising role accuracy from **`50.0% → 70.7%`**.

- **Weights (Apache-2.0 ONNX)**: [huggingface.co/minpeter/aether](https://huggingface.co/minpeter/aether)
- **iOS Agent Runtime**: [github.com/minpeter/agent-iphone](https://github.com/minpeter/agent-iphone)

---

## Release Lineup (Pure Apache-2.0 CPU ONNX)

All latencies were measured on the **exact same idle machine** (**AMD Ryzen Threadripper PRO 3945WX**, 4 intra-op / 1 inter-op threads, `OMP_WAIT_POLICY=PASSIVE`, `onnxruntime 1.32.0`, FP32) via 12-round interleaved benchmarking (`sess.run` median / full end-to-end median including letterbox + dark-mode gamma lift + decode). File sizes are in MiB (`bytes / 1024²`).

| Model | Backbone | Size | Input | 4T CPU (`sess` / `e2e`) | Classes | Default `Conf`¹ | Best For |
|---|---|---:|---:|---:|---:|---:|---|
| **`aether-v4-s`** *(Default)* | `HGNetv2-B2` | **38.3 MB** | `768` | **285** / 326 ms | `1` | `0.40` | Universal cross-OS flagship (`#1` ScreenSpot-v2 & OpenMobbin) |
| **`aether-v4-turbo`** | `HGNetv2-B0` | **14.2 MB** | `640` | **102** / 143 ms | `1` | `0.40` | Sub-105 ms CPU / edge deployments (`2.5×` smaller than YOLO11s) |
| **`aether-v4-omega-s`** | `HGNetv2-B2` | **39.7 MB** | `768` | **316** / 352 ms | **`10 roles`** | `0.40` | Drop-in 10-role UI semantics with `0.0000 pp` box degradation |

¹ *`conf=0.40` is calibrated for balanced universal recall across Mobile, Desktop, and Web (~24–26 boxes/screen on ScreenSpot-v2). For tighter precision on dense mobile-only screens, raise `conf=0.50–0.55`.*

---

## 1. Zero-Shot Public Benchmark — `ScreenSpot-v2` ALL-1,272 (Mobile + Desktop + Web)

Evaluated **zero-shot** (zero ScreenSpot-v2 images in training) across all **612 unique screens / 1,272 ground-truth targets** in [`OS-Copilot/ScreenSpot-v2`](https://huggingface.co/datasets/OS-Copilot/ScreenSpot-v2) (`501` Mobile: iOS + Android + Shop; `334` Desktop: Windows + macOS; `437` Web: GitLab + Forum + Shop + Tool).

Because `ScreenSpot-v2` annotates 1–3 target elements per screen rather than exhaustive layouts, we report **both** each model's default operating point (~22–26 boxes/screen) **and** strict budget-matched `Top-30` / `Top-50` proposal caps. `Ctr` checks whether any proposed box's tap center `(cx, cy)` falls inside the target; `R@50` requires strict `IoU ≥ 0.50`.

| Model | License | Size | 4T CPU `sess` | Default `Conf` (`bx/img`) | Default `Ctr` / `R@50` | Top-30 `Ctr` / `R@50` | Top-50 `Ctr` / `R@50` | Top-50 `R@50` (`Mobile` / `Desktop` / `Web`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`Aether-v4-S`** *(Default)* | Apache-2.0 | **38.3 MB** | **285 ms** | `0.40` (`26.2`) | **85.2%** / **69.3%** | 84.0% / **70.3%** | **93.9%** / **80.3%** | **84.8%** / **78.1%** / **76.7%** |
| **`Aether-v4-Omega-S`** *(10-Role)* | Apache-2.0 | **39.7 MB** | **316 ms** | `0.40` (`26.2`) | **85.2%** / **69.3%** | 84.0% / **70.3%** | **93.9%** / **80.3%** | **84.8%** / **78.1%** / **76.7%** |
| **`Aether-v4-Turbo`** | Apache-2.0 | **14.2 MB** | **102 ms** | `0.40` (`23.6`) | 78.5% / 59.3% | 81.0% / 64.8% | 91.4% / 75.9% | 81.4% / 74.6% / 70.5% |
| *Aether-S v1 (v3.1 data)* | *Apache-2.0* | *32.8 MB* | *323 ms* | *`0.55` (`22.5`)* | *82.6% / 62.8%* | *84.4% / 66.8%* | *92.1% / 74.9%* | *78.0% / 70.4% / 74.8%* |
| *RT-DETRv2-R34 (v3.1 data)* | *Apache-2.0* | *119.9 MB* | *395 ms* | *`0.50` (`26.4`)* | *83.2% / 63.8%* | *82.5% / 65.6%* | *91.0% / 74.0%* | *80.0% / 68.9% / 70.9%* |
| *OmniParser YOLOv8 (raw)*¹ | *AGPL-3.0* | *11.6 MB* | *64 ms* | *`0.15` (`26.3`)* | *72.9% / 60.5%* | *79.6% / 67.5%* | *88.8% / 77.7%* | *83.0% / 72.5% / 75.5%* |

¹ *OmniParser YOLOv8 is evaluated raw (no dark-mode gamma lift) at `conf=0.15` (`26.3 bx/img`, matching `Aether-v4-S`'s `26.2 bx/img`). Top-50 Mobile / Desktop / Web Center-Hit for `Aether-v4-S`: **98.8% Mobile** (`98.7%` iOS, `98.6%` Android, `100%` Shop), **91.3% Desktop**, **90.2% Web**.*

---

## 2. Same-Dataset Controlled Ablation (6 Architectures, 100% Identical v4 Data)

To verify that `AetherUI v4`'s gains stem from **genuine architectural improvements** rather than dataset changes alone, we trained **6 distinct detector architectures** on the **100% identical v4 2-Stage dataset** (Stage 1 Universal `18,568` images across 7 OSes → Stage 2 Exhaustive-Cal `6,786` images with `0%` partial A11y annotations) and benchmarked every exported ONNX in the exact same zero-load 4T CPU session.

| Architecture (All on Identical v4 Data) | Backbone & Pretrain | License | Size | Input | 4T CPU `sess` | `SS-v2` Top-50 `Ctr` / `R@50` | `SS-v2` Top-30 `R@50` | `OpenMobbin` Unseen `F1` / `AP` / `DS`¹ | `val_ios_real` `F1` / `AP` / `MaxR` | `val_real_dev` `F1` / `AP` | `val_web` `F1` / `AP` |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Aether-v4-S`** *(Default)* | `HGNetv2-B2` (IN-1k) | **Apache-2.0** | **38.3 MB** | 768 | **285 ms** | **93.9%** / **80.3%** | **70.3%** | **83.7%** / 90.5% / **82.2%** | 68.5% / 70.4% / 88.8% | 64.6% / 63.3% | 67.2% / 70.1% |
| **`Aether-v4-Turbo`** | `HGNetv2-B0` (IN-1k) | **Apache-2.0** | **14.2 MB** | 640 | **102 ms** | 91.4% / 75.9% | 64.8% | 79.3% / 86.4% / 77.8% | 63.9% / 65.2% / 82.9% | 59.7% / 57.3% | 60.1% / 61.9% |
| `Aether-S v3.1-arch` *(Control)* | `HGNetv2-B2` (IN-1k) | Apache-2.0 | 32.9 MB | 768 | 323 ms | 93.3% / 76.7% | 68.3% | 83.5% / 89.1% / 80.3% | 67.3% / 66.5% / 82.9% | 63.3% / 60.4% | **69.7%** / **72.5%** |
| `CenterNet-UI` *(Control)* | `HGNetv2-B2` (IN-1k) | Apache-2.0 | 26.4 MB | 768 | 260 ms | 92.5% / 72.5% | 64.9% | 80.7% / 84.0% / 76.0% | 67.1% / 63.0% / 80.3% | 63.6% / 60.7% | 69.2% / 69.7% |
| `YOLO11s-640` *(Control, 50ep)* | `CSPDarknet` (COCO) | AGPL-3.0 | 36.1 MB | 640 | 109 ms | 92.5% / 78.8% | 68.2% | 82.3% / 87.9% / 76.9% | **70.2%** / **72.2%** / 85.3% | **68.3%** / **67.2%** | 64.6% / 65.2% |
| `RT-DETRv2-R34-640` *(Control)* | `ResNet-34` (COCO) | Apache-2.0 | 119.9 MB | 640 | 385 ms | 92.7% / 78.1% | 67.8% | 83.1% / **90.8%** / 81.9% | 70.2% / 70.8% / **89.6%** | 67.1% / 65.0% | 68.9% / 71.8% |
| `D-FINE-s-640` *(Control)* | `HGNetv2-B2` (O365+COCO) | Apache-2.0 | 39.5 MB | 640 | 185 ms | 92.5% / 78.3% | 67.6% | 80.2% / 88.9% / 75.2% | 66.5% / 68.6% / 89.1% | 63.4% / 63.6% | 64.9% / 67.8% |

¹ *`OpenMobbin Unseen`: 37 held-out real iOS/iPadOS apps (zero app overlap with training); `DS` = Dense-Small R@50. `val_ios_real` (149 screens) & `val_real_device` (66 Korean physical iPad screens) are our private dark-skewed splits; `val_web` (474 web screens).*

### Isolating Data Gain vs. Pure Architecture Gain (`HGNetv2-B2 @ 768px`)

| Step | What Changed | 4T CPU `sess` | `SS-v2` Top-50 `R@50` | `SS-v2` Default `R@50` | `val_ios_real` `AP@50` / `MaxR` |
|---|---|---:|---:|---:|---:|
| 1. `Aether-S v1` (v3.1 data) | Baseline | `323.1 ms` | `74.9%` | `62.8%` | `69.4%` / `84.4%` |
| 2. `Aether-S v3.1-arch` (v4 data) | **+v4 Dataset Only** *(same v3.1 arch)* | `323.2 ms` (`+0.0%`) | `76.7%` (**`+1.8 pp`**) | `64.0%` (**`+1.2 pp`**) | `66.5%` / `82.9%` |
| 3. **`Aether-v4-S`** (v4 data) | **+v4 Architecture Only** *(same v4 data)* | **`284.6 ms` (`-11.9%`)** | **`80.3%` (`+3.6 pp`)** | **`69.3%` (`+5.3 pp`)** | **`70.4%` (`+3.8 pp`) / `88.8%` (`+5.9 pp`)** |

- **Two-thirds of v4's `+5.4 pp` ScreenSpot-v2 R@50 leap — AND `-38.6 ms` (`-11.9%`) faster CPU latency — comes purely from the v4 architecture**, not just the dataset.
- **vs. `D-FINE-s-640` (same `HGNetv2-B2` backbone, Objects365 + COCO pretrained)**: `Aether-v4-S` wins **every single split** across all 4 local evaluations and all 3 `ScreenSpot-v2` OS domains (`+2.0 pp` SS-v2 Top-50 R@50, `+7.02 pp` OpenMobbin Dense-Small R@50, `+2.32 pp` `val_web` F1) while using **ImageNet-1k classification pretraining only** (no Objects365/COCO detection pretraining).
- **vs. `CenterNet-UI` (same `HGNetv2-B2 @ 768px`)**: `+7.8 pp` ScreenSpot-v2 Top-50 R@50 and `+6.48 pp` OpenMobbin AP@50 — proving global set-decoder reasoning decisively outperforms dense anchor-free heatmaps on unseen cross-OS layouts.
- **vs. `RT-DETRv2-R34-640` (`119.9 MB`, `385 ms`)**: `Aether-v4-S` beats it by `+2.2 pp` ScreenSpot-v2 Top-50 R@50 (`+1.2 pp` Ctr) while being **`3.1×` smaller** and **`26.1%` faster** on CPU.
- **Honest Tradeoffs (Where Controls Excel)**: On our private dark-skewed mobile splits (`val_ios_real` / `val_real_device`), 50-epoch COCO-pretrained `YOLO11s-640` (AGPL-3.0, `109 ms`) and `3.1×`-larger `RT-DETRv2-R34` (`120 MB`, `385 ms`) retain `+1.7–3.7 pp` higher peak F1 than `Aether-v4-S`, while `Aether-S v3.1-arch` retains slightly higher `val_web` F1 (`69.7%` vs `67.2%`). Conversely, `Aether-v4-S` dominates **unseen cross-OS generalization** (`#1` ScreenSpot-v2 Top-50 Ctr & R@50 across Mobile/Desktop/Web, `#1` Top-30 R@50, `#1` OpenMobbin F1 & Dense-Small R@50 — `+5.27 pp` DS over `YOLO11s`) under pure **Apache-2.0**.

---

## 3. Zero-Interference 10-Role Semantic Head (`Aether-v4-Omega-S`)

In v3.1, joint 10-role training caused `-2.6 pp` box-F1 degradation vs. the 1-class base detector. In v4, **`Aether-v4-Omega-S`** freezes the trained `Aether-v4-S` backbone/neck/decoder, trains a dedicated stop-gradient **`RoleHeadV4`** on contradiction-cleaned 10-role supervision (`54.2% → 0.0%` repeat-box contradiction rate), and exports losslessly in the exact same 2-tensor ONNX format via:

```text
compat_logits[q, c] = obj_logit[q] + (role_logit[q, c] - max_k role_logit[q, k])
  => max_c sigmoid(compat_logits[q, c]) == sigmoid(obj_logit[q])   (exact 0.0000 float32 diff!)
```

| Model (`val_ios_real_semantic10`, 149 screens) | Box F1@50 vs Base | Matched Role Acc | Matched Macro-F1 (10 roles) | `val_real_dev` Macro-F1 | Strongest Roles (Matched F1) |
|---|---:|---:|---:|---:|---|
| *Aether-Omega-S v2 (v3.1)* | *-2.60 pp* | *50.0%* | *29.1%* | *—* | *`keyboard_key` 68.2%, `search_field` 40.5%* |
| **`Aether-v4-Omega-S` (v4)** | **`0.0000 pp`** *(0.0 diff)* | **`70.7%` (`+20.7 pp`)** | **`60.6%` (`2.08×`)** | **`62.0%`** | **`keyboard_key` 87.1%, `list_row` 84.0%, `tab` 69.1%, `chip_or_link` 67.1%, `search_field` 66.1%, `icon_button` 65.3%** |

The 10 semantic role IDs (unchanged from v3.1, drop-in compatible):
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
detector = AetherDetector("aether-v4-s")  # default; or "aether-v4-turbo", "aether-v4-omega-s"
detections = detector.detect("screenshot.png")  # pass nms_iou=None for strict zero-NMS

for d in detections[:5]:
    print(d.role, round(d.score, 3), (round(d.x1), round(d.y1), round(d.x2), round(d.y2)))

annotate_image("screenshot.png", detections).save("annotated.png")
```

### CLI

```bash
aether-detect screenshot.png --out annotated.png                         # uses aether-v4-s by default
aether-detect screenshot.png --model aether-v4-turbo --out fast.png      # ~102 ms 4T CPU
aether-detect screenshot.png --model aether-v4-omega-s --json            # 10-role semantic JSON
```

---

## Architecture & Training Breakthroughs (`AetherUI v4`)

1. **FastNeck P2/P3/P4 + StripConv + Axial-P4**: Depthwise-separable HardSwish multi-scale pyramid retaining Stride-4 P2 high-resolution detail for tiny icons/keys, wide horizontal StripConv context for banners/list rows, and 3-pool Micro/Mid/Macro queries (`160+80+60` on `v4-s`; `130+60+50` on `v4-turbo`) with `3×3` RoI grid sampling and 2–3 layer full self-attention decoding — cutting CPU latency by `-11.9%` vs. v3.1.
2. **AP@50 Calibration & Recall-Tail Fix**: Confining `peak_logit` strictly to TopK proposal selection, detaching `init_xyxy`, training fresh per-layer `cls_heads` with unclamped `IoU^1.5` MAL/VFL (`neg_w = p²`), IoU-aware Hungarian matching, progressive layer weights, and balanced `{P2, P3, P4}` dense auxiliary supervision lifted `val_ios_real` AP@50 by `+3.83 pp` and MaxR by `+5.89 pp` over `v3.1-arch` on identical data.
3. **2-Stage Exhaustive-Cal Fix for Partial-Annotation Collapse**: Public Desktop/Web accessibility datasets (OS-Atlas, Aria-UI, ScreenParse) leave many visible icons unlabeled; training Stage 2 on them creates hard-negative score suppression (`14.2 bx/img` collapse on Desktop). Decoupling **Stage 1 Universal 7-OS pretraining** (`18,568` images) from **Stage 2 Exhaustive-Cal fine-tuning** (`6,786` images, `0%` partial A11y, `backbone_lr = 0.2×`) recovered `+36.2 pp` Desktop and `+35.5 pp` Web default Center-Hit while preserving cross-OS generalization.
4. **ONNX Drop-In Contract**: Unchanged from v3.1 (`pixel_values` `[1, 3, S, S]` FP32 RGB `[0, 1]` letterboxed with `114/255` + smooth dark-mode gamma ramp → `logits` `[1, Q, C]`, `pred_boxes` `[1, Q, 4]` normalized `cxcywh`). Zero runtime code changes required for Python `aether_ui` or Rust `agent-iphone`.

---

## Methodology, INT8 Caveat & Legacy v3.1 Archive

- **Why FP32 Is Default on x86 CPU**: As established in our v3.1 INT8 quantization ablation on non-VNNI x86 CPUs (AMD Zen 3 AVX2), Dynamic/Static QDQ INT8 reduces disk size ~3× but incurs `1.36–1.98×` higher ORT inference latency and `-1.2 to -3.0 pp` F1 loss. We ship FP32 ONNX as the CPU default.
- **Training Code**: Full standalone v4 PyTorch architecture, 2-stage + RoleHeadV4 training loop, and opset-17 ONNX exporter live in [`training/train_aether_ui_v4.py`](training/train_aether_ui_v4.py) (see [`training/README.md`](training/README.md)).
- **Backward Compatibility**: All v3.1 model IDs (`aether-nano-v1`, `aether-s-v1`, `aether-pro-v2`, `aether-omega-s-v2`, `aether-omega-pro-v1`) remain hosted on Hugging Face and supported in `aether_ui.registry.MODELS`.

<details>
<summary><b>Legacy AetherUI v3.1 Mobile-First Models (Single-Machine 4T CPU Reference)</b></summary>

| Model | Backbone | Size | Input | 4T CPU `sess` | `val_ios_real` F1@50 / AP@50 | `val_real_dev` F1@50 / AP@50 | Classes | Conf |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `aether-nano-v1` | `HGNetv2-B0` | 12.3 MB | 768 | 194 ms | 68.5% / 67.7% | 63.6% / 61.1% | 1 | `0.55` |
| `aether-s-v1` | `HGNetv2-B2` | 32.8 MB | 768 | 323 ms | 70.5% / 69.1% | 68.4% / 63.9% | 1 | `0.55` |
| `aether-pro-v2` | `HGNetv2-B5` | 160.3 MB | 960 | 1309 ms | 70.8% / 67.9% | 70.2% / 66.0% | 1 | `0.70` |
| `aether-omega-s-v2` | `HGNetv2-B2` | 31.5 MB | 768 | 314 ms | 67.9% / 62.3% | 64.9% / 56.8% | 10 roles | `0.45` |
| `aether-omega-pro-v1` | `HGNetv2-B5` | 162.2 MB | 960 | 1359 ms | 69.8% / 63.2% | 68.3% / 60.8% | 10 roles | `0.55` |

</details>

## License

Apache License 2.0 — see [LICENSE](LICENSE).
