# AetherUI (v6)

**Native dynamic aspect-ratio, pure Apache-2.0 CPU-first universal cross-OS UI element detection & zero-interference 10-role semantic ONNX models for GUI agents.**

Built for [agent-iphone](https://github.com/minpeter/agent-iphone), [agent-android](https://github.com/minpeter/agent-android), and cross-platform GUI agents (**iOS, Android, macOS, Windows, Linux, Web, Tablet**) when OS Accessibility Trees are missing, incomplete, or obstructed (custom canvases, webviews, media players, maps, keyboards, remote desktops).

![AetherUI v6 Native Dynamic Aspect-Ratio Frontier](assets/pareto_frontier.png)

### Launch Video

[![Watch AetherUI v6 Launch Video (1080p60 · 74s)](assets/aether_v6_launch_card.png)](https://huggingface.co/minpeter/aether#launch-video)

*74s · 1080p60 — All 148 real benchmark runs (v1 → v6), native stride-32 dynamic aspect-ratio architecture, and live 4-OS detection showcase (`Desktop · Web · Android · iPadOS`).*  
**[Play inline on Hugging Face](https://huggingface.co/minpeter/aether#launch-video)** · **[Direct MP4 (GitHub Release `v6.0.0`)](https://github.com/minpeter/aether/releases/download/v6.0.0/aether_v6_launch.mp4)** · **[Direct MP4 (Hugging Face)](https://huggingface.co/minpeter/aether/resolve/main/assets/aether_v6_launch.mp4)**

### What's New in v6
- **Native Dynamic Aspect-Ratio ONNX (`stride=32`, Zero Square Padding Waste)**: Standard square detectors waste **40–55%** of FLOPs running convolutions over empty gray letterbox bars on `16:9` Desktop/Web (`768×448`) and `9:19.5`/`9:20` Mobile (`384×768`) screens. AetherUI v6 computes exact stride-32 runtime canvases (`compute_dynamic_canvas`), dynamic 2D SinCos positional embeddings, and dynamic-axis ONNX graphs — slashing real-screen pixels by **`41%`** and speeding up CPU inference by **`1.51×–1.62×`** with zero accuracy drop.
- **Breaks the Sub-40 ms CPU Barrier (`Aether-v6-Nano`)**: `12.8 MiB` (`13.5 MB`) `MobileNetV4-Conv-S dyn640` runs in **`38.6 ms`** on 4-thread CPU (`35.0 ms` iPhone `9:19.5`, `39.9 ms` Desktop `16:9`) — **`1.66×` faster than OmniParser YOLOv8 (`64.1 ms`, AGPL-3.0)** while scoring **`+6.3 pp` higher Default Center-Hit (`79.2%` vs `72.9%`)** and **`+3.8 pp` higher Default R@50 (`64.3%` vs `60.5%`)** under pure **Apache-2.0**.
- **OmniParser Speed, Way Beyond OmniParser Accuracy (`Aether-v6-Fast`)**: `20.2 MiB` (`21.2 MB`) `HGNetV2-B1 dyn640` runs in **`66.5 ms`** (`59.3 ms` mobile, `69.6 ms` 16:9) — **`1.64×` faster than `YOLO11s` (`109.2 ms`, AGPL)** and **`+5.5 pp` higher Default R@50 (`66.0%` vs `60.5%`) / `+9.9 pp` higher Default Ctr (`82.8%` vs `72.9%`)** than OmniParser.
- **Desktop/Web & Top-30 Champion (`Aether-v6-M`)**: `35.9 MiB` (`37.6 MB`) `HGNetV2-B2` (`Objects365+COCO`, pure Apache-2.0, `dyn768`) runs in **`132.2 ms`** and sets all-time highs on **`ScreenSpot-v2` Top-30 (`71.7% R@50 / 84.8% Ctr`)**, **Default Ctr (`86.5%`)**, **Desktop Top-50 (`79.9%`)**, and **Web Top-50 (`76.9%`)**.
- **New Universal Flagship (`Aether-v6-S`, New Default)**: `37.1 MiB` (`38.9 MB`) `HGNetV2-B2 dyn768` trained with WBF-completed 16:9 exhaustive Stage 2 runs in **`152.7 ms`** (`1.59×` faster than `v4-S-FastOpt`'s `243.2 ms`, `1.86×` faster than original `v4-S`, and faster than `640px` square `v5-M`!) while setting all-time highs in **Default R@50 (`71.1%`)**, **Icon Top-50 R@50 (`73.1%`)**, **unseen 37-app `OpenMobbin` (`84.17% F1 / 90.60% AP50 / 97.06% MaxR`)**, **`val_ios_real` AP50 (`71.42%`)**, and **`val_web` (`68.67% F1 / 71.85% AP50`)**.
- **Zero-Interference 10-Role Semantics (`Aether-v6-Omega-S`)**: Frozen `aether-v6-s` (`771/771` tensors) + stop-gradient `RoleHeadV4` exported losslessly via `compat_logits = obj + (role - max(role))` runs in **`153.7 ms`** (`+1.0 ms` vs `v6-S`) with **`0.0000 pp` F1/AP50/MaxR drift** (`1.62e-5` decoded score parity, `0.0017 px` box parity) and **`69.3%` Matched Role Acc / `59.5%` Macro-F1** (beats `v5-Omega-S` at `1.37×` faster speed).

- **Weights (Apache-2.0 ONNX)**: [huggingface.co/minpeter/aether](https://huggingface.co/minpeter/aether)
- **Mobile Agent Runtimes**: [github.com/minpeter/agent-iphone](https://github.com/minpeter/agent-iphone) · [github.com/minpeter/agent-android](https://github.com/minpeter/agent-android)

---

## Release Lineup (Pure Apache-2.0 CPU ONNX)

All latencies are single-machine **AMD Ryzen Threadripper PRO 3945WX** 4-thread CPU FP32 ONNX Runtime (`sess.run`, matched-backbone `CLOCK_PROCESS_CPUTIME_ID` interleaved calibration across real multi-aspect screens: `45% 16:9 + 25% 9:19.5 + 15% 9:20 + 15% 4:3`). File sizes in `registry.py` and below are in **MiB (`bytes / 1024²`)**.

| Model | Backbone | Size (MiB) | Input Canvas | 4T CPU `RealMix` (`16:9` / `9:19.5`) | Classes | Default `Conf` | Best For |
|---|---|---:|---:|---:|---:|---:|---|
| **`aether-v6-s`** *(Default)* | `HGNetV2-B2` | **37.1** | `dyn 768` (`s=32`) | **153 ms** (`157` / `134`) | `1` | `0.45` | Universal flagship (`#1` Def `71.1% R@50`, `80.1%` Top-50, `#1` OpenMobbin `84.2% F1`) |
| **`aether-v6-m`** | `HGNetV2-B2` *(O365)* | **35.9** | `dyn 768` (`s=32`) | **132 ms** (`135` / `123`) | `1` | `0.45` | Desktop/Web & Top-30 `#1` (`71.7%` Top-30, `79.9%` Desktop, `76.9%` Web) |
| **`aether-v6-fast`** | `HGNetV2-B1` | **20.2** | `dyn 640` (`s=32`) | **67 ms** (`70` / `59`) | `1` | `0.45` | OmniParser-speed CPU tier (`82.8% / 66.0%` Def, `1.64×` faster than `YOLO11s`) |
| **`aether-v6-nano`** | `MobileNetV4-Conv-S` | **12.8** | `dyn 640` (`s=32`) | **39 ms** (`40` / `35`) | `1` | `0.45` | Sub-40 ms ultra-fast edge/CPU (`1.66×` faster than OmniParser, pure Apache-2.0) |
| **`aether-v6-omega-s`** | `HGNetV2-B2` | **38.4** | `dyn 768` (`s=32`) | **154 ms** (`160` / `128`) | **`10 roles`** | `0.45` | Zero-interference 10-role UI semantics (`0.0000 pp` drift vs `v6-s`, `69.3%` Role Acc) |

---

## 1. Zero-Shot Public Benchmark — `ScreenSpot-v2` ALL-1,272 (Mobile + Desktop + Web)

Evaluated **zero-shot** (zero ScreenSpot-v2 images in training/validation/KD) across all **612 unique screens / 1,272 ground-truth targets** in [`OS-Copilot/ScreenSpot-v2`](https://huggingface.co/datasets/OS-Copilot/ScreenSpot-v2) (`501` Mobile: iOS + Android + Shop; `334` Desktop: Windows + macOS; `437` Web: GitLab + Forum + Shop + Tool).

Because `ScreenSpot-v2` annotates 1–3 target elements per screen rather than exhaustive layouts, we report **each model's default operating point**, **strict `Top-30`**, and **strict `Top-50`** proposal caps. `Ctr` checks whether any proposed box's tap center `(cx, cy)` falls inside the target; `R@50` requires strict `IoU ≥ 0.50`.

| Model | License | Size (MiB) | 4T CPU `sess` | Default `Conf` (`bx/img`) | Default `Ctr` / `R@50` | Top-30 `Ctr` / `R@50` | Top-50 `Ctr` / `R@50` | Top-50 `R@50` (`Mobile` / `Desktop` / `Web`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`Aether-v6-Nano`** | **Apache-2.0** | **12.8** | **38.6 ms** | `0.45` (`24.9`) | 79.2% / 64.3% | 82.1% / 68.3% | 91.4% / 77.4% | 83.4% / 74.9% / 72.5% |
| **`Aether-v6-Fast`** | **Apache-2.0** | **20.2** | **66.5 ms** | `0.45` (`26.3`) | 82.8% / 66.0% | 81.4% / 66.9% | 92.1% / 78.2% | 83.2% / 74.0% / 75.7% |
| **`Aether-v6-M`** *(O365)* | **Apache-2.0** | **35.9** | **132.2 ms** | `0.45` (`25.6`) | **86.5%** / 69.9% | **84.8%** / **71.7%** | 93.4% / 79.5% | 81.4% / **79.9%** / **76.9%** |
| **`Aether-v6-S`** *(Default)* | **Apache-2.0** | **37.1** | **152.7 ms** | `0.45` (`26.5`) | 86.1% / **71.1%** | 83.5% / 71.1% | 92.8% / **80.1%** | 84.6% / 77.8% / 76.7% |
| **`Aether-v6-Omega-S`** *(10-Role)* | **Apache-2.0** | **38.4** | **153.7 ms** | `0.45` (`26.5`) | 86.1% / **71.1%** | 83.5% / 71.1% | 92.8% / **80.1%** | 84.6% / 77.8% / 76.7% |
| *Aether-v5-Nano (square)* | *Apache-2.0* | *13.6* | *58.4 ms* | *`0.45` (`20.5`)* | *75.2% / 59.9%* | *83.2% / 69.0%* | *91.8% / 77.6%* | *83.6% / 74.6% / 73.0%* |
| *Aether-v5-Fast (square)* | *Apache-2.0* | *21.0* | *107.5 ms* | *`0.50` (`18.5`)* | *72.6% / 56.2%* | *84.0% / 68.7%* | *93.5% / 79.1%* | *84.8% / 76.6% / 74.4%* |
| *Aether-v5-M (square)* | *Apache-2.0* | *36.9* | *154.7 ms* | *`0.50` (`19.7`)* | *75.6% / 58.7%* | *83.7% / 69.2%* | *92.8% / 79.4%* | *84.6% / 77.8% / 74.6%* |
| *Aether-v4-S-FastOpt (square)* | *Apache-2.0* | *38.2* | *243.2 ms* | *`0.40` (`26.2`)* | *85.2% / 69.3%* | *84.0% / 70.3%* | ***93.9%*** / ***80.3%*** | ***84.8%*** / *78.1%* / *76.7%* |
| *OmniParser YOLOv8 (raw)*¹ | *AGPL-3.0* | *11.6* | *64.1 ms* | *`0.15` (`26.3`)* | *72.9% / 60.5%* | *79.6% / 67.5%* | *88.8% / 77.7%* | *83.0% / 72.5% / 75.5%* |

¹ *OmniParser YOLOv8 is evaluated raw at `conf=0.15` (`26.3 bx/img`). Top-50 Mobile / Desktop / Web Center-Hit for `Aether-v6-S`: **98.0% Mobile**, **91.0% Desktop**, **88.3% Web** (Text/Icon R@50: **85.5% / 73.1% #1 Icon**); for `Aether-v6-M`: **97.8% Mobile**, **91.0% Desktop**, **90.2% Web**.*

---

## 2. Unified Cross-OS & Same-Dataset Controlled Benchmark

Evaluated across unseen 37-app **`OpenMobbin`** (`val_openmobbin_unseen`, zero app overlap with training), dark-skewed **`val_ios_real`** (149 screens), Korean physical iPad **`val_real_device`** (66 screens), and **`val_web`** (474 screens). External controls (`YOLO11s`, `RT-DETRv2-R34`, `D-FINE-s`, `CenterNet-UI`, `Aether-S v3.1`) were trained on identical v4 2-Stage data under identical ORT FP32 CPU settings.

| Model | Backbone & Pretrain | License | Size | Input | 4T CPU `sess` | `SS-v2` Def / Top-50 `R@50` | `OpenMobbin` Unseen `F1` / `AP` / `DS`¹ | `val_ios_real` `F1` / `AP` / `MaxR` | `val_real_dev` `F1` / `AP` | `val_web` `F1` / `AP` |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Aether-v6-Nano`** | `MobileNetV4-S` (IN-1k) | **Apache-2.0** | **12.8 MiB** | `dyn 640` | **39 ms** | 64.3% / 77.4% | 79.0% / 85.6% / 77.3% | 64.6% / 65.8% / 81.8% | 59.6% / 57.3% | 62.4% / 62.8% |
| **`Aether-v6-Fast`** | `HGNetV2-B1` (IN-1k) | **Apache-2.0** | **20.2 MiB** | `dyn 640` | **67 ms** | 66.0% / 78.2% | 80.8% / 87.3% / 80.9% | 67.2% / 67.4% / 82.5% | 62.7% / 60.2% | 65.2% / 67.9% |
| **`Aether-v6-M`** | `HGNetV2-B2` (O365+COCO) | **Apache-2.0** | **35.9 MiB** | `dyn 768` | **132 ms** | 69.9% / 79.5% | 81.8% / 88.9% / 81.3% | 66.7% / 69.9% / 86.3% | 62.4% / 63.8% | 65.7% / 68.8% |
| **`Aether-v6-S`** *(Default)* | `HGNetV2-B2` (IN-1k) | **Apache-2.0** | **37.1 MiB** | `dyn 768` | **153 ms** | **71.1%** / **80.1%** | **84.2%** / **90.6%** / **82.0%** | 67.0% / **71.4%** / 87.0% | 64.0% / 65.8% | **68.7%** / **71.9%** |
| `Aether-v4-S-FastOpt` | `HGNetV2-B2` (IN-1k) | Apache-2.0 | 38.2 MiB | `768 sq` | 243 ms | 69.3% / **80.3%** | 83.7% / 90.5% / **82.2%** | 68.5% / 70.4% / 88.8% | 64.6% / 63.3% | 67.2% / 70.1% |
| `YOLO11s-640` *(Control)* | `CSPDarknet` (COCO) | AGPL-3.0 | 36.1 MiB | `640 sq` | 109 ms | — / 78.8% | 82.3% / 87.9% / 76.9% | **70.2%** / **72.2%** / 85.3% | **68.3%** / **67.2%** | 64.6% / 65.2% |
| `D-FINE-s-640` *(Control)* | `HGNetV2-B2` (O365+COCO) | Apache-2.0 | 39.5 MiB | `640 sq` | 185 ms | — / 78.3% | 80.2% / 88.9% / 75.2% | 66.5% / 68.6% / 89.1% | 63.4% / 63.6% | 64.9% / 67.8% |
| `RT-DETRv2-R34-640` *(Control)* | `ResNet-34` (COCO) | Apache-2.0 | 119.9 MiB | `640 sq` | 385 ms | — / 78.1% | 83.1% / **90.8%** / 81.9% | 70.2% / 70.8% / **89.6%** | 67.1% / 65.0% | 68.9% / 71.8% |
| `CenterNet-UI` *(Control)* | `HGNetV2-B2` (IN-1k) | Apache-2.0 | 26.4 MiB | `768 sq` | 260 ms | — / 72.5% | 80.7% / 84.0% / 76.0% | 67.1% / 63.0% / 80.3% | 63.6% / 60.7% | 69.2% / 69.7% |

¹ *`DS` = Dense-Small R@50 on unseen 37-app `OpenMobbin`. Notice `aether-v6-s` achieves `#1` OpenMobbin F1 (`84.17%`), `#1` Aether `val_ios_real` AP50 (`71.42%`), and `#1` `val_web` (`68.67% F1 / 71.85% AP50`) at `153 ms` — while on private dark-skewed mobile-only splits, AGPL `YOLO11s` and `3.2×`-larger `RT-DETRv2-R34` (`385 ms`) still retain slightly higher peak F1.*

### Honest Model Selection Guide
- **Need `< 40 ms` CPU / edge (faster than OmniParser, pure Apache-2.0)**: **`aether-v6-nano`** (`38.6 ms`, `12.8 MiB`, `64.3%` Def / `77.4%` Top-50).
- **Need `~65 ms` CPU (OmniParser speed, much sharper cross-OS boxes)**: **`aether-v6-fast`** (`66.5 ms`, `20.2 MiB`, `82.8% / 66.0%` Def, `78.2%` Top-50).
- **Desktop/Web heavy workloads or tight `Top-30` grounding budget**: **`aether-v6-m`** (`132.2 ms`, `35.9 MiB`, `#1` Top-30 `71.7% R@50`, `#1` Desktop `79.9%`, `#1` Web `76.9%`).
- **Best universal default across Mobile, Desktop, Tablet & Web**: **`aether-v6-s`** (`152.7 ms`, `37.1 MiB`, `#1` Def `71.1% R@50`, `80.1%` Top-50, `#1` OpenMobbin `84.2% F1`).
- **Need 10-role UI semantics with zero box degradation**: **`aether-v6-omega-s`** (`153.7 ms`, `38.4 MiB`, `0.0000 pp` drift vs `v6-s`, `69.3%` Role Acc / `59.5%` Macro-F1).

---

## 3. Zero-Interference 10-Role Semantic Head (`Aether-v6-Omega-S`)

Freezing all `771/771` detector tensors of `aether-v6-s`, training stop-gradient **`RoleHeadV4`** (14 epochs + SWA), and exporting losslessly via:

```text
compat_logits[q, c] = obj_logit[q] + (role_logit[q, c] - max_k role_logit[q, k])
  => max_c sigmoid(compat_logits[q, c]) == sigmoid(obj_logit[q])   (0.0000 pp F1/AP50/MaxR drift!)
```

| Model (`val_ios_real_semantic10`, 149 screens) | 4T CPU `sess` | Box F1/AP50 Drift vs Base | Matched Role Acc | Matched Macro-F1 | `val_real_dev` Role Acc | Strongest Roles (Matched F1) |
|---|---:|---:|---:|---:|---:|---|
| **`Aether-v6-Omega-S`** *(v6, dyn 768)* | **`154 ms`** | **`0.0000 pp`** | **`69.3%`** | **`59.5%`** | **`60.6%`** | **`keyboard_key` 83.7%, `list_row` 81.9%, `chip_or_link` 67.1%, `icon_button` 65.9%, `tab` 63.4%, `search_field` 62.2%** |
| *Aether-v5-Omega-S (v5, 768 sq)* | *211 ms* | *0.0000 pp* | *69.1%* | *58.1%* | *66.6%* | *`keyboard_key` 91.1%, `list_row` 82.9%, `search_field` 70.4%* |
| *Aether-v4-Omega-S-FastOpt (v4, 768 sq)* | *231 ms* | *0.0000 pp* | *70.7%* | *60.6%* | *63.6%* | *`keyboard_key` 87.1%, `list_row` 84.0%, `tab` 69.1%* |
| *Aether-Omega-S v2 (v3.1, 768 sq)* | *314 ms* | *-2.60 pp* | *50.0%* | *29.1%* | *—* | *`keyboard_key` 68.2%, `search_field` 40.5%* |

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

# Auto-downloads SHA-256 verified dynamic ONNX weights from huggingface.co/minpeter/aether
detector = AetherDetector("aether-v6-s")  # default (153 ms CPU); or "aether-v6-nano", "aether-v6-fast", "aether-v6-m", "aether-v6-omega-s"
detections = detector.detect("screenshot.png")  # automatically computes minimal-pad stride-32 canvas

for d in detections[:5]:
    print(d.role, round(d.score, 3), (round(d.x1), round(d.y1), round(d.x2), round(d.y2)))

annotate_image("screenshot.png", detections).save("annotated.png")
```

### CLI

```bash
aether-detect screenshot.png --out annotated.png                                # uses aether-v6-s (153 ms) by default
aether-detect screenshot.png --model aether-v6-nano --out nano.png              # 39 ms 4T CPU (12.8 MiB)
aether-detect screenshot.png --model aether-v6-fast --out fast.png              # 67 ms 4T CPU (20.2 MiB)
aether-detect screenshot.png --model aether-v6-m --out desktop.png              # 132 ms 4T CPU (#1 Desktop/Web & Top-30)
aether-detect screenshot.png --model aether-v6-omega-s --json                   # 10-role semantic JSON (154 ms)
```

---

## Architecture & Dynamic ONNX Contract (`AetherUI v6`)

1. **Stride-32 Dynamic Aspect-Ratio Canvas (`compute_dynamic_canvas`)**: Fits the long side to `max_side` (`768` or `640`) and rounds the short side up to a multiple of `stride=32` (clamped to `[160, max_side]`), preserving native aspect ratio with minimal `114/255` gray letterbox padding:
   - `1920×1080` (`16:9` Desktop/Web) → `768×448` (`42%` fewer pixels vs `768²`) or `640×384` (`40%` fewer vs `640²`)
   - `1170×2532` (`9:19.5` iPhone) → `384×768` (`50%` fewer pixels!) or `320×640` (`50%` fewer!)
   - `1080×2400` (`9:20` Android) → `352×768` (`54%` fewer pixels!) or `288×640` (`55%` fewer!)
   - `2048×1536` (`4:3` iPad) → `768×576` (`25%` fewer pixels) or `640×480` (`25%` fewer)
2. **Runtime 2D SinCos Positional Embeddings + Aspect-Bucketed Multi-Scale Training**: Removes static square `mem_pos_const` buffers so the FPN/encoder/decoder natively generalize across arbitrary `(H, W)` stride-32 shapes (`min_side >= 160`) with zero distortion.
3. **WBF-Completed 16:9 Exhaustive Stage 2 (Pure Apache-2.0)**: Upgrades desktop/web supervision without any AGPL model weights or AGPL teacher distillation — lifting `aether-v6-s` Default `R@50` to **`71.1%`** (`+1.8 pp` over `v4-S`, `+10.6 pp` over OmniParser) and `val_web` to **`68.67% F1 / 71.85% AP50`**.
4. **ONNX Input/Output Contract (for Python / Rust / Swift / Kotlin Runtimes)**:
   - **Input**: `pixel_values` `[1, 3, canvas_h, canvas_w]` FP32 RGB `[0, 1]` (smooth dark-mode gamma ramp `luma <= 70 → 0.60`, `>= 100 → 1.00`, centered letterbox pad `114/255`). Both `canvas_h` and `canvas_w` must be multiples of `32` in `[160, max_side]`.
   - **Outputs**: `logits` `[1, Q, C]` (`C=1` or `10`), `pred_boxes` `[1, Q, 4]` normalized `cx, cy, w, h` relative to `(canvas_w, canvas_h)` — decode `cx * canvas_w`, `cy * canvas_h`, `bw * canvas_w`, `bh * canvas_h`, then invert `(pad_x, pad_y, scale)`. Square v3.1/v4/v5 models remain 100% backward-compatible in `AetherDetector`.

---

## Methodology, INT8 Caveat & Legacy Archive

- **Benchmark Transparency**: All CPU numbers were collected on the same **AMD Ryzen Threadripper PRO 3945WX** (`onnxruntime`, FP32, `OMP_WAIT_POLICY=PASSIVE`, `session.intra_op.allow_spinning=0`). Because v6 latencies were measured on a busy multi-tenant workstation, v6 models were benchmarked interleaved against their exact same-backbone square anchors (`v5-Nano`, `v5-Fast`, `v5-M`, `v4-S-FastOpt`) using `CLOCK_PROCESS_CPUTIME_ID` (`p20` low-contention floor, anchor scale consistency `σ = 4.6%` across all 4 backbones) and weighted over the ScreenSpot-v2 multi-aspect screen mix.
- **Why FP32 Is Default on x86 CPU**: On non-VNNI x86 CPUs (AMD Zen 3 AVX2), QDQ INT8 increases ORT latency `1.36–1.98×` with `-1.2 to -3.0 pp` F1 loss; FP32 ONNX remains the fastest accurate CPU format.
- **Training Code**: Standalone PyTorch trainers and ONNX opset-17 exporters live in [`training/train_aether_ui_v6.py`](training/train_aether_ui_v6.py), [`training/train_aether_ui_v5.py`](training/train_aether_ui_v5.py), and [`training/train_aether_ui_v4.py`](training/train_aether_ui_v4.py) (see [`training/README.md`](training/README.md)).
- **Backward Compatibility**: All v5, v4-FastOpt, v4, and v3.1 model IDs and original SHA-256 ONNX files remain untouched on Hugging Face and supported in `aether_ui.registry.MODELS`.

<details>
<summary><b>Legacy AetherUI v5, v4-FastOpt, v4 & v3.1 Square Models (Single-Machine 4T CPU Reference)</b></summary>

| Model | Version | Backbone | Size (MiB) | Input | 4T CPU `sess` | `SS-v2` Top-50 `R@50` | `val_ios_real` F1@50 | Classes | Conf |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `aether-v5-m` | v5 | `HGNetV2-B2` | 36.9 | 640 | 155 ms | 79.4% | 67.2% | 1 | `0.50` |
| `aether-v5-fast` | v5 | `HGNetV2-B1` | 21.0 | 640 | 108 ms | 79.1% | 66.9% | 1 | `0.50` |
| `aether-v5-nano` | v5 | `MobileNetV4-S` | 13.6 | 640 | 58 ms | 77.6% | 64.5% | 1 | `0.45` |
| `aether-v5-s` | v5 | `HGNetV2-B2` | 37.3 | 768 | 197 ms | 78.8% | 67.3% | 1 | `0.50` |
| `aether-v5-omega-s` | v5 | `HGNetV2-B2` | 38.5 | 768 | 211 ms | 78.8% | 67.3% | 10 roles | `0.50` |
| `aether-v4-s-fastopt` | v4-fastopt | `HGNetV2-B2` | 38.2 | 768 | 243 ms | 80.3% | 68.5% | 1 | `0.40` |
| `aether-v4-turbo-fastopt` | v4-fastopt | `HGNetV2-B0` | 14.2 | 640 | 87 ms | 75.9% | 63.9% | 1 | `0.40` |
| `aether-v4-omega-s-fastopt` | v4-fastopt | `HGNetV2-B2` | 39.6 | 768 | 231 ms | 80.3% | 68.5% | 10 roles | `0.40` |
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
