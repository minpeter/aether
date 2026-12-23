"""Model registry and SHA-256 verified Hugging Face ONNX downloader for AetherUI v6 (and v5 / v4 / v3.1)."""

from __future__ import annotations

import hashlib
import os
import urllib.request
from dataclasses import dataclass
from pathlib import Path

HF_REPO_ID = "minpeter/aether"
HF_REVISION = "v6.0.1"
HF_RESOLVE_BASE = f"https://huggingface.co/{HF_REPO_ID}/resolve/{HF_REVISION}"

SEMANTIC_ROLES_10: tuple[str, ...] = (
    "button",
    "icon_button",
    "nav_back_close",
    "search_field",
    "switch",
    "tab",
    "list_row",
    "keyboard_key",
    "media_map_control",
    "chip_or_link",
)


@dataclass(frozen=True)
class ModelSpec:
    model_id: str
    filename: str
    backbone: str
    sha256: str
    size_mb: float
    img_size: int
    num_classes: int
    recommended_conf: float
    cpu_ms_4t: float | None = None
    dynamic_shape: bool = False
    stride: int = 32
    min_side: int = 160

    @property
    def url(self) -> str:
        return f"{HF_RESOLVE_BASE}/{self.filename}"


MODELS: dict[str, ModelSpec] = {
    # --- AetherUI v6 (Native Dynamic Aspect-Ratio stride-32 ONNX: Zero Square Padding Waste, Pure Apache-2.0) ---
    # v6.0.1: Lossless zero-retrain HGNetV2 LAB/Add graph fold (100% prediction parity, ~55 fewer ORT L3 nodes).
    "aether-v6-s": ModelSpec(
        model_id="aether-v6-s",
        filename="aether-v6-s.onnx",
        backbone="hgnetv2_b2",
        sha256="1556a55b443a71c021fb9ffbf967b599cc9bdbcb6dd5e4ae93b2559cc0d8b65e",
        size_mb=37.05,
        img_size=768,
        num_classes=1,
        recommended_conf=0.45,
        cpu_ms_4t=152.7,
        dynamic_shape=True,
        stride=32,
        min_side=160,
    ),
    "aether-v6-m": ModelSpec(
        model_id="aether-v6-m",
        filename="aether-v6-m.onnx",
        backbone="hgnetv2_b2",
        sha256="772ca887776435265c64584fa42eb8de517309af731945d595852a2f5725b977",
        size_mb=35.85,
        img_size=768,
        num_classes=1,
        recommended_conf=0.45,
        cpu_ms_4t=132.2,
        dynamic_shape=True,
        stride=32,
        min_side=160,
    ),
    "aether-v6-fast": ModelSpec(
        model_id="aether-v6-fast",
        filename="aether-v6-fast.onnx",
        backbone="hgnetv2_b1",
        sha256="9e97006d19d5ca2a931c754ba24adda4b148e546c83dfff556fabbeed23479fb",
        size_mb=20.21,
        img_size=640,
        num_classes=1,
        recommended_conf=0.45,
        cpu_ms_4t=66.5,
        dynamic_shape=True,
        stride=32,
        min_side=160,
    ),
    "aether-v6-nano": ModelSpec(
        model_id="aether-v6-nano",
        filename="aether-v6-nano.onnx",
        backbone="mobilenetv4_conv_small",
        sha256="572a31466a8cb8ea4199c6bebc9a03c2b1af6939af9621a60be4ff71ccfb264e",
        size_mb=12.83,
        img_size=640,
        num_classes=1,
        recommended_conf=0.45,
        cpu_ms_4t=38.6,
        dynamic_shape=True,
        stride=32,
        min_side=160,
    ),
    "aether-v6-omega-s": ModelSpec(
        model_id="aether-v6-omega-s",
        filename="aether-v6-omega-s.onnx",
        backbone="hgnetv2_b2",
        sha256="3e8f4c053cbd2120400ebf6464afe25fb92ba1a5bae743791ff0fd41eac39295",
        size_mb=38.37,
        img_size=768,
        num_classes=10,
        recommended_conf=0.45,
        cpu_ms_4t=153.7,
        dynamic_shape=True,
        stride=32,
        min_side=160,
    ),
    # --- AetherUI v5 (CPU Speed & Accuracy Frontier: Asymmetric FastNeck + Post-TopK + GridSample + KD) ---
    "aether-v5-m": ModelSpec(
        model_id="aether-v5-m",
        filename="aether-v5-m.onnx",
        backbone="hgnetv2_b2",
        sha256="024ba7e39c92af39fadc72e04b71c8b1148ef9d54f63dd82e5191d8c1600bbf0",
        size_mb=36.92,
        img_size=640,
        num_classes=1,
        recommended_conf=0.50,
        cpu_ms_4t=154.7,
    ),
    "aether-v5-fast": ModelSpec(
        model_id="aether-v5-fast",
        filename="aether-v5-fast.onnx",
        backbone="hgnetv2_b1",
        sha256="5b045a01daeb8588288e78b0db27bfee682539564bca61c6703929fd41e40d02",
        size_mb=21.02,
        img_size=640,
        num_classes=1,
        recommended_conf=0.50,
        cpu_ms_4t=107.5,
    ),
    "aether-v5-nano": ModelSpec(
        model_id="aether-v5-nano",
        filename="aether-v5-nano.onnx",
        backbone="mobilenetv4_conv_small",
        sha256="86672df8233746a08fc2dcb30ad048af95bf77a298560eef41131849f16561c5",
        size_mb=13.56,
        img_size=640,
        num_classes=1,
        recommended_conf=0.45,
        cpu_ms_4t=58.4,
    ),
    "aether-v5-s": ModelSpec(
        model_id="aether-v5-s",
        filename="aether-v5-s.onnx",
        backbone="hgnetv2_b2",
        sha256="8bcff63b1470192e16e1662c4e9cf7763ef7dc49ea2e7a4e104e7e8ca5080e58",
        size_mb=37.31,
        img_size=768,
        num_classes=1,
        recommended_conf=0.50,
        cpu_ms_4t=196.8,
    ),
    "aether-v5-omega-s": ModelSpec(
        model_id="aether-v5-omega-s",
        filename="aether-v5-omega-s.onnx",
        backbone="hgnetv2_b2",
        sha256="b97b77a105436947917dc21322b6d5270fa0ba8caed570148198e207c7f7228a",
        size_mb=38.53,
        img_size=768,
        num_classes=10,
        recommended_conf=0.50,
        cpu_ms_4t=210.5,
    ),
    # --- AetherUI v4-FastOpt (Zero-Retrain Lossless ONNX Graph Surgery: 0.00 pp drift vs v4) ---
    "aether-v4-s-fastopt": ModelSpec(
        model_id="aether-v4-s-fastopt",
        filename="aether-v4-s-fastopt.onnx",
        backbone="hgnetv2_b2",
        sha256="117f5dc7676ff5019b8977f7158e9819a12e81733b0784b212bf7c34795a8b01",
        size_mb=38.24,
        img_size=768,
        num_classes=1,
        recommended_conf=0.40,
        cpu_ms_4t=243.2,
    ),
    "aether-v4-turbo-fastopt": ModelSpec(
        model_id="aether-v4-turbo-fastopt",
        filename="aether-v4-turbo-fastopt.onnx",
        backbone="hgnetv2_b0",
        sha256="c9eaf61613f89f63a835ff0802bd41f8203bbd6540787cc31ee58222771448f3",
        size_mb=14.17,
        img_size=640,
        num_classes=1,
        recommended_conf=0.40,
        cpu_ms_4t=86.9,
    ),
    "aether-v4-omega-s-fastopt": ModelSpec(
        model_id="aether-v4-omega-s-fastopt",
        filename="aether-v4-omega-s-fastopt.onnx",
        backbone="hgnetv2_b2",
        sha256="4e722323f1b2e7bb06323551b806e1b7c4b5de3171e40297b8502ef8227370fb",
        size_mb=39.57,
        img_size=768,
        num_classes=10,
        recommended_conf=0.40,
        cpu_ms_4t=230.8,
    ),
    # --- AetherUI v4 (Original Universal 7-OS Exports, kept for backward compatibility) ---
    "aether-v4-s": ModelSpec(
        model_id="aether-v4-s",
        filename="aether-v4-s.onnx",
        backbone="hgnetv2_b2",
        sha256="3acc2b2c3b0c1a4a7c283d80871ff7ba057b9089c6e3662e60542103d11e04e5",
        size_mb=38.31,
        img_size=768,
        num_classes=1,
        recommended_conf=0.40,
        cpu_ms_4t=284.6,
    ),
    "aether-v4-turbo": ModelSpec(
        model_id="aether-v4-turbo",
        filename="aether-v4-turbo.onnx",
        backbone="hgnetv2_b0",
        sha256="60dfb6be5ff70eeffa9afe2f3583968755c1979d199fd4fdc60d7d4ff6204005",
        size_mb=14.22,
        img_size=640,
        num_classes=1,
        recommended_conf=0.40,
        cpu_ms_4t=102.1,
    ),
    "aether-v4-omega-s": ModelSpec(
        model_id="aether-v4-omega-s",
        filename="aether-v4-omega-s.onnx",
        backbone="hgnetv2_b2",
        sha256="fddb96910fad5b61f1326c43b22f233a8af635abf3cc92eddf953f2fd6121cd3",
        size_mb=39.66,
        img_size=768,
        num_classes=10,
        recommended_conf=0.40,
        cpu_ms_4t=315.7,
    ),
    # --- AetherUI v3.1 (Legacy Mobile-First Models, kept for backward compatibility) ---
    "aether-nano-v1": ModelSpec(
        model_id="aether-nano-v1",
        filename="aether-nano-v1.onnx",
        backbone="hgnetv2_b0",
        sha256="74e713034f211ac3ac1f5c57cf57e149169237c1b944c9e6dd6eba6e309aa8d2",
        size_mb=12.26,
        img_size=768,
        num_classes=1,
        recommended_conf=0.55,
        cpu_ms_4t=176.8,
    ),
    "aether-s-v1": ModelSpec(
        model_id="aether-s-v1",
        filename="aether-s-v1.onnx",
        backbone="hgnetv2_b2",
        sha256="7e98b625eaadb09096294d953d7da434d8f9b7b66dad066f62d1b2443087b323",
        size_mb=32.83,
        img_size=768,
        num_classes=1,
        recommended_conf=0.55,
        cpu_ms_4t=315.4,
    ),
    "aether-pro-v2": ModelSpec(
        model_id="aether-pro-v2",
        filename="aether-pro-v2.onnx",
        backbone="hgnetv2_b5",
        sha256="89d115cf7fa3ba7adb2ea6742ed879608deb4b4f12e66ce4ba17c7851fb6595a",
        size_mb=160.31,
        img_size=960,
        num_classes=1,
        recommended_conf=0.70,
        cpu_ms_4t=1308.6,
    ),
    "aether-omega-s-v2": ModelSpec(
        model_id="aether-omega-s-v2",
        filename="aether-omega-s-v2.onnx",
        backbone="hgnetv2_b2",
        sha256="502a02377023a8429731950b81577ea6533d351341fa4b45741437a1ffa589df",
        size_mb=31.45,
        img_size=768,
        num_classes=10,
        recommended_conf=0.45,
        cpu_ms_4t=314.4,
    ),
    "aether-omega-pro-v1": ModelSpec(
        model_id="aether-omega-pro-v1",
        filename="aether-omega-pro-v1.onnx",
        backbone="hgnetv2_b5",
        sha256="62da87b1488416cb1f63127b05cf2ca2739ebb6ed58912a867308e9f874b2967",
        size_mb=162.22,
        img_size=960,
        num_classes=10,
        recommended_conf=0.55,
        cpu_ms_4t=1358.8,
    ),
}


def default_cache_dir() -> Path:
    env = os.environ.get("AETHER_CACHE_DIR")
    if env:
        return Path(env).expanduser()
    xdg = os.environ.get("XDG_CACHE_HOME")
    base = Path(xdg).expanduser() if xdg else (Path.home() / ".cache")
    return base / "aether-ui"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def resolve_model_path(
    model: str | Path = "aether-v6-s",
    *,
    cache_dir: Path | None = None,
    verify_sha256: bool = True,
) -> tuple[Path, ModelSpec | None]:
    """Return local ONNX path for a named Aether model (auto-downloading from HF) or local file."""
    p = Path(model).expanduser()
    if p.is_file():
        return p, None

    key = str(model).removesuffix(".onnx")
    if key not in MODELS:
        known = ", ".join(MODELS.keys())
        raise ValueError(f"Unknown model '{model}'. Pass a local .onnx path or one of: {known}")

    spec = MODELS[key]
    target_dir = cache_dir if cache_dir is not None else default_cache_dir()
    target_dir.mkdir(parents=True, exist_ok=True)
    dst = target_dir / spec.filename

    if dst.is_file():
        if not verify_sha256 or _sha256_file(dst) == spec.sha256:
            return dst, spec
        dst.unlink(missing_ok=True)

    tmp = dst.with_suffix(".onnx.part")
    try:
        urllib.request.urlretrieve(spec.url, tmp)
        if verify_sha256:
            got = _sha256_file(tmp)
            if got != spec.sha256:
                raise ValueError(
                    f"SHA-256 mismatch for {spec.filename}: expected {spec.sha256}, got {got}"
                )
        tmp.replace(dst)
    finally:
        tmp.unlink(missing_ok=True)
    return dst, spec
