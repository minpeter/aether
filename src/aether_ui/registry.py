"""Model registry and SHA-256 verified Hugging Face ONNX downloader for Aether v4."""

from __future__ import annotations

import hashlib
import os
import urllib.request
from dataclasses import dataclass
from pathlib import Path

HF_REPO_ID = "minpeter/aether"
HF_RESOLVE_BASE = f"https://huggingface.co/{HF_REPO_ID}/resolve/main"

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

    @property
    def url(self) -> str:
        return f"{HF_RESOLVE_BASE}/{self.filename}"


MODELS: dict[str, ModelSpec] = {
    # --- AetherUI v4 (Universal 7-OS: iOS, Android, macOS, Windows, Linux, Web, Tablet) ---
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
    model: str | Path = "aether-v4-s",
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
