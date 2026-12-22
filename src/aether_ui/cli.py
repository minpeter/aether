"""Command-line interface for AetherUI ONNX inference."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from .detector import AetherDetector, annotate_image
from .registry import MODELS


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        prog="aether-detect",
        description="Detect universal cross-OS UI elements on a screenshot using AetherUI v6 Dynamic Aspect-Ratio ONNX models.",
    )
    ap.add_argument("image", type=Path, help="Path to input screenshot (PNG/JPG)")
    ap.add_argument(
        "--model",
        default="aether-v6-s",
        help=f"Model ID ({', '.join(MODELS.keys())}) or path to local .onnx file",
    )
    ap.add_argument("--conf", type=float, default=None, help="Confidence threshold override")
    ap.add_argument("--threads", type=int, default=4, help="CPU ONNX Runtime intra-op threads")
    ap.add_argument("--out", type=Path, default=None, help="Save annotated image to path")
    ap.add_argument("--json", action="store_true", dest="as_json", help="Emit detections as JSON")
    args = ap.parse_args(argv)

    det = AetherDetector(args.model, conf=args.conf, threads=args.threads)
    t0 = time.perf_counter()
    results = det.detect(args.image)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        annotate_image(args.image, results).save(args.out)

    if args.as_json:
        print(
            json.dumps(
                {
                    "model": args.model,
                    "latency_ms": round(elapsed_ms, 2),
                    "count": len(results),
                    "detections": [d.to_dict() for d in results],
                },
                indent=2,
            )
        )
    else:
        print(f"Detected {len(results)} UI elements in {elapsed_ms:.1f} ms ({args.model})")
        for idx, d in enumerate(results[:20]):
            print(
                f"  [{idx:2d}] {d.role:18s} score={d.score:.3f}  "
                f"box=({d.x1:.0f}, {d.y1:.0f}, {d.x2:.0f}, {d.y2:.0f})"
            )
        if len(results) > 20:
            print(f"  ... ({len(results) - 20} more)")


if __name__ == "__main__":
    main()
