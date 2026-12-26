#!/usr/bin/env python3
"""Export best trained YOLO weights to mobile Edge formats (ONNX / TFLite / CoreML)
and measure end-to-end single-frame inference latency (mean ms, p95 ms, FPS).
"""
from __future__ import annotations

import argparse
from pathlib import Path
import statistics
import time


def export_and_benchmark(weights: Path, fmt: str, imgsz: int, half: bool, int8: bool, runs: int) -> None:
    import numpy as np
    from ultralytics import YOLO

    model = YOLO(str(weights))
    exported = Path(model.export(format=fmt, imgsz=imgsz, half=half, int8=int8))
    print(f"Exported edge artifact: {exported} ({exported.stat().st_size / (1024 * 1024):.2f} MB)")

    edge_model = YOLO(str(exported))
    dummy = np.zeros((imgsz, imgsz, 3), dtype=np.uint8)

    # Warmup passes
    for _ in range(10):
        edge_model.predict(dummy, imgsz=imgsz, verbose=False)

    times_ms: list[float] = []
    for _ in range(runs):
        t0 = time.perf_counter()
        edge_model.predict(dummy, imgsz=imgsz, verbose=False)
        times_ms.append((time.perf_counter() - t0) * 1000.0)

    times_ms.sort()
    mean_ms = statistics.mean(times_ms)
    p95_ms = times_ms[min(len(times_ms) - 1, int(0.95 * len(times_ms)))]
    fps = 1000.0 / mean_ms if mean_ms > 0 else 0.0
    print(f"Edge Benchmark ({fmt}, {imgsz}x{imgsz}, {runs} frames): "
          f"mean={mean_ms:.2f} ms | p95={p95_ms:.2f} ms | FPS={fps:.1f}")


def main() -> None:
    p = argparse.ArgumentParser(description="Export and benchmark mobile edge weights")
    p.add_argument("--weights", type=Path, required=True, help="Path to best.pt")
    p.add_argument("--format", default="onnx", choices=["onnx", "tflite", "coreml", "ncnn"])
    p.add_argument("--imgsz", type=int, default=416)
    p.add_argument("--half", action="store_true", help="FP16 quantization")
    p.add_argument("--int8", action="store_true", help="INT8 quantization (fastest on mobile NPU)")
    p.add_argument("--runs", type=int, default=100)
    args = p.parse_args()

    export_and_benchmark(args.weights, args.format, args.imgsz, args.half, args.int8, args.runs)


if __name__ == "__main__":
    main()
