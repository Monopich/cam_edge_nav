#!/usr/bin/env python3
"""Train and benchmark lightweight Edge-AI detectors (YOLO11n, YOLOv8n, YOLOv10n)
under identical Wearable / Urban Cambodia augmentation settings.

Includes automatic NVIDIA GTX 1650 (Turing) AMP workaround (sets amp=False on GTX 16xx
to prevent FP16 NaN loss) and writes a thesis-ready Markdown + JSON comparison summary.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parents[1]


def detect_device_and_amp() -> tuple[str | int, bool, str]:
    import torch

    if not torch.cuda.is_available():
        return "cpu", False, "CPU"
    name = torch.cuda.get_device_name(0)
    # GTX 1650 / 1660 cards lack Tensor Cores and trigger FP16 NaN box_loss in Ultralytics when amp=True.
    needs_fp32 = any(tag in name.upper() for tag in ("GTX 1650", "GTX 1660", "GTX 1630"))
    return 0, (not needs_fp32), name


def train_and_eval(
    models: list[str],
    data_yaml: Path,
    epochs: int,
    imgsz: int,
    batch: int,
    project: Path,
) -> list[dict]:
    from ultralytics import YOLO

    device, use_amp, gpu_name = detect_device_and_amp()
    print(f"Hardware: {gpu_name} | device={device} | amp={use_amp}")

    summary: list[dict] = []
    for weights in models:
        run_name = Path(weights).stem
        print(f"\n{'=' * 64}\nTraining candidate model: {weights} -> {project / run_name}\n{'=' * 64}")
        t0 = time.time()
        model = YOLO(weights)
        model.train(
            data=str(data_yaml),
            epochs=epochs,
            imgsz=imgsz,
            batch=batch,
            device=device,
            amp=use_amp,
            workers=2,
            project=str(project),
            name=run_name,
            exist_ok=True,
            # Smart-glasses / Tropical Phnom Penh augmentation profile:
            hsv_h=0.015,
            hsv_s=0.60,
            hsv_v=0.45,       # Strong daylight glare vs shaded shopfronts
            degrees=8.0,      # Head roll / glasses tilt while walking
            translate=0.10,
            scale=0.45,
            fliplr=0.50,
            flipud=0.0,       # Never invert vertically: potholes/drains belong on the ground plane
            mosaic=1.0,
            mixup=0.05,
            close_mosaic=min(10, max(2, epochs // 5)),
        )
        train_min = round((time.time() - t0) / 60.0, 2)

        best_pt = project / run_name / "weights" / "best.pt"
        eval_model = YOLO(str(best_pt if best_pt.exists() else weights))
        metrics = eval_model.val(data=str(data_yaml), imgsz=imgsz, device=device, verbose=False)

        size_mb = round(best_pt.stat().st_size / (1024 * 1024), 2) if best_pt.exists() else 0.0
        speed_ms = round(float(metrics.speed.get("inference", 0.0)), 2)
        row = {
            "model": run_name,
            "mAP50": round(float(metrics.box.map50), 4),
            "mAP50_95": round(float(metrics.box.map), 4),
            "precision": round(float(metrics.box.mp), 4),
            "recall": round(float(metrics.box.mr), 4),
            "inference_ms": speed_ms,
            "weights_mb": size_mb,
            "train_minutes": train_min,
            "best_weights": str(best_pt),
        }
        summary.append(row)

    summary.sort(key=lambda r: (-r["mAP50"], r["inference_ms"]))
    write_report(summary, project)
    return summary


def write_report(rows: list[dict], project: Path) -> None:
    project.mkdir(parents=True, exist_ok=True)
    json_path = project / "comparison_summary.json"
    md_path = project / "comparison_summary.md"
    json_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")

    lines = [
        "# Edge Model Selection Benchmark Summary",
        "",
        "| Model | mAP@50 | mAP@50-95 | Precision | Recall | Inference (ms) | Size (MB) | Train (min) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            f"| `{r['model']}` | {r['mAP50']:.4f} | {r['mAP50_95']:.4f} | "
            f"{r['precision']:.4f} | {r['recall']:.4f} | {r['inference_ms']:.2f} | "
            f"{r['weights_mb']:.2f} | {r['train_minutes']:.2f} |"
        )
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + "\n".join(lines))
    print(f"\nSaved benchmark report to: {md_path}")


def main() -> None:
    p = argparse.ArgumentParser(description="Train & compare candidate Edge-AI models for Cambodia navigation")
    p.add_argument("--models", nargs="+", default=["yolo11n.pt", "yolov8n.pt", "yolov10n.pt"])
    p.add_argument("--data", type=Path, default=ROOT / "configs" / "cambodia_hazards.yaml")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--imgsz", type=int, default=416, help="416 fits GTX 1650 4GB easily & speeds up mobile NPU")
    p.add_argument("--batch", type=int, default=16, help="Reduce to 8 if VRAM is tight")
    p.add_argument("--project", type=Path, default=ROOT / "runs" / "benchmark")
    args = p.parse_args()

    train_and_eval(args.models, args.data, args.epochs, args.imgsz, args.batch, args.project)


if __name__ == "__main__":
    main()
