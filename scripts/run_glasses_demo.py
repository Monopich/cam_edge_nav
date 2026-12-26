#!/usr/bin/env python3
"""Real-Time Smart-Glasses & Street-Video Edge Inference Runner.

Supports:
  - USB UVC Smart Glasses / Webcam:  --source 0  (or 1)
  - Wi-Fi / ESP32-CAM / RTSP Glasses: --source "http://192.168.4.1:81/stream"
  - Recorded Street Video (.mp4):     --source street_clip.mp4 --out-video runs/demo.mp4

Works out-of-the-box with BOTH:
  - Pretrained Ultralytics weights (e.g. yolo11n.pt / yolov8n.pt — auto-maps COCO labels)
  - Your custom 6-class Cambodia Hazards weights (best.pt / best.onnx / best.tflite)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.distance import GlassesCameraConfig
from src.guidance import build_guidance_cue
from src.perception_edge import ALERT_M, EdgePerceptionEngine, PATH_X, STOP_M


def load_label_normalizer() -> dict[str, str]:
    cmap_path = ROOT / "configs" / "public_class_map.json"
    cmap = json.loads(cmap_path.read_text(encoding="utf-8"))
    targets = cmap["target_classes"]
    return {k.lower(): targets[str(v)] for k, v in cmap["label_aliases"].items()}


def draw_hud(cv2, frame, step_out: dict, cue: dict, fps: float) -> None:
    h, w = frame.shape[:2]
    x_left, x_right = int(PATH_X[0] * w), int(PATH_X[1] * w)

    # Central 40% walking corridor guide lines
    cv2.line(frame, (x_left, int(h * 0.25)), (x_left, h), (180, 180, 180), 1)
    cv2.line(frame, (x_right, int(h * 0.25)), (x_right, h), (180, 180, 180), 1)

    for obj in step_out["objects"]:
        x1, y1, x2, y2 = obj["box"]
        p1, p2 = (int(x1 * w), int(y1 * h)), (int(x2 * w), int(y2 * h))
        if obj["dist_m"] <= STOP_M and obj["confirmed"]:
            color = (0, 0, 255)      # Red: <= 1.2 m urgent
        elif obj["dist_m"] <= ALERT_M and obj["confirmed"]:
            color = (0, 165, 255)    # Orange: <= 3.0 m proximity alert
        else:
            color = (120, 200, 120)  # Green: beyond 3 m or unconfirmed
        cv2.rectangle(frame, p1, p2, color, 2)
        tag = f"{obj['label']} {obj['dist_m']:.1f}m"
        cv2.putText(frame, tag, (p1[0], max(20, p1[1] - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.52, color, 2)

    # Top status banner
    cv2.rectangle(frame, (0, 0), (w, 64), (18, 18, 24), -1)
    act = step_out["action"].upper()
    busy = f"Busyness: {step_out['busyness_score']:.2f} ({step_out['busyness_level']})"
    cv2.putText(frame, f"ACTION: {act}  |  {busy}  |  {fps:.1f} FPS",
                (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 2)
    tap_info = f"Tap: {cue['ear_tap']['ear']} | Haptic: {cue['haptic']['intensity']}"
    if cue["tts"]:
        tap_info += f" | Say: {cue['tts']}"
    cv2.putText(frame, tap_info[:95], (12, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (120, 235, 255), 1)


def main() -> None:
    p = argparse.ArgumentParser(description="Run Cambodia Edge-Nav on Smart Glasses or video")
    p.add_argument("--source", default="0", help="Camera index (0, 1), Wi-Fi stream URL, or video path")
    p.add_argument("--weights", default="yolo11n.pt", help="Trained best.pt / .onnx / .tflite or yolo11n.pt")
    p.add_argument("--imgsz", type=int, default=416)
    p.add_argument("--conf", type=float, default=0.35)
    p.add_argument("--cam-height", type=float, default=1.55, help="Smart glasses height in meters")
    p.add_argument("--cam-pitch", type=float, default=10.0, help="Downward pitch angle in degrees")
    p.add_argument("--out-video", type=Path, default=None, help="Optional output annotated MP4 path")
    p.add_argument("--save-metrics", type=Path, default=ROOT / "runs" / "demo_metrics.json")
    p.add_argument("--no-show", action="store_true", help="Headless mode (useful for batch video benchmarks)")
    args = p.parse_args()

    import cv2
    from ultralytics import YOLO

    source = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video/glasses source: {args.source}")

    model = YOLO(args.weights)
    alias_to_target = load_label_normalizer()
    cam_cfg = GlassesCameraConfig(height_m=args.cam_height, pitch_deg=args.cam_pitch)
    engine = EdgePerceptionEngine(cam=cam_cfg)

    writer = None
    frames = 0
    raw_box_frames = 0
    spoken_alerts = 0
    infer_times_ms: list[float] = []
    t_start = time.monotonic()

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frames += 1
            h, w = frame.shape[:2]

            t0 = time.perf_counter()
            pred = model.predict(frame, imgsz=args.imgsz, conf=args.conf, verbose=False)[0]
            infer_ms = (time.perf_counter() - t0) * 1000.0
            infer_times_ms.append(infer_ms)

            dets: list[dict] = []
            for b in pred.boxes:
                raw_name = str(pred.names[int(b.cls[0])]).lower()
                mapped = alias_to_target.get(raw_name, raw_name if raw_name in (
                    "pedestrian", "motorbike", "vehicle", "street_obstruction", "pothole", "open_drain"
                ) else None)
                if not mapped:
                    continue
                x1, y1, x2, y2 = b.xyxy[0].tolist()
                dets.append({
                    "label": mapped,
                    "conf": float(b.conf[0]),
                    "box": [x1 / w, y1 / h, x2 / w, y2 / h],
                })

            if dets:
                raw_box_frames += 1

            now_s = time.monotonic() - t_start
            step_out = engine.step(dets, now_s=now_s)
            cue = build_guidance_cue(step_out)
            if cue["tts"]:
                spoken_alerts += 1
                print(f"[{now_s:6.1f}s] {step_out['action'].upper():<10} | {cue['tts']}")

            fps = 1000.0 / infer_ms if infer_ms > 0 else 0.0
            draw_hud(cv2, frame, step_out, cue, fps)

            if args.out_video and writer is None:
                args.out_video.parent.mkdir(parents=True, exist_ok=True)
                src_fps = cap.get(cv2.CAP_PROP_FPS) or 20.0
                writer = cv2.VideoWriter(
                    str(args.out_video), cv2.VideoWriter_fourcc(*"mp4v"), src_fps, (w, h)
                )
            if writer is not None:
                writer.write(frame)

            if not args.no_show:
                cv2.imshow("Cambodia Edge-Nav (Smart Glasses Feed - press Q to quit)", frame)
                if (cv2.waitKey(1) & 0xFF) in (ord("q"), 27):
                    break
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if not args.no_show:
            cv2.destroyAllWindows()

    if frames > 0:
        mean_ms = sum(infer_times_ms) / len(infer_times_ms)
        reduction_pct = (
            round(100.0 * (1.0 - spoken_alerts / raw_box_frames), 1)
            if raw_box_frames > 0 else 0.0
        )
        report = {
            "frames_processed": frames,
            "mean_inference_ms": round(mean_ms, 2),
            "mean_fps": round(1000.0 / mean_ms, 1) if mean_ms > 0 else 0.0,
            "frames_with_raw_detections": raw_box_frames,
            "spoken_alerts_triggered": spoken_alerts,
            "cognitive_load_alert_reduction_pct": reduction_pct,
        }
        args.save_metrics.parent.mkdir(parents=True, exist_ok=True)
        args.save_metrics.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print("\nSession Thesis Metrics:", json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
