#!/usr/bin/env python3
"""Local Edge-AI Web Camera Server for Cambodia Edge-Nav.

Includes:
  1) YOLO11n real-time object detection
  2) Depth-Anything-V2-Small class-agnostic Pillar / Wall / Free-Space detection
     (loads and refreshes asynchronously so camera results do not wait for depth)
  3) Time-to-Collision (TTC) + Crowd Flow Mode anti-annoyance pedestrian filter
  4) Cached Cambodian Khmer Neural TTS (short 1-second micro-cues & full sentences)
"""
from __future__ import annotations

import argparse
import asyncio
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
import math
import os
from pathlib import Path
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / "runs" / ".ultralytics"))
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "runs" / ".mpl"))


def _load_env_file(path: Path) -> None:
    """Read KEY=value lines from .env (e.g. GOOGLE_MAPS_API_KEY) without overriding real env vars."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key, value = key.strip(), value.strip().strip('"').strip("'")
        if key and value and key not in os.environ:
            os.environ[key] = value


_load_env_file(ROOT / ".env")

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response, JSONResponse
from fastapi.staticfiles import StaticFiles
import numpy as np
from PIL import Image
import uvicorn

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import maps_api
from src.depth_freespace import (
    analyze_depth_freespace,
    calibrate_relative_disparity_to_meters,
    sample_box_depth_m,
)
from src.distance import GlassesCameraConfig
from src.experiment_lab import (
    CAMBODIA_OSM_PRESETS,
    SAMPLE_HAZARDS_CSV,
    SAMPLE_KHMER_OCR_CSV,
    list_cached_osm_files,
    load_osm_graph_from_json_bytes,
    load_osm_graph_from_path,
    parse_custom_hazards,
    parse_ocr_records_from_bytes,
    run_safe_router_experiment,
    train_and_test_khmer_ocr_dataset,
)
from src.guidance import build_guidance_cue
from src.hazard_mapper import (
    DEFAULT_HAZARD_DB_PATH,
    CameraBlockageConfirmationGate,
    SpatialHazardMemory,
)
from src.khmer_banner_qa import (
    build_grounded_vlm_prompt,
    detect_banner_regions,
    parse_scene_context,
    parse_vlm_qa_response,
)
from src.khmer_ocr_dataset import load_lexicon, retrieve_similar_khmer_phrases
from src.navigation import (
    MAX_RADIUS_M,
    Navigator,
    annotate_candidates,
    haversine_m,
    reroute_prompt,
    search_prompt,
)
from src.perception_edge import EdgePerceptionEngine
from src.safe_graph import OSM_CACHE_DIR, fetch_osm_pedestrian_graph
from src.safe_router import (
    ROUTE_MODES,
    RouteUnavailable,
    camera_reroute_prompt,
    compute_safe_walking_route,
    normalize_mode,
    safe_start_prompt,
)

WEB_DIR = ROOT / "web"
TTS_CACHE_DIR = ROOT / "data" / "tts_cache_km"
CLASS_MAP_PATH = ROOT / "configs" / "public_class_map.json"
DEPTH_MODEL_ID = os.getenv("DEPTH_MODEL_ID", "depth-anything/Depth-Anything-V2-Small-hf")
DEPTH_REFRESH_S = 0.45

ALLOWED_VOICES = {
    "km-KH-SreymomNeural",
    "km-KH-PisethNeural",
    "en-US-AriaNeural",
}

DESK_TEST_ALIASES: dict[str, str] = {
    "backpack": "street_obstruction",
    "handbag": "street_obstruction",
    "suitcase": "street_obstruction",
    "umbrella": "street_obstruction",
    "bottle": "street_obstruction",
    "wine glass": "street_obstruction",
    "cup": "street_obstruction",
    "bowl": "street_obstruction",
    "laptop": "street_obstruction",
    "keyboard": "street_obstruction",
    "cell phone": "street_obstruction",
    "microwave": "street_obstruction",
    "book": "street_obstruction",
    "clock": "street_obstruction",
    "teddy bear": "street_obstruction",
    "sports ball": "street_obstruction",
    "skateboard": "street_obstruction",
    "tv": "street_obstruction",
    "couch": "street_obstruction",
    "bed": "street_obstruction",
}


def load_street_aliases() -> dict[str, str]:
    cmap = json.loads(CLASS_MAP_PATH.read_text(encoding="utf-8"))
    targets = cmap["target_classes"]
    out = {k.lower().replace("_", " "): targets[str(v)] for k, v in cmap["label_aliases"].items()}
    out.update({k.lower(): targets[str(v)] for k, v in cmap["label_aliases"].items()})
    return out


STREET_ALIASES = load_street_aliases()
VALID_TARGETS = {
    "pedestrian",
    "motorbike",
    "vehicle",
    "street_obstruction",
    "pothole",
    "open_drain",
    "pillar_pole",
    "wall_obstacle",
    "traffic_light",
    "traffic_sign",
}


def _classify_traffic_light_color(np_img: np.ndarray, x1: float, y1: float, x2: float, y2: float) -> str | None:
    """Estimate traffic light color (red / yellow / green) from bright saturated pixels in the box."""
    h, w = np_img.shape[:2]
    ix1, iy1 = max(0, int(x1)), max(0, int(y1))
    ix2, iy2 = min(w, int(x2)), min(h, int(y2))
    if ix2 - ix1 < 4 or iy2 - iy1 < 6:
        return None
    crop = np_img[iy1:iy2, ix1:ix2].astype(np.float32)
    r, g, b = crop[:, :, 0], crop[:, :, 1], crop[:, :, 2]
    red_score = float(np.sum((r > 165) & (r - g > 55) & (r - b > 55)))
    green_score = float(np.sum((g > 150) & (g - r > 35) & (g - b > 20)))
    yellow_score = float(np.sum((r > 175) & (g > 155) & (b < 110)))
    best_val = max(red_score, green_score, yellow_score)
    if best_val < 6.0:
        return None
    if red_score == best_val:
        return "red"
    if green_score == best_val:
        return "green"
    return "yellow"


class EdgeRuntime:
    def __init__(self, weights: str = "yolo11n.pt", imgsz: int = 512) -> None:
        self.weights_name = weights
        self.imgsz = imgsz
        self._lock = threading.Lock()
        self._depth_lock = threading.Lock()
        self._depth_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="depth-ai")
        self._model = None
        self._depth_proc = None
        self._depth_model = None
        self.depth_error: str | None = None
        self.device_str = "cpu"
        self.use_half = False
        self.gpu_name = "CPU"
        self.sessions: OrderedDict[str, dict] = OrderedDict()

    def ensure_loaded(self):
        with self._lock:
            if self._model is not None:
                return self._model
            import torch
            from ultralytics import YOLO

            if torch.cuda.is_available():
                self.device_str = "cuda:0"
                self.use_half = True
                self.gpu_name = torch.cuda.get_device_name(0)
            else:
                self.device_str = "cpu"
                self.use_half = False
                self.gpu_name = "CPU"

            weights_path = str(ROOT / self.weights_name) if (ROOT / self.weights_name).exists() else self.weights_name
            self._model = YOLO(weights_path)
            dummy = np.zeros((self.imgsz, self.imgsz, 3), dtype=np.uint8)
            self._model.predict(dummy, imgsz=self.imgsz, device=self.device_str, verbose=False)
            return self._model

    def ensure_depth_loaded(self) -> bool:
        with self._depth_lock:
            if self._depth_model is not None:
                return True
            if self.depth_error is not None:
                return False
            try:
                import torch
                from transformers import AutoImageProcessor, AutoModelForDepthEstimation

                proc = AutoImageProcessor.from_pretrained(
                    DEPTH_MODEL_ID,
                    size={"height": 252, "width": 252},
                )
                mdl = AutoModelForDepthEstimation.from_pretrained(DEPTH_MODEL_ID)
                mdl.to(self.device_str)
                mdl.eval()
                self._depth_proc = proc
                self._depth_model = mdl
                return True
            except Exception as exc:
                self.depth_error = str(exc)
                return False

    def compute_depth_meters(self, pil_img: Image.Image, cam_height: float) -> tuple[np.ndarray | None, float]:
        if not self.ensure_depth_loaded():
            return None, 0.0
        import torch

        t0 = time.perf_counter()
        with self._depth_lock:
            inputs = self._depth_proc(images=pil_img, return_tensors="pt")
            inputs = {k: v.to(self.device_str) for k, v in inputs.items()}
            with torch.inference_mode():
                if self.use_half:
                    with torch.autocast(device_type="cuda", dtype=torch.float16):
                        out = self._depth_model(**inputs)
                else:
                    out = self._depth_model(**inputs)
            disp = out.predicted_depth.squeeze().detach().float().cpu().numpy()
        depth_m = calibrate_relative_disparity_to_meters(disp, cam_height_m=cam_height)
        ms = round((time.perf_counter() - t0) * 1000.0, 1)
        return depth_m, ms

    def update_depth_async(self, sess: dict, pil_img: Image.Image, cam_height: float) -> None:
        if sess.get("depth_busy"):
            return
        sess["depth_busy"] = True

        def _worker():
            try:
                dm, ms = self.compute_depth_meters(pil_img, cam_height)
                if dm is not None:
                    sess["depth_m"] = dm
                    sess["depth_t"] = time.monotonic()
                    sess["depth_ms"] = ms
            finally:
                sess["depth_busy"] = False

        self._depth_executor.submit(_worker)

    def get_session(self, session_id: str, cam_height: float, cam_pitch: float, smart_ped: bool) -> dict:
        with self._lock:
            if session_id not in self.sessions:
                if len(self.sessions) >= 32:
                    self.sessions.popitem(last=False)
                self.sessions[session_id] = {
                    "engine": EdgePerceptionEngine(
                        cam=GlassesCameraConfig(height_m=cam_height, pitch_deg=cam_pitch),
                        smart_pedestrian_filter=smart_ped,
                    ),
                    "blockage_gate": CameraBlockageConfirmationGate(),
                    "t0": time.monotonic(),
                    "frames": 0,
                    "raw_detection_frames": 0,
                    "spoken_alerts": 0,
                    "camera_reroutes": 0,
                    "depth_m": None,
                    "depth_t": -999.0,
                    "depth_ms": 0.0,
                    "depth_busy": False,
                }
            sess = self.sessions[session_id]
            sess["engine"].cam = GlassesCameraConfig(height_m=cam_height, pitch_deg=cam_pitch)
            sess["engine"].smart_pedestrian_filter = smart_ped
            self.sessions.move_to_end(session_id)
            return sess

    def reset_session(self, session_id: str) -> None:
        with self._lock:
            self.sessions.pop(session_id, None)


runtime = EdgeRuntime()
app = FastAPI(title="Cambodia Edge-Nav Web Camera Server")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


@app.get("/")
def index():
    return FileResponse(WEB_DIR / "index.html", headers={"Cache-Control": "no-cache, must-revalidate"})


@app.get("/api/health")
def health():
    runtime.ensure_loaded()
    return {
        "ok": True,
        "model": runtime.weights_name,
        "depth_model": DEPTH_MODEL_ID,
        "maps_provider": maps_api.provider(),
        "imgsz": runtime.imgsz,
        "device": runtime.device_str,
        "gpu_name": runtime.gpu_name,
        "vlm_available": bool(os.getenv("GEMINI_API_KEY", "").strip()),
    }


@app.post("/api/reset")
def reset(session: str = Form("default")):
    runtime.reset_session(session)
    return {"ok": True, "session": session}


_TTS_MEM_CACHE: OrderedDict[str, bytes] = OrderedDict()
_TTS_MEM_MAX = 128


@app.get("/api/tts")
async def tts_endpoint(
    text: str = Query(..., min_length=1, max_length=300),
    voice: str = Query("km-KH-SreymomNeural"),
):
    if voice not in ALLOWED_VOICES:
        voice = "km-KH-SreymomNeural"
    digest = hashlib.sha256(f"{voice}|{text}".encode("utf-8")).hexdigest()[:24]
    if digest in _TTS_MEM_CACHE:
        _TTS_MEM_CACHE.move_to_end(digest)
        return Response(_TTS_MEM_CACHE[digest], media_type="audio/mpeg", headers={"Cache-Control": "public, max-age=86400"})

    TTS_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_file = TTS_CACHE_DIR / f"{digest}.mp3"

    if cache_file.exists() and cache_file.stat().st_size > 0:
        data = cache_file.read_bytes()
        _TTS_MEM_CACHE[digest] = data
        if len(_TTS_MEM_CACHE) > _TTS_MEM_MAX:
            _TTS_MEM_CACHE.popitem(last=False)
        return Response(data, media_type="audio/mpeg", headers={"Cache-Control": "public, max-age=86400"})

    audio_bytes = b""
    try:
        import edge_tts

        async def _fetch_edge() -> bytes:
            communicate = edge_tts.Communicate(text=text, voice=voice)
            chunks: list[bytes] = []
            async for chunk in communicate.stream():
                if chunk["type"] == "audio":
                    chunks.append(chunk["data"])
            return b"".join(chunks)

        audio_bytes = await asyncio.wait_for(_fetch_edge(), timeout=2.5)
    except Exception:
        audio_bytes = b""

    if not audio_bytes:
        try:
            import httpx
            tl = "km" if voice.startswith("km-") else "en"
            r = httpx.get(
                "https://translate.googleapis.com/translate_tts",
                params={"client": "gtx", "ie": "UTF-8", "tl": tl, "q": text},
                headers={"User-Agent": "Mozilla/5.0"},
                timeout=8.0,
            )
            r.raise_for_status()
            audio_bytes = r.content
        except Exception as exc:
            raise HTTPException(502, f"TTS synthesis failed: {exc}") from None

    cache_file.write_bytes(audio_bytes)
    _TTS_MEM_CACHE[digest] = audio_bytes
    if len(_TTS_MEM_CACHE) > _TTS_MEM_MAX:
        _TTS_MEM_CACHE.popitem(last=False)
    return Response(audio_bytes, media_type="audio/mpeg", headers={"Cache-Control": "public, max-age=86400"})


@app.post("/api/perceive")
def perceive(
    frame: UploadFile = File(...),
    session: str = Form("default"),
    conf: float = Form(0.35),
    cam_height: float = Form(1.45),
    cam_pitch: float = Form(10.0),
    desk_mode: bool = Form(True),
    reroute: bool = Form(False),
    lang: str = Form("km"),
    voice_style: str = Form("short"),
    depth_pillars: bool = Form(True),
    smart_ped: bool = Form(True),
    lat: str = Form(""),
    lon: str = Form(""),
    heading: str = Form(""),
    geo_tag_allowed: str = Form("true"),
):
    raw = frame.file.read(4_000_000)
    if not raw:
        raise HTTPException(400, "Empty image frame")
    try:
        pil_img = Image.open(io.BytesIO(raw)).convert("RGB")
    except Exception as exc:
        raise HTTPException(400, f"Invalid image: {exc}") from None

    w, h = pil_img.size
    np_img = np.asarray(pil_img)

    base_conf = max(0.15, min(0.90, conf))
    hard_conf = max(0.22, round(base_conf * 0.72, 3))
    model = runtime.ensure_loaded()
    t0 = time.perf_counter()
    with runtime._lock:
        pred = model.predict(
            np_img,
            imgsz=runtime.imgsz,
            conf=hard_conf,
            iou=0.48,
            device=runtime.device_str,
            verbose=False,
        )[0]
    infer_ms = round((time.perf_counter() - t0) * 1000.0, 1)

    sess = runtime.get_session(session, cam_height=cam_height, cam_pitch=cam_pitch, smart_ped=smart_ped)
    now_mono = time.monotonic()
    fresh_depth_m = (
        sess["depth_m"]
        if depth_pillars and sess["depth_m"] is not None and (now_mono - sess["depth_t"]) <= 2.5
        else None
    )

    dets: list[dict] = []
    yolo_boxes: list[list[float]] = []
    for b in pred.boxes:
        raw_cls = str(pred.names[int(b.cls[0])]).lower().strip()
        score = float(b.conf[0])
        if raw_cls == "traffic light":
            mapped = "traffic_light"
        elif raw_cls == "stop sign":
            mapped = "traffic_sign"
        else:
            mapped = STREET_ALIASES.get(raw_cls)
        if not mapped and raw_cls in VALID_TARGETS:
            mapped = raw_cls
        if not mapped and desk_mode:
            mapped = DESK_TEST_ALIASES.get(raw_cls)
        if not mapped:
            continue
        # Require standard conf for pedestrians/small desk items to avoid noise, while catching >=hard_conf physical obstacles
        min_req = base_conf if (mapped == "pedestrian" or raw_cls in ("cell phone", "book", "cup", "bottle")) else hard_conf
        if score < min_req:
            continue

        x1, y1, x2, y2 = b.xyxy[0].tolist()
        nbox = [round(x1 / w, 4), round(y1 / h, 4), round(x2 / w, 4), round(y2 / h, 4)]
        yolo_boxes.append(nbox)
        det_item: dict = {
            "label": mapped,
            "raw_label": raw_cls,
            "conf": score,
            "box": nbox,
        }
        if mapped == "traffic_light":
            sig_col = _classify_traffic_light_color(np_img, x1, y1, x2, y2)
            if sig_col == "red":
                det_item["signal_color"] = "red"
                det_item["name"] = "red traffic light"
                det_item["name_km"] = "ភ្លើងស្តុបក្រហម"
            elif sig_col == "green":
                det_item["signal_color"] = "green"
                det_item["name"] = "green traffic light"
                det_item["name_km"] = "ភ្លើងស្តុបបៃតង"
            elif sig_col == "yellow":
                det_item["signal_color"] = "yellow"
                det_item["name"] = "yellow traffic light"
                det_item["name_km"] = "ភ្លើងស្តុបលឿង"
        if fresh_depth_m is not None and mapped not in ("pothole", "open_drain"):
            box_d = sample_box_depth_m(fresh_depth_m, nbox)
            if box_d is not None:
                det_item["depth_est_m"] = box_d
        dets.append(det_item)

    # Load and refresh depth in the background, including the first camera frame.
    depth_info = None
    if depth_pillars:
        if sess["depth_m"] is None or (now_mono - sess["depth_t"]) >= DEPTH_REFRESH_S:
            runtime.update_depth_async(sess, pil_img.copy(), cam_height)

        if fresh_depth_m is not None:
            depth_info = analyze_depth_freespace(fresh_depth_m, yolo_boxes=yolo_boxes)

    sess["frames"] += 1
    has_any_raw = bool(dets) or bool(depth_info and depth_info.get("obstacles"))
    if has_any_raw:
        sess["raw_detection_frames"] += 1

    now_s = now_mono - sess["t0"]
    manual_reroute = bool(reroute) if isinstance(reroute, bool) else str(reroute).lower() == "true"
    step_out = sess["engine"].step(
        dets,
        now_s=now_s,
        user_requested_reroute=manual_reroute,
        depth_info=depth_info,
    )
    lang_norm = "km" if (lang if isinstance(lang, str) else "km") == "km" else "en"
    style_norm = "short" if (voice_style if isinstance(voice_style, str) else "short") == "short" else "full"
    cue = build_guidance_cue(
        step_out,
        lang=lang_norm,
        style=style_norm,
    )

    # --- Closed-Loop Camera-to-GPS Hazard Geo-Tagging & Automatic Safe Detour ---
    auto_reroute: dict | None = None
    hz_trigger = sess["blockage_gate"].evaluate(step_out, manual_trigger=manual_reroute, now_s=now_s)
    if hz_trigger is not None and _str_param(geo_tag_allowed, "true") != "false":
        w_lat, w_lon, w_hdg = _opt_float(lat), _opt_float(lon), _opt_float(heading)
        nav_entry = NAV_SESSIONS.get(session)
        if (w_lat is None or w_lon is None) and nav_entry and nav_entry.get("last_pos"):
            w_lat, w_lon, fallback_hdg = nav_entry["last_pos"]
            if w_hdg is None:
                w_hdg = fallback_hdg
        if w_hdg is None and nav_entry and nav_entry["nav"].course is not None:
            w_hdg = nav_entry["nav"].course

        if w_lat is not None and w_lon is not None:
            rec = HAZARD_MEMORY.record_camera_hazard(
                walker_lat=w_lat,
                walker_lon=w_lon,
                heading_deg=w_hdg,
                label=hz_trigger["label"],
                dist_m=hz_trigger["dist_m"],
                box=hz_trigger.get("box"),
                severity=hz_trigger["severity"],
                blocked=hz_trigger["blocked"],
                source=hz_trigger["source"],
            )
            pub_hz = rec.to_public_dict()
            sess["camera_reroutes"] += 1

            if nav_entry is not None:
                name, d_lat, d_lon = nav_entry["dest"]
                detour_mode = "balanced" if nav_entry.get("mode") == "shortest" else nav_entry.get("mode", "balanced")
                try:
                    new_route, used_prov, r_err = compute_safe_walking_route(
                        w_lat, w_lon, d_lat, d_lon,
                        mode=detour_mode,
                        lang=nav_entry["lang"],
                        hazard_mem=HAZARD_MEMORY,
                    )
                    nav_entry["nav"] = Navigator(new_route, name, d_lat, d_lon, lang=nav_entry["lang"])
                    nav_entry["mode"] = detour_mode
                    nav_entry["comparison"] = new_route.get("comparison")
                    nav_entry["baseline_points"] = new_route.get("baseline_points") or []
                    nav_entry["last_reroute"] = time.monotonic()
                    nav_state = nav_entry["nav"].update(w_lat, w_lon, heading=w_hdg, accuracy=5.0)
    
                    detour_speech = (
                        camera_reroute_prompt(pub_hz["name_km"], pub_hz["name_en"], nav_entry["lang"])
                        + " "
                        + (nav_state.get("speak") or nav_state.get("instruction") or "")
                    ).strip()
                    cue["tts"] = detour_speech
                    step_out["action"] = "reroute"
                    auto_reroute = {
                        "triggered": True,
                        "rerouted_nav": True,
                        "provider": used_prov,
                        "provider_error": r_err,
                        "hazard": pub_hz,
                        "mode": detour_mode,
                        "points": [list(p) for p in nav_entry["nav"].pts],
                        "baseline_points": [list(p) for p in nav_entry["baseline_points"]],
                        "distance_m": round(nav_entry["nav"].total),
                        "comparison": nav_entry["comparison"],
                        "nav_state": nav_state,
                        "hazards": HAZARD_MEMORY.active_hazards(w_lat, w_lon, MAX_RADIUS_M),
                        "speak": detour_speech,
                    }
                except RouteUnavailable as exc:
                    nav_entry["route_paused"] = str(exc)
                    step_out["action"] = "stop"
                    cue = build_guidance_cue(step_out, lang=lang_norm, style=style_norm)
                    cue["tts"] = str(exc) if lang_norm == "en" else "រកមិនឃើញផ្លូវវាងទេ។ សូមឈប់ ហើយជ្រើសរើសផ្លូវម្ដងទៀត។"
                    auto_reroute = {"triggered": True, "rerouted_nav": False, "hazard": pub_hz,
                                    "hazards": HAZARD_MEMORY.active_hazards(w_lat, w_lon, MAX_RADIUS_M),
                                    "nav_state": paused_route_state(nav_entry), "speak": cue["tts"]}

            else:
                auto_reroute = {
                    "triggered": True,
                    "rerouted_nav": False,
                    "hazard": pub_hz,
                    "hazards": HAZARD_MEMORY.active_hazards(w_lat, w_lon, MAX_RADIUS_M),
                }

    if cue["tts"]:
        sess["spoken_alerts"] += 1

    raw_f = sess["raw_detection_frames"]
    reduction = round(100.0 * (1.0 - sess["spoken_alerts"] / raw_f), 1) if raw_f > 0 else 0.0

    return {
        "ok": True,
        "infer_ms": infer_ms,
        "depth_ms": sess["depth_ms"],
        "fps": round(1000.0 / infer_ms, 1) if infer_ms > 0 else 0.0,
        "device": runtime.gpu_name,
        "step": step_out,
        "cue": cue,
        "auto_reroute": auto_reroute,
        "metrics": {
            "frames": sess["frames"],
            "raw_detection_frames": raw_f,
            "spoken_alerts": sess["spoken_alerts"],
            "suppressed_ped_alerts": step_out["suppressed_ped_alerts"],
            "alert_reduction_pct": reduction,
            "camera_reroutes": sess["camera_reroutes"],
        },
    }


# ------------------------------------------------- spoken-place navigation ----

NAV_SESSIONS: OrderedDict[str, dict] = OrderedDict()
HAZARD_MEMORY = SpatialHazardMemory(persist_path=DEFAULT_HAZARD_DB_PATH)
REROUTE_MIN_S = 12.0   # Don't hammer the routing API when GPS jumps around


def _opt_float(value: str) -> float | None:
    if not isinstance(value, (str, int, float)):
        return None
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    return v if v == v and abs(v) != float("inf") else None


def _str_param(value: object, default: str) -> str:
    return value if isinstance(value, str) else default


@app.get("/api/nav/provider")
def nav_provider():
    return {
        "provider": maps_api.provider(),
        "safe_router": "osm_safe_astar",
        "modes": list(ROUTE_MODES.keys()),
        "radius_m": MAX_RADIUS_M,
        "active_hazards": len(HAZARD_MEMORY.active_hazards()),
    }


@app.get("/api/nav/hazards")
def nav_hazards(lat: str = Query(""), lon: str = Query("")):
    clat, clon = _opt_float(lat), _opt_float(lon)
    return {
        "ok": True,
        "hazards": HAZARD_MEMORY.active_hazards(clat, clon, MAX_RADIUS_M),
    }


@app.post("/api/nav/hazards/clear")
def nav_hazards_clear():
    cleared = HAZARD_MEMORY.clear()
    return {"ok": True, "cleared": cleared}


def _extract_best_google_alt(resp: object, is_english: bool) -> tuple[str, float]:
    """Parse SpeechRecognition `show_all=True` dict, preferring known Cambodia landmarks/acronyms among top-3 alts."""
    if not isinstance(resp, dict):
        return (str(resp).strip(), 0.75) if isinstance(resp, str) and resp.strip() else ("", 0.0)
    alts = resp.get("alternative") or []
    if not alts:
        return "", 0.0

    best_t = ""
    best_c = 0.0
    for idx, item in enumerate(alts[:4]):
        if not isinstance(item, dict):
            continue
        t = str(item.get("transcript") or "").strip()
        if not t:
            continue
        raw_c = item.get("confidence")
        c = float(raw_c) if isinstance(raw_c, (int, float)) else max(0.55, 0.76 - idx * 0.06)
        cleaned = maps_api.clean_spoken_place_query(t)
        if is_english and maps_api.normalize_english_key(cleaned) in maps_api.ENGLISH_PLACE_ALIASES:
            c = max(c, 0.94)
        elif not is_english and maps_api.collapse_khmer_spaces(cleaned) in maps_api.KHMER_PLACE_ALIASES:
            c = max(c, 0.94)
        if not best_t or c > best_c:
            best_t, best_c = t, c
    return best_t, best_c


@app.post("/api/nav/stt")
def nav_stt(
    audio: UploadFile = File(...),
    lang: str = Form("km"),
):
    """Parallel Bilingual (Khmer `km-KH` + English `en-US`) Speech-to-Text from 16 kHz WAV so users
    can freely speak Khmer ('ផ្សារធំថ្មី') OR English ('RUPP', 'IFL', 'Central Market', 'yes') anytime."""
    raw = audio.file.read(3_000_000)
    if len(raw) < 200:
        return {"ok": True, "text": "", "alt_text": "", "cleaned": "", "detected_lang": "km"}
    try:
        import speech_recognition as sr
    except ImportError as exc:
        raise HTTPException(500, f"SpeechRecognition not installed: {exc}") from None

    rec = sr.Recognizer()
    try:
        with sr.AudioFile(io.BytesIO(raw)) as src:
            audio_data = rec.record(src)
    except Exception as exc:
        raise HTTPException(400, f"Invalid WAV audio: {exc}") from None

    pref = "km" if _str_param(lang, "km") == "km" else "en"
    req_errors: list[str] = []

    def _run_one(code: str) -> tuple[str, float]:
        local_rec = sr.Recognizer()
        try:
            resp = local_rec.recognize_google(audio_data, language=code, show_all=True)
            return _extract_best_google_alt(resp, is_english=code.startswith("en"))
        except sr.UnknownValueError:
            return "", 0.0
        except sr.RequestError as exc:
            req_errors.append(str(exc))
            return "", 0.0

    with ThreadPoolExecutor(max_workers=2) as pool:
        fut_km = pool.submit(_run_one, "km-KH")
        fut_en = pool.submit(_run_one, "en-US")
        km_text, km_conf = fut_km.result()
        en_text, en_conf = fut_en.result()

    if not km_text and not en_text and req_errors:
        raise HTTPException(502, f"Speech service unreachable: {req_errors[0]}")

    best = maps_api.choose_best_bilingual_transcript(
        km_text=km_text,
        km_conf=km_conf,
        en_text=en_text,
        en_conf=en_conf,
        preferred_lang=pref,
    )
    return {
        "ok": True,
        **best,
    }


@app.post("/api/nav/search")
def nav_search(
    query: str = Form(...),
    lat: float = Form(...),
    lon: float = Form(...),
    lang: str = Form("km"),
    alt_query: str = Form(""),
):
    query = query.strip()[:120]
    if not query:
        raise HTTPException(400, "Empty place name")
    lang = "km" if _str_param(lang, "km") == "km" else "en"
    alt_q = _str_param(alt_query, "").strip()[:120] or None
    cleaned = maps_api.clean_spoken_place_query(query) or query
    try:
        raw, used, err = maps_api.search_places(cleaned, lat, lon, MAX_RADIUS_M, lang, alt_query=alt_q)
    except Exception as exc:
        raise HTTPException(502, f"Place search failed: {exc}") from None
    within, too_far = annotate_candidates(raw, lat, lon, MAX_RADIUS_M, lang)
    return {
        "ok": True,
        "query": query,
        "cleaned_query": cleaned,
        "provider": used,
        "provider_error": err,
        "candidates": within[:5],
        "too_far": too_far,
        "speak": search_prompt(cleaned, within, too_far, lang),
    }


def paused_route_state(entry):
    message = ("រកមិនឃើញផ្លូវវាងទេ។ ផ្អាកការណែនាំផ្លូវ។" if entry["lang"] == "km" else
               "No mapped detour is available. Walking directions paused. Retry the route when ready.")
    nav = entry["nav"]
    return {"status": "route_unavailable", "instruction": message, "speak": "",
            "remaining_text": "—", "remaining_m": round(max(0, nav.total - nav.progress)), "eta_min": 0,
            "next": None, "steer": {"ear": "none", "rate_hz": 0, "text": ""}}


@app.exception_handler(RouteUnavailable)
async def route_unavailable_response(request, exc):
    return JSONResponse(status_code=503, content={"ok": False, "status": "route_unavailable", "detail": str(exc)})


@app.post("/api/nav/start")
def nav_start(
    session: str = Form("default"),
    lat: float = Form(...),
    lon: float = Form(...),
    dest_name: str = Form(...),
    dest_lat: float = Form(...),
    dest_lon: float = Form(...),
    lang: str = Form("km"),
    route_mode: str = Form("balanced"),
):
    lang = "km" if _str_param(lang, "km") == "km" else "en"
    mode = normalize_mode(_str_param(route_mode, "balanced"))
    if not all(math.isfinite(v) for v in (lat, lon, dest_lat, dest_lon)) or abs(lat) > 90 or abs(dest_lat) > 90 or abs(lon) > 180 or abs(dest_lon) > 180:
        raise HTTPException(400, "Invalid origin or destination coordinates")
    straight = haversine_m(lat, lon, dest_lat, dest_lon)
    if straight > MAX_RADIUS_M:
        raise HTTPException(400, f"Destination is {straight / 1000:.1f} km away; the limit is 3 km")
    route, used, err = compute_safe_walking_route(
        lat, lon, dest_lat, dest_lon, mode=mode, lang=lang, hazard_mem=HAZARD_MEMORY
    )
    nav = Navigator(route, dest_name[:80], dest_lat, dest_lon, lang=lang)
    base_pts = route.get("baseline_points") or nav.pts
    comp = route.get("comparison") or {}
    if len(NAV_SESSIONS) >= 32:
        NAV_SESSIONS.popitem(last=False)
    NAV_SESSIONS[session] = {
        "nav": nav,
        "dest": (dest_name[:80], dest_lat, dest_lon),
        "lang": lang,
        "mode": mode,
        "comparison": comp,
        "baseline_points": base_pts,
        "last_pos": (lat, lon, None),
        "last_reroute": time.monotonic(),
    }
    preview_nav = Navigator(route, dest_name[:80], dest_lat, dest_lon, lang=lang)
    initial_state = preview_nav.update(lat, lon, accuracy=5.0)
    return {
        "ok": True,
        "provider": used,
        "provider_error": err,
        "mode": mode,
        "approx": nav.approx,
        "points": [list(p) for p in nav.pts],
        "baseline_points": [list(p) for p in base_pts],
        "comparison": comp,
        "hazards": HAZARD_MEMORY.active_hazards(lat, lon, MAX_RADIUS_M),
        "distance_m": round(nav.total),
        "duration_s": round(route.get("duration_s") or nav.total),
        "initial_state": initial_state,
        "speak": safe_start_prompt(dest_name[:80], nav.total, comp, lang, nav.approx),
    }


@app.post("/api/nav/mode")
def nav_set_mode(
    session: str = Form("default"),
    route_mode: str = Form("balanced"),
    lat: str = Form(""),
    lon: str = Form(""),
):
    """Switch between 'balanced', 'safest', and 'shortest' live during navigation."""
    entry = NAV_SESSIONS.get(session)
    mode = normalize_mode(_str_param(route_mode, "balanced"))
    if not entry:
        return {"ok": True, "active": False, "mode": mode}

    w_lat, w_lon = _opt_float(lat), _opt_float(lon)
    last_hdg = None
    if (w_lat is None or w_lon is None) and entry.get("last_pos"):
        w_lat, w_lon, last_hdg = entry["last_pos"]
    if w_lat is None or w_lon is None:
        w_lat, w_lon = entry["nav"].pts[0]

    name, d_lat, d_lon = entry["dest"]
    route, used, err = compute_safe_walking_route(
        w_lat, w_lon, d_lat, d_lon, mode=mode, lang=entry["lang"], hazard_mem=HAZARD_MEMORY
    )
    entry["nav"] = Navigator(route, name, d_lat, d_lon, lang=entry["lang"])
    entry.pop("route_paused", None)
    entry["mode"] = mode
    entry["comparison"] = route.get("comparison") or {}
    entry["baseline_points"] = route.get("baseline_points") or entry["nav"].pts
    state = entry["nav"].update(w_lat, w_lon, heading=last_hdg, accuracy=5.0)
    return {
        "ok": True,
        "active": True,
        "provider": used,
        "provider_error": err,
        "mode": mode,
        "points": [list(p) for p in entry["nav"].pts],
        "baseline_points": [list(p) for p in entry["baseline_points"]],
        "comparison": entry["comparison"],
        "hazards": HAZARD_MEMORY.active_hazards(w_lat, w_lon, MAX_RADIUS_M),
        "distance_m": round(entry["nav"].total),
        "state": state,
    }


@app.post("/api/nav/update")
def nav_update(
    session: str = Form("default"),
    lat: float = Form(...),
    lon: float = Form(...),
    heading: str = Form(""),
    accuracy: str = Form(""),
):
    entry = NAV_SESSIONS.get(session)
    if not entry:
        return {"ok": False, "status": "idle"}
    if entry.get("route_paused"):
        return {"ok": True, **paused_route_state(entry)}
    h, acc = _opt_float(heading), _opt_float(accuracy)
    state = entry["nav"].update(lat, lon, heading=h, accuracy=acc)
    if not state.get("gps_weak"):
        entry["last_pos"] = (lat, lon, h)

    if state["status"] == "off_route" and time.monotonic() - entry["last_reroute"] >= REROUTE_MIN_S:
        entry["last_reroute"] = time.monotonic()
        name, d_lat, d_lon = entry["dest"]
        try:
            route, used, err = compute_safe_walking_route(
                lat, lon, d_lat, d_lon,
                mode=entry.get("mode", "balanced"),
                lang=entry["lang"],
                hazard_mem=HAZARD_MEMORY,
            )
        except RouteUnavailable as exc:
            entry["route_paused"] = str(exc)
            return {"ok": True, **paused_route_state(entry)}
        entry["nav"] = Navigator(route, name, d_lat, d_lon, lang=entry["lang"])
        entry["comparison"] = route.get("comparison") or {}
        entry["baseline_points"] = route.get("baseline_points") or entry["nav"].pts
        state = entry["nav"].update(lat, lon, heading=h, accuracy=acc)
        state["points"] = [list(p) for p in entry["nav"].pts]
        state["baseline_points"] = [list(p) for p in entry["baseline_points"]]
        state["comparison"] = entry["comparison"]
        state["speak"] = (reroute_prompt(entry["lang"]) + " " + state["speak"]).strip()
        state["status"] = "rerouted" if state["status"] == "navigating" else state["status"]
        state["provider_error"] = err

    state["hazards"] = HAZARD_MEMORY.active_hazards(lat, lon, MAX_RADIUS_M)
    state["comparison"] = entry.get("comparison")
    state["mode"] = entry.get("mode", "balanced")
    if state["status"] == "arrived":
        NAV_SESSIONS.pop(session, None)
    return {"ok": True, **state}


_KHMER_LEXICON_CACHE: dict | None = None


def _get_khmer_lexicon() -> dict:
    global _KHMER_LEXICON_CACHE
    if _KHMER_LEXICON_CACHE is None:
        _KHMER_LEXICON_CACHE = load_lexicon()
    return _KHMER_LEXICON_CACHE


@app.post("/api/qa/vision")
def qa_vision(
    question: str = Form(...),
    lang: str = Form("km"),
    scene_context: str = Form(""),
    ocr_text: str = Form(""),
    frame: UploadFile | None = File(None),
):
    """Grounded Gemini/OpenAI-compatible Vision Q&A + KhmerST OCR dataset lexicon RAG + banner localization."""
    q = (question or "").strip()[:300]
    lang_norm = "km" if _str_param(lang, "km") == "km" else "en"
    ctx = parse_scene_context(_str_param(scene_context, ""))
    raw_ocr = _str_param(ocr_text, "").strip()[:300]

    lexicon = _get_khmer_lexicon()
    dataset_hints = retrieve_similar_khmer_phrases(raw_ocr or q, lexicon=lexicon, top_k=5) if (raw_ocr or q) else []

    raw = frame.file.read(4_000_000) if frame is not None else b""
    banner_boxes: list[dict] = []
    if raw:
        try:
            pil_img = Image.open(io.BytesIO(raw)).convert("RGB")
            banner_boxes = detect_banner_regions(np.asarray(pil_img))
        except Exception:
            banner_boxes = []

    gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
    openai_compat_url = os.getenv("OPENAI_COMPAT_BASE_URL", "").strip()
    if (not gemini_key and not openai_compat_url) or not raw:
        return {
            "ok": True,
            "used_vlm": False,
            "grounded": bool(ctx or raw_ocr or dataset_hints),
            "dataset_source": lexicon.get("source", ""),
            "dataset_hints": dataset_hints,
            "answer": "",
            "banners": [],
            "banner_boxes": banner_boxes,
        }

    import base64
    import httpx

    b64 = base64.b64encode(raw).decode("ascii")
    prompt = build_grounded_vlm_prompt(
        question=q,
        lang=lang_norm,
        scene_context=ctx,
        banner_regions=banner_boxes,
        ocr_text=raw_ocr,
        dataset_hints=dataset_hints,
    )

    try:
        if gemini_key:
            model_name = os.getenv("GEMINI_VLM_MODEL", "gemini-2.5-flash").strip() or "gemini-2.5-flash"
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent?key={gemini_key}"
            payload = {
                "contents": [{
                    "parts": [
                        {"text": prompt},
                        {"inline_data": {"mime_type": "image/jpeg", "data": b64}},
                    ]
                }],
                "generationConfig": {"temperature": 0.2, "maxOutputTokens": 260},
            }
            r = httpx.post(url, json=payload, timeout=14.0)
            r.raise_for_status()
            cands = r.json().get("candidates") or []
            parts = ((cands[0].get("content") or {}).get("parts") or []) if cands else []
            raw_answer = " ".join(p.get("text", "").strip() for p in parts if p.get("text")).strip()
        else:
            # OpenAI-compatible Vision endpoint (e.g., local Ollama Qwen2.5-VL / OpenRouter / vLLM)
            base = openai_compat_url.rstrip("/")
            vlm_model = os.getenv("VLM_MODEL", "qwen2.5vl:7b").strip()
            headers = {"Content-Type": "application/json"}
            compat_key = os.getenv("OPENAI_COMPAT_API_KEY", "").strip()
            if compat_key:
                headers["Authorization"] = f"Bearer {compat_key}"
            payload = {
                "model": vlm_model,
                "temperature": 0.2,
                "max_tokens": 260,
                "messages": [{
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                    ],
                }],
            }
            r = httpx.post(f"{base}/chat/completions", json=payload, headers=headers, timeout=20.0)
            r.raise_for_status()
            choices = r.json().get("choices") or []
            raw_answer = (((choices[0].get("message") or {}).get("content")) or "").strip() if choices else ""

        parsed = parse_vlm_qa_response(raw_answer, lang=lang_norm)
        return {
            "ok": True,
            "used_vlm": bool(parsed["answer"]),
            "grounded": bool(ctx or raw_ocr or dataset_hints),
            "dataset_source": lexicon.get("source", ""),
            "dataset_hints": dataset_hints,
            "answer": parsed["answer"],
            "banners": parsed["banners"],
            "banner_boxes": banner_boxes,
        }
    except Exception as exc:
        return {
            "ok": False,
            "used_vlm": False,
            "grounded": bool(ctx or raw_ocr or dataset_hints),
            "dataset_source": lexicon.get("source", ""),
            "dataset_hints": dataset_hints,
            "answer": "",
            "banners": [],
            "banner_boxes": banner_boxes,
            "error": str(exc)[:120],
        }


@app.post("/api/nav/stop")
def nav_stop(session: str = Form("default")):
    NAV_SESSIONS.pop(session, None)
    return {"ok": True}


# ---------------------------------------------------------------------------
# Experiment Lab (Option 3: Khmer OCR Train/Test · Option 4: OSM Safe Router)
# ---------------------------------------------------------------------------

@app.get("/experiments")
def experiments_page():
    return FileResponse(WEB_DIR / "experiments.html")


@app.get("/api/experiments/status")
def experiments_status():
    lex = load_lexicon()
    return {
        "ok": True,
        "cached_osm_files": list_cached_osm_files(),
        "osm_presets": {
            k: {"label": v["label"], "bbox": list(v["bbox"])}
            for k, v in CAMBODIA_OSM_PRESETS.items()
        },
        "lexicon": {
            "source": lex.get("source", ""),
            "unique_phrases": lex.get("unique_phrases", 0),
        },
    }


@app.get("/api/experiments/template/{kind}")
def experiments_template(kind: str):
    if kind == "hazards":
        return Response(
            content=SAMPLE_HAZARDS_CSV,
            media_type="text/csv; charset=utf-8",
            headers={"Content-Disposition": 'attachment; filename="cambodia_hazards_template.csv"'},
        )
    if kind == "khmer_ocr":
        return Response(
            content=SAMPLE_KHMER_OCR_CSV,
            media_type="text/csv; charset=utf-8",
            headers={"Content-Disposition": 'attachment; filename="khmer_ocr_template.csv"'},
        )
    raise HTTPException(status_code=404, detail="Unknown template kind")


@app.post("/api/experiments/khmer-ocr/run")
async def experiments_khmer_ocr_run(
    dataset_file: UploadFile | None = File(None),
    use_sample: bool = Form(False),
    train_ratio: float = Form(0.8),
    save_lexicon: bool = Form(True),
):
    try:
        if dataset_file is not None and dataset_file.filename:
            raw = await dataset_file.read()
            records = parse_ocr_records_from_bytes(raw, dataset_file.filename)
            source_name = f"uploaded:{dataset_file.filename}"
        elif use_sample:
            records = parse_ocr_records_from_bytes(SAMPLE_KHMER_OCR_CSV.encode("utf-8"), "sample_khmer_ocr.csv")
            source_name = "builtin_cambodia_sample"
        else:
            raise HTTPException(status_code=400, detail="Upload a .csv, .jsonl, or .zip dataset (or enable sample).")

        result = train_and_test_khmer_ocr_dataset(
            records,
            source_name=source_name,
            train_ratio=train_ratio,
            save_to_lexicon=save_lexicon,
        )
        out_path = ROOT / "runs" / "khmer_ocr_experiment_report.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        return {"ok": True, "report_path": str(out_path), **result}
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/experiments/safe-router/run")
async def experiments_safe_router_run(
    source_mode: str = Form("cached_osm"),
    cached_file: str = Form(""),
    preset: str = Form("rupp_tuol_kork"),
    custom_bbox: str = Form(""),
    pairs: int = Form(60),
    osm_file: UploadFile | None = File(None),
    hazards_file: UploadFile | None = File(None),
):
    try:
        n_pairs = max(5, min(200, int(pairs)))
        hazard_records = None
        if hazards_file is not None and hazards_file.filename:
            h_raw = await hazards_file.read()
            hazard_records = parse_custom_hazards(h_raw, filename=hazards_file.filename)

        if source_mode == "upload_osm":
            if osm_file is None or not osm_file.filename:
                raise HTTPException(status_code=400, detail="Please upload an Overpass/OSM .json graph file.")
            graph = load_osm_graph_from_json_bytes(await osm_file.read())
            graph_source = f"uploaded_osm:{osm_file.filename}"
        elif source_mode == "live_osm":
            if custom_bbox.strip():
                parts = [float(x.strip()) for x in custom_bbox.split(",")]
                if len(parts) != 4:
                    raise HTTPException(status_code=400, detail="Custom bbox must be: south,west,north,east")
                south, west, north, east = parts
            else:
                info = CAMBODIA_OSM_PRESETS.get(preset) or CAMBODIA_OSM_PRESETS["rupp_tuol_kork"]
                south, west, north, east = info["bbox"]
            graph = fetch_osm_pedestrian_graph(south, west, north, east)
            graph_source = f"live_osm:{preset}"
        else:
            cached = list_cached_osm_files()
            if not cached:
                raise HTTPException(status_code=400, detail="No cached OSM files found. Choose Live OSM or Upload OSM.")
            target_name = cached_file if any(c["name"] == cached_file for c in cached) else cached[0]["name"]
            graph = load_osm_graph_from_path(OSM_CACHE_DIR / target_name)
            graph_source = f"cached_osm:{target_name}"

        result = run_safe_router_experiment(
            graph,
            n_pairs=n_pairs,
            hazard_records=hazard_records,
            graph_source=graph_source,
        )
        out_path = ROOT / "runs" / "safe_router_experiment_report.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        return {"ok": True, "report_path": str(out_path), **result}
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")


def main() -> None:
    p = argparse.ArgumentParser(description="Start Cambodia Edge-Nav Web Camera Server")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8080)
    p.add_argument("--weights", default="yolo11n.pt", help="Path to best.pt or yolo11n.pt / yolov8n.pt")
    p.add_argument("--imgsz", type=int, default=416)
    args = p.parse_args()

    runtime.weights_name = args.weights
    runtime.imgsz = args.imgsz
    print(f"Starting Cambodia Edge-Nav Web App on http://{args.host}:{args.port} (weights={args.weights})")
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
