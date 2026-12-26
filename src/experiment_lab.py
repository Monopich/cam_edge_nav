"""Experiment Lab core engine for:
  - Option 3: Khmer OCR / Banner Q&A dataset upload, train/test split, lexicon training & CER evaluation
  - Option 4: Custom OSM Cambodia graph & street-risk hazard dataset Safe Router evaluation
"""
from __future__ import annotations

import csv
import io
import json
from pathlib import Path
import random
import re
import time
from typing import Any
import zipfile

from .hazard_mapper import CameraBlockageConfirmationGate, SpatialHazardMemory
from .khmer_ocr_dataset import (
    BUILTIN_KHMER_LEXICON,
    DEFAULT_LEXICON_PATH,
    KHMER_CHAR_RE,
    build_lexicon_from_labels,
    compute_cer,
    load_local_ocr_records,
    normalize_khmer_text,
    retrieve_similar_khmer_phrases,
    save_lexicon,
)
from .safe_graph import (
    OSM_CACHE_DIR,
    PedestrianGraph,
    build_graph_from_overpass_json,
    fetch_osm_pedestrian_graph,
)
from .safe_router import plan_safe_route_on_graph

ROOT = Path(__file__).resolve().parents[1]
UPLOADS_DIR = ROOT / "data" / "uploaded_experiments"
RUNS_DIR = ROOT / "runs"

# Preset Cambodia urban bounding boxes (south, west, north, east)
CAMBODIA_OSM_PRESETS: dict[str, dict[str, Any]] = {
    "rupp_tuol_kork": {
        "label": "Phnom Penh — RUPP / Russian Blvd / Tuol Kork",
        "bbox": (11.5640, 104.8880, 11.5760, 104.9080),
    },
    "phsar_thmei": {
        "label": "Phnom Penh — Phsar Thmei (Central Market)",
        "bbox": (11.5645, 104.9140, 11.5745, 104.9265),
    },
    "bkk1_monivong": {
        "label": "Phnom Penh — BKK1 / Monivong Blvd",
        "bbox": (11.5470, 104.9180, 11.5570, 104.9300),
    },
}

SAMPLE_HAZARDS_CSV = """lat,lon,label,severity,blocked
11.5695,104.8925,motorbike,0.85,true
11.5708,104.8962,open_drain,1.0,true
11.5682,104.8990,street_obstruction,0.8,true
11.5721,104.9015,pothole,0.75,false
11.5670,104.8950,vendor_cart,0.9,true
"""

SAMPLE_KHMER_OCR_CSV = """filename,label,prediction
banner_01.jpg,សាកលវិទ្យាល័យភូមិន្ទភ្នំពេញ,សាកលវិទ្យាល័យភូមិន្ទភ្នំពេ
banner_02.jpg,វិទ្យាស្ថានបច្ចេកវិទ្យាកម្ពុជា,វិទ្យាស្ថានបច្ចេកវិទ្យាកម្ពុជ
banner_03.jpg,ធនាគារ អេស៊ីលីដា,ធនាគារ អេស៊ីលីដ
banner_04.jpg,ធនាគារ អេប៊ីអេ,ធនាគារ អេប៊ីអ
banner_05.jpg,កាហ្វេប្រោន,កាហ្វេប្រោ
banner_06.jpg,ឱសថស្ថាន,ឱសថស្ថា
banner_07.jpg,ភោជនីយដ្ឋាន,ភោជនីយដ្ឋា
banner_08.jpg,ផ្សារធំថ្មី,ផ្សារធំថ្ម
banner_09.jpg,ហាងកាហ្វេ,ហាងកាហ្វ
banner_10.jpg,មន្ទីរពេទ្យ,មន្ទីរពេទ្
"""


# ---------------------------------------------------------------------------
# Option 4: Custom OSM Cambodia Graph & Street-Risk Safe Router Experiment
# ---------------------------------------------------------------------------

def list_cached_osm_files() -> list[dict[str, Any]]:
    """Return cached Overpass OSM JSON files available locally for offline testing."""
    if not OSM_CACHE_DIR.exists():
        return []
    files: list[dict[str, Any]] = []
    for p in sorted(OSM_CACHE_DIR.glob("*.json"), key=lambda x: x.stat().st_size, reverse=True):
        files.append({
            "name": p.name,
            "size_kb": round(p.stat().st_size / 1024.0, 1),
        })
    return files


def load_osm_graph_from_json_bytes(raw_bytes: bytes) -> PedestrianGraph:
    """Parse an Overpass API JSON export (or cached OSM JSON) into a PedestrianGraph."""
    try:
        payload = json.loads(raw_bytes.decode("utf-8-sig"))
    except Exception as exc:
        raise ValueError(f"Invalid OSM JSON file: {exc}") from exc

    if isinstance(payload, dict) and isinstance(payload.get("elements"), list):
        graph = build_graph_from_overpass_json(payload)
    else:
        raise ValueError("OSM JSON must be an Overpass response object containing an 'elements' list.")

    if not graph.nodes or not graph.edges:
        raise ValueError("OSM JSON contained no walkable nodes/edges.")
    return graph


def load_osm_graph_from_path(path: Path) -> PedestrianGraph:
    if not path.exists():
        raise FileNotFoundError(f"OSM JSON file not found: {path}")
    return load_osm_graph_from_json_bytes(path.read_bytes())


def _parse_bool(value: Any, default: bool = True) -> bool:
    if isinstance(value, bool):
        return value
    s = str(value or "").strip().lower()
    if s in {"1", "true", "yes", "y", "blocked"}:
        return True
    if s in {"0", "false", "no", "n"}:
        return False
    return default


def parse_custom_hazards(raw_bytes: bytes, filename: str = "hazards.csv") -> list[dict[str, Any]]:
    """Parse custom Cambodia street-risk / sidewalk hazard annotations from CSV or JSON."""
    text = raw_bytes.decode("utf-8-sig").strip()
    if not text:
        return []

    records: list[dict[str, Any]] = []
    lower = filename.lower()

    if lower.endswith(".json") or text.startswith("[") or text.startswith("{"):
        data = json.loads(text)
        rows = data.get("hazards", []) if isinstance(data, dict) else data
        if not isinstance(rows, list):
            raise ValueError("Hazards JSON must be a list or an object with a 'hazards' list.")
        raw_rows = rows
    else:
        reader = csv.DictReader(io.StringIO(text))
        raw_rows = list(reader)

    for row in raw_rows:
        if not isinstance(row, dict):
            continue
        try:
            lat = float(row.get("lat") or row.get("latitude"))
            lon = float(row.get("lon") or row.get("lng") or row.get("longitude"))
        except (TypeError, ValueError):
            continue
        if not (-90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0):
            continue
        label = str(row.get("label") or row.get("hazard") or row.get("type") or "street_obstruction").strip()
        try:
            severity = max(0.1, min(1.0, float(row.get("severity", 0.85))))
        except (TypeError, ValueError):
            severity = 0.85
        blocked = _parse_bool(row.get("blocked", True), default=True)
        records.append({
            "lat": lat,
            "lon": lon,
            "label": label,
            "severity": severity,
            "blocked": blocked,
        })
    return records


def load_custom_hazards_file(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"Hazards dataset not found: {path}")
    return parse_custom_hazards(path.read_bytes(), filename=path.name)


def run_safe_router_experiment(
    graph: PedestrianGraph,
    n_pairs: int = 60,
    seed: int = 42,
    hazard_records: list[dict[str, Any]] | None = None,
    graph_source: str = "custom_osm_json",
) -> dict[str, Any]:
    """Run Safe Router comparison (Shortest vs Balanced vs Max Safe) on any OSM/custom graph."""
    rng = random.Random(seed)
    nids = list(graph.nodes.keys())
    if len(nids) < 2:
        raise ValueError("Graph has fewer than 2 intersections.")

    # Populate SpatialHazardMemory if custom street-risk hazards were uploaded
    base_hazard_mem: SpatialHazardMemory | None = None
    hazards_applied = 0
    if hazard_records:
        base_hazard_mem = SpatialHazardMemory(persist_path=None)
        for h in hazard_records:
            base_hazard_mem.record_camera_hazard(
                walker_lat=h["lat"],
                walker_lon=h["lon"],
                heading_deg=None,
                label=h["label"],
                dist_m=0.0,
                severity=h["severity"],
                blocked=h["blocked"],
            )
            hazards_applied += 1

    agg: dict[str, dict[str, float]] = {
        m: {"dist": 0.0, "risk_red": 0.0, "hr_m": 0.0, "hr_red": 0.0, "detour": 0.0, "ms": 0.0, "count": 0}
        for m in ("shortest", "balanced", "safest")
    }

    sampled_pairs: list[tuple[tuple[float, float], tuple[float, float]]] = []
    attempts = 0
    max_attempts = max(n_pairs * 25, 400)
    while len(sampled_pairs) < n_pairs and attempts < max_attempts:
        attempts += 1
        u, v = rng.sample(nids, 2)
        p1, p2 = graph.nodes[u], graph.nodes[v]
        dlat = (p1[0] - p2[0]) * 111320.0
        dlon = (p1[1] - p2[1]) * 109000.0
        euclid = (dlat * dlat + dlon * dlon) ** 0.5
        if 350.0 <= euclid <= 2600.0:
            sampled_pairs.append((p1, p2))

    # Fallback for very small uploaded graphs
    if not sampled_pairs:
        for _ in range(min(n_pairs, len(nids))):
            u, v = rng.sample(nids, 2)
            sampled_pairs.append((graph.nodes[u], graph.nodes[v]))

    for (o_lat, o_lon), (d_lat, d_lon) in sampled_pairs:
        for mode in ("shortest", "balanced", "safest"):
            try:
                res = plan_safe_route_on_graph(
                    graph,
                    o_lat,
                    o_lon,
                    d_lat,
                    d_lon,
                    mode=mode,
                    hazard_mem=base_hazard_mem,
                )
            except Exception:
                continue
            comp = res["comparison"]
            slot = agg[mode]
            slot["dist"] += comp["safe_distance_m"]
            slot["risk_red"] += comp["risk_reduction_pct"]
            slot["hr_m"] += comp["safe_high_risk_m"]
            slot["hr_red"] += comp["high_risk_reduction_pct"]
            slot["detour"] += comp["detour_pct"]
            slot["ms"] += comp["solve_ms"]
            slot["count"] += 1

    summary_modes: dict[str, dict[str, Any]] = {}
    base_hr_total = max(1.0, agg["shortest"]["hr_m"])
    for mode, s in agg.items():
        n = max(1, int(s["count"]))
        summary_modes[mode] = {
            "routes_evaluated": int(s["count"]),
            "avg_distance_m": round(s["dist"] / n, 1),
            "avg_detour_overhead_pct": round(s["detour"] / n, 2),
            "avg_high_risk_exposure_m": round(s["hr_m"] / n, 1),
            "total_high_risk_reduction_pct": round(100.0 * (1.0 - s["hr_m"] / base_hr_total), 1),
            "avg_weighted_risk_reduction_pct": round(s["risk_red"] / n, 1),
            "avg_solve_ms": round(s["ms"] / n, 2),
        }

    # Closed-loop camera rerouting check
    gate = CameraBlockageConfirmationGate(min_frames=3, min_duration_s=2.0, cooldown_s=5.0)
    transient_ped_step = {
        "action": "bear_right",
        "busyness_score": 0.25,
        "side_clearance_m": {"left": 1.4, "ahead": 1.8, "right": 3.2},
        "primary": {"label": "pedestrian", "dist_m": 1.8, "box": [0.40, 0.30, 0.60, 0.88], "side": "ahead"},
        "objects": [{"label": "pedestrian", "dist_m": 1.8, "confirmed": True, "box": [0.40, 0.30, 0.60, 0.88], "side": "ahead"}],
    }
    false_reroutes = sum(
        1 for i in range(30)
        if gate.evaluate(transient_ped_step, manual_trigger=False, now_s=float(i)) is not None
    )

    detour_trials = min(20, len(sampled_pairs))
    detour_success = 0
    for idx in range(detour_trials):
        (o_lat, o_lon), (d_lat, d_lon) = sampled_pairs[idx]
        mem = SpatialHazardMemory(persist_path=None)
        try:
            initial = plan_safe_route_on_graph(graph, o_lat, o_lon, d_lat, d_lon, mode="balanced", hazard_mem=mem)
        except Exception:
            continue
        pts = initial["points"]
        if len(pts) < 3:
            continue
        mid_idx = len(pts) // 2
        w_lat, w_lon = pts[mid_idx - 1]
        nxt_lat, nxt_lon = pts[mid_idx]
        mem.record_camera_hazard(
            walker_lat=(w_lat + nxt_lat) * 0.5,
            walker_lon=(w_lon + nxt_lon) * 0.5,
            heading_deg=None,
            label="open_drain",
            dist_m=0.0,
            severity=1.0,
            blocked=True,
        )
        try:
            rerouted = plan_safe_route_on_graph(graph, o_lat, o_lon, d_lat, d_lon, mode="balanced", hazard_mem=mem)
            if rerouted["points"] != initial["points"]:
                detour_success += 1
        except Exception:
            pass

    return {
        "graph_nodes": len(graph.nodes),
        "graph_directed_edges": len(graph.edges),
        "custom_hazards_loaded": hazards_applied,
        "routing_comparison": summary_modes,
        "closed_loop_camera_rerouting": {
            "transient_pedestrian_frames_tested": 30,
            "false_reroute_suppression_pct": round(100.0 * (1.0 - false_reroutes / 30.0), 1),
            "blocked_sidewalk_trials": detour_trials,
            "loop_free_detour_success_pct": round(100.0 * detour_success / max(1, detour_trials), 1),
        },
        "evaluation_context": {
            "graph_source": graph_source,
            "hazards": "custom_uploaded_hazards" if hazards_applied > 0 else "scripted_injections",
            "field_validated": False,
            "risk_metrics": "OSM map-attribute + hazard scoring estimates",
        },
    }


# ---------------------------------------------------------------------------
# Option 3: Khmer OCR / Banner Q&A Dataset Upload, Train & Test
# ---------------------------------------------------------------------------

def parse_ocr_records_from_bytes(raw_bytes: bytes, filename: str) -> list[dict[str, Any]]:
    """Parse Khmer OCR records from an uploaded .csv, .jsonl, or .zip archive."""
    lower = filename.lower()
    records: list[dict[str, Any]] = []

    if lower.endswith(".zip"):
        dest_dir = UPLOADS_DIR / f"khmer_ocr_{int(time.time())}"
        dest_dir.mkdir(parents=True, exist_ok=True)
        resolved_dest = dest_dir.resolve()
        with zipfile.ZipFile(io.BytesIO(raw_bytes)) as zf:
            for member in zf.infolist():
                if member.is_dir():
                    continue
                target = (dest_dir / member.filename).resolve()
                if not str(target).startswith(str(resolved_dest)):
                    continue  # Block Zip Slip path traversal
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(zf.read(member))

        # Locate labels.csv or labels.jsonl inside extracted folder (root or 1 level deep)
        candidates = list(dest_dir.rglob("labels.jsonl")) + list(dest_dir.rglob("labels.csv"))
        if not candidates:
            candidates = list(dest_dir.rglob("*.jsonl")) + list(dest_dir.rglob("*.csv"))
        if not candidates:
            raise ValueError("ZIP archive must include a labels.csv or labels.jsonl file.")
        label_file = candidates[0]
        return parse_ocr_records_from_bytes(label_file.read_bytes(), label_file.name)

    text = raw_bytes.decode("utf-8-sig").strip()
    if not text:
        return []

    if lower.endswith(".jsonl") or (text.startswith("{") and "\n" in text):
        for idx, line in enumerate(text.splitlines()):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            label = normalize_khmer_text(row.get("label") or row.get("text") or row.get("transcription") or "")
            if not label:
                continue
            pred = normalize_khmer_text(row.get("prediction") or row.get("ocr_text") or row.get("pred") or "")
            records.append({
                "id": str(row.get("id") or row.get("filename") or f"row_{idx}"),
                "label": label,
                "prediction": pred,
            })
        return records

    # CSV fallback
    reader = csv.DictReader(io.StringIO(text))
    for idx, row in enumerate(reader):
        label = normalize_khmer_text(row.get("label") or row.get("text") or row.get("transcription") or "")
        if not label:
            continue
        pred = normalize_khmer_text(row.get("prediction") or row.get("ocr_text") or row.get("pred") or "")
        records.append({
            "id": str(row.get("id") or row.get("filename") or row.get("image") or f"row_{idx}"),
            "label": label,
            "prediction": pred,
        })
    return records


def _simulate_ocr_noise(text: str, rng: random.Random, drop_prob: float = 0.14) -> str:
    """Simulate realistic Khmer/EN camera OCR character drops (e.g. clipped subscripts/endings)."""
    if len(text) <= 3:
        return text
    chars = list(text)
    kept = [ch for ch in chars if ch == " " or rng.random() > drop_prob]
    noisy = "".join(kept).strip()
    if not noisy or noisy == text:
        # Guarantee at least 1 character perturbation for meaningful stress test
        cut = max(2, len(text) - 1)
        noisy = text[:cut]
    return noisy


def train_and_test_khmer_ocr_dataset(
    records: list[dict[str, Any]],
    source_name: str = "uploaded_khmer_ocr",
    train_ratio: float = 0.8,
    seed: int = 42,
    save_to_lexicon: bool = True,
) -> dict[str, Any]:
    """Split dataset into Train/Test, train Khmer OCR lexicon on Train split, and evaluate CER on Test split."""
    clean_records = [
        {
            "id": str(r.get("id", idx)),
            "label": normalize_khmer_text(r.get("label", "")),
            "prediction": normalize_khmer_text(r.get("prediction", "")),
        }
        for idx, r in enumerate(records)
        if normalize_khmer_text(r.get("label", ""))
    ]
    if len(clean_records) < 2:
        raise ValueError("Need at least 2 labeled Khmer OCR rows to run Train/Test evaluation.")

    rng = random.Random(seed)
    shuffled = list(clean_records)
    rng.shuffle(shuffled)

    train_ratio = max(0.5, min(0.9, float(train_ratio)))
    split_idx = max(1, min(len(shuffled) - 1, int(round(len(shuffled) * train_ratio))))
    train_split = shuffled[:split_idx]
    test_split = shuffled[split_idx:]

    # Train: build lexicon from train split (+ built-in Cambodian storefront floor)
    t0 = time.perf_counter()
    lexicon = build_lexicon_from_labels([r["label"] for r in train_split], source_name=source_name)
    saved_path = str(save_lexicon(lexicon, DEFAULT_LEXICON_PATH)) if save_to_lexicon else ""
    train_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    # Test: evaluate raw OCR vs. lexicon-grounded OCR on held-out test split
    t1 = time.perf_counter()
    has_real_predictions = any(bool(r["prediction"]) for r in test_split)
    raw_cers: list[float] = []
    grounded_cers: list[float] = []
    raw_exact = 0
    grounded_exact = 0
    top5_hits = 0
    sample_rows: list[dict[str, Any]] = []

    for rec in test_split:
        ref = rec["label"]
        raw_ocr = rec["prediction"] if rec["prediction"] else _simulate_ocr_noise(ref, rng)
        raw_cer = compute_cer(raw_ocr, ref)
        raw_cers.append(raw_cer)
        if raw_ocr == ref:
            raw_exact += 1

        matches = retrieve_similar_khmer_phrases(raw_ocr, lexicon=lexicon, top_k=5, min_score=0.30)
        top1_text = matches[0]["text"] if matches and matches[0]["score"] >= 0.55 else raw_ocr
        grounded_cer = compute_cer(top1_text, ref)
        grounded_cers.append(grounded_cer)
        if top1_text == ref:
            grounded_exact += 1
        if any(m["text"] == ref for m in matches):
            top5_hits += 1

        if len(sample_rows) < 20:
            sample_rows.append({
                "id": rec["id"],
                "reference": ref,
                "raw_ocr": raw_ocr,
                "grounded_output": top1_text,
                "top_match_score": matches[0]["score"] if matches else 0.0,
                "raw_cer": raw_cer,
                "grounded_cer": grounded_cer,
            })

    test_ms = round((time.perf_counter() - t1) * 1000.0, 2)
    n_test = len(test_split)
    khmer_count = sum(1 for r in clean_records if KHMER_CHAR_RE.search(r["label"]))

    avg_raw_cer = round(sum(raw_cers) / n_test, 4)
    avg_grounded_cer = round(sum(grounded_cers) / n_test, 4)
    cer_improvement_pct = (
        round(100.0 * (avg_raw_cer - avg_grounded_cer) / avg_raw_cer, 1)
        if avg_raw_cer > 0
        else 0.0
    )

    return {
        "source": source_name,
        "dataset_summary": {
            "total_records": len(clean_records),
            "train_records": len(train_split),
            "test_records": n_test,
            "khmer_script_pct": round(100.0 * khmer_count / len(clean_records), 1),
            "lexicon_unique_phrases": lexicon["unique_phrases"],
            "saved_lexicon_path": saved_path,
        },
        "evaluation_mode": "uploaded_ocr_predictions" if has_real_predictions else "simulated_ocr_noise_stress_test",
        "metrics": {
            "raw_avg_cer": avg_raw_cer,
            "grounded_avg_cer": avg_grounded_cer,
            "cer_reduction_pct": cer_improvement_pct,
            "raw_exact_match_pct": round(100.0 * raw_exact / n_test, 1),
            "grounded_exact_match_pct": round(100.0 * grounded_exact / n_test, 1),
            "top5_retrieval_recall_pct": round(100.0 * top5_hits / n_test, 1),
            "train_ms": train_ms,
            "test_ms": test_ms,
        },
        "samples": sample_rows,
    }
