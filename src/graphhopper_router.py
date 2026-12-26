"""GraphHopper Safe Pedestrian Routing Adapter (Cloud API & Self-Hosted Local Server).

Supports both:
  1) GraphHopper Cloud Directions API:
       Set GRAPHHOPPER_API_KEY in .env (uses https://graphhopper.com/api/1/route)
  2) Self-hosted GraphHopper Server (free & offline with Geofabrik cambodia-latest.osm.pbf):
       Set GRAPHHOPPER_BASE_URL=http://127.0.0.1:8989 in .env

Uses GraphHopper's `custom_model` to:
  - Penalize high-risk Cambodian arterial roads (TRUNK, PRIMARY, SECONDARY)
  - Prefer footways, pedestrian walkways, living streets, and residential roads
  - Dynamically block or penalize camera-detected hazards via GeoJSON `areas` polygons
  - Compute Shortest vs. Safe comparison metrics using GraphHopper `details: ["road_class"]`
"""
from __future__ import annotations

import logging
import math
import os
import time
from typing import Any

import httpx

from .hazard_mapper import SpatialHazardMemory, point_to_segment_distance_m
from .navigation import WALK_MPS, haversine_m

log = logging.getLogger("edge-nav.graphhopper")

GRAPHHOPPER_CLOUD_URL = "https://graphhopper.com/api/1"
TIMEOUT_S = 12.0
_FLEXIBLE_MODE_ALLOWED: bool | None = None

HIGH_RISK_ROAD_CLASSES = {"TRUNK", "PRIMARY", "SECONDARY", "MOTORWAY"}
ROAD_CLASS_RISK: dict[str, float] = {
    "FOOTWAY": 0.05,
    "PEDESTRIAN": 0.05,
    "PATH": 0.10,
    "LIVING_STREET": 0.12,
    "CYCLEWAY": 0.15,
    "STEPS": 0.18,
    "SERVICE": 0.18,
    "TRACK": 0.22,
    "RESIDENTIAL": 0.22,
    "UNCLASSIFIED": 0.30,
    "TERTIARY": 0.42,
    "SECONDARY": 0.68,
    "PRIMARY": 0.86,
    "TRUNK": 0.95,
    "MOTORWAY": 1.00,
}

# GraphHopper instruction sign codes -> app maneuver types
_GH_SIGN_MAP: dict[int, str] = {
    -98: "uturn",
    -8: "uturn",
    -7: "slight_left",
    -3: "sharp_left",
    -2: "left",
    -1: "slight_left",
    0: "straight",
    1: "slight_right",
    2: "right",
    3: "sharp_right",
    4: "arrive",
    5: "straight",
    6: "straight",
    7: "slight_right",
    8: "uturn",
}


def graphhopper_api_key() -> str:
    return os.getenv("GRAPHHOPPER_API_KEY", "").strip()


def graphhopper_base_url() -> str:
    custom = os.getenv("GRAPHHOPPER_BASE_URL", "").strip().rstrip("/")
    if custom:
        return custom
    if graphhopper_api_key():
        return GRAPHHOPPER_CLOUD_URL
    return ""


def is_graphhopper_configured() -> bool:
    return bool(graphhopper_base_url())


def _hazard_box_polygon(lat: float, lon: float, radius_m: float = 14.0) -> list[list[float]]:
    """Build a small closed GeoJSON polygon ([lon, lat]) around a camera-detected hazard."""
    dlat = radius_m / 111320.0
    dlon = radius_m / max(1.0, 111320.0 * math.cos(math.radians(lat)))
    return [
        [round(lon - dlon, 6), round(lat - dlat, 6)],
        [round(lon + dlon, 6), round(lat - dlat, 6)],
        [round(lon + dlon, 6), round(lat + dlat, 6)],
        [round(lon - dlon, 6), round(lat + dlat, 6)],
        [round(lon - dlon, 6), round(lat - dlat, 6)],
    ]


def build_graphhopper_custom_model(
    mode: str = "balanced",
    hazards: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Construct a GraphHopper `custom_model` JSON matching our Safe Router modes."""
    m = (mode or "balanced").lower().strip()
    priority_rules: list[dict[str, Any]] = []

    if m == "balanced":
        priority_rules.extend([
            {"if": "road_class == TRUNK", "multiply_by": "0.18"},
            {"if": "road_class == PRIMARY", "multiply_by": "0.28"},
            {"if": "road_class == SECONDARY", "multiply_by": "0.48"},
            {"if": "road_class == TERTIARY", "multiply_by": "0.78"},
            {"if": "road_class == FOOTWAY || road_class == PEDESTRIAN || road_class == LIVING_STREET", "multiply_by": "1.25"},
        ])
        distance_influence = 75
    elif m == "safest":
        priority_rules.extend([
            {"if": "road_class == TRUNK", "multiply_by": "0.08"},
            {"if": "road_class == PRIMARY", "multiply_by": "0.14"},
            {"if": "road_class == SECONDARY", "multiply_by": "0.30"},
            {"if": "road_class == TERTIARY", "multiply_by": "0.65"},
            {"if": "road_class == FOOTWAY || road_class == PEDESTRIAN || road_class == LIVING_STREET", "multiply_by": "1.35"},
        ])
        distance_influence = 40
    else:
        # Shortest mode still avoids confirmed blocked hazards below
        distance_influence = 100

    features: list[dict[str, Any]] = []
    for idx, hz in enumerate((hazards or [])[:25]):
        area_id = f"hazard_{idx}"
        blocked = bool(hz.get("blocked"))
        radius_m = 16.0 if blocked else 12.0
        features.append({
            "type": "Feature",
            "id": area_id,
            "properties": {"label": str(hz.get("label", "hazard"))},
            "geometry": {
                "type": "Polygon",
                "coordinates": [_hazard_box_polygon(float(hz["lat"]), float(hz["lon"]), radius_m=radius_m)],
            },
        })
        if blocked:
            priority_rules.append({"if": f"in_{area_id}", "multiply_by": "0"})
        elif m != "shortest":
            priority_rules.append({"if": f"in_{area_id}", "multiply_by": "0.2"})

    model: dict[str, Any] = {
        "distance_influence": distance_influence,
        "priority": priority_rules,
    }
    if features:
        model["areas"] = {"type": "FeatureCollection", "features": features}
    return model


def _build_route_payload(
    o_lat: float,
    o_lon: float,
    d_lat: float,
    d_lon: float,
    mode: str,
    hazards: list[dict[str, Any]] | None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "profile": "foot",
        "points": [[o_lon, o_lat], [d_lon, d_lat]],
        "points_encoded": False,
        "instructions": True,
        "details": ["road_class", "surface"],
        "ch.disable": True,
    }
    custom_model = build_graphhopper_custom_model(mode=mode, hazards=hazards)
    if custom_model.get("priority") or custom_model.get("areas"):
        payload["custom_model"] = custom_model
    return payload


def _analyze_gh_path_risk(path: dict[str, Any]) -> tuple[list[tuple[float, float]], float, float]:
    """Extract (lat, lon) points, high-risk arterial exposure (m), and weighted avg risk."""
    coords = ((path.get("points") or {}).get("coordinates")) or []
    pts = [(float(c[1]), float(c[0])) for c in coords if len(c) >= 2]
    if len(pts) < 2:
        return pts, 0.0, 0.25

    seg_lens = [haversine_m(pts[i][0], pts[i][1], pts[i + 1][0], pts[i + 1][1]) for i in range(len(pts) - 1)]
    total_len = max(1.0, sum(seg_lens))

    road_details = ((path.get("details") or {}).get("road_class")) or []
    if not road_details:
        return pts, 0.0, 0.25

    high_risk_m = 0.0
    weighted_risk = 0.0
    for item in road_details:
        if len(item) < 3:
            continue
        start_i, end_i, rclass = int(item[0]), int(item[1]), str(item[2] or "").upper()
        span_m = sum(seg_lens[max(0, start_i) : min(len(seg_lens), end_i)])
        r = ROAD_CLASS_RISK.get(rclass, 0.30)
        weighted_risk += r * span_m
        if rclass in HIGH_RISK_ROAD_CLASSES:
            high_risk_m += span_m

    return pts, round(high_risk_m, 1), round(weighted_risk / total_len, 4)


def _extract_gh_steps(path: dict[str, Any], pts: list[tuple[float, float]]) -> list[dict[str, Any]]:
    instructions = path.get("instructions") or []
    steps: list[dict[str, Any]] = []
    for idx, inst in enumerate(instructions):
        interval = inst.get("interval") or [0, 0]
        pt_idx = max(0, min(len(pts) - 1, int(interval[0]))) if pts else 0
        lat, lon = pts[pt_idx] if pts else (0.0, 0.0)
        sign = int(inst.get("sign", 0))
        mtype = "depart" if idx == 0 else _GH_SIGN_MAP.get(sign, "straight")
        steps.append({
            "type": mtype,
            "lat": lat,
            "lon": lon,
            "distance_m": round(float(inst.get("distance", 0.0)), 1),
            "name": str(inst.get("street_name") or "").strip(),
        })
    if not steps and pts:
        steps.append({"type": "depart", "lat": pts[0][0], "lon": pts[0][1], "distance_m": float(path.get("distance", 0.0)), "name": ""})
        steps.append({"type": "arrive", "lat": pts[-1][0], "lon": pts[-1][1], "distance_m": 0.0, "name": ""})
    return steps


def _post_graphhopper_paths(payload: dict[str, Any]) -> list[dict[str, Any]]:
    base = graphhopper_base_url()
    if not base:
        raise RuntimeError("GraphHopper is not configured (set GRAPHHOPPER_API_KEY or GRAPHHOPPER_BASE_URL).")
    url = f"{base}/route"
    params = {}
    key = graphhopper_api_key()
    if key:
        params["key"] = key
    r = httpx.post(url, params=params, json=payload, timeout=TIMEOUT_S)
    if r.status_code >= 400:
        try:
            msg = str(r.json().get("message") or r.text[:140])
        except Exception:
            msg = r.text[:140]
        raise RuntimeError(f"GraphHopper HTTP {r.status_code}: {msg}")
    data = r.json()
    paths = data.get("paths") or []
    if not paths:
        raise RuntimeError("GraphHopper returned no route paths.")
    return paths


def _post_graphhopper_route(payload: dict[str, Any]) -> dict[str, Any]:
    return _post_graphhopper_paths(payload)[0]


def _count_blocked_hits(pts: list[tuple[float, float]], blocked_hazards: list[dict[str, Any]]) -> int:
    hits = 0
    for hz in blocked_hazards:
        for a, b in zip(pts, pts[1:]):
            if point_to_segment_distance_m(float(hz["lat"]), float(hz["lon"]), a[0], a[1], b[0], b[1]) <= 16.0:
                hits += 1
                break
    return hits


def _plan_graphhopper_free_alternatives(
    o_lat: float,
    o_lon: float,
    d_lat: float,
    d_lon: float,
    mode: str,
    active_hazards: list[dict[str, Any]],
    t0: float,
) -> dict[str, Any]:
    """GraphHopper Cloud Free-tier safe routing: fetches up to 3 alternative foot paths
    with road_class details and selects the safest route within the detour budget."""
    blocked_only = [h for h in active_hazards if h.get("blocked")]
    payload = {
        "profile": "foot",
        "points": [[o_lon, o_lat], [d_lon, d_lat]],
        "points_encoded": False,
        "instructions": True,
        "details": ["road_class", "surface"],
        "algorithm": "alternative_route",
        "alternative_route.max_paths": 3,
    }
    paths = _post_graphhopper_paths(payload)
    analyzed = []
    for path in paths:
        pts, hr_m, avg_risk = _analyze_gh_path_risk(path)
        dist = max(1.0, float(path.get("distance") or 1.0))
        blocked_hits = _count_blocked_hits(pts, blocked_only)
        analyzed.append((path, pts, dist, hr_m, avg_risk, blocked_hits))

    # Shortest baseline is minimum distance path
    base_entry = min(analyzed, key=lambda x: x[2])
    base_path, base_pts, base_dist, base_hr_m, base_avg_risk, base_blocked = base_entry

    max_detour = 30.0 if mode == "balanced" else (60.0 if mode == "safest" else 0.0)
    if mode == "shortest":
        chosen = min(analyzed, key=lambda x: (x[5], x[2]))
    else:
        within_budget = [
            x for x in analyzed
            if (100.0 * (x[2] - base_dist) / base_dist) <= max_detour or (base_blocked > 0 and x[5] < base_blocked)
        ]
        pool = within_budget or [base_entry]
        # Score by: avoid blocked hazards first, then minimize weighted risk * distance
        beta = 1.85 if mode == "balanced" else 3.80
        chosen = min(pool, key=lambda x: (x[5], x[2] * (1.0 + beta * x[4])))

    chosen_path, chosen_pts, chosen_dist, chosen_hr_m, chosen_avg_risk, chosen_blocked = chosen
    detour_pct = round(100.0 * (chosen_dist - base_dist) / base_dist, 1)
    hr_red_pct = round(100.0 * (base_hr_m - chosen_hr_m) / base_hr_m, 1) if base_hr_m > 0.0 else 0.0
    risk_red_pct = round(100.0 * (base_avg_risk - chosen_avg_risk) / base_avg_risk, 1) if base_avg_risk > 0.0 else 0.0
    solve_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    duration_s = float(chosen_path.get("time", 0.0)) / 1000.0 or (chosen_dist / WALK_MPS)

    return {
        "points": chosen_pts,
        "steps": _extract_gh_steps(chosen_path, chosen_pts),
        "distance_m": round(chosen_dist, 1),
        "duration_s": round(duration_s, 1),
        "approx": False,
        "safety_assessed": True,
        "baseline_points": base_pts,
        "mode": mode,
        "comparison": {
            "safety_assessed": True,
            "mode": mode,
            "safe_distance_m": round(chosen_dist, 1),
            "shortest_distance_m": round(base_dist, 1),
            "detour_pct": detour_pct,
            "safe_avg_risk": chosen_avg_risk,
            "shortest_avg_risk": base_avg_risk,
            "safe_high_risk_m": chosen_hr_m,
            "shortest_high_risk_m": base_hr_m,
            "risk_reduction_pct": risk_red_pct,
            "high_risk_reduction_pct": hr_red_pct,
            "avoided_blocked_segments": max(0, base_blocked - chosen_blocked),
            "routes_differ": chosen_pts != base_pts,
            "solve_ms": solve_ms,
        },
    }


def plan_safe_route_graphhopper(
    o_lat: float,
    o_lon: float,
    d_lat: float,
    d_lon: float,
    mode: str = "balanced",
    hazard_mem: SpatialHazardMemory | None = None,
) -> dict[str, Any]:
    """Query GraphHopper for baseline shortest + safe walking routes.

    Uses `custom_model` (flexible mode) on self-hosted or paid GraphHopper servers,
    and automatically falls back to `alternative_route` risk reranking on the free Cloud tier.
    """
    global _FLEXIBLE_MODE_ALLOWED
    t0 = time.perf_counter()
    active_hazards = (
        hazard_mem.active_hazards(o_lat, o_lon, radius_m=3200.0)
        if hazard_mem is not None
        else []
    )
    blocked_only = [h for h in active_hazards if h.get("blocked")]

    if _FLEXIBLE_MODE_ALLOWED is False:
        return _plan_graphhopper_free_alternatives(o_lat, o_lon, d_lat, d_lon, mode, active_hazards, t0)

    try:
        base_path = _post_graphhopper_route(
            _build_route_payload(o_lat, o_lon, d_lat, d_lon, mode="shortest", hazards=blocked_only)
        )
        base_pts, base_hr_m, base_avg_risk = _analyze_gh_path_risk(base_path)
        base_dist = max(1.0, float(base_path.get("distance") or 1.0))

        if mode == "shortest":
            chosen_path = base_path
            chosen_pts, chosen_hr_m, chosen_avg_risk = base_pts, base_hr_m, base_avg_risk
        else:
            chosen_path = _post_graphhopper_route(
                _build_route_payload(o_lat, o_lon, d_lat, d_lon, mode=mode, hazards=active_hazards)
            )
            chosen_pts, chosen_hr_m, chosen_avg_risk = _analyze_gh_path_risk(chosen_path)
        _FLEXIBLE_MODE_ALLOWED = True
    except RuntimeError as exc:
        if "flexible mode" in str(exc).lower() or "400" in str(exc):
            log.info("GraphHopper flexible mode unavailable on current plan; using alternative_route risk reranking.")
            _FLEXIBLE_MODE_ALLOWED = False
            return _plan_graphhopper_free_alternatives(o_lat, o_lon, d_lat, d_lon, mode, active_hazards, t0)
        raise

    chosen_dist = max(1.0, float(chosen_path.get("distance") or base_dist))
    detour_pct = round(100.0 * (chosen_dist - base_dist) / base_dist, 1)

    # Enforce detour budget cap (<= 30% balanced, <= 60% safest) unless hazards require it
    max_detour = 30.0 if mode == "balanced" else (60.0 if mode == "safest" else 0.0)
    if mode != "shortest" and not blocked_only and detour_pct > max_detour:
        chosen_path = base_path
        chosen_pts, chosen_hr_m, chosen_avg_risk = base_pts, base_hr_m, base_avg_risk
        chosen_dist = base_dist
        detour_pct = 0.0

    hr_red_pct = (
        round(100.0 * (base_hr_m - chosen_hr_m) / base_hr_m, 1)
        if base_hr_m > 0.0
        else 0.0
    )
    risk_red_pct = (
        round(100.0 * (base_avg_risk - chosen_avg_risk) / base_avg_risk, 1)
        if base_avg_risk > 0.0
        else 0.0
    )
    solve_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    duration_s = float(chosen_path.get("time", 0.0)) / 1000.0 or (chosen_dist / WALK_MPS)

    return {
        "points": chosen_pts,
        "steps": _extract_gh_steps(chosen_path, chosen_pts),
        "distance_m": round(chosen_dist, 1),
        "duration_s": round(duration_s, 1),
        "approx": False,
        "safety_assessed": True,
        "baseline_points": base_pts,
        "mode": mode,
        "comparison": {
            "safety_assessed": True,
            "mode": mode,
            "safe_distance_m": round(chosen_dist, 1),
            "shortest_distance_m": round(base_dist, 1),
            "detour_pct": detour_pct,
            "safe_avg_risk": chosen_avg_risk,
            "shortest_avg_risk": base_avg_risk,
            "safe_high_risk_m": chosen_hr_m,
            "shortest_high_risk_m": base_hr_m,
            "risk_reduction_pct": risk_red_pct,
            "high_risk_reduction_pct": hr_red_pct,
            "avoided_blocked_segments": len(blocked_only),
            "routes_differ": chosen_pts != base_pts,
            "solve_ms": solve_ms,
        },
    }
