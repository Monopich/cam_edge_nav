"""Bounded-Detour Multi-Criteria Safe A* Pedestrian Route Optimizer.

Implements Section 6.1, 6.4 & 8.2 of the Master's Thesis methodology:
  - Minimizes composite edge cost:
      C(e, t) = d_e * (1 + beta_s * R_static(e) + beta_v * H_vision(e, t))
    subject to bounded walking distance:
      sum_{e in P} d_e <= (1 + alpha) * D_min(u, v)
  - Computes both the Baseline Shortest Path and the Optimized Safe Path on the same
    OpenStreetMap pedestrian graph so every route reports quantitative thesis metrics:
      * High-Risk Arterial Exposure Reduction (%)
      * Weighted Risk Reduction (%)
      * Walking Distance Overhead / Detour Ratio (%)
      * Camera-Detected Blocked Hazards Avoided
"""
from __future__ import annotations

import heapq
import logging
import math
import time

from . import maps_api
from .graphhopper_router import is_graphhopper_configured, plan_safe_route_graphhopper
from .hazard_mapper import SpatialHazardMemory, point_to_segment_distance_m
from .navigation import WALK_MPS, angle_diff, bearing_deg, dist_words, haversine_m
from .safe_graph import GraphEdge, PedestrianGraph, fast_dist_m, fetch_osm_pedestrian_graph

log = logging.getLogger("edge-nav.safe_router")

ROUTE_MODES: dict[str, dict[str, float]] = {
    "shortest": {"beta_s": 0.0, "beta_v": 0.0, "alpha": 0.0},
    "balanced": {"beta_s": 1.85, "beta_v": 5.5, "alpha": 0.30},
    "safest": {"beta_s": 3.80, "beta_v": 9.5, "alpha": 0.60},
}


class RouteUnavailable(ValueError):
    """No mapped route avoiding confirmed blockages could be established."""


def normalize_mode(mode: str | None) -> str:
    m = (mode or "balanced").lower().strip()
    return m if m in ROUTE_MODES else "balanced"


def _turn_type_from_delta(delta_deg: float) -> str | None:
    ad = abs(delta_deg)
    if ad < 28.0:
        return None
    side = "right" if delta_deg > 0 else "left"
    if ad >= 148.0:
        return "uturn"
    if ad >= 105.0:
        return f"sharp_{side}"
    if ad >= 45.0:
        return side
    return f"slight_{side}"


def _extract_steps_from_edges(
    origin: tuple[float, float],
    edges: list[GraphEdge],
    dest: tuple[float, float],
) -> list[dict]:
    if not edges:
        d = haversine_m(*origin, *dest)
        return [{"type": "depart", "lat": origin[0], "lon": origin[1], "distance_m": d, "name": ""}]

    steps: list[dict] = [{
        "type": "depart",
        "lat": edges[0].lat1,
        "lon": edges[0].lon1,
        "distance_m": round(edges[0].length_m, 1),
        "name": edges[0].name,
    }]

    acc_since_turn = edges[0].length_m
    for prev_e, cur_e in zip(edges, edges[1:]):
        delta = angle_diff(prev_e.bearing, cur_e.bearing)
        ttype = _turn_type_from_delta(delta)
        # Suppress micro-wiggles on curving footpaths (< 14 m apart with mild angle & same street name)
        is_real_turn = ttype is not None and (
            abs(delta) >= 48.0
            or acc_since_turn >= 16.0
            or (prev_e.name != cur_e.name and (prev_e.name or cur_e.name))
        )
        if is_real_turn and ttype:
            steps.append({
                "type": ttype,
                "lat": cur_e.lat1,
                "lon": cur_e.lon1,
                "distance_m": round(cur_e.length_m, 1),
                "name": cur_e.name,
            })
            acc_since_turn = cur_e.length_m
        else:
            steps[-1]["distance_m"] = round(float(steps[-1]["distance_m"]) + cur_e.length_m, 1)
            acc_since_turn += cur_e.length_m

    steps.append({"type": "arrive", "lat": dest[0], "lon": dest[1], "distance_m": 0.0, "name": ""})
    return steps


def _evaluate_edge_list(
    edges: list[GraphEdge],
    hazard_mem: SpatialHazardMemory | None = None,
    now_ts: float | None = None,
) -> dict:
    total_m = sum(e.length_m for e in edges)
    if total_m <= 1e-6:
        return {
            "distance_m": 0.0,
            "risk_weighted_m": 0.0,
            "avg_static_risk": 0.0,
            "high_risk_m": 0.0,
            "vision_hazard_hits": 0,
            "blocked_edges": 0,
        }
    risk_m = sum(e.length_m * e.static_risk for e in edges)
    high_m = sum(e.length_m for e in edges if e.is_high_risk)
    vis_hits = 0
    blocked_edges = 0
    if hazard_mem is not None:
        for e in edges:
            h_cost, hard_blk, cnt = hazard_mem.edge_hazard_cost(e.lat1, e.lon1, e.lat2, e.lon2, now_ts=now_ts)
            if cnt > 0 or h_cost > 0.05:
                vis_hits += 1
            if hard_blk:
                blocked_edges += 1

    return {
        "distance_m": round(total_m, 1),
        "risk_weighted_m": round(risk_m, 2),
        "avg_static_risk": round(risk_m / total_m, 4),
        "high_risk_m": round(high_m, 1),
        "vision_hazard_hits": vis_hits,
        "blocked_edges": blocked_edges,
    }


def astar_route(
    graph: PedestrianGraph,
    start_id: int,
    goal_id: int,
    beta_s: float = 1.85,
    beta_v: float = 5.5,
    hazard_mem: SpatialHazardMemory | None = None,
    avoid_hard_blocks: bool = True,
    now_ts: float | None = None,
    edge_vis_cache: dict[str, tuple[float, bool]] | None = None,
) -> list[GraphEdge] | None:
    """Admissible multi-criteria A* search on PedestrianGraph."""
    if start_id not in graph.nodes or goal_id not in graph.nodes:
        return None
    if start_id == goal_id:
        return []

    goal_lat, goal_lon = graph.nodes[goal_id]
    cos_lat = math.cos(math.radians(goal_lat))
    if edge_vis_cache is None:
        edge_vis_cache = {}
    check_hz = hazard_mem is not None and (beta_v > 0.0 or avoid_hard_blocks)

    def _edge_cost(edge: GraphEdge) -> float:
        h_pen = 0.0
        hard_blk = False
        if check_hz:
            cached = edge_vis_cache.get(edge.edge_id)
            if cached is None:
                hp, hb, _ = hazard_mem.edge_hazard_cost(
                    edge.lat1, edge.lon1, edge.lat2, edge.lon2, now_ts=now_ts
                )
                cached = (hp, hb)
                edge_vis_cache[edge.edge_id] = cached
            h_pen, hard_blk = cached

        if avoid_hard_blocks and hard_blk:
            return float("inf")
        return edge.length_m * (1.0 + beta_s * edge.static_risk + beta_v * h_pen)

    g_score: dict[int, float] = {start_id: 0.0}
    came_from: dict[int, GraphEdge] = {}
    counter = 0
    slat, slon = graph.nodes[start_id]
    h0 = fast_dist_m(slat, slon, goal_lat, goal_lon, cos_lat)
    pq: list[tuple[float, int, int]] = [(h0, counter, start_id)]
    closed: set[int] = set()

    while pq:
        _, _, u = heapq.heappop(pq)
        if u in closed:
            continue
        if u == goal_id:
            path: list[GraphEdge] = []
            cur = goal_id
            while cur in came_from:
                e = came_from[cur]
                path.append(e)
                cur = e.u
            path.reverse()
            return path
        closed.add(u)

        gu = g_score[u]
        for edge in graph.adj.get(u, ()):
            v = edge.v
            if v in closed:
                continue
            tentative = gu + _edge_cost(edge)
            if tentative < g_score.get(v, float("inf")):
                g_score[v] = tentative
                came_from[v] = edge
                counter += 1
                vlat, vlon = graph.nodes[v]
                f = tentative + fast_dist_m(vlat, vlon, goal_lat, goal_lon, cos_lat)
                heapq.heappush(pq, (f, counter, v))

    return None


def plan_safe_route_on_graph(
    graph: PedestrianGraph,
    o_lat: float,
    o_lon: float,
    d_lat: float,
    d_lon: float,
    mode: str = "balanced",
    hazard_mem: SpatialHazardMemory | None = None,
    now_ts: float | None = None,
) -> dict:
    """Solve both Shortest Baseline and Bounded Multi-Criteria Safe Route on an OSM PedestrianGraph."""
    t0 = time.perf_counter()
    mode = normalize_mode(mode)
    cfg = ROUTE_MODES[mode]

    u_id, u_snap_m = graph.nearest_node(o_lat, o_lon)
    v_id, v_snap_m = graph.nearest_node(d_lat, d_lon)
    if u_id is None or v_id is None or u_snap_m > 350.0 or v_snap_m > 350.0:
        raise ValueError("Origin or destination too far from walkable OSM street network")

    shared_vis_cache: dict[str, tuple[float, bool]] = {}
    base_edges = astar_route(
        graph, u_id, v_id, beta_s=0.0, beta_v=0.0, hazard_mem=hazard_mem, avoid_hard_blocks=False, now_ts=now_ts, edge_vis_cache=shared_vis_cache
    )
    if base_edges is None:
        raise ValueError("No connected walkable path between origin and destination in OSM graph")

    base_stats = _evaluate_edge_list(base_edges, hazard_mem=hazard_mem, now_ts=now_ts)
    base_dist = max(1.0, base_stats["distance_m"])

    if mode == "shortest":
        chosen_edges = astar_route(
            graph, u_id, v_id, beta_s=0.0, beta_v=0.0,
            hazard_mem=hazard_mem, avoid_hard_blocks=True, now_ts=now_ts, edge_vis_cache=shared_vis_cache
        )
    else:
        chosen_edges = astar_route(
            graph,
            u_id,
            v_id,
            beta_s=cfg["beta_s"],
            beta_v=cfg["beta_v"],
            hazard_mem=hazard_mem,
            avoid_hard_blocks=True,
            now_ts=now_ts,
            edge_vis_cache=shared_vis_cache,
        )

        if chosen_edges is None:
            raise RouteUnavailable("No mapped route avoids the confirmed blockage. Navigation paused.")

        # Enforce bounded detour (1 + alpha) * D_min when baseline has NO physical camera blockage
        max_allowed = (1.0 + cfg["alpha"]) * base_dist
        chosen_dist = sum(e.length_m for e in chosen_edges)
        if chosen_dist > max_allowed and base_stats["blocked_edges"] == 0 and cfg["alpha"] > 0:
            lo, hi = 0.0, cfg["beta_s"]
            best_valid = base_edges
            for _ in range(4):
                mid = (lo + hi) * 0.5
                cand = astar_route(
                    graph,
                    u_id,
                    v_id,
                    beta_s=mid,
                    beta_v=cfg["beta_v"],
                    hazard_mem=hazard_mem,
                    avoid_hard_blocks=True,
                    now_ts=now_ts,
                    edge_vis_cache=shared_vis_cache,
                )
                if cand is not None and sum(e.length_m for e in cand) <= max_allowed:
                    best_valid = cand
                    lo = mid
                else:
                    hi = mid
            chosen_edges = best_valid

    if chosen_edges is None:
        raise RouteUnavailable("No mapped route avoids the confirmed blockage. Navigation paused.")
    safe_stats = _evaluate_edge_list(chosen_edges, hazard_mem=hazard_mem, now_ts=now_ts)
    solve_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    def _edges_to_pts(elist: list[GraphEdge]) -> list[tuple[float, float]]:
        pts: list[tuple[float, float]] = [(o_lat, o_lon)]
        for idx, e in enumerate(elist):
            if idx == 0 and haversine_m(o_lat, o_lon, e.lat1, e.lon1) > 2.5:
                pts.append((e.lat1, e.lon1))
            pts.append((e.lat2, e.lon2))
        if haversine_m(*pts[-1], d_lat, d_lon) > 2.5:
            pts.append((d_lat, d_lon))
        return pts

    pts = _edges_to_pts(chosen_edges)
    base_pts = _edges_to_pts(base_edges)

    # Compute exact connector-inclusive distance
    total_m = sum(haversine_m(*a, *b) for a, b in zip(pts, pts[1:]))
    base_total_m = sum(haversine_m(*a, *b) for a, b in zip(base_pts, base_pts[1:]))
    detour_pct = round(100.0 * (total_m - base_total_m) / max(1.0, base_total_m), 1)

    if base_stats["risk_weighted_m"] > 1e-6:
        risk_red_pct = round(
            100.0 * (1.0 - safe_stats["risk_weighted_m"] / base_stats["risk_weighted_m"]), 1
        )
    else:
        risk_red_pct = 0.0

    if base_stats["high_risk_m"] > 1e-6:
        hr_red_pct = round(
            100.0 * (1.0 - safe_stats["high_risk_m"] / base_stats["high_risk_m"]), 1
        )
    else:
        hr_red_pct = 100.0 if safe_stats["high_risk_m"] == 0 else 0.0

    avoided_hazards = max(0, base_stats["blocked_edges"] - safe_stats["blocked_edges"])
    steps = _extract_steps_from_edges((o_lat, o_lon), chosen_edges, (d_lat, d_lon))

    return {
        "points": pts,
        "baseline_points": base_pts,
        "steps": steps,
        "distance_m": round(total_m, 1),
        "duration_s": round(total_m / WALK_MPS, 1),
        "approx": False,
        "mode": mode,
        "safety_assessed": True,
        "comparison": {
            "safety_assessed": True,
            "mode": mode,
            "safe_distance_m": round(total_m, 1),
            "shortest_distance_m": round(base_total_m, 1),
            "detour_pct": detour_pct,
            "safe_avg_risk": safe_stats["avg_static_risk"],
            "shortest_avg_risk": base_stats["avg_static_risk"],
            "safe_high_risk_m": safe_stats["high_risk_m"],
            "shortest_high_risk_m": base_stats["high_risk_m"],
            "risk_reduction_pct": risk_red_pct,
            "high_risk_reduction_pct": hr_red_pct,
            "avoided_blocked_segments": avoided_hazards,
            "routes_differ": chosen_edges != base_edges,
            "solve_ms": solve_ms,
        },
    }


def _fallback_detour_if_blocked(
    base_route: dict,
    o_lat: float,
    o_lon: float,
    d_lat: float,
    d_lon: float,
    hazard_mem: SpatialHazardMemory | None,
) -> tuple[dict, int]:
    """If Overpass graph is unavailable, check whether baseline polyline crosses a blocked camera hazard
    and reject it when no mapped detour is available."""
    if hazard_mem is None:
        return base_route, 0
    pts = [tuple(p) for p in (base_route.get("points") or [])]
    if len(pts) < 2:
        return base_route, 0

    hazards = [h for h in hazard_mem.active_hazards(o_lat, o_lon, radius_m=3200.0) if h.get("blocked")]
    blocking_hz: dict | None = None
    for hz in hazards:
        for a, b in zip(pts, pts[1:]):
            if point_to_segment_distance_m(hz["lat"], hz["lon"], a[0], a[1], b[0], b[1]) <= 16.0:
                blocking_hz = hz
                break
        if blocking_hz:
            break

    if not blocking_hz:
        return base_route, 0

    raise RouteUnavailable("The available mapped route crosses a confirmed blockage. No verified detour is available.")


def compute_safe_walking_route(
    o_lat: float,
    o_lon: float,
    d_lat: float,
    d_lon: float,
    mode: str = "balanced",
    lang: str = "km",
    hazard_mem: SpatialHazardMemory | None = None,
) -> tuple[dict, str, str | None]:
    """Primary entry point: builds/loads OSM safety graph & runs Multi-Criteria Safe A*
    (giving distinct Shortest vs. Safe Balanced vs. Max Safe paths and full dynamic hazard
    blocking). Falls back to GraphHopper (when configured) and then maps_api.walking_route()."""
    mode = normalize_mode(mode)
    try:
        graph = fetch_osm_pedestrian_graph(o_lat, o_lon, d_lat, d_lon)
        planned = plan_safe_route_on_graph(
            graph, o_lat, o_lon, d_lat, d_lon, mode=mode, hazard_mem=hazard_mem
        )
        return planned, "osm_safe_astar", None
    except RouteUnavailable:
        raise
    except Exception as exc:
        note = f"OSM Safe-Graph unavailable ({type(exc).__name__}: {str(exc)[:110]}); used fallback router"
        log.warning(note)
        if is_graphhopper_configured():
            try:
                planned = plan_safe_route_graphhopper(
                    o_lat, o_lon, d_lat, d_lon, mode=mode, hazard_mem=hazard_mem
                )
                return planned, "graphhopper_safe", note
            except Exception as gh_exc:
                note = f"{note}; GraphHopper fallback failed ({type(gh_exc).__name__}: {str(gh_exc)[:90]})"
                log.warning(note)
        base_route, used, err = maps_api.walking_route(o_lat, o_lon, d_lat, d_lon, lang)
        raw_points = base_route.get("points") or []
        if (base_route.get("approx") or len(raw_points) < 2 or
            any(len(p) != 2 or not all(math.isfinite(v) for v in p) or abs(p[0]) > 90 or abs(p[1]) > 180 for p in raw_points)):
            raise RouteUnavailable("No mapped walking route is available. Check your connection and try again.")
        base_pts = [tuple(p) for p in raw_points]
        if haversine_m(o_lat, o_lon, *base_pts[0]) > 350 or haversine_m(d_lat, d_lon, *base_pts[-1]) > 350:
            raise RouteUnavailable("The mapped route does not reach the origin or destination within 350 m.")
        chosen_route, avoided = _fallback_detour_if_blocked(
            base_route, o_lat, o_lon, d_lat, d_lon, hazard_mem
        )
        base_d = float(base_route.get("distance_m") or 1.0)
        safe_d = float(chosen_route.get("distance_m") or base_d)
        detour_pct = round(100.0 * (safe_d - base_d) / max(1.0, base_d), 1)
        merged_err = f"{note}; {err}" if err else note
        out = {
            **chosen_route,
            "safety_assessed": False,
            "baseline_points": base_pts,
            "mode": mode,
            "comparison": {
                "safety_assessed": False,
                "mode": mode,
                "safe_distance_m": round(safe_d, 1),
                "shortest_distance_m": round(base_d, 1),
                "detour_pct": detour_pct,
                "safe_avg_risk": None,
                "shortest_avg_risk": None,
                "safe_high_risk_m": None,
                "shortest_high_risk_m": None,
                "risk_reduction_pct": None,
                "high_risk_reduction_pct": None,
                "avoided_blocked_segments": avoided,
                "routes_differ": avoided > 0,
                "solve_ms": 1.0,
            },
        }
        return out, used, merged_err


def safe_start_prompt(
    dest_name: str,
    total_m: float,
    comparison: dict | None,
    lang: str = "km",
    approx: bool = False,
) -> str:
    """Spoken Khmer/English start guidance highlighting safety optimization when active."""
    mins = max(1, round(total_m / WALK_MPS / 60))
    comp = comparison or {}
    if comp.get("safety_assessed") is False:
        return (f"ចាប់ផ្តើមនាំផ្លូវទៅ {dest_name}។ មិនមានការវាយតម្លៃសុវត្ថិភាពផ្លូវទេ។"
                if lang == "km" else f"Starting walking directions to {dest_name}. Route safety has not been assessed.")
    mode = comp.get("mode", "balanced")
    hr_red = float(comp.get("high_risk_reduction_pct") or 0.0)
    avoided = int(comp.get("avoided_blocked_segments") or 0)

    if lang == "km":
        if mode != "shortest" and (comp.get("routes_differ") or avoided > 0):
            extra = f" បានជ្រើសរើសផ្លូវសុវត្ថិភាព"
            if hr_red >= 10:
                extra += f" កាត់បន្ថយផ្លូវគ្រោះថ្នាក់ {round(hr_red)} ភាគរយ"
            if avoided > 0:
                extra += f" និងវាងឧបសគ្គស្ទះផ្លូវ {avoided} កន្លែង"
            extra += "។"
        else:
            extra = ""
        base = f"ចាប់ផ្តើមនាំផ្លូវទៅ {dest_name}។ ផ្លូវដើរ {dist_words(total_m, 'km')} ប្រហែល {mins} នាទី។{extra}"
        return base + (" មិនមានផ្លូវលម្អិតទេ នឹងនាំតាមទិសដៅត្រង់។" if approx else "")

    if mode != "shortest" and (comp.get("routes_differ") or avoided > 0):
        extra = " Selected safety-optimized route"
        if hr_red >= 10:
            extra += f", reducing high-risk road exposure by {round(hr_red)} percent"
        if avoided > 0:
            extra += f" and avoiding {avoided} blocked segment"
        extra += "."
    else:
        extra = ""
    base = f"Starting navigation to {dest_name}. {dist_words(total_m, 'en')}, about {mins} minutes.{extra}"
    return base + (" No detailed path, guiding by direction." if approx else "")


def camera_reroute_prompt(hazard_name_km: str, hazard_name_en: str, lang: str = "km") -> str:
    if lang == "km":
        return f"កាមេរ៉ារកឃើញ{hazard_name_km}ស្ទះផ្លូវខាងមុខ។ បានប្តូរទៅផ្លូវវាងសុវត្ថិភាពថ្មីហើយ។"
    return f"Camera detected {hazard_name_en} blocking the path ahead. Rerouted to a safer detour."
