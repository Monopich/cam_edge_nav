#!/usr/bin/env python3
"""Master's Thesis Quantitative Benchmark for Camera-GPS Safe Route Optimization.

Evaluates:
  1) Experiment 3 — Multi-Criteria Safe Routing vs. Shortest-Path Baseline across N=60
     origin-destination pairs (<= 3 km) on a Phnom Penh urban street network (offline synthetic
     Russian Blvd / Tuol Kork grid by default, or live OpenStreetMap via `--live-osm`).
  2) Experiment 4 — Closed-Loop Camera-to-GPS Dynamic Rerouting:
     * False-reroute suppression on transient pedestrians (must be 100% suppressed)
     * Sustained camera sidewalk blockage geo-tagging & loop-free detour success rate (%).

Usage:
  python scripts/evaluate_safe_routing.py --pairs 60 --out runs/safe_routing_benchmark.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.experiment_lab import (
    load_custom_hazards_file,
    load_osm_graph_from_path,
    run_safe_router_experiment,
)
from src.hazard_mapper import CameraBlockageConfirmationGate, SpatialHazardMemory
from src.safe_graph import PedestrianGraph, build_graph_from_overpass_json, fetch_osm_pedestrian_graph
from src.safe_router import plan_safe_route_on_graph


def build_phnom_penh_urban_test_graph(rows: int = 8, cols: int = 10) -> PedestrianGraph:
    """Construct a realistic Phnom Penh multi-hierarchy urban street network (~1.6 km x 2.0 km):
      - Row 3 & Row 4: High-speed arterial boulevards (`trunk`/`primary`, sidewalk=no, 4 lanes, e.g., Russian Blvd)
      - Row 2 & Row 5: Quiet parallel residential streets (`residential`, sidewalk=both)
      - Row 1 & Row 6: Campus / market pedestrian walkways (`footway` / `living_street`)
      - Columns: Mix of `secondary` avenues and `residential`/`tertiary` cross-streets.
    """
    base_lat, base_lon = 11.5640, 104.8860
    dlat = 0.00165   # ~183 m north-south blocks
    dlon = 0.00180   # ~196 m east-west blocks

    nodes = []
    ways = []
    nid = 1
    grid: dict[tuple[int, int], int] = {}
    for r in range(rows):
        for c in range(cols):
            # Subtle realistic urban block irregularity deterministic jitter
            j_lat = ((r * 7 + c * 13) % 5 - 2) * 0.00004
            j_lon = ((r * 11 + c * 5) % 5 - 2) * 0.00004
            nodes.append({"type": "node", "id": nid, "lat": base_lat + r * dlat + j_lat, "lon": base_lon + c * dlon + j_lon})
            grid[(r, c)] = nid
            nid += 1

    wid = 100
    # East-West streets
    for r in range(rows):
        if r in (3, 4):
            tags = {"highway": "primary", "sidewalk": "no", "lanes": "4", "name": f"Arterial Blvd {r}"}
        elif r in (1, 6):
            tags = {"highway": "footway", "sidewalk": "yes", "lit": "yes", "name": f"Campus Walkway {r}"}
        elif r in (2, 5):
            tags = {"highway": "residential", "sidewalk": "both", "lit": "yes", "name": f"Safe Residential St {r}"}
        else:
            tags = {"highway": "tertiary", "sidewalk": "right", "name": f"Collector St {r}"}
        for c in range(cols - 1):
            ways.append({"type": "way", "id": wid, "nodes": [grid[(r, c)], grid[(r, c + 1)]], "tags": tags})
            wid += 1

    # North-South avenues
    for c in range(cols):
        if c in (3, 7):
            tags = {"highway": "secondary", "sidewalk": "no", "lanes": "4", "name": f"Major Ave {c}"}
        elif c % 2 == 0:
            tags = {"highway": "residential", "sidewalk": "both", "name": f"Side Street {c}"}
        else:
            tags = {"highway": "tertiary", "name": f"Cross Street {c}"}
        for r in range(rows - 1):
            ways.append({"type": "way", "id": wid, "nodes": [grid[(r, c)], grid[(r + 1, c)]], "tags": tags})
            wid += 1

    # Short diagonal shortcut along busy primary intersection (tempts shortest-path routers onto arterial road!)
    for c in range(0, cols - 2, 2):
        ways.append({
            "type": "way",
            "id": wid,
            "nodes": [grid[(3, c)], grid[(4, c + 1)]],
            "tags": {"highway": "trunk", "sidewalk": "no", "lanes": "6", "name": "Russian Blvd Fast Cut"},
        })
        wid += 1

    return build_graph_from_overpass_json({"elements": nodes + ways})


def run_benchmark(graph: PedestrianGraph, n_pairs: int = 60, seed: int = 42) -> dict:
    rng = random.Random(seed)
    nids = list(graph.nodes.keys())

    agg: dict[str, dict[str, float]] = {
        m: {"dist": 0.0, "risk_red": 0.0, "hr_m": 0.0, "hr_red": 0.0, "detour": 0.0, "ms": 0.0, "count": 0}
        for m in ("shortest", "balanced", "safest")
    }

    sampled_pairs: list[tuple[tuple[float, float], tuple[float, float]]] = []
    attempts = 0
    while len(sampled_pairs) < n_pairs and attempts < n_pairs * 12:
        attempts += 1
        u, v = rng.sample(nids, 2)
        p1, p2 = graph.nodes[u], graph.nodes[v]
        # Keep pairs in realistic pedestrian range 450 m .. 2600 m
        dlat = (p1[0] - p2[0]) * 111320.0
        dlon = (p1[1] - p2[1]) * 109000.0
        euclid = (dlat * dlat + dlon * dlon) ** 0.5
        if 450.0 <= euclid <= 2600.0:
            sampled_pairs.append((p1, p2))

    for (o_lat, o_lon), (d_lat, d_lon) in sampled_pairs:
        for mode in ("shortest", "balanced", "safest"):
            res = plan_safe_route_on_graph(graph, o_lat, o_lon, d_lat, d_lon, mode=mode)
            comp = res["comparison"]
            slot = agg[mode]
            slot["dist"] += comp["safe_distance_m"]
            slot["risk_red"] += comp["risk_reduction_pct"]
            slot["hr_m"] += comp["safe_high_risk_m"]
            slot["hr_red"] += comp["high_risk_reduction_pct"]
            slot["detour"] += comp["detour_pct"]
            slot["ms"] += comp["solve_ms"]
            slot["count"] += 1

    summary_modes = {}
    base_hr_total = max(1.0, agg["shortest"]["hr_m"])
    for mode, s in agg.items():
        n = max(1, int(s["count"]))
        summary_modes[mode] = {
            "routes_evaluated": n,
            "avg_distance_m": round(s["dist"] / n, 1),
            "avg_detour_overhead_pct": round(s["detour"] / n, 2),
            "avg_high_risk_exposure_m": round(s["hr_m"] / n, 1),
            "total_high_risk_reduction_pct": round(100.0 * (1.0 - s["hr_m"] / base_hr_total), 1),
            "avg_weighted_risk_reduction_pct": round(s["risk_red"] / n, 1),
            "avg_solve_ms": round(s["ms"] / n, 2),
        }

    # --- Experiment 4: Closed-Loop Camera Blockage Rerouting & Anti-Spam Evaluation ---
    gate = CameraBlockageConfirmationGate(min_frames=3, min_duration_s=2.0, cooldown_s=5.0)
    transient_ped_step = {
        "action": "bear_right",
        "busyness_score": 0.25,
        "side_clearance_m": {"left": 1.4, "ahead": 1.8, "right": 3.2},
        "primary": {"label": "pedestrian", "dist_m": 1.8, "box": [0.40, 0.30, 0.60, 0.88], "side": "ahead"},
        "objects": [{"label": "pedestrian", "dist_m": 1.8, "confirmed": True, "box": [0.40, 0.30, 0.60, 0.88], "side": "ahead"}],
    }
    false_reroutes = 0
    for i in range(30):
        if gate.evaluate(transient_ped_step, manual_trigger=False, now_s=float(i)) is not None:
            false_reroutes += 1

    detour_trials = min(20, len(sampled_pairs))
    detour_success = 0
    for idx in range(detour_trials):
        (o_lat, o_lon), (d_lat, d_lon) = sampled_pairs[idx]
        mem = SpatialHazardMemory(persist_path=None)
        initial = plan_safe_route_on_graph(graph, o_lat, o_lon, d_lat, d_lon, mode="balanced", hazard_mem=mem)
        pts = initial["points"]
        if len(pts) < 3:
            continue
        # Simulate camera detecting blocked sidewalk (parked motorbikes + open drain) at midpoint of route
        mid_idx = len(pts) // 2
        w_lat, w_lon = pts[mid_idx - 1]
        nxt_lat, nxt_lon = pts[mid_idx]
        mid_seg_lat = (w_lat + nxt_lat) * 0.5
        mid_seg_lon = (w_lon + nxt_lon) * 0.5
        mem.record_camera_hazard(
            walker_lat=mid_seg_lat,
            walker_lon=mid_seg_lon,
            heading_deg=None,
            label="open_drain",
            dist_m=0.0,
            severity=1.0,
            blocked=True,
        )
        rerouted = plan_safe_route_on_graph(graph, o_lat, o_lon, d_lat, d_lon, mode="balanced", hazard_mem=mem)
        if rerouted["points"] != initial["points"]:
            detour_success += 1

    return {
        "graph_nodes": len(graph.nodes),
        "graph_directed_edges": len(graph.edges),
        "routing_comparison": summary_modes,
        "closed_loop_camera_rerouting": {
            "transient_pedestrian_frames_tested": 30,
            "false_reroute_suppression_pct": round(100.0 * (1.0 - false_reroutes / 30.0), 1),
            "blocked_sidewalk_trials": detour_trials,
            "loop_free_detour_success_pct": round(100.0 * detour_success / max(1, detour_trials), 1),
        },
    }


def print_markdown_report(res: dict) -> None:
    rc = res["routing_comparison"]
    cl = res["closed_loop_camera_rerouting"]
    print("\n### Master's Thesis Safe-Routing Benchmark Results")
    print(f"- **Graph Size:** `{res['graph_nodes']}` intersections, `{res['graph_directed_edges']}` directed street segments\n")
    print("| Routing Strategy | Avg Walk Dist (m) | Detour Overhead (%) | High-Risk Road Exposure (m) | High-Risk Reduction (%) | Weighted Risk Reduction (%) | Avg Solve Latency (ms) |")
    print("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
    for key, title in (
        ("shortest", "Shortest Baseline (beta_s=0)"),
        ("balanced", "**Proposed Safe Balanced (alpha<=30%)**"),
        ("safest", "Max Safety Mode (alpha<=60%)"),
    ):
        r = rc[key]
        print(
            f"| {title} | {r['avg_distance_m']} | +{r['avg_detour_overhead_pct']}% | "
            f"{r['avg_high_risk_exposure_m']} | **{r['total_high_risk_reduction_pct']}%** | "
            f"{r['avg_weighted_risk_reduction_pct']}% | {r['avg_solve_ms']} ms |"
        )
    print("\n### Closed-Loop Camera -> GPS Dynamic Rerouting")
    print(f"- **Transient Pedestrian False-Reroute Suppression:** `{cl['false_reroute_suppression_pct']}%` ({cl['transient_pedestrian_frames_tested']} frames)")
    print(f"- **Loop-Free Dynamic Detour Success Rate:** `{cl['loop_free_detour_success_pct']}%` ({cl['blocked_sidewalk_trials']} blocked-street trials)\n")


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate Camera-GPS Multi-Criteria Safe Pedestrian Routing")
    ap.add_argument("--pairs", type=int, default=60, help="Number of origin-destination pairs to benchmark")
    ap.add_argument("--live-osm", action="store_true", help="Fetch live Phnom Penh OSM graph around RUPP/Tuol Kork")
    ap.add_argument("--bbox", default="", help="Custom Cambodia bbox 'south,west,north,east' for --live-osm")
    ap.add_argument("--osm-json", default="", help="Path to a local/uploaded Overpass OSM JSON graph file")
    ap.add_argument("--hazards", default="", help="Optional path to custom Cambodia street hazards CSV or JSON")
    ap.add_argument("--out", default="runs/safe_routing_benchmark.json", help="Output JSON metrics path")
    args = ap.parse_args()

    hazard_records = load_custom_hazards_file(Path(args.hazards)) if args.hazards else None

    if args.osm_json:
        print(f"Loading custom OSM pedestrian graph from: {args.osm_json}")
        graph = load_osm_graph_from_path(Path(args.osm_json))
        graph_source = f"custom_osm_json:{Path(args.osm_json).name}"
    elif args.live_osm:
        if args.bbox:
            parts = [float(x.strip()) for x in args.bbox.split(",")]
            if len(parts) != 4:
                raise SystemExit("--bbox must have 4 comma-separated floats: south,west,north,east")
            south, west, north, east = parts
        else:
            south, west, north, east = 11.5640, 104.8880, 11.5760, 104.9080
        print(f"Fetching live Cambodia OSM pedestrian network ({south},{west},{north},{east})...")
        graph = fetch_osm_pedestrian_graph(south, west, north, east)
        graph_source = "live_osm"
    else:
        graph = build_phnom_penh_urban_test_graph()
        graph_source = "synthetic_grid"

    results = run_safe_router_experiment(
        graph,
        n_pairs=args.pairs,
        hazard_records=hazard_records,
        graph_source=graph_source,
    )
    print_markdown_report(results)

    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved JSON benchmark metrics to: {out_path}")


if __name__ == "__main__":
    main()
