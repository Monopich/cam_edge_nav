"""Unit and integration tests for Camera-GPS Safe Pedestrian Routing & Dynamic Hazard Mapping."""
from __future__ import annotations

import io
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.evaluate_safe_routing import build_phnom_penh_urban_test_graph
from src.hazard_mapper import (
    CameraBlockageConfirmationGate,
    SpatialHazardMemory,
    project_gps_point,
)
from src.navigation import Navigator, bearing_deg, haversine_m
from src.safe_graph import build_graph_from_overpass_json, compute_static_road_risk
from src.safe_router import plan_safe_route_on_graph


def two_corridor_overpass_fixture() -> dict:
    """Two parallel east-west routes (~440 m) between Node 1 and Node 4:
      - Direct Trunk Highway (1 -> 2 -> 4): slightly shorter (~436 m), high risk (trunk, sidewalk=no)
      - Parallel Safe Residential + Footway (1 -> 5 -> 6 -> 4): ~485 m (+11% distance), very low risk.
    """
    return {
        "elements": [
            {"type": "node", "id": 1, "lat": 11.5680, "lon": 104.8900},
            {"type": "node", "id": 2, "lat": 11.5680, "lon": 104.8920},
            {"type": "node", "id": 4, "lat": 11.5680, "lon": 104.8940},
            {"type": "node", "id": 5, "lat": 11.56835, "lon": 104.8905},
            {"type": "node", "id": 6, "lat": 11.56835, "lon": 104.8935},
            {
                "type": "way",
                "id": 10,
                "nodes": [1, 2, 4],
                "tags": {"highway": "trunk", "sidewalk": "no", "lanes": "6", "name": "Russian Blvd"},
            },
            {
                "type": "way",
                "id": 20,
                "nodes": [1, 5, 6, 4],
                "tags": {"highway": "footway", "sidewalk": "both", "lit": "yes", "name": "RUPP Safe Walkway"},
            },
        ]
    }


class SafeRoutingThesisTests(unittest.TestCase):
    def test_static_road_risk_ranks_footway_below_residential_below_trunk(self) -> None:
        r_foot, hr_foot = compute_static_road_risk({"highway": "footway", "sidewalk": "yes"})
        r_res, hr_res = compute_static_road_risk({"highway": "residential", "sidewalk": "both"})
        r_trunk, hr_trunk = compute_static_road_risk({"highway": "trunk", "sidewalk": "no", "lanes": "6"})

        self.assertLess(r_foot, r_res)
        self.assertLess(r_res, r_trunk)
        self.assertFalse(hr_foot)
        self.assertFalse(hr_res)
        self.assertTrue(hr_trunk)

    def test_safe_astar_avoids_high_risk_trunk_road_within_detour_budget(self) -> None:
        g = build_graph_from_overpass_json(two_corridor_overpass_fixture())
        o = (11.5680, 104.8900)
        d = (11.5680, 104.8940)

        shortest = plan_safe_route_on_graph(g, *o, *d, mode="shortest")
        balanced = plan_safe_route_on_graph(g, *o, *d, mode="balanced")

        self.assertGreater(shortest["comparison"]["shortest_high_risk_m"], 400.0)
        self.assertEqual(balanced["comparison"]["safe_high_risk_m"], 0.0)
        self.assertEqual(balanced["comparison"]["high_risk_reduction_pct"], 100.0)
        self.assertLessEqual(balanced["comparison"]["detour_pct"], 30.0)
        self.assertTrue(balanced["comparison"]["routes_differ"])

        # Resulting safe route must work seamlessly inside Navigator turn-by-turn engine
        nav = Navigator(balanced, "RUPP Gate", *d, lang="km")
        state = nav.update(*o, heading=90.0, accuracy=5.0, now=0.0)
        self.assertEqual(state["status"], "navigating")

    def test_camera_hazard_projection_temporal_decay_and_dynamic_detour(self) -> None:
        # Projecting 3.0 m North (0 deg) from walker pose must land ~3.0 m due North
        lat0, lon0 = 11.5680, 104.8900
        h_lat, h_lon = project_gps_point(lat0, lon0, bearing_deg_val=0.0, dist_m=3.0)
        self.assertAlmostEqual(haversine_m(lat0, lon0, h_lat, h_lon), 3.0, delta=0.08)
        self.assertAlmostEqual(bearing_deg(lat0, lon0, h_lat, h_lon), 0.0, delta=1.0)

        # Transient motorbike blockage decays much faster than structural open_drain
        mem = SpatialHazardMemory(persist_path=None)
        t0 = 1_000_000.0
        moto = mem.record_camera_hazard(lat0, lon0, 90.0, "motorbike", dist_m=2.5, severity=0.9, now_ts=t0)
        drain = mem.record_camera_hazard(11.5700, 104.8900, 90.0, "open_drain", dist_m=2.5, severity=0.9, now_ts=t0)
        two_hours_later = t0 + 2 * 3600.0
        self.assertLess(moto.effective_severity(two_hours_later), 0.20)
        self.assertGreater(drain.effective_severity(two_hours_later), 0.88)

        # Blocking the safe walkway with a confirmed camera hazard forces a dynamic detour!
        g = build_graph_from_overpass_json(two_corridor_overpass_fixture())
        o, d = (11.5680, 104.8900), (11.5680, 104.8940)
        mem_detour = SpatialHazardMemory(persist_path=None)
        before = plan_safe_route_on_graph(g, *o, *d, mode="balanced", hazard_mem=mem_detour, now_ts=t0)
        # Place confirmed open_drain blockage right in the middle of the northern walkway (11.56835, 104.8920)
        mem_detour.record_camera_hazard(
            11.56835, 104.8920, heading_deg=None, label="open_drain", dist_m=0.0, severity=1.0, blocked=True, now_ts=t0
        )
        after = plan_safe_route_on_graph(g, *o, *d, mode="balanced", hazard_mem=mem_detour, now_ts=t0)
        self.assertNotEqual(before["points"], after["points"])

    def test_confirmation_gate_suppresses_passing_pedestrians_but_fires_on_sustained_blockage(self) -> None:
        gate = CameraBlockageConfirmationGate(min_frames=3, min_duration_s=2.0, cooldown_s=10.0)
        ped_step = {
            "action": "bear_left",
            "busyness_score": 0.22,
            "side_clearance_m": {"left": 3.0, "ahead": 1.7, "right": 1.3},
            "primary": {"label": "pedestrian", "dist_m": 1.7, "box": [0.42, 0.3, 0.58, 0.9], "side": "ahead"},
            "objects": [{"label": "pedestrian", "dist_m": 1.7, "confirmed": True, "box": [0.42, 0.3, 0.58, 0.9], "side": "ahead"}],
        }
        for t in range(10):
            self.assertIsNone(gate.evaluate(ped_step, manual_trigger=False, now_s=float(t)))

        blocked_step = {
            "action": "reroute",
            "busyness_score": 0.86,
            "side_clearance_m": {"left": 1.1, "ahead": 1.1, "right": 1.2},
            "primary": {"label": "motorbike", "dist_m": 1.5, "box": [0.25, 0.35, 0.75, 0.92], "side": "ahead"},
            "objects": [{"label": "motorbike", "dist_m": 1.5, "confirmed": True, "box": [0.25, 0.35, 0.75, 0.92], "side": "ahead"}],
        }
        self.assertIsNone(gate.evaluate(blocked_step, now_s=20.0))
        self.assertIsNone(gate.evaluate(blocked_step, now_s=21.0))
        trig = gate.evaluate(blocked_step, now_s=22.2)
        self.assertIsNotNone(trig)
        self.assertEqual(trig["label"], "motorbike")
        self.assertTrue(trig["blocked"])

    def test_phnom_penh_grid_benchmark_achieves_major_high_risk_reduction(self) -> None:
        g = build_phnom_penh_urban_test_graph(rows=6, cols=7)
        o = g.nodes[1]
        d = g.nodes[max(g.nodes)]
        res = plan_safe_route_on_graph(g, *o, *d, mode="balanced")
        self.assertGreaterEqual(res["comparison"]["risk_reduction_pct"], 15.0)
        self.assertLessEqual(res["comparison"]["detour_pct"], 31.0)


if __name__ == "__main__":
    unittest.main()
