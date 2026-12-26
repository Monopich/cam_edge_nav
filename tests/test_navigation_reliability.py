"""Offline failure-path checks: never substitute invented paths or advance on weak GPS."""
import unittest
from unittest.mock import patch

from src.navigation import Navigator, straight_line_route
from src.safe_router import RouteUnavailable, compute_safe_walking_route, plan_safe_route_on_graph
from src.hazard_mapper import SpatialHazardMemory
from src.safe_graph import build_graph_from_overpass_json
from tests.test_safe_routing import two_corridor_overpass_fixture

START, END = (11.5680, 104.8900), (11.5680, 104.8940)


class NavigationReliabilityTests(unittest.TestCase):
    def test_weak_or_unknown_location_cannot_advance_or_arrive(self):
        nav = Navigator(straight_line_route(*START, *END), "Gate", *END, lang="en")
        nav.update(*START, accuracy=5)
        for accuracy in (None, 31, 150, float("nan"), float("inf"), -1):
            with self.subTest(accuracy=accuracy):
                state = nav.update(*END, accuracy=accuracy, heading=90)
                self.assertEqual(state["status"], "gps_weak")
                self.assertEqual(state["steer"]["ear"], "none")
                self.assertEqual(nav.progress, 0)
                self.assertFalse(nav.arrived)
        self.assertEqual(nav.update(*END, accuracy=5)["status"], "arrived")

    def test_invalid_coordinates_pause(self):
        nav = Navigator(straight_line_route(*START, *END), "Gate", *END)
        for lat, lon in ((float("nan"), 104), (91, 104), (11, 181)):
            self.assertEqual(nav.update(lat, lon, accuracy=5)["status"], "gps_weak")
        message = nav.update(*START, accuracy=100)["instruction"]
        self.assertTrue(any("\u1780" <= c <= "\u17ff" for c in message))
        self.assertNotIn("???", message)

    def test_all_corridors_blocked_rejects_every_mode(self):
        graph = build_graph_from_overpass_json(two_corridor_overpass_fixture())
        memory = SpatialHazardMemory(persist_path=None)
        for lat in (11.5680, 11.56835):
            memory.record_camera_hazard(lat, 104.892, None, "open_drain", dist_m=0,
                                        severity=1, blocked=True)
        for mode in ("balanced", "safest", "shortest"):
            with self.subTest(mode=mode), self.assertRaises(RouteUnavailable):
                plan_safe_route_on_graph(graph, *START, *END, mode=mode, hazard_mem=memory)

    @patch("src.safe_router.fetch_osm_pedestrian_graph", side_effect=OSError("offline"))
    def test_no_provider_route_does_not_become_straight_line(self, _):
        with patch("src.safe_router.maps_api.walking_route", return_value=(
                straight_line_route(*START, *END), "straight_line", "offline")):
            with self.assertRaises(RouteUnavailable):
                compute_safe_walking_route(*START, *END)

    @patch("src.safe_router.fetch_osm_pedestrian_graph", side_effect=OSError("offline"))
    def test_fallback_crossing_blockage_does_not_invent_detour(self, _):
        memory = SpatialHazardMemory(persist_path=None)
        memory.record_camera_hazard(START[0], 104.892, None, "open_drain", dist_m=0,
                                    severity=1, blocked=True)
        route = {**straight_line_route(*START, *END), "approx": False}
        with patch("src.safe_router.maps_api.walking_route", return_value=(route, "openstreetmap", None)):
            for mode in ("balanced", "shortest"):
                with self.assertRaises(RouteUnavailable):
                    compute_safe_walking_route(*START, *END, mode=mode, hazard_mem=memory)

    @patch("src.safe_router.fetch_osm_pedestrian_graph", side_effect=OSError("offline"))
    def test_fallback_does_not_fabricate_risk_metrics(self, _):
        route = {**straight_line_route(*START, *END), "approx": False}
        with patch("src.safe_router.maps_api.walking_route", return_value=(route, "openstreetmap", None)):
            result, _, _ = compute_safe_walking_route(*START, *END)
        self.assertFalse(result["safety_assessed"])
        self.assertIsNone(result["comparison"]["safe_avg_risk"])
        self.assertIsNone(result["comparison"]["risk_reduction_pct"])


class NavigationFailureApiTests(unittest.TestCase):
    def setUp(self):
        from fastapi.testclient import TestClient
        from scripts.run_web_app import app, NAV_SESSIONS
        self.client = TestClient(app)
        self.sessions = NAV_SESSIONS
        self.session = "reliability-api-test"
        self.fields = {"session": self.session, "lat": START[0], "lon": START[1],
                       "dest_lat": END[0], "dest_lon": END[1], "dest_name": "Gate", "lang": "en"}

    def tearDown(self):
        self.sessions.pop(self.session, None)
        self.client.close()

    @patch("scripts.run_web_app.compute_safe_walking_route", side_effect=RouteUnavailable("No mapped route"))
    def test_start_returns_clear_failure_without_creating_session(self, _):
        response = self.client.post("/api/nav/start", data=self.fields)
        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.json()["status"], "route_unavailable")
        self.assertNotIn(self.session, self.sessions)

    def test_failed_off_route_replan_pauses_until_explicit_retry(self):
        import time
        route = {**straight_line_route(*START, *END), "approx": False}
        with patch("scripts.run_web_app.compute_safe_walking_route", return_value=(route, "fixture", None)):
            self.assertEqual(self.client.post("/api/nav/start", data=self.fields).status_code, 200)
        self.sessions[self.session]["last_reroute"] = time.monotonic() - 30
        update = {"session": self.session, "lat": START[0] + 0.001, "lon": START[1], "accuracy": 5}
        with patch("scripts.run_web_app.compute_safe_walking_route", side_effect=RouteUnavailable("No detour")) as compute:
            self.client.post("/api/nav/update", data=update)
            response = self.client.post("/api/nav/update", data=update).json()
            self.assertEqual(response["status"], "route_unavailable")
            self.assertEqual(response["steer"]["ear"], "none")
            self.assertEqual(self.client.post("/api/nav/update", data=update).json()["status"], "route_unavailable")
            self.assertEqual(compute.call_count, 1, "Paused navigation does not hammer the failed router")
        with patch("scripts.run_web_app.compute_safe_walking_route", return_value=(route, "fixture", None)):
            response = self.client.post("/api/nav/mode", data={"session": self.session, "route_mode": "balanced"})
            self.assertEqual(response.status_code, 200)
            self.assertNotIn("route_paused", self.sessions[self.session])

    @patch("scripts.run_web_app.compute_safe_walking_route")
    def test_invalid_coordinates_never_reach_router(self, compute):
        response = self.client.post("/api/nav/start", data={**self.fields, "lat": "nan"})
        self.assertIn(response.status_code, (400, 422))
        compute.assert_not_called()


if __name__ == "__main__":
    unittest.main()
