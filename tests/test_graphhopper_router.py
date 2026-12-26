import unittest
from unittest.mock import patch

from src import graphhopper_router as gh
from src.hazard_mapper import SpatialHazardMemory


class TestGraphHopperSafeRouter(unittest.TestCase):
    def test_custom_model_includes_arterial_penalties_and_hazard_areas(self) -> None:
        hazards = [
            {"lat": 11.569, "lon": 104.892, "label": "open_drain", "blocked": True},
            {"lat": 11.570, "lon": 104.894, "label": "pothole", "blocked": False},
        ]
        model = gh.build_graphhopper_custom_model("balanced", hazards=hazards)
        self.assertIn("priority", model)
        self.assertIn("areas", model)
        self.assertEqual(len(model["areas"]["features"]), 2)
        rules_str = str(model["priority"])
        self.assertIn("road_class == TRUNK", rules_str)
        self.assertIn("in_hazard_0", rules_str)
        self.assertIn("'multiply_by': '0'", rules_str)

    def test_plan_safe_route_graphhopper_computes_risk_reduction(self) -> None:
        # Shortest goes over PRIMARY road (high risk), Safe goes over RESIDENTIAL/FOOTWAY
        shortest_mock = {
            "distance": 1000.0,
            "time": 800000,
            "points": {"coordinates": [[104.890, 11.565], [104.895, 11.565], [104.899, 11.565]]},
            "details": {"road_class": [[0, 2, "PRIMARY"]]},
            "instructions": [
                {"sign": 0, "distance": 1000.0, "street_name": "Russian Blvd", "interval": [0, 2]},
                {"sign": 4, "distance": 0.0, "street_name": "", "interval": [2, 2]},
            ],
        }
        safe_mock = {
            "distance": 1080.0,
            "time": 864000,
            "points": {"coordinates": [[104.890, 11.565], [104.895, 11.567], [104.899, 11.565]]},
            "details": {"road_class": [[0, 1, "RESIDENTIAL"], [1, 2, "FOOTWAY"]]},
            "instructions": [
                {"sign": 0, "distance": 540.0, "street_name": "Street 138", "interval": [0, 1]},
                {"sign": 2, "distance": 540.0, "street_name": "Campus Walkway", "interval": [1, 2]},
                {"sign": 4, "distance": 0.0, "street_name": "", "interval": [2, 2]},
            ],
        }

        mem = SpatialHazardMemory(persist_path=None)
        mem.record_camera_hazard(
            walker_lat=11.565,
            walker_lon=104.895,
            heading_deg=None,
            label="open_drain",
            dist_m=0.0,
            severity=1.0,
            blocked=True,
        )

        with patch.object(gh, "_post_graphhopper_route", side_effect=[shortest_mock, safe_mock]):
            res = gh.plan_safe_route_graphhopper(11.565, 104.890, 11.565, 104.899, mode="balanced", hazard_mem=mem)

        self.assertTrue(res["safety_assessed"])
        self.assertEqual(res["comparison"]["detour_pct"], 8.0)
        self.assertEqual(res["comparison"]["high_risk_reduction_pct"], 100.0)
        self.assertGreater(res["comparison"]["risk_reduction_pct"], 70.0)
        self.assertTrue(res["comparison"]["routes_differ"])
        self.assertEqual(res["steps"][0]["type"], "depart")
        self.assertEqual(res["steps"][1]["type"], "right")


if __name__ == "__main__":
    unittest.main()
