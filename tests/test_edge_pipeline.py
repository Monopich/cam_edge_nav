"""Unit tests for Cambodia Edge-Nav (<3m distance, depth pillars, TTC pedestrian filter, Khmer micro-cues)."""
from __future__ import annotations

from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.prepare_public_data import build_source_id_map, load_class_map, remap_yolo_lines
from src.depth_freespace import (
    analyze_depth_freespace,
    calibrate_relative_disparity_to_meters,
    sample_box_depth_m,
)
from src.distance import GlassesCameraConfig, estimate_distance_m
from src.guidance import build_guidance_cue
from src.perception_edge import EdgePerceptionEngine


class EdgePipelineTests(unittest.TestCase):
    def test_distance_decreases_as_hazard_approaches_bottom_of_frame(self) -> None:
        cam = GlassesCameraConfig(height_m=1.55, pitch_deg=10.0)
        far_pothole = estimate_distance_m("pothole", [0.42, 0.52, 0.54, 0.58], cam)
        near_pothole = estimate_distance_m("pothole", [0.38, 0.78, 0.62, 0.92], cam)
        self.assertGreater(far_pothole, 3.0)
        self.assertLessEqual(near_pothole, 2.5)

    def test_unlabeled_white_pillar_detected_via_depth_and_recommends_escape_right(self) -> None:
        # Simulate user's hallway screenshot: open 7.5 m room, with a 1.35 m vertical pillar at x in [0.25, 0.44]
        depth_m = np.full((120, 160), 7.5, dtype=np.float32)
        depth_m[:, 40:70] = 1.35  # Vertical pillar intruding into left-center of front path

        d_info = analyze_depth_freespace(depth_m, yolo_boxes=[])
        self.assertEqual(len(d_info["obstacles"]), 1)
        self.assertEqual(d_info["obstacles"][0]["label"], "pillar_pole")

        engine = EdgePerceptionEngine()
        engine.step([], now_s=1.0, depth_info=d_info)
        res = engine.step([], now_s=1.25, depth_info=d_info)

        self.assertEqual(res["action"], "bear_right")
        self.assertEqual(res["escape_side"], "right")
        cue = build_guidance_cue(res, lang="km", style="short")
        self.assertEqual(cue["tts"], "សសរ គេចស្តាំ។")

    def test_receding_and_crossing_pedestrians_do_not_trigger_annoying_voice_alerts(self) -> None:
        engine = EdgePerceptionEngine(smart_pedestrian_filter=True)

        # 1) Pedestrian walking ahead at constant 2.2 m (not approaching walker) -> zero voice alerts!
        p_same1 = [{"label": "pedestrian", "conf": 0.85, "box": [0.42, 0.35, 0.56, 0.82], "dist_m": 2.2}]
        p_same2 = [{"label": "pedestrian", "conf": 0.85, "box": [0.42, 0.35, 0.56, 0.82], "dist_m": 2.25}]
        r1 = engine.step(p_same1, now_s=1.0)
        r2 = engine.step(p_same2, now_s=1.4)
        self.assertFalse(r1["speak_now"])
        self.assertFalse(r2["speak_now"])
        self.assertEqual(build_guidance_cue(r2, lang="km")["tts"], "")

        # 2) Pedestrian approaching fast head-on (2.2 m -> 1.5 m in 0.4 s, TTC ~ 0.86 s) -> triggers voice escape!
        p_fast = [{"label": "pedestrian", "conf": 0.88, "box": [0.40, 0.30, 0.56, 0.88], "dist_m": 1.5}]
        r3 = engine.step(p_fast, now_s=1.8)
        self.assertTrue(r3["speak_now"])
        self.assertIn("គេច", build_guidance_cue(r3, lang="km", style="short")["tts"])

    def test_crowd_flow_mode_mutes_pedestrian_spam_but_still_speaks_for_hard_obstacles(self) -> None:
        engine = EdgePerceptionEngine(smart_pedestrian_filter=True)
        crowd = [
            {"label": "pedestrian", "conf": 0.82, "box": [0.10, 0.35, 0.25, 0.85], "dist_m": 2.1},
            {"label": "pedestrian", "conf": 0.86, "box": [0.42, 0.35, 0.56, 0.88], "dist_m": 1.45},
            {"label": "pedestrian", "conf": 0.80, "box": [0.74, 0.36, 0.88, 0.85], "dist_m": 2.3},
        ]
        engine.step(crowd, now_s=1.0)
        r_enter = engine.step(crowd, now_s=1.3)
        self.assertTrue(r_enter["crowd_mode"])
        self.assertEqual(r_enter["feedback_mode"], "crowd_notice")
        self.assertIn("មនុស្សច្រើន", build_guidance_cue(r_enter, lang="km", style="short")["tts"])

        # Subsequent frame in crowd: pedestrian at 1.45 m uses ear-tap ONLY (no voice spam!)
        r_quiet = engine.step(crowd, now_s=1.8)
        self.assertEqual(r_quiet["feedback_mode"], "tap_only")
        self.assertFalse(r_quiet["speak_now"])
        self.assertEqual(build_guidance_cue(r_quiet, lang="km", style="short")["tts"], "")

        # Hard obstacle (open drain) inside the crowd STILL triggers immediate spoken Khmer warning!
        crowd_with_drain = crowd + [
            {"label": "open_drain", "conf": 0.88, "box": [0.40, 0.74, 0.60, 0.93], "dist_m": 1.1}
        ]
        r_drain = engine.step(crowd_with_drain, now_s=2.1)
        self.assertTrue(r_drain["speak_now"])
        self.assertIn("លូ", build_guidance_cue(r_drain, lang="km", style="short")["tts"])

    def test_obstacle_left_of_center_recommends_escape_right_in_full_and_short_khmer(self) -> None:
        engine = EdgePerceptionEngine()
        moto = {"label": "motorbike", "conf": 0.72, "box": [0.32, 0.45, 0.58, 0.85], "dist_m": 2.2}
        engine.step([moto], now_s=1.0)
        r2 = engine.step([moto], now_s=1.25)
        self.assertEqual(r2["action"], "bear_right")
        self.assertEqual(build_guidance_cue(r2, lang="km", style="short")["tts"], "ម៉ូតូ គេចស្តាំ។")
        self.assertIn("សូមគេចទៅស្តាំ", build_guidance_cue(r2, lang="km", style="full")["tts"])

    def test_public_dataset_label_mapping_includes_pillar_pole_and_surface_hazards(self) -> None:
        cmap = load_class_map()
        src_names = ["Autorickshaw", "Pothole-v2", "open_manhole", "concrete_pillar", "electric_pole"]
        id_map = build_source_id_map(src_names, cmap)
        self.assertEqual(id_map, {0: 2, 1: 4, 2: 5, 3: 6, 4: 6})
        remapped = remap_yolo_lines(["3 0.35 0.5 0.2 0.8", "2 0.4 0.8 0.3 0.2"], id_map)
        self.assertEqual(remapped, ["6 0.35 0.5 0.2 0.8", "5 0.4 0.8 0.3 0.2"])

    def test_near_center_obstacle_jitter_does_not_flicker_between_left_and_right(self) -> None:
        engine = EdgePerceptionEngine()
        # Establish initial slight right preference: left_gap=0.33, right_gap=0.37 -> bear_right
        boxes = [
            [0.33, 0.35, 0.63, 0.88],
            [0.33, 0.35, 0.63, 0.88],
            # Jitter slightly across center (left_gap=0.37 > right_gap=0.34) — must NOT flip to bear_left!
            [0.37, 0.35, 0.66, 0.88],
            [0.34, 0.35, 0.64, 0.88],
            [0.38, 0.35, 0.67, 0.88],
        ]
        actions = []
        spoken_count = 0
        for i, b in enumerate(boxes):
            r = engine.step([{"label": "pillar_pole", "conf": 0.85, "box": b, "dist_m": 1.9}], now_s=1.0 + i * 0.12)
            if r["action"] != "continue":
                actions.append(r["action"])
            if r["speak_now"]:
                spoken_count += 1
        self.assertEqual(actions, ["bear_right", "bear_right", "bear_right", "bear_right"])
        self.assertEqual(spoken_count, 1)

        # Single dropped detector frame (100 ms) holds bear_right and does not re-trigger duplicate speech on return
        r_drop = engine.step([], now_s=1.60)
        self.assertEqual(r_drop["action"], "bear_right")
        self.assertFalse(r_drop["speak_now"])
        r_back = engine.step([{"label": "pillar_pole", "conf": 0.85, "box": boxes[0], "dist_m": 1.9}], now_s=1.72)
        self.assertEqual(r_back["action"], "bear_right")
        self.assertFalse(r_back["speak_now"])

        # Decisive shift to the right side of the path for 2 frames cleanly switches to bear_left
        far_right_box = [0.48, 0.35, 0.76, 0.88]  # left_gap=0.48 >> right_gap=0.24
        engine.step([{"label": "pillar_pole", "conf": 0.88, "box": far_right_box, "dist_m": 1.9}], now_s=2.8)
        r_switch = engine.step([{"label": "pillar_pole", "conf": 0.88, "box": far_right_box, "dist_m": 1.9}], now_s=2.95)
        self.assertEqual(r_switch["action"], "bear_left")
        self.assertEqual(r_switch["escape_side"], "left")

    def test_waist_high_unlabeled_obstacle_and_close_flat_wall_detected_by_depth(self) -> None:
        # 1) Waist-high box/table (y in 0.48..0.88 at 1.45 m, far 7.0 m background above y=0.48)
        depth_m = np.full((120, 160), 7.0, dtype=np.float32)
        depth_m[58:106, 55:105] = 1.45
        d_info = analyze_depth_freespace(depth_m, yolo_boxes=[])
        self.assertEqual(len(d_info["obstacles"]), 1)
        self.assertEqual(d_info["obstacles"][0]["label"], "street_obstruction")
        self.assertAlmostEqual(d_info["obstacles"][0]["dist_m"], 1.45, places=1)
        self.assertAlmostEqual(sample_box_depth_m(depth_m, [0.35, 0.50, 0.65, 0.86]) or 0.0, 1.45, places=1)

        # 2) Close flat wall / closed door filling the entire frame (uniform disparity) reads <= 1.05 m (STOP)
        flat_wall_disp = np.full((96, 128), 8.5, dtype=np.float32)
        wall_m = calibrate_relative_disparity_to_meters(flat_wall_disp, cam_height_m=1.45)
        self.assertLessEqual(float(np.median(wall_m)), 1.05)


if __name__ == "__main__":
    unittest.main()
