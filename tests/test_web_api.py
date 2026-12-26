"""Integration tests for the Cambodia Edge-Nav Web Camera FastAPI backend."""
from __future__ import annotations

import asyncio
import io
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    from fastapi import HTTPException, UploadFile
    from PIL import Image
    from scripts.run_web_app import (
        health,
        index,
        nav_hazards,
        nav_hazards_clear,
        nav_provider,
        nav_start,
        nav_stop,
        perceive,
        reset,
    )
    HAVE_WEB_DEPS = True
except ImportError:
    HAVE_WEB_DEPS = False


@unittest.skipUnless(HAVE_WEB_DEPS, "Requires fastapi and Pillow in .venv")
class WebCameraApiTests(unittest.TestCase):
    def test_index_and_health_endpoints(self) -> None:
        resp_file = index()
        self.assertTrue(Path(resp_file.path).exists())

        body = health()
        self.assertTrue(body["ok"])
        self.assertIn("yolo11n", body["model"])

    def test_perceive_and_reset_roundtrip(self) -> None:
        img = Image.new("RGB", (640, 480), color=(90, 100, 110))
        buf = io.BytesIO()
        img.save(buf, format="JPEG")
        buf.seek(0)

        upload = UploadFile(filename="frame.jpg", file=buf)
        data = perceive(
            frame=upload,
            session="test-sess",
            conf=0.35,
            cam_height=1.45,
            cam_pitch=10.0,
            desk_mode=True,
            reroute=False,
            lang="km",
            voice_style="short",
            depth_pillars=False,
            smart_ped=True,
        )
        self.assertTrue(data["ok"])
        self.assertIn("step", data)
        self.assertIn("cue", data)
        self.assertEqual(data["metrics"]["frames"], 1)

        r_rst = reset(session="test-sess")
        self.assertTrue(r_rst["ok"])

    def test_nav_provider_and_3km_radius_limit(self) -> None:
        prov = nav_provider()
        self.assertEqual(prov["radius_m"], 3000.0)
        self.assertIn(prov["provider"], ("google", "openstreetmap"))

        # Destination ~6.7 km away must be rejected by the 3 km safety limit
        with self.assertRaises(HTTPException) as ctx:
            nav_start(
                session="nav-limit-test",
                lat=11.5564,
                lon=104.9282,
                dest_name="Too Far Place",
                dest_lat=11.6164,
                dest_lon=104.9282,
                lang="km",
            )
        self.assertEqual(ctx.exception.status_code, 400)
        self.assertTrue(nav_stop(session="nav-limit-test")["ok"])

    def test_first_frame_does_not_wait_for_depth(self) -> None:
        from scripts.run_web_app import runtime

        buf = io.BytesIO()
        Image.new("RGB", (320, 240), color=(90, 100, 110)).save(buf, format="JPEG")
        buf.seek(0)
        session = "async-depth-first-frame"
        reset(session=session)
        try:
            with patch.object(runtime, "update_depth_async") as background, patch.object(
                runtime, "compute_depth_meters", side_effect=AssertionError("Depth blocks camera")
            ) as synchronous:
                data = perceive(
                    frame=UploadFile(filename="frame.jpg", file=buf), session=session,
                    conf=0.35, cam_height=1.45, cam_pitch=10.0, desk_mode=True,
                    reroute=False, lang="en", voice_style="short", depth_pillars=True,
                    smart_ped=True, lat="", lon="", heading="",
                )
                self.assertTrue(data["ok"])
                self.assertEqual(data["metrics"]["frames"], 1)
                background.assert_called_once()
                synchronous.assert_not_called()
        finally:
            reset(session=session)

    def test_camera_to_gps_hazard_projection_and_clear_via_perceive(self) -> None:
        nav_hazards_clear()
        img = Image.new("RGB", (640, 480), color=(80, 90, 100))
        buf = io.BytesIO()
        img.save(buf, format="JPEG")
        buf.seek(0)

        upload = UploadFile(filename="block.jpg", file=buf)
        data = perceive(
            frame=upload,
            session="cam-gps-sess",
            conf=0.35,
            cam_height=1.45,
            cam_pitch=10.0,
            desk_mode=True,
            reroute=True,
            lang="km",
            voice_style="short",
            depth_pillars=False,
            smart_ped=True,
            lat="11.5682",
            lon="104.8907",
            heading="90.0",
        )
        self.assertTrue(data["ok"])
        self.assertIsNotNone(data["auto_reroute"])
        self.assertTrue(data["auto_reroute"]["triggered"])
        self.assertEqual(data["metrics"]["camera_reroutes"], 1)

        hz_list = nav_hazards(lat="11.5682", lon="104.8907")
        self.assertGreaterEqual(len(hz_list["hazards"]), 1)
        self.assertTrue(nav_hazards_clear()["ok"])
        reset(session="cam-gps-sess")


if __name__ == "__main__":
    unittest.main()
