"""Unit tests for Khmer banner/logo detection and grounded bilingual scene Q&A."""
from __future__ import annotations

import io
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.khmer_banner_qa import (
    build_grounded_vlm_prompt,
    detect_banner_regions,
    extract_khmer_phrases,
    match_khmer_banner_text,
    parse_scene_context,
    parse_vlm_qa_response,
)


class KhmerBannerQATests(unittest.TestCase):
    def test_khmer_brand_and_banner_matching(self) -> None:
        res_bank = match_khmer_banner_text("ធនាគារ អេស៊ីលីដា ACLEDA BANK", lang="km")
        ids = [m["id"] for m in res_bank["matches"]]
        self.assertIn("acleda", ids)
        self.assertNotIn("bank_generic", ids, "Specific bank match should suppress generic bank duplicate")
        self.assertTrue(res_bank["has_khmer"])
        self.assertIn("អេស៊ីលីដា", res_bank["answer"])

        res_cafe = match_khmer_banner_text("កាហ្វេ អាម៉ាហ្សូន Café Amazon", lang="en")
        self.assertEqual(res_cafe["matches"][0]["id"], "amazon")
        self.assertIn("Amazon", res_cafe["answer"])

        res_kh_only = match_khmer_banner_text("ឱសថស្ថាន សុខភាពល្អ ២៤ម៉ោង", lang="km")
        self.assertEqual(res_kh_only["matches"][0]["id"], "pharmacy")
        self.assertTrue(extract_khmer_phrases("ឱសថស្ថាន សុខភាពល្អ"))

        res_unknown_kh = match_khmer_banner_text("ហាងកាត់សក់ វិចិត្រ", lang="km")
        self.assertEqual(res_unknown_kh["matches"], [])
        self.assertIn("ហាងកាត់សក់ វិចិត្រ", res_unknown_kh["answer"])

        res_noise = match_khmer_banner_text("  a ", lang="km")
        self.assertEqual(res_noise["answer"], "")

    def test_detect_banner_regions_finds_synthetic_storefront_banner(self) -> None:
        # Neutral gray street scene with a bright blue rectangular shop banner in upper half
        img = np.full((360, 640, 3), 120, dtype=np.uint8)
        img[40:120, 120:520] = (15, 75, 165)  # banner background
        # High-contrast white "lettering" bars inside the banner
        for x in range(150, 490, 28):
            img[60:100, x : x + 14] = (245, 245, 245)

        regions = detect_banner_regions(img)
        self.assertGreaterEqual(len(regions), 1)
        bx1, by1, bx2, by2 = regions[0]["box"]
        self.assertLess(bx1, 0.25)
        self.assertGreater(bx2, 0.70)
        self.assertLess(by1, 0.20)
        self.assertGreater(by2, 0.28)
        self.assertEqual(regions[0]["kind"], "banner")

    def test_grounded_prompt_and_vlm_json_parser(self) -> None:
        ctx = parse_scene_context(
            json.dumps(
                {
                    "objects": [{"label": "motorbike", "name": "motorbike", "dist_m": 2.4, "side": "right"}],
                    "nav": {"active": True, "destName": "RUPP", "remaining_m": 240, "instruction": "Walk straight"},
                }
            )
        )
        prompt = build_grounded_vlm_prompt(
            question="បដានេះសរសេរថាអ្វី?",
            lang="km",
            scene_context=ctx,
            banner_regions=[{"box": [0.1, 0.1, 0.8, 0.3], "score": 0.9, "kind": "banner"}],
        )
        self.assertIn("motorbike (2.4m right)", prompt)
        self.assertIn("heading to RUPP", prompt)
        self.assertIn("ភាសាខ្មែរ", prompt)

        parsed = parse_vlm_qa_response(
            '```json\n{"answer": "នេះជាបដាធនាគារ ABA នៅខាងមុខ។", "banners": [{"brand": "ABA Bank", "text_km": "ធនាគារ ABA", "text_en": "ABA Bank", "category": "bank"}]}\n```',
            lang="km",
        )
        self.assertEqual(parsed["answer"], "នេះជាបដាធនាគារ ABA នៅខាងមុខ។")
        self.assertEqual(parsed["banners"][0]["brand"], "ABA Bank")

        # Graceful fallback for plain text
        plain = parse_vlm_qa_response("ឃើញកាហ្វេប្រោន (Brown Coffee) នៅខាងស្តាំ។", lang="km")
        self.assertIn("Brown Coffee", plain["answer"])
        self.assertEqual(plain["banners"][0]["category"], "cafe")

    def test_qa_vision_endpoint_returns_banner_boxes_and_vlm_result(self) -> None:
        try:
            from fastapi import UploadFile
            from PIL import Image
            from scripts.run_web_app import qa_vision
        except ImportError:
            self.skipTest("Requires fastapi and Pillow")

        img = np.full((300, 500, 3), 115, dtype=np.uint8)
        img[35:105, 80:420] = (10, 60, 140)
        for x in range(100, 400, 24):
            img[52:88, x : x + 12] = (250, 250, 250)
        buf = io.BytesIO()
        Image.fromarray(img).save(buf, format="JPEG")
        buf.seek(0)

        # Without GEMINI_API_KEY: still returns detected banner_boxes
        with patch.dict("os.environ", {"GEMINI_API_KEY": ""}, clear=False):
            res = qa_vision(
                question="អានបដានេះ",
                lang="km",
                scene_context='{"objects":[{"name":"motorbike","dist_m":2.0,"side":"left"}]}',
                frame=UploadFile(filename="banner.jpg", file=buf),
            )
        self.assertTrue(res["ok"])
        self.assertFalse(res["used_vlm"])
        self.assertTrue(res["grounded"])
        self.assertGreaterEqual(len(res["banner_boxes"]), 1)

        # With mocked GEMINI_API_KEY + httpx.post
        buf.seek(0)
        fake_resp = MagicMock()
        fake_resp.json.return_value = {
            "candidates": [
                {
                    "content": {
                        "parts": [
                            {
                                "text": json.dumps(
                                    {
                                        "answer": "ឃើញបដា ធនាគារ ABA នៅខាងមុខ។",
                                        "banners": [
                                            {
                                                "brand": "ABA Bank",
                                                "text_km": "ធនាគារ ABA",
                                                "text_en": "ABA Bank",
                                                "category": "bank",
                                            }
                                        ],
                                    }
                                )
                            }
                        ]
                    }
                }
            ]
        }
        with patch.dict("os.environ", {"GEMINI_API_KEY": "test-key"}, clear=False), patch(
            "httpx.post", return_value=fake_resp
        ):
            res_vlm = qa_vision(
                question="បដាអ្វី?",
                lang="km",
                scene_context='{"nav":{"active":true,"destName":"RUPP","remaining_m":150}}',
                frame=UploadFile(filename="banner.jpg", file=buf),
            )
        self.assertTrue(res_vlm["ok"])
        self.assertTrue(res_vlm["used_vlm"])
        self.assertTrue(res_vlm["grounded"])
        self.assertIn("ABA", res_vlm["answer"])
        self.assertEqual(res_vlm["banners"][0]["brand"], "ABA Bank")


if __name__ == "__main__":
    unittest.main()
