"""Unit tests for Khmer OCR dataset (KhmerST) lexicon RAG, CER metrics, and LLM grounding."""
from __future__ import annotations

import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.khmer_banner_qa import build_grounded_vlm_prompt
from src.khmer_ocr_dataset import (
    build_lexicon_from_labels,
    compute_cer,
    load_lexicon,
    load_local_ocr_records,
    retrieve_similar_khmer_phrases,
    save_lexicon,
)


class KhmerOcrDatasetTests(unittest.TestCase):
    def test_cer_metric_for_khmer_strings(self) -> None:
        self.assertEqual(compute_cer("ធនាគារ អេស៊ីលីដា", "ធនាគារ អេស៊ីលីដា"), 0.0)
        # Zero-width spaces should normalize cleanly
        self.assertEqual(compute_cer("ធនាគារ\u200b អេស៊ីលីដា", "ធនាគារ អេស៊ីលីដា"), 0.0)
        cer_noisy = compute_cer("ធនាគារ អេស៊ីលីដ", "ធនាគារ អេស៊ីលីដា")
        self.assertGreater(cer_noisy, 0.0)
        self.assertLess(cer_noisy, 0.2)

    def test_build_save_load_and_retrieve_khmer_lexicon(self) -> None:
        labels = [
            "ឱសថស្ថាន សុខភាពល្អ",
            "ឱសថស្ថាន សុខភាពល្អ",
            "ភោជនីយដ្ឋាន ម្ហូបខ្មែរ",
            "កាហ្វេប្រោន",
        ]
        lex = build_lexicon_from_labels(labels, source_name="test-khmerst")
        self.assertEqual(lex["source"], "test-khmerst")
        self.assertGreaterEqual(lex["unique_phrases"], 3)

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "lex.json"
            save_lexicon(lex, p)
            loaded = load_lexicon(p)
            self.assertEqual(loaded["source"], "test-khmerst")

        # Noisy OCR query missing a vowel/character should still retrieve the real KhmerST phrase
        hits = retrieve_similar_khmer_phrases("ឱសថស្ថាន សុខភាព", lexicon=lex, top_k=3)
        self.assertGreaterEqual(len(hits), 1)
        self.assertIn("ឱសថស្ថាន សុខភាពល្អ", [h["text"] for h in hits])

    def test_load_local_ocr_records_csv_and_jsonl(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            (d / "labels.jsonl").write_text(
                json.dumps({"filename": "b1.jpg", "label": "ធនាគារ អេប៊ីអេ"}, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            recs = load_local_ocr_records(d)
            self.assertEqual(len(recs), 1)
            self.assertEqual(recs[0]["label"], "ធនាគារ អេប៊ីអេ")

    def test_grounded_prompt_includes_ocr_and_khmerst_hints(self) -> None:
        prompt = build_grounded_vlm_prompt(
            question="អានបដានេះ",
            lang="km",
            ocr_text="ឱសថស្ថន សុខភាព",
            dataset_hints=[{"text": "ឱសថស្ថាន សុខភាពល្អ", "score": 0.88}],
        )
        self.assertIn("Raw Khmer/English OCR draft", prompt)
        self.assertIn("ឱសថស្ថាន សុខភាពល្អ", prompt)
        self.assertIn("KhmerST", prompt)

    def test_qa_vision_with_ocr_text_and_openai_compat_vlm(self) -> None:
        try:
            from fastapi import UploadFile
            from PIL import Image
            from scripts.run_web_app import qa_vision
        except ImportError:
            self.skipTest("Requires fastapi and Pillow")

        buf = io.BytesIO()
        Image.fromarray(np.full((120, 240, 3), 120, dtype=np.uint8)).save(buf, format="JPEG")
        buf.seek(0)

        fake_resp = MagicMock()
        fake_resp.json.return_value = {
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            {
                                "answer": "នេះជាបដា ឱសថស្ថាន។",
                                "banners": [
                                    {
                                        "brand": "Pharmacy",
                                        "text_km": "ឱសថស្ថាន",
                                        "text_en": "Pharmacy",
                                        "category": "health",
                                    }
                                ],
                            }
                        )
                    }
                }
            ]
        }
        with patch.dict(
            "os.environ",
            {"GEMINI_API_KEY": "", "OPENAI_COMPAT_BASE_URL": "http://127.0.0.1:11434/v1", "VLM_MODEL": "qwen2.5vl:7b"},
            clear=False,
        ), patch("httpx.post", return_value=fake_resp):
            res = qa_vision(
                question="បដាអ្វី?",
                lang="km",
                scene_context="",
                ocr_text="ឱសថស្ថន",
                frame=UploadFile(filename="sign.jpg", file=buf),
            )
        self.assertTrue(res["ok"])
        self.assertTrue(res["used_vlm"])
        self.assertTrue(res["grounded"])
        self.assertGreaterEqual(len(res["dataset_hints"]), 1)
        self.assertIn("ឱសថស្ថាន", res["answer"])


if __name__ == "__main__":
    unittest.main()
