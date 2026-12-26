import io
import json
from pathlib import Path
import unittest
import zipfile

from src.experiment_lab import (
    SAMPLE_HAZARDS_CSV,
    SAMPLE_KHMER_OCR_CSV,
    load_osm_graph_from_json_bytes,
    parse_custom_hazards,
    parse_ocr_records_from_bytes,
    run_safe_router_experiment,
    train_and_test_khmer_ocr_dataset,
)
from scripts.evaluate_safe_routing import build_phnom_penh_urban_test_graph


class TestExperimentLab(unittest.TestCase):
    def test_parse_custom_hazards_csv_and_json(self) -> None:
        csv_hazards = parse_custom_hazards(SAMPLE_HAZARDS_CSV.encode("utf-8"), "hazards.csv")
        self.assertEqual(len(csv_hazards), 5)
        self.assertEqual(csv_hazards[0]["label"], "motorbike")
        self.assertTrue(csv_hazards[0]["blocked"])

        json_bytes = json.dumps({"hazards": csv_hazards[:2]}).encode("utf-8")
        json_hazards = parse_custom_hazards(json_bytes, "hazards.json")
        self.assertEqual(len(json_hazards), 2)

    def test_safe_router_experiment_with_custom_hazards(self) -> None:
        graph = build_phnom_penh_urban_test_graph(rows=5, cols=6)
        hazards = parse_custom_hazards(SAMPLE_HAZARDS_CSV.encode("utf-8"), "hazards.csv")
        res = run_safe_router_experiment(
            graph,
            n_pairs=12,
            seed=7,
            hazard_records=hazards,
            graph_source="unit_test_osm",
        )
        self.assertEqual(res["custom_hazards_loaded"], 5)
        self.assertEqual(res["evaluation_context"]["graph_source"], "unit_test_osm")
        self.assertEqual(res["evaluation_context"]["hazards"], "custom_uploaded_hazards")
        self.assertIn("balanced", res["routing_comparison"])
        self.assertGreater(res["routing_comparison"]["balanced"]["routes_evaluated"], 0)

    def test_load_osm_graph_from_overpass_json_bytes(self) -> None:
        overpass = {
            "elements": [
                {"type": "node", "id": 1, "lat": 11.565, "lon": 104.890},
                {"type": "node", "id": 2, "lat": 11.565, "lon": 104.895},
                {"type": "node", "id": 3, "lat": 11.570, "lon": 104.895},
                {"type": "way", "id": 10, "nodes": [1, 2, 3], "tags": {"highway": "residential", "sidewalk": "both"}},
            ]
        }
        graph = load_osm_graph_from_json_bytes(json.dumps(overpass).encode("utf-8"))
        self.assertEqual(len(graph.nodes), 3)
        self.assertGreaterEqual(len(graph.edges), 4)

    def test_khmer_ocr_csv_and_zip_train_test(self) -> None:
        records = parse_ocr_records_from_bytes(SAMPLE_KHMER_OCR_CSV.encode("utf-8"), "khmer.csv")
        self.assertEqual(len(records), 10)

        res = train_and_test_khmer_ocr_dataset(
            records,
            source_name="unit_test_khmer",
            train_ratio=0.8,
            seed=42,
            save_to_lexicon=False,
        )
        self.assertEqual(res["dataset_summary"]["train_records"], 8)
        self.assertEqual(res["dataset_summary"]["test_records"], 2)
        self.assertEqual(res["evaluation_mode"], "uploaded_ocr_predictions")
        self.assertLessEqual(res["metrics"]["grounded_avg_cer"], res["metrics"]["raw_avg_cer"])

        # Also test ZIP archive upload containing labels.csv
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as zf:
            zf.writestr("dataset/labels.csv", SAMPLE_KHMER_OCR_CSV)
        zip_records = parse_ocr_records_from_bytes(buf.getvalue(), "my_banners.zip")
        self.assertEqual(len(zip_records), 10)


if __name__ == "__main__":
    unittest.main()
