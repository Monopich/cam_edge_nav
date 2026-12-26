"""Unit and smoke tests for trainable Khmer CRNN-CTC OCR and bilingual Q&A models."""
from __future__ import annotations

from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from PIL import Image
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.khmer_ocr_model import (
    CRNNConfig,
    KhmerCRNN,
    KhmerCTCCharset,
    KhmerOCRPredictor,
    compute_wer,
    evaluate_ocr_predictions,
    preprocess_ocr_image,
    save_crnn_checkpoint,
)
from src.qa_model import (
    check_response_language,
    compute_char_rouge_l,
    evaluate_qa_predictions,
    format_grounded_qa_input,
    generate_starter_qa_dataset,
)


class TestKhmerCRNNModel(unittest.TestCase):
    def test_charset_encode_decode_khmer_and_english(self) -> None:
        charset = KhmerCTCCharset()
        text = "ធនាគារ ABA 123"
        encoded = charset.encode(text)
        self.assertGreater(len(encoded), 5)
        # Simulate CTC repeated tokens + blank (0)
        ctc_seq = [0]
        for idx in encoded:
            ctc_seq.extend([idx, idx, 0])
        decoded = charset.decode_greedy(ctc_seq)
        self.assertEqual(decoded, text)

    def test_crnn_forward_backward_and_checkpoint(self) -> None:
        charset = KhmerCTCCharset()
        cfg = CRNNConfig(img_h=48, max_w=192, hidden_size=64, num_lstm_layers=1)
        model = KhmerCRNN(vocab_size=charset.vocab_size, config=cfg)

        img = Image.new("RGB", (160, 48), color=(220, 220, 220))
        x = preprocess_ocr_image(img, img_h=48, max_w=192).unsqueeze(0)
        log_probs = model(x)  # (T, B, C)
        self.assertEqual(log_probs.shape[0], 192 // 4)
        self.assertEqual(log_probs.shape[1], 1)
        self.assertEqual(log_probs.shape[2], charset.vocab_size)

        target = torch.tensor(charset.encode("កាហ្វេប្រោន"), dtype=torch.long)
        ctc = torch.nn.CTCLoss(blank=0, zero_infinity=True)
        loss = ctc(
            log_probs,
            target,
            torch.tensor([log_probs.size(0)], dtype=torch.long),
            torch.tensor([len(target)], dtype=torch.long),
        )
        loss.backward()
        self.assertTrue(torch.isfinite(loss))

        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "test_crnn.pt"
            save_crnn_checkpoint(model, charset, ckpt)
            predictor = KhmerOCRPredictor(ckpt, device="cpu")
            out = predictor.predict(img)
            self.assertIsInstance(out, str)

    def test_ocr_metrics(self) -> None:
        self.assertEqual(compute_wer("ABA Bank", "ABA Bank"), 0.0)
        m = evaluate_ocr_predictions(["ធនាគារ ABA", "កាហ្វេ"], ["ធនាគារ ABA", "កាហ្វេប្រោន"])
        self.assertEqual(m["samples"], 2)
        self.assertEqual(m["exact_match_pct"], 50.0)
        self.assertGreater(m["mean_cer"], 0.0)


class TestTrainableQAModel(unittest.TestCase):
    def test_prompt_format_and_metrics(self) -> None:
        prompt = format_grounded_qa_input(
            question="តើផ្លូវខាងមុខស្ទះទេ?",
            lang="km",
            detections=[{"label": "motorbike", "dist_m": 1.6, "side": "ahead"}],
            ocr_text="ធនាគារ ABA",
            route_context={"dest": "RUPP", "remaining_m": 180},
        )
        self.assertIn("motorbike (1.6m, ahead)", prompt)
        self.assertIn("ធនាគារ ABA", prompt)
        self.assertIn("destination=RUPP", prompt)

        self.assertTrue(check_response_language("ផ្លូវខាងមុខមានម៉ូតូចត។", "km"))
        self.assertTrue(check_response_language("There is a motorbike ahead.", "en"))
        self.assertEqual(compute_char_rouge_l("ធនាគារ ABA", "ធនាគារ ABA"), 1.0)

        metrics = evaluate_qa_predictions(
            ["ផ្លូវខាងមុខមានម៉ូតូចត។", "The sign reads ABA Bank."],
            ["ផ្លូវខាងមុខមានម៉ូតូចត។", "The sign reads ABA Bank."],
            ["km", "en"],
        )
        self.assertEqual(metrics["exact_match_pct"], 100.0)
        self.assertEqual(metrics["language_accuracy_pct"], 100.0)

    def test_starter_dataset_balance(self) -> None:
        data = generate_starter_qa_dataset(num_examples=40, seed=7)
        self.assertEqual(len(data), 40)
        km_n = sum(1 for r in data if r["lang"] == "km")
        en_n = sum(1 for r in data if r["lang"] == "en")
        self.assertEqual(km_n, 20)
        self.assertEqual(en_n, 20)


class TestCLISmokeTraining(unittest.TestCase):
    def test_train_khmer_ocr_smoke(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            proc = subprocess.run(
                [sys.executable, str(ROOT / "scripts" / "train_khmer_ocr.py"), "--smoke-test", "--out-dir", tmp],
                capture_output=True,
                text=True,
                timeout=120,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr or proc.stdout)
            self.assertTrue((Path(tmp) / "best_khmer_crnn.pt").exists())
            self.assertTrue((Path(tmp) / "metrics.json").exists())

    def test_train_qa_model_smoke(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            proc = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "scripts" / "train_qa_model.py"),
                    "--smoke-test",
                    "--starter-size",
                    "30",
                    "--out-dir",
                    tmp,
                ],
                capture_output=True,
                text=True,
                timeout=120,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr or proc.stdout)
            self.assertTrue((Path(tmp) / "metrics.json").exists())
            self.assertTrue((Path(tmp) / "smoke_t5").exists())


if __name__ == "__main__":
    unittest.main()
