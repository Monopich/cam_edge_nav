#!/usr/bin/env python3
"""Real Neural Model Fine-Tuning for 3.2 Khmer OCR (TrOCR) & Grounded Khmer Visual Q&A (VLM LoRA).

Trains actual deep-learning weights (not rule-based/lexicon code):
  1) --task ocr : Fine-tunes TrOCR (VisionEncoderDecoderModel) on KhmerST
                  (`SoyVitou/KhmerST-Dataset-OCR-Cropped` or local images + labels.csv)
                  and evaluates held-out Character Error Rate (CER).
  2) --task vqa : Fine-tunes a Vision-Language Model (e.g. Qwen/Qwen2-VL-2B-Instruct)
                  with QLoRA (PEFT + 4-bit bitsandbytes) on local Khmer/EN scene Q&A pairs
                  (`vqa.jsonl`: {"image": "...", "question": "...", "answer": "..."}).

Install training dependencies once:
  .venv\\Scripts\\pip install transformers datasets accelerate peft bitsandbytes sentencepiece

Examples:
  # 1. Fine-tune TrOCR on KhmerST (Hugging Face)
  .venv\\Scripts\\python.exe scripts\\train_khmer_ocr_vqa.py --task ocr --epochs 5 --batch-size 8

  # 2. Fine-tune TrOCR on your own uploaded local folder (images + labels.csv)
  .venv\\Scripts\\python.exe scripts\\train_khmer_ocr_vqa.py --task ocr --local-dir data\\my_khmer_banners --epochs 10

  # 3. Fine-tune Qwen2-VL-2B with LoRA on your Khmer/EN VQA dataset (600 Q&As)
  .venv\\Scripts\\python.exe scripts\\train_khmer_ocr_vqa.py --task vqa --vqa-jsonl data\\pp_khmer_vqa\\vqa.jsonl --epochs 3
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import random
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.khmer_ocr_dataset import DEFAULT_HF_DATASET, compute_cer, normalize_khmer_text


def _load_local_ocr_pairs(local_dir: Path) -> list[dict[str, Any]]:
    """Load (image_path, label) pairs from a local directory with labels.csv or labels.jsonl."""
    csv_path = local_dir / "labels.csv"
    jsonl_path = local_dir / "labels.jsonl"
    rows: list[dict[str, Any]] = []

    if jsonl_path.exists():
        for line in jsonl_path.read_text(encoding="utf-8-sig").splitlines():
            if not line.strip():
                continue
            obj = json.loads(line)
            fname = obj.get("filename") or obj.get("image") or ""
            label = normalize_khmer_text(obj.get("label") or obj.get("text") or "")
            img_path = local_dir / fname
            if fname and label and img_path.exists():
                rows.append({"image_path": str(img_path), "label": label})
    elif csv_path.exists():
        with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
            for obj in csv.DictReader(f):
                fname = obj.get("filename") or obj.get("image") or ""
                label = normalize_khmer_text(obj.get("label") or obj.get("text") or "")
                img_path = local_dir / fname
                if fname and label and img_path.exists():
                    rows.append({"image_path": str(img_path), "label": label})
    else:
        raise FileNotFoundError(f"Expected labels.csv or labels.jsonl inside {local_dir}")

    if len(rows) < 4:
        raise ValueError(f"Found only {len(rows)} valid image+label pairs in {local_dir}; need at least 4.")
    return rows


def train_khmer_trocr(args: argparse.Namespace) -> None:
    """Fine-tune a TrOCR VisionEncoderDecoderModel on Khmer scene-text banners."""
    try:
        import torch
        from PIL import Image
        from torch.utils.data import Dataset
        from transformers import (
            Seq2SeqTrainer,
            Seq2SeqTrainingArguments,
            TrOCRProcessor,
            VisionEncoderDecoderModel,
            default_data_collator,
        )
    except ImportError as exc:
        raise SystemExit(
            "Missing training libraries. Install with:\n"
            "  .venv\\Scripts\\pip install transformers datasets accelerate sentencepiece"
        ) from exc

    if args.local_dir:
        all_rows = _load_local_ocr_pairs(Path(args.local_dir))
    else:
        from datasets import load_dataset
        ds = load_dataset(args.dataset, split="train")
        all_rows = []
        for row in ds:
            lbl = normalize_khmer_text(row.get("label") or row.get("text") or "")
            if lbl and row.get("image") is not None:
                all_rows.append({"image": row["image"], "label": lbl})
            if args.max_samples and len(all_rows) >= args.max_samples:
                break

    rng = random.Random(args.seed)
    rng.shuffle(all_rows)
    split_idx = max(1, int(len(all_rows) * 0.85))
    train_rows, val_rows = all_rows[:split_idx], all_rows[split_idx:]
    print(f"[OCR] Loaded {len(all_rows)} samples -> train={len(train_rows)}, val={len(val_rows)}")

    processor = TrOCRProcessor.from_pretrained(args.ocr_model)
    model = VisionEncoderDecoderModel.from_pretrained(args.ocr_model)
    model.config.decoder_start_token_id = processor.tokenizer.cls_token_id
    model.config.pad_token_id = processor.tokenizer.pad_token_id
    model.config.vocab_size = model.config.decoder.vocab_size

    class KhmerOCRDataset(Dataset):
        def __init__(self, items: list[dict[str, Any]]) -> None:
            self.items = items

        def __len__(self) -> int:
            return len(self.items)

        def __getitem__(self, idx: int) -> dict[str, Any]:
            rec = self.items[idx]
            img = rec.get("image")
            if img is None:
                img = Image.open(rec["image_path"]).convert("RGB")
            else:
                img = img.convert("RGB")
            pixel_values = processor(images=img, return_tensors="pt").pixel_values.squeeze(0)
            labels = processor.tokenizer(
                rec["label"],
                padding="max_length",
                max_length=64,
                truncation=True,
            ).input_ids
            labels = [tok if tok != processor.tokenizer.pad_token_id else -100 for tok in labels]
            return {"pixel_values": pixel_values, "labels": torch.tensor(labels, dtype=torch.long)}

    def compute_metrics(pred) -> dict[str, float]:
        pred_ids = pred.predictions
        label_ids = pred.label_ids
        label_ids[label_ids == -100] = processor.tokenizer.pad_token_id
        pred_strs = processor.batch_decode(pred_ids, skip_special_tokens=True)
        ref_strs = processor.batch_decode(label_ids, skip_special_tokens=True)
        cers = [compute_cer(p, r) for p, r in zip(pred_strs, ref_strs)]
        exact = sum(1 for p, r in zip(pred_strs, ref_strs) if normalize_khmer_text(p) == normalize_khmer_text(r))
        return {
            "cer": round(sum(cers) / max(1, len(cers)), 4),
            "exact_match_pct": round(100.0 * exact / max(1, len(cers)), 1),
        }

    out_dir = Path(args.out_dir or (ROOT / "runs" / "khmer_trocr"))
    out_dir.mkdir(parents=True, exist_ok=True)

    # Disable fp16 on GTX 16xx GPUs (Turing lacks Tensor Cores and can produce NaN loss)
    use_fp16 = torch.cuda.is_available() and "1650" not in torch.cuda.get_device_name(0) and "1660" not in torch.cuda.get_device_name(0)

    training_args = Seq2SeqTrainingArguments(
        output_dir=str(out_dir),
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        fp16=use_fp16,
        predict_with_generate=True,
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_steps=20,
        load_best_model_at_end=True,
        metric_for_best_model="cer",
        greater_is_better=False,
        report_to="none",
    )

    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=KhmerOCRDataset(train_rows),
        eval_dataset=KhmerOCRDataset(val_rows),
        data_collator=default_data_collator,
        compute_metrics=compute_metrics,
    )
    trainer.train()
    metrics = trainer.evaluate()
    model.save_pretrained(out_dir / "best_model")
    processor.save_pretrained(out_dir / "best_model")
    (out_dir / "eval_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"[OK] Saved fine-tuned Khmer TrOCR model to {out_dir / 'best_model'}")
    print(f"[OK] Validation metrics: {metrics}")


def train_khmer_vqa_lora(args: argparse.Namespace) -> None:
    """Fine-tune a Vision-Language Model (Qwen2-VL-2B) with QLoRA on Khmer/EN scene Q&A pairs."""
    try:
        import torch
        from PIL import Image
        from peft import LoraConfig, get_peft_model
        from transformers import (
            AutoProcessor,
            BitsAndBytesConfig,
            Qwen2VLForConditionalGeneration,
            Trainer,
            TrainingArguments,
        )
    except ImportError as exc:
        raise SystemExit(
            "Missing VLM LoRA libraries. Install with:\n"
            "  .venv\\Scripts\\pip install transformers peft bitsandbytes accelerate qwen-vl-utils"
        ) from exc

    vqa_path = Path(args.vqa_jsonl)
    if not vqa_path.exists():
        raise FileNotFoundError(
            f"VQA dataset not found: {vqa_path}\n"
            'Expected JSONL lines like: {"image": "scene_001.jpg", "question": "តើផ្លូវខាងមុខនេះអាចដើរបានទេ?", "answer": "Blocked 2.5 m right (motorbikes); keep left."}'
        )

    base_dir = vqa_path.parent
    samples = []
    for line in vqa_path.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        img_path = Path(row["image"])
        if not img_path.is_absolute():
            img_path = base_dir / img_path
        if img_path.exists() and row.get("question") and row.get("answer"):
            samples.append({
                "image_path": str(img_path),
                "question": str(row["question"]).strip(),
                "answer": str(row["answer"]).strip(),
            })

    if len(samples) < 4:
        raise ValueError(f"Need at least 4 valid VQA pairs in {vqa_path}; found {len(samples)}.")

    rng = random.Random(args.seed)
    rng.shuffle(samples)
    split_idx = max(1, int(len(samples) * 0.85))
    train_samples, val_samples = samples[:split_idx], samples[split_idx:]
    print(f"[VQA] Loaded {len(samples)} Q&A pairs -> train={len(train_samples)}, val={len(val_samples)}")

    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
    )
    processor = AutoProcessor.from_pretrained(args.vqa_model)
    model = Qwen2VLForConditionalGeneration.from_pretrained(
        args.vqa_model,
        quantization_config=bnb_cfg if torch.cuda.is_available() else None,
        device_map="auto" if torch.cuda.is_available() else None,
    )
    lora_cfg = LoraConfig(
        r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    def collate_fn(batch: list[dict[str, Any]]) -> dict[str, Any]:
        texts = []
        images = []
        for item in batch:
            img = Image.open(item["image_path"]).convert("RGB")
            images.append(img)
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image"},
                        {"type": "text", "text": item["question"]},
                    ],
                },
                {"role": "assistant", "content": [{"type": "text", "text": item["answer"]}]},
            ]
            texts.append(processor.apply_chat_template(messages, tokenize=False))
        enc = processor(text=texts, images=images, padding=True, return_tensors="pt")
        enc["labels"] = enc["input_ids"].clone()
        return enc

    out_dir = Path(args.out_dir or (ROOT / "runs" / "khmer_vqa_lora"))
    out_dir.mkdir(parents=True, exist_ok=True)
    train_args = TrainingArguments(
        output_dir=str(out_dir),
        per_device_train_batch_size=max(1, args.batch_size),
        gradient_accumulation_steps=4,
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        logging_steps=10,
        save_strategy="epoch",
        remove_unused_columns=False,
        report_to="none",
    )
    trainer = Trainer(
        model=model,
        args=train_args,
        train_dataset=train_samples,
        eval_dataset=val_samples,
        data_collator=collate_fn,
    )
    trainer.train()
    model.save_pretrained(out_dir / "lora_adapter")
    processor.save_pretrained(out_dir / "lora_adapter")
    print(f"[OK] Saved fine-tuned Khmer VQA LoRA adapter to {out_dir / 'lora_adapter'}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Fine-tune neural models for 3.2 Khmer OCR (TrOCR) & Khmer VQA (VLM LoRA)")
    ap.add_argument("--task", choices=("ocr", "vqa"), required=True, help="Which model to train")
    ap.add_argument("--dataset", default=DEFAULT_HF_DATASET, help="Hugging Face OCR dataset ID (for --task ocr)")
    ap.add_argument("--local-dir", default="", help="Local folder with images + labels.csv/labels.jsonl (for --task ocr)")
    ap.add_argument("--vqa-jsonl", default="data/pp_khmer_vqa/vqa.jsonl", help="Local VQA JSONL path (for --task vqa)")
    ap.add_argument("--ocr-model", default="microsoft/trocr-small-printed", help="Base TrOCR checkpoint")
    ap.add_argument("--vqa-model", default="Qwen/Qwen2-VL-2B-Instruct", help="Base VLM checkpoint")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--max-samples", type=int, default=500, help="Limit HF samples for quick GPU training (0 = all)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-dir", default="", help="Output checkpoint directory")
    args = ap.parse_args()

    if args.task == "ocr":
        train_khmer_trocr(args)
    else:
        train_khmer_vqa_lora(args)


if __name__ == "__main__":
    main()
