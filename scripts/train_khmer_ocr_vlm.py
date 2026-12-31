#!/usr/bin/env python3
"""Fine-tune Qwen2.5-VL-3B-Instruct with LoRA for high-accuracy Khmer/English Scene OCR.

Designed for Google Colab T4 (16 GB VRAM) without requiring bitsandbytes:
- Loads Qwen/Qwen2.5-VL-3B-Instruct in FP16 + LoRA (r=16) + gradient checkpointing.
- Uses the exact same 80/10/10 deterministic split as scripts/train_khmer_ocr.py
  so Test CER / WER / Exact Match are directly comparable to KhmerCRNN-CTC.
- Resizes cropped street-sign images cleanly (preserving aspect ratio, <= 384px)
  so Khmer stacked subscripts (coeng) stay sharp while VRAM stays under ~11 GB.

Example (Colab T4):
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python scripts/train_khmer_ocr_vlm.py \
        --dataset SoyVitou/KhmerST-Dataset-OCR-Cropped \
        --epochs 3 \
        --grad-accum 16 \
        --lr 2e-4 \
        --out-dir /content/drive/MyDrive/cambodia-edge-nav-models/khmer_ocr_qwen_vl
"""
from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import random
import sys
import time
from typing import Any

from PIL import Image
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.khmer_ocr_dataset import (
    DEFAULT_HF_DATASET,
    load_local_ocr_records,
    normalize_khmer_text,
)
from src.khmer_ocr_model import evaluate_ocr_predictions

OCR_SYSTEM_PROMPT = (
    "You are an accurate Khmer and English street-sign OCR model. "
    "Transcribe only the exact text visible in the image without explanation."
)
OCR_USER_PROMPT = "Read the exact Khmer or English text in this image."


def prepare_rgb_crop(img_or_path: Any, min_h: int = 56, max_side: int = 384) -> Image.Image:
    """Load an image as RGB and resize cleanly so Khmer subscripts remain crisp."""
    if isinstance(img_or_path, Image.Image):
        img = img_or_path.convert("RGB")
    else:
        img = Image.open(img_or_path).convert("RGB")

    w, h = img.size
    if h < min_h and h > 0:
        scale = min_h / float(h)
        w = max(28, int(round(w * scale)))
        h = min_h
        img = img.resize((w, h), Image.Resampling.BICUBIC)

    if max(w, h) > max_side:
        scale = max_side / float(max(w, h))
        w = max(28, int(round(w * scale)))
        h = max(28, int(round(h * scale)))
        img = img.resize((w, h), Image.Resampling.BICUBIC)

    # Ensure dimensions are at least 28x28 for Qwen2.5-VL patch size
    if w < 28 or h < 28:
        w = max(28, w)
        h = max(28, h)
        img = img.resize((w, h), Image.Resampling.BICUBIC)
    return img


def load_hf_records(dataset_id: str, split: str = "train", max_samples: int = 0) -> list[dict[str, Any]]:
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError("Install Hugging Face datasets: pip install datasets") from exc

    ds_path = Path(dataset_id)
    if ds_path.is_file() and ds_path.suffix.lower() == ".parquet":
        ds = load_dataset("parquet", data_files=str(ds_path), split="train")
    elif ds_path.is_dir() and list(ds_path.rglob("*.parquet")):
        pq_files = sorted(str(p) for p in ds_path.rglob("*.parquet"))
        ds = load_dataset("parquet", data_files=pq_files, split="train")
    else:
        ds = load_dataset(dataset_id, split=split)
    records: list[dict[str, Any]] = []
    for idx, row in enumerate(ds):
        label = normalize_khmer_text(row.get("label") or row.get("text") or row.get("transcription") or "")
        img = row.get("image")
        if not label or img is None:
            continue
        records.append({"id": str(row.get("id", idx)), "image": img, "label": label})
        if max_samples > 0 and len(records) >= max_samples:
            break
    return records


def split_records(
    records: list[dict[str, Any]],
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    shuffled = list(records)
    random.Random(seed).shuffle(shuffled)
    n = len(shuffled)
    n_test = max(1, int(round(n * test_ratio)))
    n_val = max(1, int(round(n * val_ratio)))
    n_train = max(1, n - n_val - n_test)
    return (
        shuffled[:n_train],
        shuffled[n_train : n_train + n_val],
        shuffled[n_train + n_val :],
    )


def build_ocr_messages(image: Image.Image, target_text: str | None = None) -> list[dict[str, Any]]:
    msgs: list[dict[str, Any]] = [
        {"role": "system", "content": [{"type": "text", "text": OCR_SYSTEM_PROMPT}]},
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": OCR_USER_PROMPT},
            ],
        },
    ]
    if target_text is not None:
        msgs.append({"role": "assistant", "content": [{"type": "text", "text": target_text}]})
    return msgs


def prepare_training_tensors(
    processor: Any,
    image: Image.Image,
    label: str,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """Tokenize image + prompt + answer and mask prompt tokens with -100."""
    prompt_msgs = build_ocr_messages(image, target_text=None)
    full_msgs = build_ocr_messages(image, target_text=label)

    prompt_str = processor.apply_chat_template(prompt_msgs, tokenize=False, add_generation_prompt=True)
    full_str = processor.apply_chat_template(full_msgs, tokenize=False, add_generation_prompt=False)

    prompt_inputs = processor(text=[prompt_str], images=[image], return_tensors="pt")
    full_inputs = processor(text=[full_str], images=[image], return_tensors="pt")

    prompt_len = int(prompt_inputs["input_ids"].shape[1])
    labels = full_inputs["input_ids"].clone()
    labels[:, :prompt_len] = -100

    batch: dict[str, torch.Tensor] = {}
    for k, v in full_inputs.items():
        if isinstance(v, torch.Tensor):
            batch[k] = v.to(device)
    batch["labels"] = labels.to(device)
    return batch


@torch.inference_mode()
def evaluate_vlm_ocr(
    model: Any,
    processor: Any,
    records: list[dict[str, Any]],
    device: torch.device,
    max_side: int = 384,
    max_eval: int = 0,
    max_new_tokens: int = 64,
) -> tuple[dict[str, Any], list[dict[str, str]]]:
    model.eval()
    subset = records[:max_eval] if max_eval > 0 else records
    preds: list[str] = []
    refs: list[str] = []

    for rec in subset:
        img = prepare_rgb_crop(rec["image"], max_side=max_side)
        prompt_msgs = build_ocr_messages(img, target_text=None)
        prompt_str = processor.apply_chat_template(prompt_msgs, tokenize=False, add_generation_prompt=True)
        inputs = processor(text=[prompt_str], images=[img], return_tensors="pt")
        inputs = {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in inputs.items()}

        gen_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
        )
        prompt_len = inputs["input_ids"].shape[1]
        new_tokens = gen_ids[0, prompt_len:]
        raw_pred = processor.decode(new_tokens, skip_special_tokens=True)
        pred = normalize_khmer_text(raw_pred.splitlines()[0] if raw_pred.strip() else "")
        preds.append(pred)
        refs.append(normalize_khmer_text(rec["label"]))

    metrics = evaluate_ocr_predictions(preds, refs)
    samples = [{"reference": r, "prediction": p} for r, p in list(zip(refs, preds))[:15]]
    return metrics, samples


def main() -> None:
    ap = argparse.ArgumentParser(description="Fine-tune Qwen2.5-VL-3B-Instruct LoRA for Khmer OCR")
    ap.add_argument("--model-name", default="Qwen/Qwen2.5-VL-3B-Instruct", help="Pretrained VLM ID")
    ap.add_argument("--dataset", default=DEFAULT_HF_DATASET, help="Hugging Face Khmer OCR dataset ID")
    ap.add_argument("--split", default="train", help="Hugging Face split name")
    ap.add_argument("--local-dir", default="", help="Optional local OCR dir")
    ap.add_argument("--max-samples", type=int, default=0, help="Optional cap on total samples (0 = all)")
    ap.add_argument("--epochs", type=int, default=5, help="LoRA fine-tuning epochs (5-8 recommended for KhmerST)")
    ap.add_argument("--grad-accum", type=int, default=16, help="Gradient accumulation steps (batch_size=1)")
    ap.add_argument("--lr", type=float, default=2e-4, help="Peak AdamW learning rate with cosine decay")
    ap.add_argument("--lora-r", type=int, default=32, help="LoRA rank (32 recommended for Khmer script adaptation)")
    ap.add_argument("--max-side", type=int, default=672, help="Max image side in pixels (672 keeps wide Khmer signs sharp)")
    ap.add_argument("--init-adapter", default="", help="Optional Stage-1 LoRA adapter directory to continue fine-tuning from")
    ap.add_argument("--val-ratio", type=float, default=0.1)
    ap.add_argument("--test-ratio", type=float, default=0.1)
    ap.add_argument("--max-val-eval", type=int, default=120, help="Max val samples per epoch (0 = all)")
    ap.add_argument("--eval-zero-shot", action="store_true", help="Evaluate zero-shot before training")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-dir", default="runs/khmer_ocr_qwen_vl")
    ap.add_argument("--smoke-test", action="store_true", help="Run fast offline data/metric self-check")
    args = ap.parse_args()

    if args.smoke_test:
        dummy_img = Image.new("RGB", (180, 40), color=(240, 240, 240))
        resized = prepare_rgb_crop(dummy_img, max_side=args.max_side)
        msgs = build_ocr_messages(resized, target_text="ផ្លូវ ១៣២")
        m = evaluate_ocr_predictions(["ផ្លូវ ១៣២", "STREET 132"], ["ផ្លូវ ១៣២", "STREET 132"])
        print(f"[SMOKE OK] resized={resized.size} msgs={len(msgs)} metrics={m}")
        return

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    if not torch.cuda.is_available():
        raise RuntimeError("Qwen2.5-VL-3B-Instruct LoRA training requires a CUDA GPU (e.g. Google Colab T4).")
    device = torch.device("cuda")
    print(f"[INFO] Device: {torch.cuda.get_device_name(0)}")

    if args.local_dir:
        records = load_local_ocr_records(args.local_dir)
    else:
        print(f"[INFO] Loading Hugging Face dataset: {args.dataset} (split={args.split})")
        records = load_hf_records(args.dataset, split=args.split, max_samples=args.max_samples)

    train_recs, val_recs, test_recs = split_records(
        records, val_ratio=args.val_ratio, test_ratio=args.test_ratio, seed=args.seed
    )
    print(f"[INFO] Split -> train={len(train_recs)} | val={len(val_recs)} | test={len(test_recs)}")

    try:
        from peft import LoraConfig, PeftModel, get_peft_model
        from transformers import (
            AutoProcessor,
            Qwen2_5_VLForConditionalGeneration,
            get_cosine_schedule_with_warmup,
        )
    except ImportError as exc:
        raise RuntimeError(
            "Install required packages: pip install -U 'transformers>=4.49.0' peft accelerate qwen-vl-utils"
        ) from exc

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    best_dir = out_dir / "best_qwen_vl_ocr"

    use_bf16 = torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if use_bf16 else torch.float16
    dtype_name = "BF16" if use_bf16 else "FP16"
    max_pixels = max(28 * 28 * 256, min(28 * 28 * 768, int((args.max_side * args.max_side) * 0.65)))
    print(f"[INFO] Loading {args.model_name} ({dtype_name} + LoRA r={args.lora_r}, max_side={args.max_side})...")
    processor = AutoProcessor.from_pretrained(
        args.model_name,
        min_pixels=28 * 28 * 4,
        max_pixels=max_pixels,
    )
    base_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.model_name,
        torch_dtype=dtype,
        device_map="auto",
    )
    base_model.config.use_cache = False
    base_model.gradient_checkpointing_enable()
    base_model.enable_input_require_grads()

    if args.init_adapter:
        init_dir = Path(args.init_adapter)
        if not init_dir.is_dir():
            raise FileNotFoundError(f"Stage-1 LoRA adapter not found: {init_dir}")
        print(f"[INFO] Resuming LoRA adapter from Stage 1: {init_dir}")
        model = PeftModel.from_pretrained(base_model, str(init_dir), is_trainable=True)
    else:
        lora_cfg = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_r * 2,
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=[
                "q_proj", "k_proj", "v_proj", "o_proj",
                "gate_proj", "up_proj", "down_proj",
            ],
        )
        model = get_peft_model(base_model, lora_cfg)
    model.print_trainable_parameters()

    zero_shot_metrics = None
    if args.eval_zero_shot:
        print("[INFO] Running zero-shot baseline on validation subset...")
        zero_shot_metrics, _ = evaluate_vlm_ocr(
            model, processor, val_recs, device, max_side=args.max_side, max_eval=min(60, len(val_recs))
        )
        print(
            f"[ZERO-SHOT] val_CER={zero_shot_metrics['mean_cer']:.4f} | "
            f"val_WER={zero_shot_metrics['mean_wer']:.4f} | val_EM={zero_shot_metrics['exact_match_pct']:.2f}%"
        )

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    steps_per_epoch = max(1, (len(train_recs) + args.grad_accum - 1) // args.grad_accum)
    total_steps = max(1, steps_per_epoch * args.epochs)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=max(1, int(total_steps * 0.05)),
        num_training_steps=total_steps,
    )
    best_val_cer = float("inf")
    history: list[dict[str, Any]] = []
    rng = random.Random(args.seed)

    for epoch in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        model.train()
        model.config.use_cache = False
        order = list(range(len(train_recs)))
        rng.shuffle(order)

        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        steps = 0

        for idx, rec_idx in enumerate(order, start=1):
            rec = train_recs[rec_idx]
            img = prepare_rgb_crop(rec["image"], max_side=args.max_side)
            batch = prepare_training_tensors(processor, img, rec["label"], device)

            outputs = model(**batch)
            loss = outputs.loss / float(args.grad_accum)
            loss.backward()
            running_loss += float(outputs.loss.item())
            steps += 1

            if idx % args.grad_accum == 0 or idx == len(order):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

            if idx % 200 == 0:
                torch.cuda.empty_cache()

        train_loss = running_loss / max(1, steps)
        torch.cuda.empty_cache()
        gc.collect()

        # Re-enable cache briefly for fast validation generation
        model.config.use_cache = True
        val_metrics, _ = evaluate_vlm_ocr(
            model, processor, val_recs, device, max_side=args.max_side, max_eval=args.max_val_eval
        )
        model.config.use_cache = False
        dt = time.perf_counter() - t0

        row = {
            "epoch": epoch,
            "train_loss": round(train_loss, 4),
            "val_cer": val_metrics["mean_cer"],
            "val_wer": val_metrics["mean_wer"],
            "val_em": val_metrics["exact_match_pct"],
            "elapsed_sec": round(dt, 1),
        }
        history.append(row)
        print(
            f"Epoch {epoch:02d}/{args.epochs:02d} | loss={train_loss:.4f} | "
            f"val_CER={val_metrics['mean_cer']:.4f} | val_WER={val_metrics['mean_wer']:.4f} | "
            f"val_EM={val_metrics['exact_match_pct']:.2f}% ({dt:.1f}s)"
        )

        if val_metrics["mean_cer"] < best_val_cer:
            best_val_cer = val_metrics["mean_cer"]
            model.save_pretrained(str(best_dir))
            processor.save_pretrained(str(best_dir))

    # Final held-out test evaluation (reload best LoRA adapter)
    print(f"[INFO] Evaluating best LoRA checkpoint ({best_dir}) on full held-out test split...")
    if best_dir.is_dir():
        model = PeftModel.from_pretrained(base_model, str(best_dir), is_trainable=False)
    model.config.use_cache = True
    test_metrics, test_samples = evaluate_vlm_ocr(
        model, processor, test_recs, device, max_side=args.max_side, max_eval=0
    )

    summary = {
        "model_name": args.model_name,
        "dataset": args.local_dir or args.dataset,
        "epochs": args.epochs,
        "lora_r": args.lora_r,
        "lr": args.lr,
        "grad_accum": args.grad_accum,
        "split_sizes": {"train": len(train_recs), "val": len(val_recs), "test": len(test_recs)},
        "zero_shot_val_metrics": zero_shot_metrics,
        "best_val_cer": best_val_cer,
        "test_metrics": test_metrics,
        "test_samples_preview": test_samples,
        "history": history,
        "adapter_dir": str(best_dir),
    }
    metrics_path = out_dir / "metrics.json"
    metrics_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(
        f"\n[DONE] Best Val CER={best_val_cer:.4f} | "
        f"Test CER={test_metrics['mean_cer']:.4f} | Test WER={test_metrics['mean_wer']:.4f} | "
        f"Test Exact Match={test_metrics['exact_match_pct']:.2f}%"
    )
    print(f"Adapter saved: {best_dir}")
    print(f"Metrics saved: {metrics_path}")


if __name__ == "__main__":
    main()
