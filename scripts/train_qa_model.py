#!/usr/bin/env python3
"""Train and evaluate a grounded bilingual (Khmer + English) Q&A model.

Replaces rule-based regex intent routing with a real fine-tuned neural model:
  - ``--arch qwen-qlora``: Qwen/Qwen2.5-1.5B-Instruct + LoRA / 4-bit QLoRA (Colab / Kaggle GPU)
  - ``--arch mt5``       : google/mt5-small (or mt5-base) Seq2Seq fine-tuning

Examples:
  1) Train Qwen2.5-1.5B-Instruct QLoRA on Colab / Kaggle T4 GPU:
       python scripts/train_qa_model.py --arch qwen-qlora --use-4bit --epochs 5 --batch-size 4

  2) Train mT5-small on your own annotated Khmer/English Q&A JSONL dataset:
       python scripts/train_qa_model.py --arch mt5 --data-jsonl data/my_thesis_qa.jsonl --epochs 8

  3) Fast offline smoke test on CPU (tiny T5 architecture, zero downloads):
       python scripts/train_qa_model.py --smoke-test
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import sys
import time
from typing import Any

import torch
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.khmer_ocr_dataset import normalize_khmer_text
from src.qa_model import (
    evaluate_qa_predictions,
    format_chat_messages,
    format_grounded_qa_input,
    generate_starter_qa_dataset,
    load_qa_jsonl,
    save_qa_jsonl,
)

DEFAULT_STARTER_DATA = ROOT / "data" / "qa_bilingual_starter.jsonl"


def detect_device() -> tuple[torch.device, str]:
    if torch.cuda.is_available():
        return torch.device("cuda"), torch.cuda.get_device_name(0)
    return torch.device("cpu"), "CPU"


class Seq2SeqQADataset(Dataset):
    def __init__(self, records: list[dict[str, Any]], tokenizer: Any, max_in: int = 384, max_out: int = 128) -> None:
        self.records = records
        self.tokenizer = tokenizer
        self.max_in = max_in
        self.max_out = max_out

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        rec = self.records[idx]
        inp_text = format_grounded_qa_input(
            question=rec.get("question", ""),
            lang=rec.get("lang", "km"),
            detections=rec.get("detections"),
            ocr_text=rec.get("ocr_text", ""),
            route_context=rec.get("route_context"),
        )
        tgt_text = normalize_khmer_text(rec.get("answer", ""))
        enc = self.tokenizer(
            inp_text,
            truncation=True,
            max_length=self.max_in,
            padding="max_length",
            return_tensors="pt",
        )
        dec = self.tokenizer(
            text_target=tgt_text,
            truncation=True,
            max_length=self.max_out,
            padding="max_length",
            return_tensors="pt",
        )
        labels = dec["input_ids"].squeeze(0)
        labels[labels == self.tokenizer.pad_token_id] = -100
        return {
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "labels": labels,
        }


class CausalQADataset(Dataset):
    """Masks prompt tokens with -100 so loss is computed ONLY on the assistant answer."""

    def __init__(self, records: list[dict[str, Any]], tokenizer: Any, max_len: int = 512) -> None:
        self.records = records
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        rec = self.records[idx]
        prompt_msgs = format_chat_messages(rec, include_answer=False)
        full_msgs = format_chat_messages(rec, include_answer=True)

        prompt_str = self.tokenizer.apply_chat_template(prompt_msgs, tokenize=False, add_generation_prompt=True)
        full_str = self.tokenizer.apply_chat_template(full_msgs, tokenize=False, add_generation_prompt=False)

        prompt_ids = self.tokenizer(prompt_str, add_special_tokens=False)["input_ids"]
        full_enc = self.tokenizer(
            full_str,
            truncation=True,
            max_length=self.max_len,
            padding="max_length",
            add_special_tokens=False,
            return_tensors="pt",
        )
        input_ids = full_enc["input_ids"].squeeze(0)
        attention_mask = full_enc["attention_mask"].squeeze(0)
        labels = input_ids.clone()

        # Ignore prompt tokens and padding tokens in loss
        prompt_len = min(len(prompt_ids), self.max_len)
        labels[:prompt_len] = -100
        labels[attention_mask == 0] = -100
        return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}


def run_offline_smoke_test(
    train_recs: list[dict[str, Any]],
    test_recs: list[dict[str, Any]],
    out_dir: Path,
    device: torch.device,
) -> dict[str, Any]:
    """Offline tiny byte-level T5 training + generation test (verifies end-to-end pipeline)."""
    from transformers import T5Config, T5ForConditionalGeneration

    # Byte-level vocab: 0=pad, 1=eos, 2..257 = raw UTF-8 bytes
    PAD_ID, EOS_ID = 0, 1

    def encode_bytes(text: str, max_len: int) -> list[int]:
        raw = [b + 2 for b in text.encode("utf-8")[: max_len - 1]] + [EOS_ID]
        return raw + [PAD_ID] * (max_len - len(raw))

    def decode_bytes(ids: list[int]) -> str:
        buf = bytearray()
        for tok in ids:
            if tok == EOS_ID:
                break
            if tok >= 2:
                buf.append(min(255, tok - 2))
        return buf.decode("utf-8", errors="ignore")

    cfg = T5Config(
        vocab_size=260,
        d_model=64,
        d_kv=16,
        d_ff=128,
        num_layers=1,
        num_decoder_layers=1,
        num_heads=2,
        pad_token_id=PAD_ID,
        eos_token_id=EOS_ID,
        decoder_start_token_id=PAD_ID,
    )
    model = T5ForConditionalGeneration(cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)

    t0 = time.time()
    history: list[dict[str, Any]] = []
    for epoch in range(1, 3):
        model.train()
        total_loss = 0.0
        for rec in train_recs[:16]:
            inp_str = format_grounded_qa_input(
                rec["question"], rec["lang"], rec.get("detections"), rec.get("ocr_text", ""), rec.get("route_context")
            )
            inp_ids = torch.tensor([encode_bytes(inp_str, 160)], dtype=torch.long, device=device)
            tgt_ids = torch.tensor([encode_bytes(rec["answer"], 96)], dtype=torch.long, device=device)
            tgt_ids[tgt_ids == PAD_ID] = -100
            optimizer.zero_grad(set_to_none=True)
            out = model(input_ids=inp_ids, labels=tgt_ids)
            out.loss.backward()
            optimizer.step()
            total_loss += float(out.loss.item())
        avg_loss = round(total_loss / max(1, min(16, len(train_recs))), 4)
        history.append({"epoch": epoch, "train_loss": avg_loss})
        print(f"[smoke-test] Epoch {epoch}/2 | loss={avg_loss:.4f}")

    model.eval()
    preds, refs, langs = [], [], []
    with torch.inference_mode():
        for rec in test_recs[:6]:
            inp_str = format_grounded_qa_input(
                rec["question"], rec["lang"], rec.get("detections"), rec.get("ocr_text", ""), rec.get("route_context")
            )
            inp_ids = torch.tensor([encode_bytes(inp_str, 160)], dtype=torch.long, device=device)
            gen = model.generate(input_ids=inp_ids, max_new_tokens=32)
            preds.append(decode_bytes(gen[0].tolist()))
            refs.append(rec["answer"])
            langs.append(rec["lang"])

    metrics = evaluate_qa_predictions(preds, refs, langs)
    model.save_pretrained(str(out_dir / "smoke_t5"))
    return {
        "arch": "smoke-tiny-t5",
        "elapsed_sec": round(time.time() - t0, 2),
        "history": history,
        "test_metrics": metrics,
        "checkpoint": str(out_dir / "smoke_t5"),
    }


def train_mt5(
    train_recs: list[dict[str, Any]],
    val_recs: list[dict[str, Any]],
    test_recs: list[dict[str, Any]],
    args: argparse.Namespace,
    out_dir: Path,
    device: torch.device,
) -> dict[str, Any]:
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, get_cosine_schedule_with_warmup

    model_name = args.model_name or "google/mt5-small"
    print(f"Loading Seq2Seq model: {model_name}")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name).to(device)

    train_ds = Seq2SeqQADataset(train_recs, tokenizer, max_in=args.max_len, max_out=args.max_new_tokens)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total_steps = max(1, len(train_loader) * args.epochs)
    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=max(1, total_steps // 10), num_training_steps=total_steps)

    history: list[dict[str, Any]] = []
    best_rouge = -1.0
    best_dir = out_dir / "best_mt5_qa"
    t0 = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        for step, batch in enumerate(train_loader, 1):
            optimizer.zero_grad(set_to_none=True)
            out = model(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
                labels=batch["labels"].to(device),
            )
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            running_loss += float(out.loss.item())

        avg_loss = round(running_loss / max(1, len(train_loader)), 4)

        # Validation generation
        model.eval()
        val_preds, val_refs, val_langs = [], [], []
        with torch.inference_mode():
            for rec in val_recs[: args.eval_limit]:
                inp = format_grounded_qa_input(
                    rec["question"], rec["lang"], rec.get("detections"), rec.get("ocr_text", ""), rec.get("route_context")
                )
                toks = tokenizer(inp, return_tensors="pt", truncation=True, max_length=args.max_len).to(device)
                gen = model.generate(**toks, max_new_tokens=args.max_new_tokens, num_beams=2)
                val_preds.append(normalize_khmer_text(tokenizer.decode(gen[0], skip_special_tokens=True)))
                val_refs.append(rec["answer"])
                val_langs.append(rec["lang"])

        val_metrics = evaluate_qa_predictions(val_preds, val_refs, val_langs)
        val_rouge = val_metrics["mean_char_rouge_l"] or 0.0
        history.append({"epoch": epoch, "train_loss": avg_loss, **val_metrics})
        print(
            f"Epoch {epoch:02d}/{args.epochs:02d} | loss={avg_loss:.4f} | "
            f"val_ROUGE-L={val_rouge:.4f} | val_LangAcc={val_metrics['language_accuracy_pct']}%"
        )

        if val_rouge >= best_rouge:
            best_rouge = val_rouge
            best_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(str(best_dir))
            tokenizer.save_pretrained(str(best_dir))
            (best_dir / "qa_model_meta.json").write_text(
                json.dumps({"arch": "mt5", "base_model": model_name, "epoch": epoch}, indent=2),
                encoding="utf-8",
            )

    # Test evaluation on best checkpoint
    best_model = AutoModelForSeq2SeqLM.from_pretrained(str(best_dir)).to(device).eval()
    test_preds, test_refs, test_langs = [], [], []
    with torch.inference_mode():
        for rec in test_recs[: args.eval_limit]:
            inp = format_grounded_qa_input(
                rec["question"], rec["lang"], rec.get("detections"), rec.get("ocr_text", ""), rec.get("route_context")
            )
            toks = tokenizer(inp, return_tensors="pt", truncation=True, max_length=args.max_len).to(device)
            gen = best_model.generate(**toks, max_new_tokens=args.max_new_tokens, num_beams=2)
            test_preds.append(normalize_khmer_text(tokenizer.decode(gen[0], skip_special_tokens=True)))
            test_refs.append(rec["answer"])
            test_langs.append(rec["lang"])

    test_metrics = evaluate_qa_predictions(test_preds, test_refs, test_langs)
    samples = [
        {"lang": l, "question": r["question"], "reference": ref, "prediction": p}
        for r, ref, p, l in list(zip(test_recs, test_refs, test_preds, test_langs))[:12]
    ]
    return {
        "arch": "mt5",
        "base_model": model_name,
        "elapsed_sec": round(time.time() - t0, 2),
        "best_val_rouge_l": best_rouge,
        "test_metrics": test_metrics,
        "checkpoint": str(best_dir),
        "history": history,
        "test_samples_preview": samples,
    }


def train_qwen_qlora(
    train_recs: list[dict[str, Any]],
    val_recs: list[dict[str, Any]],
    test_recs: list[dict[str, Any]],
    args: argparse.Namespace,
    out_dir: Path,
    device: torch.device,
) -> dict[str, Any]:
    try:
        from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training
    except ImportError as exc:
        raise RuntimeError("Install PEFT for LoRA/QLoRA training: pip install peft accelerate bitsandbytes") from exc

    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, get_cosine_schedule_with_warmup

    model_name = args.model_name or "Qwen/Qwen2.5-1.5B-Instruct"
    print(f"Loading Causal LM: {model_name} (4-bit QLoRA={args.use_4bit})")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    load_kwargs: dict[str, Any] = {}
    if args.use_4bit and device.type == "cuda":
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16,
        )
        load_kwargs["device_map"] = "auto"
    else:
        load_kwargs["torch_dtype"] = torch.float16 if device.type == "cuda" else torch.float32
        if device.type == "cuda":
            load_kwargs["device_map"] = "auto"

    base_model = AutoModelForCausalLM.from_pretrained(model_name, **load_kwargs)
    if args.use_4bit and device.type == "cuda":
        base_model = prepare_model_for_kbit_training(base_model)
    elif device.type != "cuda":
        base_model.to(device)
    else:
        base_model.gradient_checkpointing_enable()
        base_model.enable_input_require_grads()
        base_model.config.use_cache = False

    lora_cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=args.lora_r,
        lora_alpha=args.lora_r * 2,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(base_model, lora_cfg)
    model.print_trainable_parameters()

    train_ds = CausalQADataset(train_recs, tokenizer, max_len=args.max_len)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total_steps = max(1, (len(train_loader) // max(1, args.grad_accum)) * args.epochs)
    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=max(1, total_steps // 10), num_training_steps=total_steps)

    history: list[dict[str, Any]] = []
    best_rouge = -1.0
    best_dir = out_dir / "best_qwen_qlora_qa"
    t0 = time.time()

    def _generate_answers(eval_records: list[dict[str, Any]]) -> tuple[list[str], list[str], list[str]]:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        model.eval()
        preds, refs, langs = [], [], []
        with torch.inference_mode():
            for rec in eval_records[: args.eval_limit]:
                msgs = format_chat_messages(rec, include_answer=False)
                prompt = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
                toks = tokenizer(prompt, return_tensors="pt").to(model.device)
                gen = model.generate(
                    **toks,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=False,
                    pad_token_id=tokenizer.eos_token_id,
                )
                ans_ids = gen[0][toks["input_ids"].shape[1] :]
                preds.append(normalize_khmer_text(tokenizer.decode(ans_ids, skip_special_tokens=True)))
                refs.append(rec["answer"])
                langs.append(rec["lang"])
        return preds, refs, langs

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        optimizer.zero_grad(set_to_none=True)

        for step, batch in enumerate(train_loader, 1):
            out = model(
                input_ids=batch["input_ids"].to(model.device),
                attention_mask=batch["attention_mask"].to(model.device),
                labels=batch["labels"].to(model.device),
            )
            loss = out.loss / max(1, args.grad_accum)
            loss.backward()
            running_loss += float(out.loss.item())

            if step % args.grad_accum == 0 or step == len(train_loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

        avg_loss = round(running_loss / max(1, len(train_loader)), 4)
        val_preds, val_refs, val_langs = _generate_answers(val_recs)
        val_metrics = evaluate_qa_predictions(val_preds, val_refs, val_langs)
        val_rouge = val_metrics["mean_char_rouge_l"] or 0.0
        history.append({"epoch": epoch, "train_loss": avg_loss, **val_metrics})
        print(
            f"Epoch {epoch:02d}/{args.epochs:02d} | loss={avg_loss:.4f} | "
            f"val_ROUGE-L={val_rouge:.4f} | val_LangAcc={val_metrics['language_accuracy_pct']}%"
        )

        if val_rouge >= best_rouge:
            best_rouge = val_rouge
            best_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(str(best_dir))
            tokenizer.save_pretrained(str(best_dir))
            (best_dir / "qa_model_meta.json").write_text(
                json.dumps({"arch": "qwen-qlora", "base_model": model_name, "epoch": epoch}, indent=2),
                encoding="utf-8",
            )

    test_preds, test_refs, test_langs = _generate_answers(test_recs)
    test_metrics = evaluate_qa_predictions(test_preds, test_refs, test_langs)
    samples = [
        {"lang": l, "question": r["question"], "reference": ref, "prediction": p}
        for r, ref, p, l in list(zip(test_recs, test_refs, test_preds, test_langs))[:12]
    ]
    return {
        "arch": "qwen-qlora",
        "base_model": model_name,
        "elapsed_sec": round(time.time() - t0, 2),
        "best_val_rouge_l": best_rouge,
        "test_metrics": test_metrics,
        "checkpoint": str(best_dir),
        "history": history,
        "test_samples_preview": samples,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Train grounded bilingual (Khmer + English) Scene Q&A model")
    ap.add_argument("--arch", choices=["qwen-qlora", "mt5"], default="qwen-qlora", help="Model architecture")
    ap.add_argument("--model-name", default="", help="Override Hugging Face model ID")
    ap.add_argument("--data-jsonl", default="", help="Path to annotated Q&A JSONL dataset")
    ap.add_argument("--starter-size", type=int, default=400, help="Starter dataset size if --data-jsonl is omitted")
    ap.add_argument("--epochs", type=int, default=5, help="Training epochs")
    ap.add_argument("--batch-size", type=int, default=4, help="Per-step batch size")
    ap.add_argument("--grad-accum", type=int, default=4, help="Gradient accumulation steps (for qwen-qlora)")
    ap.add_argument("--lr", type=float, default=2e-4, help="Learning rate (2e-4 for LoRA, 3e-4 for mT5)")
    ap.add_argument("--lora-r", type=int, default=16, help="LoRA rank for qwen-qlora")
    ap.add_argument("--use-4bit", action="store_true", help="Enable 4-bit NF4 QLoRA (recommended on T4/P100)")
    ap.add_argument("--max-len", type=int, default=384, help="Max input token length")
    ap.add_argument("--max-new-tokens", type=int, default=96, help="Max generated answer tokens")
    ap.add_argument("--eval-limit", type=int, default=40, help="Max val/test samples to decode per eval")
    ap.add_argument("--seed", type=int, default=42, help="Random seed")
    ap.add_argument("--out-dir", default=str(ROOT / "runs" / "bilingual_qa_model"), help="Output directory")
    ap.add_argument("--smoke-test", action="store_true", help="Run fast offline tiny-T5 smoke test on CPU")
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device, hw_name = detect_device()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.data_jsonl:
        data_path = Path(args.data_jsonl)
        records = load_qa_jsonl(data_path)
        source_name = str(data_path)
    else:
        records = generate_starter_qa_dataset(num_examples=args.starter_size, seed=args.seed)
        save_qa_jsonl(records, DEFAULT_STARTER_DATA)
        source_name = str(DEFAULT_STARTER_DATA)
        print(f"[INFO] Generated {len(records)} bilingual Cambodia Q&A starter pairs -> {DEFAULT_STARTER_DATA}")

    rng = random.Random(args.seed)
    rng.shuffle(records)
    n = len(records)
    n_test = max(2, int(round(n * 0.1)))
    n_val = max(2, int(round(n * 0.1)))
    train_recs = records[: n - n_val - n_test]
    val_recs = records[n - n_val - n_test : n - n_test]
    test_recs = records[n - n_test :]

    print(
        f"Hardware: {hw_name} | arch={args.arch} | dataset={source_name} | "
        f"train={len(train_recs)} val={len(val_recs)} test={len(test_recs)}"
    )

    if args.smoke_test:
        result = run_offline_smoke_test(train_recs, test_recs, out_dir, device)
    elif args.arch == "mt5":
        result = train_mt5(train_recs, val_recs, test_recs, args, out_dir, device)
    else:
        result = train_qwen_qlora(train_recs, val_recs, test_recs, args, out_dir, device)

    report = {
        "hardware": hw_name,
        "source": source_name,
        "train_samples": len(train_recs),
        "val_samples": len(val_recs),
        "test_samples": len(test_recs),
        **result,
    }
    report_path = out_dir / "metrics.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[DONE] Q&A Training complete -> {report['checkpoint']}")
    print(f"Test metrics: {report['test_metrics']}")
    print(f"Metrics saved to: {report_path}")


if __name__ == "__main__":
    main()
