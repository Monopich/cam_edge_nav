#!/usr/bin/env python3
"""Prepare Khmer OCR dataset (KhmerST) lexicon and evaluate LLM/VLM Khmer banner recognition.

Examples:
  1) Build KhmerST lexicon from Hugging Face (SoyVitou/KhmerST-Dataset-OCR-Cropped):
       .venv\\Scripts\\python.exe scripts\\prepare_khmer_ocr_dataset.py --build-lexicon

  2) Build lexicon from a local Khmer OCR folder (images + labels.csv or labels.jsonl):
       .venv\\Scripts\\python.exe scripts\\prepare_khmer_ocr_dataset.py --local-dir data\\my_khmer_banners --build-lexicon

  3) Benchmark LLM/VLM Khmer OCR accuracy (CER) on KhmerST samples:
       .venv\\Scripts\\python.exe scripts\\prepare_khmer_ocr_dataset.py --eval-llm --limit 25
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.khmer_banner_qa import build_grounded_vlm_prompt, parse_vlm_qa_response
from src.khmer_ocr_dataset import (
    DEFAULT_HF_DATASET,
    DEFAULT_LEXICON_PATH,
    build_lexicon_from_labels,
    compute_cer,
    load_lexicon,
    load_local_ocr_records,
    normalize_khmer_text,
    retrieve_similar_khmer_phrases,
    save_lexicon,
)


def _load_env(path: Path) -> None:
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k, v = k.strip(), v.strip().strip('"').strip("'")
        if k and v and k not in os.environ:
            os.environ[k] = v


def load_hf_khmer_dataset(dataset_id: str, split: str = "train", max_samples: int | None = None) -> list[dict[str, Any]]:
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError(
            "Missing Hugging Face `datasets` library. Install it with: .venv\\Scripts\\pip install datasets"
        ) from exc

    ds = load_dataset(dataset_id, split=split)
    out: list[dict[str, Any]] = []
    for idx, row in enumerate(ds):
        label = normalize_khmer_text(row.get("label") or row.get("text") or row.get("transcription") or "")
        if not label:
            continue
        out.append({"id": str(row.get("id", idx)), "image": row.get("image"), "label": label})
        if max_samples and len(out) >= max_samples:
            break
    return out


def call_vlm_on_jpeg(jpeg_bytes: bytes, prompt: str) -> str:
    import httpx

    b64 = base64.b64encode(jpeg_bytes).decode("ascii")
    gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
    openai_compat_url = os.getenv("OPENAI_COMPAT_BASE_URL", "").strip()

    if gemini_key:
        model_name = os.getenv("GEMINI_VLM_MODEL", "gemini-2.5-flash").strip() or "gemini-2.5-flash"
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent?key={gemini_key}"
        payload = {
            "contents": [{
                "parts": [
                    {"text": prompt},
                    {"inline_data": {"mime_type": "image/jpeg", "data": b64}},
                ]
            }],
            "generationConfig": {"temperature": 0.1, "maxOutputTokens": 200},
        }
        r = httpx.post(url, json=payload, timeout=20.0)
        r.raise_for_status()
        cands = r.json().get("candidates") or []
        parts = ((cands[0].get("content") or {}).get("parts") or []) if cands else []
        return " ".join(p.get("text", "").strip() for p in parts if p.get("text")).strip()

    if openai_compat_url:
        base = openai_compat_url.rstrip("/")
        vlm_model = os.getenv("VLM_MODEL", "qwen2.5vl:7b").strip()
        headers = {"Content-Type": "application/json"}
        compat_key = os.getenv("OPENAI_COMPAT_API_KEY", "").strip()
        if compat_key:
            headers["Authorization"] = f"Bearer {compat_key}"
        payload = {
            "model": vlm_model,
            "temperature": 0.1,
            "max_tokens": 200,
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                ],
            }],
        }
        r = httpx.post(f"{base}/chat/completions", json=payload, headers=headers, timeout=30.0)
        r.raise_for_status()
        choices = r.json().get("choices") or []
        return (((choices[0].get("message") or {}).get("content")) or "").strip() if choices else ""

    raise RuntimeError("Set GEMINI_API_KEY or OPENAI_COMPAT_BASE_URL in .env to run --eval-llm.")


def _to_jpeg_bytes(record: dict[str, Any]) -> bytes:
    from PIL import Image

    img = record.get("image")
    if img is None and record.get("image_path"):
        img = Image.open(record["image_path"]).convert("RGB")
    if img is None:
        return b""
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=90)
    return buf.getvalue()


def main() -> None:
    _load_env(ROOT / ".env")
    ap = argparse.ArgumentParser(description="Build KhmerST OCR lexicon and evaluate LLM Khmer banner recognition")
    ap.add_argument("--dataset", default=DEFAULT_HF_DATASET, help="Hugging Face Khmer OCR dataset ID")
    ap.add_argument("--split", default="train", help="Dataset split")
    ap.add_argument("--local-dir", default="", help="Optional local dataset dir containing labels.csv or labels.jsonl")
    ap.add_argument("--build-lexicon", action="store_true", help="Build data/khmer_ocr_lexicon.json from the dataset")
    ap.add_argument("--save-samples", type=int, default=0, help="Save N sample images + labels.jsonl to data/khmerst_samples")
    ap.add_argument("--eval-llm", action="store_true", help="Benchmark LLM/VLM Khmer CER on dataset samples")
    ap.add_argument("--limit", type=int, default=20, help="Number of images to evaluate with --eval-llm")
    ap.add_argument("--out", default=str(ROOT / "runs" / "khmer_ocr_llm_eval.json"), help="Evaluation JSON report path")
    args = ap.parse_args()

    if not args.build_lexicon and not args.eval_llm and args.save_samples <= 0:
        ap.print_help()
        return

    if args.local_dir:
        records = load_local_ocr_records(Path(args.local_dir))
        source_name = str(args.local_dir)
    else:
        max_n = None if args.build_lexicon else max(args.limit, args.save_samples, 20)
        records = load_hf_khmer_dataset(args.dataset, split=args.split, max_samples=max_n)
        source_name = args.dataset

    print(f"Loaded {len(records)} Khmer OCR records from {source_name}")

    if args.build_lexicon:
        lex = build_lexicon_from_labels([r["label"] for r in records], source_name=source_name)
        saved = save_lexicon(lex, DEFAULT_LEXICON_PATH)
        print(f"[OK] Saved Khmer OCR lexicon ({lex['unique_phrases']} unique phrases) to {saved}")

    if args.save_samples > 0:
        sample_dir = ROOT / "data" / "khmerst_samples"
        sample_dir.mkdir(parents=True, exist_ok=True)
        lines = []
        for idx, rec in enumerate(records[: args.save_samples]):
            jpg = _to_jpeg_bytes(rec)
            if not jpg:
                continue
            fname = f"sample_{idx:03d}.jpg"
            (sample_dir / fname).write_bytes(jpg)
            lines.append(json.dumps({"filename": fname, "label": rec["label"]}, ensure_ascii=False))
        (sample_dir / "labels.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"[OK] Saved {len(lines)} sample banner images to {sample_dir}")

    if args.eval_llm:
        lexicon = load_lexicon(DEFAULT_LEXICON_PATH)
        eval_rows = []
        cers = []
        latencies_ms = []
        exact_matches = 0

        for rec in records[: args.limit]:
            jpg = _to_jpeg_bytes(rec)
            if not jpg:
                continue
            ref = rec["label"]
            hints = retrieve_similar_khmer_phrases(ref[:4], lexicon=lexicon, top_k=4)
            prompt = build_grounded_vlm_prompt(
                question="Read the exact Khmer/English text on this street banner or signboard.",
                lang="km",
                dataset_hints=hints,
            )
            t0 = time.perf_counter()
            raw = call_vlm_on_jpeg(jpg, prompt)
            ms = round((time.perf_counter() - t0) * 1000.0, 1)
            parsed = parse_vlm_qa_response(raw, lang="km")
            pred = (
                parsed["banners"][0].get("text_km")
                if parsed["banners"] and parsed["banners"][0].get("text_km")
                else parsed["answer"]
            )
            cer = compute_cer(pred, ref)
            is_exact = normalize_khmer_text(pred) == normalize_khmer_text(ref)
            if is_exact:
                exact_matches += 1
            cers.append(cer)
            latencies_ms.append(ms)
            eval_rows.append({"ref": ref, "pred": pred, "cer": cer, "exact": is_exact, "latency_ms": ms})
            print(f"  REF: {ref}  |  PRED: {pred}  |  CER={cer:.3f} ({ms:.0f} ms)")

        n = len(eval_rows)
        summary = {
            "dataset": source_name,
            "samples": n,
            "mean_cer": round(sum(cers) / n, 4) if n else None,
            "exact_match_pct": round((exact_matches / n) * 100.0, 2) if n else 0.0,
            "mean_latency_ms": round(sum(latencies_ms) / n, 1) if n else None,
            "results": eval_rows,
        }
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        print(
            f"\n[DONE] Evaluated {n} KhmerST images -> Mean CER: {summary['mean_cer']}, "
            f"Exact Match: {summary['exact_match_pct']}%, Mean Latency: {summary['mean_latency_ms']} ms"
        )
        print(f"Report saved to {out_path}")


if __name__ == "__main__":
    main()
