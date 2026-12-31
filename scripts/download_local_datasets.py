#!/usr/bin/env python3
"""Download & cache Hugging Face OCR datasets and Qwen2.5-1.5B-Instruct locally."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
from huggingface_hub import snapshot_download

ROOT = Path(__file__).resolve().parents[1]
DATASETS_DIR = ROOT / "datasets"

DATASETS = [
    ("SoyVitou/62k-images-khmer-printed-dataset", "khmer_printed_62k"),
    ("SoyVitou/KhmerST-Dataset-OCR-Cropped", "khmerst_ocr"),
]


def main() -> None:
    ap = argparse.ArgumentParser(description="Cache OCR datasets and base Q&A model locally.")
    ap.add_argument("--skip-qa-model", action="store_true", help="Skip pre-downloading Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--qa-model", default="Qwen/Qwen2.5-1.5B-Instruct", help="HF model ID to pre-download")
    args = ap.parse_args()

    token = os.environ.get("HF_TOKEN", "").strip() or None
    DATASETS_DIR.mkdir(parents=True, exist_ok=True)

    for repo_id, folder_name in DATASETS:
        local_dir = DATASETS_DIR / folder_name
        print(f"[SYNC] {repo_id} -> {local_dir} ...", flush=True)
        snapshot_download(
            repo_id=repo_id,
            repo_type="dataset",
            allow_patterns=["*.parquet"],
            local_dir=str(local_dir),
            token=token,
        )
        pqs = sorted(local_dir.rglob("*.parquet"))
        total_mb = sum(p.stat().st_size for p in pqs) / 1048576.0
        print(f"[READY] {folder_name}: {len(pqs)} parquet file(s), {total_mb:.1f} MB", flush=True)

    if not args.skip_qa_model:
        print(f"[CACHE MODEL] {args.qa_model} ...", flush=True)
        model_path = snapshot_download(repo_id=args.qa_model, repo_type="model", token=token)
        print(f"[READY] {args.qa_model} cached at {model_path}", flush=True)


if __name__ == "__main__":
    main()
