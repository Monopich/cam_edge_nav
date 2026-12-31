#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

PYTHON_BIN="${PYTHON_BIN:-$ROOT_DIR/.venv/bin/python}"
if [ ! -x "$PYTHON_BIN" ]; then
  echo "[ERROR] Virtual environment not found at $PYTHON_BIN"
  exit 1
fi

# Usage:
#   ./scripts/run_local_train.sh all                    # Stage 1 + Stage 2 KhmerCRNN + Qwen2.5-1.5B QA
#   ./scripts/run_local_train.sh ocr-pretrain           # Stage 1: 62k printed Khmer pre-training
#   ./scripts/run_local_train.sh ocr-finetune           # Stage 2: KhmerST fine-tuning + ONNX export
#   ./scripts/run_local_train.sh ocr-pretrain-finetune  # Stage 1 + Stage 2 sequentially
#   ./scripts/run_local_train.sh ocr-vlm                # Optional: Qwen2.5-VL-3B-Instruct LoRA OCR
#   ./scripts/run_local_train.sh qa-qwen                # Grounded Bilingual Q&A (Qwen2.5-1.5B-Instruct LoRA)

MODE="${1:-all}"
PRETRAIN_DATASET="${PRETRAIN_DATASET:-$ROOT_DIR/datasets/khmer_printed_62k}"
OCR_DATASET="${OCR_DATASET:-$ROOT_DIR/datasets/khmerst_ocr}"
QA_JSONL="${QA_JSONL:-$ROOT_DIR/data/qa_bilingual_400.jsonl}"
OUT_ROOT="${OUT_ROOT:-$ROOT_DIR/runs/local_models}"
PRETRAIN_CKPT="${PRETRAIN_CKPT:-$OUT_ROOT/khmer_ocr_pretrain_62k_resnet_se/best_khmer_crnn.pt}"
WORKERS="${WORKERS:-8}"

export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
mkdir -p "$OUT_ROOT"

run_ocr_pretrain() {
  echo "=== Stage 1: Pre-training KhmerCRNN-CTC (ResNet-SE RGB 64x512) on $PRETRAIN_DATASET ==="
  "$PYTHON_BIN" scripts/train_khmer_ocr.py \
    --dataset "$PRETRAIN_DATASET" \
    --backbone resnet_se \
    --in-channels 3 \
    --img-h 64 \
    --max-w 512 \
    --hidden-size 320 \
    --epochs 25 \
    --batch-size 128 \
    --grad-accum 1 \
    --lr 1.5e-3 \
    --ema-decay 0.995 \
    --beam-width 10 \
    --workers "$WORKERS" \
    --out-dir "$OUT_ROOT/khmer_ocr_pretrain_62k_resnet_se"
}

run_ocr_finetune() {
  echo "=== Stage 2: Fine-tuning KhmerCRNN-CTC on $OCR_DATASET (init-from=$PRETRAIN_CKPT) ==="
  "$PYTHON_BIN" scripts/train_khmer_ocr.py \
    --dataset "$OCR_DATASET" \
    --init-from "$PRETRAIN_CKPT" \
    --epochs 80 \
    --batch-size 64 \
    --grad-accum 1 \
    --lr 6e-4 \
    --backbone-lr-mult 0.35 \
    --ema-decay 0.995 \
    --beam-width 10 \
    --workers "$WORKERS" \
    --export-onnx \
    --out-dir "$OUT_ROOT/khmer_ocr_crnn_finetuned_v2"
}

run_ocr_vlm() {
  echo "=== Optional Stage 3C: Fine-tuning Qwen2.5-VL-3B-Instruct LoRA on $OCR_DATASET ==="
  "$PYTHON_BIN" scripts/train_khmer_ocr_vlm.py \
    --model-name Qwen/Qwen2.5-VL-3B-Instruct \
    --dataset "$OCR_DATASET" \
    --epochs 3 \
    --grad-accum 16 \
    --lr 2e-4 \
    --lora-r 16 \
    --max-side 384 \
    --eval-zero-shot \
    --out-dir "$OUT_ROOT/khmer_ocr_qwen_vl"
}

run_qa_qwen() {
  echo "=== Stage 4: Fine-tuning Qwen2.5-1.5B-Instruct LoRA on $QA_JSONL ==="
  "$PYTHON_BIN" scripts/train_qa_model.py \
    --arch qwen-qlora \
    --model-name Qwen/Qwen2.5-1.5B-Instruct \
    --data-jsonl "$QA_JSONL" \
    --epochs 5 \
    --batch-size 4 \
    --grad-accum 4 \
    --max-len 256 \
    --lr 2e-4 \
    --lora-r 16 \
    --out-dir "$OUT_ROOT/bilingual_qa_qwen"
}

case "$MODE" in
  ocr-pretrain)
    run_ocr_pretrain
    ;;
  ocr-finetune)
    run_ocr_finetune
    ;;
  ocr-pretrain-finetune)
    run_ocr_pretrain
    run_ocr_finetune
    ;;
  ocr-vlm)
    run_ocr_vlm
    ;;
  qa-qwen)
    run_qa_qwen
    ;;
  all)
    run_ocr_pretrain
    run_ocr_finetune
    run_qa_qwen
    ;;
  *)
    echo "Unknown mode: $MODE"
    echo "Valid modes: ocr-pretrain | ocr-finetune | ocr-pretrain-finetune | ocr-vlm | qa-qwen | all"
    exit 1
    ;;
esac

echo "[DONE] Outputs saved in: $OUT_ROOT"
