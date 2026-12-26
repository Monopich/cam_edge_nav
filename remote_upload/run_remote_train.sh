#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

if [ -f ".venv_remote/bin/activate" ]; then
  source .venv_remote/bin/activate
fi

# Usage:
#   ./run_remote_train.sh ocr-pretrain-finetune  # Stage 1: pre-train 62k printed -> Stage 2: fine-tune on KhmerST/WildKhmerST
#   ./run_remote_train.sh ocr-pretrain           # Stage 1 only: pre-train on SoyVitou/62k-images-khmer-printed-dataset
#   ./run_remote_train.sh ocr-finetune           # Stage 2 only: fine-tune from pretrained checkpoint on OCR_DATASET
#   ./run_remote_train.sh ocr-crnn               # Train KhmerCRNN-CTC directly on OCR_DATASET (from scratch)
#   ./run_remote_train.sh ocr-vlm                # Fine-tune Qwen2.5-VL-3B LoRA on OCR_DATASET
#   ./run_remote_train.sh qa-qwen                # Fine-tune Qwen2.5-1.5B-Instruct LoRA on uploaded QA JSONL
#   ./run_remote_train.sh qa-mt5                 # Fine-tune google/mt5-small on uploaded QA JSONL
#   ./run_remote_train.sh all                    # Run ocr-pretrain-finetune + qa-qwen sequentially
#
# Optional overrides:
#   OCR_DATASET=KrorngAI/WildKhmerST-Cropped ./run_remote_train.sh ocr-pretrain-finetune
#   PRETRAIN_DATASET=SoyVitou/62k-images-khmer-printed-dataset ./run_remote_train.sh ocr-pretrain-finetune
#   OUT_ROOT=runs/remote_models ./run_remote_train.sh all

MODE="${1:-all}"
PRETRAIN_DATASET="${PRETRAIN_DATASET:-SoyVitou/62k-images-khmer-printed-dataset}"
OCR_DATASET="${OCR_DATASET:-datasets/khmerst_ocr/data/train-00000-of-00001.parquet}"
QA_JSONL="${QA_JSONL:-datasets/qa_bilingual_400.jsonl}"
OUT_ROOT="${OUT_ROOT:-runs/remote_models}"
PRETRAIN_CKPT="${PRETRAIN_CKPT:-$OUT_ROOT/khmer_ocr_pretrain_62k_resnet_se/best_khmer_crnn.pt}"

export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
mkdir -p "$OUT_ROOT"

run_ocr_pretrain() {
  echo "=== Stage 1: Pre-training KhmerCRNN-CTC (ResNet-SE RGB 64x512) on $PRETRAIN_DATASET ==="
  python scripts/train_khmer_ocr.py \
    --dataset "$PRETRAIN_DATASET" \
    --backbone resnet_se \
    --in-channels 3 \
    --img-h 64 \
    --max-w 512 \
    --hidden-size 320 \
    --epochs 25 \
    --batch-size 64 \
    --grad-accum 2 \
    --lr 1.5e-3 \
    --ema-decay 0.995 \
    --beam-width 10 \
    --workers 4 \
    --out-dir "$OUT_ROOT/khmer_ocr_pretrain_62k_resnet_se"
}

run_ocr_finetune() {
  echo "=== Stage 2: Fine-tuning KhmerCRNN-CTC (ResNet-SE RGB 64x512) on $OCR_DATASET (init-from=$PRETRAIN_CKPT) ==="
  python scripts/train_khmer_ocr.py \
    --dataset "$OCR_DATASET" \
    --init-from "$PRETRAIN_CKPT" \
    --epochs 80 \
    --batch-size 32 \
    --grad-accum 2 \
    --lr 6e-4 \
    --backbone-lr-mult 0.35 \
    --ema-decay 0.995 \
    --beam-width 10 \
    --workers 4 \
    --export-onnx \
    --out-dir "$OUT_ROOT/khmer_ocr_crnn_finetuned_v2"
}

run_ocr_crnn() {
  echo "=== Training KhmerCRNN-CTC (ResNet-SE RGB 64x512) from scratch (dataset=$OCR_DATASET) ==="
  python scripts/train_khmer_ocr.py \
    --dataset "$OCR_DATASET" \
    --backbone resnet_se \
    --in-channels 3 \
    --img-h 64 \
    --max-w 512 \
    --hidden-size 320 \
    --epochs 100 \
    --batch-size 32 \
    --grad-accum 2 \
    --lr 1.2e-3 \
    --ema-decay 0.995 \
    --beam-width 10 \
    --workers 4 \
    --export-onnx \
    --out-dir "$OUT_ROOT/khmer_ocr_crnn_v2"
}

run_ocr_vlm() {
  echo "=== Fine-tuning Qwen2.5-VL-3B-Instruct LoRA (dataset=$OCR_DATASET) ==="
  python scripts/train_khmer_ocr_vlm.py \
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
  echo "=== Fine-tuning Qwen2.5-1.5B-Instruct LoRA (data=$QA_JSONL) ==="
  python scripts/train_qa_model.py \
    --arch qwen-qlora \
    --model-name Qwen/Qwen2.5-1.5B-Instruct \
    --data-jsonl "$QA_JSONL" \
    --epochs 5 \
    --batch-size 2 \
    --grad-accum 8 \
    --max-len 256 \
    --lr 2e-4 \
    --lora-r 16 \
    --out-dir "$OUT_ROOT/bilingual_qa_qwen"
}

run_qa_mt5() {
  echo "=== Fine-tuning google/mt5-small (data=$QA_JSONL) ==="
  python scripts/train_qa_model.py \
    --arch mt5 \
    --model-name google/mt5-small \
    --data-jsonl "$QA_JSONL" \
    --epochs 8 \
    --batch-size 8 \
    --lr 3e-4 \
    --out-dir "$OUT_ROOT/bilingual_qa_mt5"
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
  ocr-crnn)
    run_ocr_crnn
    ;;
  ocr-vlm)
    run_ocr_vlm
    ;;
  qa-qwen)
    run_qa_qwen
    ;;
  qa-mt5)
    run_qa_mt5
    ;;
  all)
    run_ocr_pretrain
    run_ocr_finetune
    run_qa_qwen
    ;;
  *)
    echo "Unknown mode: $MODE"
    echo "Valid modes: ocr-pretrain-finetune | ocr-pretrain | ocr-finetune | ocr-crnn | ocr-vlm | qa-qwen | qa-mt5 | all"
    exit 1
    ;;
esac

echo "[DONE] Outputs saved in: $OUT_ROOT"
