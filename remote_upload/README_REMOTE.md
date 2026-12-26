# Remote Linux GPU Training Bundle (Cambodia Edge-Nav)

This bundle contains the latest training code and **both prepared datasets** ready to upload to a Linux GPU server over SSH/SCP:

1. **Khmer OCR Dataset (`SoyVitou/KhmerST-Dataset-OCR-Cropped`)**
   - `datasets/khmerst_ocr/data/train-00000-of-00001.parquet` (~295.6 MB, single compressed Parquet file, loads offline via Arrow)
   - Plus Stage-1 pre-training support on **`SoyVitou/62k-images-khmer-printed-dataset`** (auto-downloaded on the Linux server) -> Stage-2 fine-tuning on **`KhmerST`** or **`WildKhmerST`**!
2. **Bilingual Q&A Dataset (400 balanced Khmer + English Cambodia navigation Q&As)**
   - `datasets/qa_bilingual_400.jsonl` (200 Khmer + 200 English grounded Q&A pairs)

---

## 1. Upload from Windows (PowerShell) to Linux GPU Server

Upload the single combined archive (`cambodia_edge_nav_remote_full.tar.gz`) via `scp`:

```powershell
scp "d:\Master Project\cambodia-edge-nav\remote_upload\cambodia_edge_nav_remote_full.tar.gz" user@YOUR_SERVER_IP:~/
```

*(If you already uploaded the datasets earlier, you only need the tiny 30 KB code archive:)*

```powershell
scp "d:\Master Project\cambodia-edge-nav\remote_upload\cambodia_edge_nav_code.tar.gz" user@YOUR_SERVER_IP:~/
```

---

## 2. Extract & Set Up Environment on the Linux Server

```bash
ssh user@YOUR_SERVER_IP
mkdir -p ~/cambodia-edge-nav-remote
tar -xzf ~/cambodia_edge_nav_remote_full.tar.gz -C ~/cambodia-edge-nav-remote
cd ~/cambodia-edge-nav-remote
chmod +x setup_remote.sh run_remote_train.sh
./setup_remote.sh
```

---

## 3. Run Training (Recommended inside `tmux`)

```bash
tmux new -s train

# Recommended: Pre-train KhmerCRNN on 62k printed Khmer -> Fine-tune on KhmerST -> Train Qwen2.5-1.5B Bilingual Q&A
./run_remote_train.sh all

# Or run OCR 2-stage pre-train + fine-tune only (fine-tuning on uploaded KhmerST):
./run_remote_train.sh ocr-pretrain-finetune

# Or fine-tune Stage 2 on WildKhmerST (30k outdoor street signs) instead of KhmerST:
OCR_DATASET=KrorngAI/WildKhmerST-Cropped ./run_remote_train.sh ocr-pretrain-finetune

# Individual modes:
./run_remote_train.sh ocr-pretrain   # Stage 1 only (SoyVitou/62k-images-khmer-printed-dataset)
./run_remote_train.sh ocr-finetune   # Stage 2 only (uses Stage 1 checkpoint via --init-from)
./run_remote_train.sh ocr-crnn       # Train KhmerCRNN-CTC from scratch on OCR_DATASET
./run_remote_train.sh ocr-vlm        # Fine-tune Qwen2.5-VL-3B-Instruct LoRA OCR
./run_remote_train.sh qa-qwen        # Fine-tune Qwen2.5-1.5B-Instruct LoRA Bilingual Q&A
./run_remote_train.sh qa-mt5         # Fine-tune google/mt5-small Seq2Seq Bilingual Q&A
```

---

## 4. Download Trained Models Back to Windows

On the Linux server, pack the trained outputs:
```bash
tar -czf ~/trained_remote_models.tar.gz -C ~/cambodia-edge-nav-remote runs/remote_models
```

From Windows PowerShell:
```powershell
scp user@YOUR_SERVER_IP:~/trained_remote_models.tar.gz "d:\Master Project\cambodia-edge-nav\runs\"
```
