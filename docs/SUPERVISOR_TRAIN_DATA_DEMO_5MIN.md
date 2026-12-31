# 5-Minute Supervisor Demo — Local Khmer OCR Training Progress

**Notebook:** `notebooks/train_khmer_ocr_and_qa_local.ipynb` (Steps 0, 1, 2A, 2B, 2C)  
**Local Hardware:** Ubuntu Workstation · **NVIDIA GeForce RTX 5090 (32 GB VRAM)** · PyTorch `2.14.1+cu130` (CUDA `13.0`)  
**Focus:** **Khmer Street-Sign OCR only** — how we improved outdoor Khmer reading from **15.17%** to **61.52%–66.29% Exact Match**.

---

## 1. Main Result Table (Show This First!)

All three models below were evaluated on the **exact same 356 unseen real outdoor street signs** (held-out 10% test split of `KhmerST`):

| Khmer OCR Model | Training Strategy | Test CER ↓ *(Lower = Better)* | Test WER ↓ *(Lower = Better)* | Exact Match ↑ *(Higher = Better)* | Role |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Baseline (`KhmerCRNN-CTC` v1)** | Trained on `KhmerST` only (no pre-training, 40 ep) | `0.3283` | `0.8579` | `15.17%` | Starting baseline |
| **Local Edge Model (`KhmerCRNN-CTC` v4)** | **2-Stage:** 62.7k printed (25 ep) $\rightarrow$ `KhmerST` (80 ep) + 30% replay + 4-gram LM + Beam(10) + TTA | **`0.1089`** | **`0.3691`** | **`61.52%`** | **Fast offline mobile model** (exported to `.pt` + `.onnx`) |
| **Local VLM (`Qwen2.5-VL-3B` LoRA `r=32`)** | **2-Stage:** 15k printed (2 ep) $\rightarrow$ `KhmerST` (6 ep), BF16, 1.94% params trained | **`0.0722`** | **`0.3012`** | **`66.29%`** | **Highest-accuracy model** (~92.8% char accuracy, multi-line signs) |

---

## 2. How Our 2-Stage Local Training Works (Simple View)

```mermaid
flowchart LR
    D1["Dataset 1 (Local)<br/>62,680 Printed Khmer Images<br/>(khmer_printed_62k · 2.29 GB)"] --> S1["Stage 1: Pre-Training<br/>Learn Khmer letters &<br/>stacked subscripts (coeng)"]
    S1 --> S2["Stage 2: Fine-Tuning<br/>Adapt to blurry/angled<br/>outdoor street signs"]
    D2["Dataset 2 (Local)<br/>3,563 Real Street Signs<br/>(KhmerST · 295.5 MB)"] --> S2
    S2 --> T["Held-Out Test Evaluation<br/>356 Unseen Street Signs<br/>(Strict 80/10/10 Split)"]
```

- **Why 2 Stages?** `KhmerST` only has **2,851** training images—too small to learn 232 Khmer characters + subscripts from scratch. Pre-training on **62,680** clean printed images teaches Khmer script first, then Stage 2 adapts to real outdoor street signs.

### Real Sample Images From Your `KhmerST` Training Dataset (3,563 Outdoor Street Signs)

![KhmerST Dataset Samples](assets/khmerst_dataset_samples.png)

| Sample | Ground-Truth Khmer Label | Sample | Ground-Truth Khmer Label |
| :---: | :--- | :---: | :--- |
| **#1** (`row 0`) | `បាយស្រូបបឋម មីស៊ុបបឋម` | **#2** (`row 15`) | `ឥតការប្រាក់យូរជាងមុន` |
| **#3** (`row 42`) | `សង់ត្រេ` | **#4** (`row 120`) | `ពេលវេលាជាមួយគ្រុឌ` |
| **#5** (`row 300`) | `ស្គេនទូទាត់តាម` | **#6** (`row 750`) | `តាម` |
| **#7** (`row 1500`) | `មានអាសន្ន` | **#8** (`row 2500`) | `គុយទាវ` |

---

## 3. Your < 5-Minute Speaking Script (Easy to Follow)

### `[0:00 – 0:40]` Opening & Local Setup
- **What to say:**
  > *"Good morning/afternoon Professor. Today I want to share a quick update focused only on our **local Khmer OCR training** on our **RTX 5090 (32 GB)** machine."*
  > *"Previously, training on `KhmerST` alone gave **0.3283 CER** and **15.17% Exact Match**. On our local GPU, we downloaded two datasets—**62,680 printed Khmer images** and **3,563 real outdoor street signs (`KhmerST`)**—and trained two models using **2-stage transfer learning**."*

---

### `[0:40 – 1:55]` Model 1: Lightweight Edge OCR (`KhmerCRNN-CTC` v4 — Steps 2A & 2B)
- **What to show:** Step 2A & Step 2B outputs + sample Khmer predictions.
- **What to say:**
  > *"First is our lightweight **KhmerCRNN-CTC** model (ResNet-SE + BiLSTM + CTC, `64×512` RGB) built to run fast on smartphones:"*
  > - *"**Stage 1 (Printed Khmer, 25 epochs):** Learned clean Khmer text with **0.0030 Test CER** and **96.84% Exact Match**."*
  > - *"**Stage 2 (`KhmerST` Street Signs, 80 epochs):** Fine-tuned from Stage 1 with **30% mixed replay** from the 62k dataset (so it doesn't forget Khmer script), plus **SpecAugment**, **Test-Time Augmentation (TTA)**, and a **4-gram Khmer character language model with Beam Search**."*
  > - *"**Result on 356 unseen street signs:** Error dropped **3×** (CER `0.3283` $\rightarrow$ **`0.1089`**) and Exact Match jumped **4×** (`15.17%` $\rightarrow$ **`61.52%`**). We also exported it to **`khmer_crnn.onnx`**."*

**Real Held-Out Street-Sign Predictions to Point To (Step 2B):**
- ✅ `ប្រអប់ដាក់ម្ហូបអាហារ` $\rightarrow$ `ប្រអប់ដាក់ម្ហូបអាហារ`
- ✅ `និង ដំបូលសំយ៉ាបគ្រប់ប្រភេទ` $\rightarrow$ `និង ដំបូលសំយ៉ាបគ្រប់ប្រភេទ`
- ✅ `ម៉ាស៊ីនលក់ទំនិញ` $\rightarrow$ `ម៉ាស៊ីនលក់ទំនិញ`
- ✅ `បង់វិក្កយបត្រផ្សេងៗ` $\rightarrow$ `បង់វិក្កយបត្រផ្សេងៗ`
- ⚠️ Small remaining error example: `អម្រឺត` $\rightarrow$ `អម្រឹត` *(just 1 tiny vowel mark difference!)*

---

### `[1:55 – 3:00]` Model 2: High-Accuracy VLM OCR (`Qwen2.5-VL-3B` LoRA — Step 2C)
- **What to show:** Step 2C output (`Test CER=0.0722`, `Test Exact Match=66.29%`).
- **What to say:**
  > *"Second, we trained **Qwen2.5-VL-3B-Instruct** with **LoRA (`r=32`)**—updating only **1.94%** of its parameters—using the same 2-stage method:"*
  > - *"**Stage 1 (15,000 printed Khmer, 2 epochs):** Reached **0.0293 Test CER** and **82.60% Exact Match**."*
  > - *"**Stage 2 (`KhmerST`, 6 epochs):** Improved outdoor street-sign accuracy further to **0.0722 Test CER** (**~92.8% character accuracy**) and **66.29% Exact Match**."*
  > *"So now we have two strong Khmer OCR options: **CRNN-CTC (ONNX)** for fast offline mobile use, and **Qwen2.5-VL-3B LoRA** for highest accuracy on hard multi-line or vertical signs."*

---

### `[3:00 – 4:00]` Next Steps for Khmer OCR & Question for Supervisor
- **What to say:**
  > *"For Khmer OCR, my immediate next steps are:"*
  1. **Error analysis** on the remaining ~7–11% character errors (mostly small vowel/subscript confusions and heavy motion blur).
  2. **Speed & size benchmark** comparing `khmer_crnn.onnx` vs `Qwen2.5-VL-3B` LoRA (`ms/image`).
  3. **Test on new real Phnom Penh street photos** we capture ourselves (outside `KhmerST`).
  > *"Do you have any feedback on these Khmer OCR results, or anything else you'd like me to test before moving to the next module?"*

---

## 4. Simple Beginner Cheat Sheet (Khmer OCR Terms)

| Term | 1-Sentence Plain-English Meaning |
| :--- | :--- |
| **80 / 10 / 10 Split** | 80% training (`2,851` signs), 10% validation (`356`), 10% unseen test (`356`). |
| **CER (Character Error Rate)** | % of wrong characters. `0.1089` = ~89% right; `0.0722` = ~93% right. *(Lower is better)* |
| **WER (Word Error Rate)** | % of wrong words (stricter than CER because 1 wrong vowel makes the whole word wrong). *(Lower is better)* |
| **Exact Match (EM)** | % of signs read 100% perfectly with zero character mistakes. *(Higher is better)* |
| **30% Replay** | Mixing 30% clean 62k printed Khmer into Stage 2 so the model doesn't forget rare Khmer letters/subscripts. |
| **4-gram Char LM + Beam(10)** | Uses Khmer character statistics to pick the most likely Khmer spelling among the top 10 paths (beat Greedy: `61.52%` vs `59.27%`). |
| **TTA (Test-Time Augmentation)** | Tests slightly varied views of the same sign and combines predictions for better accuracy. |
| **LoRA (`r=32`)** | Trains only a tiny adapter (`1.94%` of weights) on `Qwen2.5-VL-3B` so it trains fast and avoids overfitting. |
| **ONNX (`khmer_crnn.onnx`)** | Lightweight exported model file ready to run fast on phones/edge devices. |

---

## 5. Top 4 Supervisor Questions (With Short Answers)

1. **Q: Why did Exact Match jump from 15.17% to 61.52%?**
   - **A:** *"Pre-training on 62,680 printed Khmer images taught the model all 232 Khmer characters and subscripts first; adding 30% replay and the 4-gram Khmer language model kept it accurate on noisy outdoor signs."*
2. **Q: Why keep `KhmerCRNN-CTC` if `Qwen2.5-VL-3B` has lower CER (`0.0722` vs `0.1089`)?**
   - **A:** *"CRNN-CTC is tiny and exports to ONNX for fast offline smartphone inference, whereas Qwen2.5-VL-3B is a 3B-parameter VLM better suited for high-accuracy or server/cloud comparison."*
3. **Q: Did `Qwen2.5-VL-3B` overfit in Stage 2?**
   - **A:** *"We monitored validation CER every epoch: it peaked at Epoch 5 (`val_CER = 0.0838`), and we saved and evaluated that best checkpoint on the unseen 356-image test set (`test_CER = 0.0722`)."*
4. **Q: What kind of mistakes are left?**
   - **A:** *"Mostly single-character vowel or subscript confusions on blurry signs—for example `អម្រឺត` predicted as `អម្រឹត`—which is why our next step is error analysis and testing on our own Phnom Penh street photos."*
