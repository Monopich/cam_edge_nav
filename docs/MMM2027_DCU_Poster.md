# ITC – DCU MMM 2027 Collaborative Workshop Poster

**Event:** ITC – DCU MMM 2027 Collaborative Workshop · Siem Reap, Cambodia  
**Poster Number:** Poster - 18  
**Title:** Multimodal Vision-Language Street Guidance and Khmer Scene OCR for Blind Pedestrians in Cambodia  
**Authors:** Din Pich¹\*, Sotheany Nou², Dona Valy²  
**Affiliation:** ¹ Graduate School, Master of Engineering in Computer Science | ² Research and Innovation Center, ITC, Institute of Technology of Cambodia, Phnom Penh  
**Contact:** `din_pich@gsc.itc.edu.kh`  
**Print-Ready HTML:** [MMM2027_DCU_Poster_A0.html](file:///d:/Master%20Project/cambodia-edge-nav/docs/MMM2027_DCU_Poster_A0.html)

---

## Abstract
Standard GPS navigation apps route visually impaired pedestrians onto high-traffic arterial roads or sidewalks blocked by parked motorbikes and vendor stalls in urban Cambodia. This work combines **OpenStreetMap (OSM) Bounded A\* safe routing** with **live smartphone camera hazard perception** and a **trained Khmer/English OCR + LoRA Q&A pipeline**. On a real Phnom Penh OSM network (3,505 nodes, 8,288 edges, 60 OD pairs), our Safe Balanced mode reduces high-risk exposure by **60.6%** with only **+5.88%** detour overhead (`2.06 ms` solve time), while achieving **100%** transient pedestrian suppression and **95%** loop-free detour recovery.

---

## 1. Motivation & Research Questions
*Unstructured Cambodian sidewalks; low-cost smartphone navigation & Khmer Q&A.*

- **RQ1 — Road Risk:** Can OSM data reliably estimate road risk and route blockage?
- **RQ2 — Safe Short Routes:** Can combining OSM with a live camera produce safe, short-distance routes?
- **RQ3 — Bilingual Q&A:** How accurately can trained Khmer OCR and VLM/LLM models answer questions in real time?

---

## 2. Proposed Experimental Setup
- **Mobile Capture & Guidance:** Standard smartphone running camera (path ahead), microphone (Khmer/EN voice queries), and GPS (snapped to OSM pedestrian streets).
- **On-Device & Cloud-Trained Stack:**
  - **Object Detection:** YOLOv10 (motorbikes, vendor carts, obstacles `<5 m`)
  - **Metric Depth:** Depth Anything V2 (obstacle distance estimation)
  - **Safe Navigation:** Bounded A\* search engine on real Phnom Penh OSM (`3,505` nodes)
  - **Khmer OCR + Bilingual Q&A:** `KhmerCRNN-CTC` (`.pt`/`.onnx`) + `Qwen2.5-1.5B LoRA (r=16)`

---

## 3. Methodology: Safe Routing (Bounded A\* Search)
- **Edge Cost Function:** `C(e, t) = d_e * (1 + beta_s * R_static(e) + beta_v * H_vision(e, t))`
- **Bounded Detour:** Caps extra walking distance (`<= +30%` for Safe Balanced, `<= +60%` for Max Safe).
- **Closed-Loop Feedback:** Sustained camera sidewalk blockages are geo-tagged into `SpatialHazardMemory` (filtering out passing pedestrians) to trigger fast loop-free detours.

---

## 4. Datasets & Transfer Learning
- **A. Real Phnom Penh & KhmerST Scenes:**
  - Real Phnom Penh blocked-sidewalk street photos (faces blurred for privacy)
  - Real Cambodian street/market signs (`SoyVitou/KhmerST-Dataset-OCR-Cropped`, e.g. *Toul Tom Poung Market / ផ្សារទួលទំពូង*)
  - Real Phnom Penh OSM pedestrian graph (`3,505` nodes, `8,288` directed edges, `60` OD pairs)
- **B. Pre-training & Bilingual Q&A Data:**
  - `SoyVitou/62k-images-khmer-printed-dataset` (62.7k multi-font printed Khmer images)
  - 400 balanced bilingual starter Q&A pairs (200 Khmer + 200 English); 600 real field Q&As planned next.
- **C. 2-Stage Transfer Learning Pipeline:**
  - Pre-train `KhmerCRNN-CTC` on 62k multi-font printed Khmer (**B**), then fine-tune via `--init-from` on real outdoor street signs (**A**) to sharpen stacked Khmer subscripts (*coeng*).

---

## 5. Methodology: Khmer OCR & Bilingual Q&A
1. **KhmerCRNN-CTC (48 px):** Reads Khmer & English street banners while preserving stacked Khmer subscripts.
2. **Context Grounding:** Merges OCR text with live `<5 m` YOLOv10 + Depth Anything V2 hazards and Bounded A\* route state.
3. **Qwen2.5-1.5B LoRA (r=16):** Generates concise Khmer/English spoken answers (`Walkability`, `Text OCR`, `Detour Why`) with safe abstention when evidence is unclear.

---

## 6. Evaluation Protocol
- **Safe Routing:** Risk Reduction (%) ↑ · Detour Overhead (%) ↓ · Solve Time (ms) ↓
- **Khmer OCR:** Character Error Rate (CER) ↓ · Exact Match (%) ↑
- **Bilingual Q&A:** ROUGE-L ↑ · Exact Match (%) ↑ · Language Match (%) ↑
- **Protocol:** Strict 80/10/10 held-out splits for OCR/Q&A and 60 Phnom Penh OD pairs (`<= 3 km`) for routing; 30-frame pedestrian suppression and 20-trial blockage detour tests.

---

## 7. Preliminary & Experimental Results

### Safe Routing Benchmark (60 Real Phnom Penh OSM OD Pairs)
| Mode | High-Risk Exposure ↓ | Risk Reduction ↑ | Detour Overhead ↓ |
|---|---:|---:|---:|
| **Shortest** (Baseline) | 796.0 m | 0.0% | 0.0% |
| **Safe Balanced** | **313.7 m** | **60.6%** | **+5.88%** |
| **Max Safe** | **265.9 m** | **66.6%** | +9.95% |

### Trained Models & Reliability
- **Khmer OCR (`KhmerCRNN-CTC`, 40 ep, KhmerST):** Val CER **0.3110** · Test CER **0.3283** · EM **15.17%**
- **Bilingual Q&A (`Qwen2.5-1.5B LoRA`, 400 starter):** ROUGE-L **0.9753** · EM **90.0%** · Lang **100%**
- **Closed-Loop Reliability:** **100%** transient pedestrian suppression (30 frames) · **95%** loop-free detour recovery (20 trials)

---

## 8. Challenges & Next Steps
1. **62k Pre-train + Fine-tune OCR** *(reduce Khmer subscript blur CER from 0.33)*
2. **Collect 200 Scenes & 600 Field Q&As** *(bridge 400-pair starter Q&A gap)*
3. **Export ONNX / LoRA to Edge Phone**
4. **Run Supervised Phnom Penh Walking Trials**

---

## 9. Key References & Contact
- **[1]** Hart, Nilsson, & Raphael (1968). *A Formal Basis for the Heuristic Determination of Minimum Cost Paths (A\*).* IEEE TSSC.
- **[2]** OpenStreetMap Contributors (2025). *Phnom Penh Pedestrian Street Network.*
- **[3]** Yang et al. (2024). *Depth Anything V2.* NeurIPS.
- **[4]** Wang et al. (2024). *YOLOv10: Real-Time End-to-End Object Detection.*
- **[5]** Valy et al. / ViLa Lab — *KhmerST Cambodian Scene-Text OCR Benchmark.*
- **[6]** Qwen Team (2024). *Qwen2.5 Technical Report & LoRA Fine-Tuning.*

**Contact:** `din_pich@gsc.itc.edu.kh`  
**Supervisors:** Sotheany Nou · Dona Valy (ITC)

---

## Official Grant Acknowledgement
> *"This program is funded by the Government of Ireland's International Development Program through the Embassy of Ireland in Hanoi."*
