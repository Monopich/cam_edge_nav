# LMS'26 Poster Presentation Preparation Guide

**Poster Title:** *Adaptive Safe Navigation and Bilingual Scene Q&A for Visually Impaired Pedestrians in Urban Cambodia*  
**Authors:** Din Pich\*, Sotheany Nou, Dona Valy — Institute of Technology of Cambodia (ITC), Phnom Penh  
**Venue:** Life Mechatronics Symposium 2026 (LMS'26)

---

## 1. 30-Second Elevator Pitch (When Someone Walks Up)

> "Good morning/afternoon. Standard GPS apps like Google Maps always pick the shortest route—even if that sends a visually impaired pedestrian onto a busy Phnom Penh arterial road or a sidewalk blocked by parked motorbikes and vendor stalls.  
> My project combines **OpenStreetMap safe routing (Bounded A\* search)** with **real-time smartphone camera perception** and a **trained Khmer/English OCR + Q&A pipeline**. On a real Phnom Penh street network of 3,505 nodes, our Safe Balanced mode cuts high-risk road exposure by **60.6%** while adding only **+5.88%** walking distance—and solves routes in **2.06 milliseconds**."

---

## 2. Full 3-Minute Poster Walkthrough (Section by Section)

Follow the exact numbered order on your poster (`1 → 2 → 3 → 4 → 5 → 6 → 7`) and point to the visuals as you speak.

### Section 1 — Motivation & Research Questions *(~25 sec)*
- **Point to:** The scope strip and `RQ1`, `RQ2`, `RQ3`.
- **What to say:**
  - In urban Cambodia, sidewalks are frequently blocked by parked motorbikes, vendor carts, or missing pavements, and street signs are written in Khmer script.
  - Our scope focuses on **one unified approach**: OSM + live camera safe routing and grounded Khmer/English Q&A *(explicitly noting we do not yet handle active road-crossing traffic light detection)*.
  - We address three research questions:
    - **RQ1:** Can OSM attributes estimate road risk and route blockage?
    - **RQ2:** Can fusing OSM with live camera detections produce safe, short-distance routes?
    - **RQ3:** How accurately can trained Khmer OCR and VLM/LLM models answer bilingual scene questions in real time?

### Section 2 — Methodology *(~50 sec)*
- **Point to:** The full-width Methodology block (Left: Safe Routing; Right: Khmer OCR & Bilingual Q&A).
- **Left — Closed-Loop Safe Routing (Bounded A\* Search):**
  - Instead of standard shortest-path A\*, each street edge cost combines distance, **static OSM road risk** (`beta_s`), and **live camera hazard penalties** (`beta_v`):
    `C(e, t) = d_e * (1 + beta_s * R_static(e) + beta_v * H_vision(e, t))`
  - A **detour bound** caps extra distance (e.g., `<= +30%` for Safe Balanced) so routes stay practical for walking.
  - **Closed-loop feedback:** When the camera sees a sustained sidewalk blockage (not just a passing pedestrian), it geo-tags that hazard onto the OSM edge and triggers a fast, loop-free detour.
- **Right — 3-Step Grounded Khmer OCR & Bilingual Q&A:**
  - Point down the arrows (`Input → 1 ↓ 2 ↓ 3 → Spoken Audio`):
    1. **KhmerCRNN-CTC [8]:** Reads Khmer/English street signs (48 px height preserves stacked Khmer *coeng* subscripts).
    2. **Context Grounding:** Merges the OCR text with live `<5 m` obstacle detections (YOLOv10 + Depth Anything V2) and Safe A\* route state.
    3. **Qwen2.5-1.5B LoRA:** Generates short, grounded spoken answers in Khmer or English—and **safely abstains** instead of guessing when evidence is missing.

### Section 3 — Experimental Setup *(~20 sec)*
- **Point to:** Panel A (Mobile App HUD) and Panel B (Models & Routing Engine).
- **What to say:**
  - **Mobile App:** Uses a standard smartphone's camera (path ahead), microphone (Khmer/EN voice queries), and GPS (snapped to OSM streets).
  - **AI & Routing Stack:** YOLOv10 for obstacle detection, Depth Anything V2 for metric distance estimation, Bounded A\* search on real Phnom Penh OSM, and our trained `KhmerCRNN-CTC` (`.pt`/`.onnx`) + `Qwen2.5-1.5B LoRA` (`PEFT`).

### Section 4 — Datasets *(~20 sec)*
- **Point to:** The 3 real visual cards.
- **What to say:**
  - **Blocked Sidewalk:** Real Phnom Penh street scenes with parked motorbikes and vendors (faces blurred for privacy).
  - **Khmer/EN Banners (`KhmerST`):** Real Cambodian street and market signs (like *Toul Tom Poung Market / ផ្សារទួលទំពូង*) with tight Khmer/English text boxes.
  - **Arterial vs. Safe Routes (Real Phnom Penh OSM):** 3,505 nodes, 8,288 edges, and 60 origin-destination pairs—showing the real difference between **Shortest** (red arterial), **Safe Balanced** (green), and **Max Safe** (blue).

### Section 5 — Evaluation Protocol *(~15 sec)*
- **Point to:** `E1 → E2 → E3 → E4` and the metrics table.
- **What to say:**
  - We evaluate on held-out splits (80/10/10 for OCR/Q&A and 60 OD pairs for routing) using task-specific metrics: Risk Reduction & Detour Overhead for routing, CER & Exact Match for Khmer OCR, ROUGE-L & Exact Match for Bilingual Q&A, and latency / `<5 m` alert rate for live execution.

### Section 6 — Preliminary & Experimental Results *(~35 sec)*
- **Point to:** Table 1, Table 2, and the green reliability strip.
- **Table 1 — Safe Routing (60 Phnom Penh OD pairs):**
  - **Shortest (Baseline):** `796.0 m` high-risk exposure (`0%` reduction).
  - **Safe Balanced (Recommended):** Drops high-risk exposure to `313.7 m` — a **60.6% risk reduction** for only **+5.88% detour** (solved in `2.06 ms`).
  - **Max Safe:** Pushes risk reduction to **66.6%** (`265.9 m` high-risk) with **+9.95% detour**.
- **Table 2 — Trained Neural Models:**
  - **Khmer OCR (`KhmerCRNN-CTC`, 40 epochs on KhmerST):** Val CER **0.3110**, Test CER **0.3283**, Exact Match **15.17%**.
  - **Bilingual Q&A (`Qwen2.5-1.5B LoRA r=16`, 400 starter pairs):** ROUGE-L **0.9753**, Exact Match **90.0%**, Language Match **100%**.
- **Closed-loop Reliability:** **100%** transient pedestrian suppression (30 frames) and **95%** loop-free detour recovery (20 blocked-sidewalk trials).

### Section 7 — Challenges & Next Steps *(~15 sec)*
- **Point to:** Both orange (Challenges) and green (Next Steps) boxes.
- **What to say:**
  - We clearly recognize three current challenges: urban GPS drift (5–15 m), Khmer stacked-subscript blur (CER 0.33), and the starter Q&A dataset size (400 pairs).
  - Our immediate next steps are: **(1)** pre-training OCR on 62k multi-font printed Khmer before fine-tuning on KhmerST/WildKhmerST, **(2)** collecting 200 real Phnom Penh scenes & 600 field Q&A pairs, **(3)** exporting ONNX/LoRA to the mobile edge device, and **(4)** running supervised walking trials in Phnom Penh.

---

## 3. Key Numbers Cheat Sheet (Memorize These)

| Area | Metric | Value |
|---|---|---|
| **OSM Graph** | Real Phnom Penh Network | **3,505** nodes · **8,288** directed edges · **60** OD pairs |
| **Safe Balanced Routing** | Risk Reduction / Detour / Solve Time | **−60.6%** risk · **+5.88%** detour · **2.06 ms** |
| **Max Safe Routing** | Risk Reduction / Detour | **−66.6%** risk · **+9.95%** detour |
| **Closed-Loop Rerouting** | Pedestrian Suppression / Detour Recovery | **100%** (30 frames) · **95%** (20 trials) |
| **Khmer OCR (CRNN-CTC)** | Val CER / Test CER / Exact Match | **0.3110** / **0.3283** / **15.17%** |
| **Bilingual Q&A (Qwen2.5 LoRA)** | ROUGE-L / Exact Match / Lang Match | **0.9753** / **90.0%** / **100%** |

---

## 4. Likely Judge & Professor Questions (With Strong Answers)

1. **"Why not just use Google Maps or standard A\*?"**  
   *Answer:* Google Maps optimizes for shortest distance or vehicle speed and does not penalize missing sidewalks, arterial traffic risk, or temporary sidewalk blockages. Our Bounded A\* search incorporates both static OSM risk and live camera hazard memory, cutting high-risk exposure by 60.6% with under 6% extra distance.

2. **"Won't the route constantly reroute whenever a normal pedestrian walks in front of the camera?"**  
   *Answer:* No. We use a temporal confirmation gate (`CameraBlockageConfirmationGate`) that ignores transient pedestrians and only geo-tags persistent static blockages (like parked motorbikes or vendor stalls). In our benchmark, it achieved **100% false-reroute suppression** across 30 pedestrian frames.

3. **"Your Khmer OCR Test CER is 0.3283 and Exact Match is 15.17%—why is it still high, and how will you improve it?"**  
   *Answer:* Khmer script has complex stacked subscripts (*coeng*) and above/below vowels that are easily blurred on outdoor street signs, and training from scratch on KhmerST alone has limited font diversity. Our next step is **2-stage training**: pre-training `KhmerCRNN-CTC` on 62.7k multi-font printed Khmer (`SoyVitou/62k-images-khmer-printed-dataset`) and then fine-tuning on real outdoor signs (`KhmerST` / `WildKhmerST`), plus benchmarking a pretrained `Qwen2.5-VL-3B` LoRA model.

4. **"Your Bilingual Q&A got 90% Exact Match and 0.9753 ROUGE-L—is that on real field data?"**  
   *Answer:* Be 100% transparent: those preliminary numbers are on our **400-pair bilingual starter benchmark** (200 Khmer + 200 English) to validate grounded LoRA training and safe abstention. Collecting **200 real Phnom Penh scenes and 600 field Q&A pairs** is explicitly listed as our next step (Section 7).

5. **"How do you prevent the LLM from hallucinating dangerous advice to a blind user?"**  
   *Answer:* Two safeguards: (1) **Context Grounding**—the model only receives structured facts from live `<5 m` detections, OCR text, and Safe A\* route state; (2) **Safe Abstention**—the LoRA model is trained to refuse guessing and report uncertainty when visual evidence is missing or unclear.

6. **"Can this actually run in real time on a phone or edge device?"**  
   *Answer:* Yes. Bounded A\* routing takes only **2.06 ms** on CPU. `KhmerCRNN-CTC` is ~8M parameters and exports directly to **ONNX** for fast mobile/browser inference, and YOLOv10n runs in real time on edge hardware.

7. **"How do you handle GPS drift (5–15 m) in dense Phnom Penh streets?"**  
   *Answer:* We snap GPS coordinates to the nearest valid pedestrian OSM edge and apply a `<= 30 m` drift gate so noisy GPS jumps do not trigger false off-route warnings or erratic rerouting.

8. **"Why did you blur faces in the poster photos?"**  
   *Answer:* To protect bystander privacy in real Phnom Penh street photography while still clearly demonstrating authentic sidewalk blockages and Khmer signage.

---

## 5. Pre-Presentation Checklist

- [ ] **Print check:** Export `docs/LMS2026_Poster_A0_updated.html` to PDF at **A0 portrait** (zoom 100%, check all 3 photos, both tables, and arrows render crisply).
- [ ] **Practice timing:** Run through the 3-minute walkthrough twice out loud—aim for **2.5 to 3 minutes** so judges have time to ask questions.
- [ ] **Highlight honesty:** Judges respect clear separation between *completed preliminary results* (real OSM routing + trained CRNN/LoRA) and *next steps* (62k pre-train, 600 field Q&As, supervised walks).
- [ ] **Optional live demo:** Have your phone or laptop ready with the web app or a 15-second screen recording of the safe route / Khmer voice Q&A in case a judge asks to see it live.
