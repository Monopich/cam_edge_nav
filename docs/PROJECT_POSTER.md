# Poster Generation Specification — LMS'26 Visual Portrait Poster (A1 / A0)

> **Style Goal:** **Visual-first, low-text, zero math formulas.** Replace dense paragraphs and equations with clean flowcharts, icon cards, street thumbnails, tables, and charts so every section is scannable from `1.5–2 m` away.

---

## Global Design, Position, Font & Fit Specification

### 1. Canvas & Margins (`1 : 1.414` Portrait Ratio)
- **Target Print Size:** **A1 Portrait** (`594 × 841 mm` / `23.4 × 33.1 in`) or **A0 Portrait** (`841 × 1189 mm` / `33.1 × 46.8 in`), `300 DPI`.
- **Outer Margins:** `2.5%` left & right (`15 mm` A1 / `21 mm` A0) | **Center Gutter:** `2.0%` (`12 mm` A1 / `17 mm` A0) | **Card Gap:** `1.0%`.
- **Card Styling:** White (`#FFFFFF`), `1.5 px` border (`#1B5E3A`), `8 px` radius, padding `10 mm` (`A1`) / `14 mm` (`A0`).
- **Text Density Rule:** Maximum **10–14 words per bullet**; at least **45–55% visual area** (flowcharts, icons, thumbnails, bar chart, badges).

### 2. Color Palette
- **Primary Forest Green (Banner, Headers, Footer, Safe Route):** `#1B5E3A`
- **Soft Mint Tint (Safe Router Flowchart Boxes):** `#EBF5EE`
- **Warm Amber Accent (Khmer VQA Proposed Step & Q&A Cards):** `#B45309` border / `#FFF8E7` fill
- **Hazard Red (Blocked Sidewalk / Structural Hazard):** `#DC2626`
- **Neutral Slate (Baselines, Borders, Arrows):** `#64748B` / `#CBD5E1`
- **Page Background:** `#F4F7F5` | **Body Text:** `#0F172A`

### 3. Typography (Exact Fonts & Sizes for A1 / A0)
- **English Font:** `Inter` or `Roboto` (fallback: `Segoe UI`, `Arial`)
- **Khmer Font:** `Noto Sans Khmer` (**required**; set `+1–2 pt` larger with `1.5` line-height so Khmer subscripts never clip)

| Poster Element | Weight & Style | A1 (`594×841 mm`) | A0 (`841×1189 mm`) | Line Height |
| :--- | :--- | :---: | :---: | :---: |
| Top Event Banner | Bold, Uppercase, `+0.06em` tracking | `16 pt` | `22 pt` | `1.20` |
| Main Poster Title | ExtraBold, Centered (max 2 lines) | `34 pt` | `48 pt` | `1.15` |
| Author Names | Bold, Centered | `18 pt` | `26 pt` | `1.25` |
| Affiliations & Email | Regular, Centered | `13 pt` | `18 pt` | `1.30` |
| Section Header Bar (`1.`–`8.`) | Bold, Uppercase, White on `#1B5E3A` | `15–16 pt` | `21–22 pt` | `1.20` |
| Subsection Titles (`3.1`, `3.2`) | Bold, `#1B5E3A` | `13.5–14 pt` | `19–20 pt` | `1.25` |
| Body Text & Short Bullets | Regular (`#0F172A`) | `12 pt` | `17 pt` | `1.35` |
| Khmer Text (`Noto Sans Khmer`) | Regular / SemiBold | `13 pt` | `18 pt` | `1.50` |
| Flowchart & Diagram Labels | SemiBold / Regular | `10–11 pt` | `14–15.5 pt` | `1.20` |
| Table Header / Cells | Bold / Regular | `10.5 pt` / `10 pt` | `15 pt` / `14 pt` | `1.30` |
| Key References (`8.`) | Regular (compact IEEE list) | `8.5–9 pt` | `12–12.5 pt` | `1.25` |
| Bottom Footer Disclaimer | Italic, Centered, White on `#1B5E3A` | `10.5 pt` | `15 pt` | `1.20` |

### 4. Exact Position & Size Map (`x`, `y`, `width`, `height` in `%` of Canvas)

| Block / Section | Column | `x` | `y` | `w` | `h` | Visual Layout Inside Block |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Top Event Banner** | Full | `0.0%` | `0.0%` | `100.0%` | `3.0%` | Full-bleed dark-green bar |
| **ITC Logo (Left)** | Header | `3.0%` | `4.2%` | `11.0%` | `8.2%` | Circular ITC crest |
| **Title + Authors + Email** | Header | `15.5%` | `3.8%` | `69.0%` | `9.4%` | Centered text; no repo/URL |
| **LMS'26 Logo (Right)** | Header | `86.0%` | `4.2%` | `11.0%` | `8.2%` | Four-petal LMS'26 logo |
| **ABSTRACT** | Full | `2.5%` | `14.5%` | `95.0%` | `7.5%` | 2-sentence intro + 2 side-by-side pill badges |
| **1. Motivation & RQs** | Left | `2.5%` | `23.0%` | `46.5%` | `16.0%` | 3 short 1-line RQs (aligns with Sec. 2) |
| **2. Experimental Setup** | Right | `51.0%` | `23.0%` | `46.5%` | `16.0%` | Phone mockup + 4 icons (left) / 3 street photos (right) |
| **3. Methodology (3.1 & 3.2)** | Left | `2.5%` | `40.0%` | `46.5%` | `43.5%` | **3.1** Flowchart + Decay Badges (`21.5%`) / **3.2** Flowchart + Q&A Cards (`22.0%`) |
| **4. Datasets & Comparisons** | Left | `2.5%` | `84.5%` | `46.5%` | `12.0%` | Visual 3-column flow (`Data → Compare → Held-Out Test`) |
| **5. Evaluation Protocol** | Right | `51.0%` | `40.0%` | `46.5%` | `12.0%` | 3 horizontal icon cards (Routing · Khmer VQA · Latency) |
| **6. Preliminary & Expected** | Right | `51.0%` | `53.0%` | `46.5%` | `22.5%` | Mini table + Bar Chart (`56% w`) + Amber Q&A Card (`42% w`) |
| **7. Challenges & Next Steps** | Right | `51.0%` | `76.5%` | `46.5%` | `8.5%` | 4-step horizontal/grid visual pipeline + 3 risk chips |
| **8. Key References** | Right | `51.0%` | `86.0%` | `46.5%` | `10.5%` | 8 compact IEEE items (aligns flush at `96.5%`) |
| **Bottom Footer Banner** | Full | `0.0%` | `97.5%` | `100.0%` | `2.5%` | Full-bleed dark-green bar |

---

## Top Banner & Header (Full Width)

- **Top Banner:** `LIFE MECHATRONICS SYMPOSIUM 2026  |  24–25 DECEMBER  |  ITC, PHNOM PENH`
- **Logos:** Left = `ITC` circular crest | Right = `LMS'26` four-petal logo
- **Title:**
  **Adaptive Safe Pedestrian Routing and Grounded Khmer Visual Q&A**  
  **for Visually Impaired Navigation in Urban Cambodia**
- **Authors:** **Din Pich¹\*, Sotheany Nou², Dona Valy²**
- **Affiliations:**
  ¹ Graduate School, Master of Engineering in Computer Science; ² Research and Innovation Center, ITC  
  Institute of Technology of Cambodia, Phnom Penh · `*din_pich@gsc.itc.edu.kh`

---

## ABSTRACT (Full Width — Compact)

Standard GPS apps send visually impaired pedestrians onto high-traffic or blocked Cambodian sidewalks and cannot answer questions about nearby Khmer signs. We combine **camera–GPS safe routing** with **grounded Khmer/English visual Q&A** on a mobile device.

- **Green Pill — Safe Router (`<= 3 km`):** Dynamic OSM + camera-hazard routing with `<= 30%` detour cap.
- **Amber Pill — Khmer Visual Q&A:** On-demand walkability checks & Khmer/EN logo/banner reading.

---

## LEFT COLUMN

### 1. MOTIVATION & RESEARCH QUESTIONS

*Scope: safe walking routes (`<= 3 km`) & scene/sign Q&A — not autonomous road crossing.*

- **RQ1 (Safe Routing):** Can OSM road risk + camera blockages yield safer routes within `+30%` distance?
- **RQ2 (Khmer Q&A):** How accurately can VLM + OCR check walkability and read Khmer logos/banners?
- **RQ3 (Grounding):** Does adding detector & route facts reduce VLM hallucinations vs. image-only?

*Test zones: RUPP / Russian Blvd · Tuol Kork · Phsar Thmei (`<= 3 km`).*

---

### 3. METHODOLOGY *(Visual Flowcharts — Zero Math Formulas)*

#### 3.1 Safe Router (`<= 3 km`) — Dynamic Camera–GPS Routing Flowchart

```mermaid
flowchart LR
    A["1. Edge Camera<br/>Detects < 5m Blockage"] --> B["2. Camera -> GPS Map<br/>Pin Hazard on OSM Street<br/>(GPS Gate <= 30 m)"]
    C["OSM Cambodia Map<br/>Road & Sidewalk Risk"] --> D["3. Street Risk Scoring<br/>Distance + Road Risk<br/>+ Active Blockages"]
    B --> D
    D --> E["4. Bounded Safe A*<br/>Max +30% Detour<br/>Loop-Free Reroute"]
    E --> F["Safe Walking Route<br/>vs. Shortest Path"]
```

**Visual Hazard Decay Strip (3 Colored Pill Cards Below Flowchart):**
- 🟡 **Transient (`20–45 min`):** Pedestrians, parked motorbikes
- 🟠 **Semi-Permanent (`6–12 hr`):** Vendor carts, street barriers
- 🔴 **Structural (`7–30 days`):** Potholes, open drains

#### 3.2 Grounded Khmer Visual Q&A — Trained Modular Pipeline

```mermaid
flowchart LR
    Q["Live Frame +<br/>Khmer / EN Voice"] --> OCR["Trained KhmerCRNN-CTC<br/>(48px CNN+BiLSTM+CTC)<br/>Exported .pt / .onnx"]
    Q --> DET["YOLO + Depth +<br/>Active Route State"]
    OCR & DET --> QA["Fine-Tuned Qwen2.5-1.5B<br/>LoRA (r=16) Grounded Q&A"]
    QA --> OUT["Concise Khmer / EN<br/>Spoken Answer"]
```

*(Highlight `QA` box in Warm Amber `#FFF8E7` with `#B45309` border.)*

**Compact Q&A Examples Table:**

| Task | Example Spoken Query (Khmer / EN) | Grounded Spoken Output |
| :--- | :--- | :--- |
| **Walkability** | *"តើផ្លូវខាងមុខនេះអាចដើរបានទេ?"* ("Can I walk ahead?") | Reports visible blockage (`2.5 m`) + uncertainty |
| **Logo / Banner** | *"សូមអានស្លាកយីហោ ឬបដាជុំវិញខ្ញុំ។"* ("Read logo/banner") | Reads Khmer/EN sign via OCR; asks closer view if blurred |
| **Detour Why** | *"ហេតុអ្វីបានជាប្រព័ន្ធប្តូរផ្លូវ?"* ("Why detour?") | Explains detour from newly pinned sidewalk hazard |

*Safety rule: `< 5 m` obstacle alerts always interrupt Q&A speech; never authorizes road crossing.*

---

### 4. DATASETS & EVALUATION FLOW *(Visual 3-Step Diagram)*

```mermaid
flowchart LR
    D["1. Real Experimental Data<br/>• Phnom Penh OSM (3,505 Nodes, 8,288 Edges)<br/>• KhmerST OCR (SoyVitou/KhmerST, 80/10/10)<br/>• 400 Bilingual Cambodia Q&A Pairs (80/10/10)<br/>• Next: 200 Field Scenes / 600 Human Q&As"] --> C["2. Models & Baselines<br/>• Shortest vs. Safe Balanced vs. Max Safe A*<br/>• Trained KhmerCRNN-CTC (40 ep, .pt/.onnx)<br/>• Fine-Tuned Qwen2.5-1.5B LoRA (r=16, 5 ep)"]
    C --> T["3. Held-Out Evaluation<br/>• 60 OSM OD Pairs + 20 Reroute Trials<br/>• Held-Out CER/WER + ROUGE-L/Lang Acc"]
```

---

## RIGHT COLUMN

### 2. EXPERIMENTAL SETUP *(Real Hardware, Cloud Training & Phnom Penh Zone)*

- **Left Panel — A. Edge App & Cloud Training Pipeline:**
  - Smartphone/Web live view + Colab T4 GPU model training (`KhmerCRNN-CTC` + `Qwen2.5-1.5B` LoRA).
  - 4 short icon labels:
    - 📷 **Camera (`< 5 m`):** YOLO + Depth
    - 📍 **GPS + Compass:** OSM Map-Match
    - ☁️ **Colab T4 GPU:** OCR + LoRA Q&A
    - 🛡️ **Priority:** `Alert > Turn > Q&A`
- **Right Panel — B. Phnom Penh Test Zone (`11.55–11.58°N, 104.85–104.92°E`):**
  - 3 square thumbnails with exact experimental scope:
    1. **Real OSM Graph** (`3,505 Nodes · 8,288 Edges`)
    2. **KhmerST Banners** (`Trained CRNN-CTC OCR`)
    3. **Bilingual Q&A** (`400 Starter → 600 Field`)

---

### 5. EVALUATION PROTOCOL *(3 Compact Icon Cards — Executed & Planned)*

- 🗺️ **Safe Routing (`60` OSM OD pairs + `20` blockages):** High-risk exposure (`m`) · Risk reduction (`%`) · Detour (`%`) · Solve (`ms`) · Detour recovery & false-reroute suppression (`%`)
- 🪧 **Khmer OCR (`KhmerST` held-out test):** Character Error Rate (`CER`) · Word Error Rate (`WER`) · Exact Match (`%`) · ONNX export
- 💬 **Bilingual Q&A (`Qwen2.5-1.5B` LoRA):** Char `ROUGE-L` · Exact Match (`%`) · Language Accuracy (`%`) · *Next: human hallucination/abstention audit on 600 field pairs*

---

### 6. PRELIMINARY & EXPERIMENTAL RESULTS

**Safe Routing Benchmark (`60` OD Pairs, Real Phnom Penh OSM Graph — `3,505` Nodes, `8,288` Edges):**

| Mode | Avg Dist | Detour | Risk Exposure | Risk Reduction | Solve |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Shortest** | `1,926 m` | `0.00%` | `796.0 m` | `0.0%` | `1.32 ms` |
| **Safe Balanced (`<= +30%`)** | **`2,058 m`** | **`+5.88%`** | **`313.7 m`** | **`60.6%`** | **`2.06 ms`** |
| **Max Safe (`<= +60%`)** | `2,128 m` | `+9.95%` | `265.9 m` | `66.6%` | `2.19 ms` |

*Closed-Loop Camera→GPS Rerouting: **`100.0%`** transient false-reroute suppression (`30` frames) · **`95.0%`** loop-free detour recovery (`20` blocked-street trials).*

**Side-by-Side Visual Panel Below Table:**
- **Left (`52%` width) — Grouped Bar Chart (`Real Phnom Penh OSM Safe Routing`):**
  - Dark-Green bars (`High-Risk Reduction`): `0.0%` · **`60.6%`** · `66.6%`
  - Slate bars (`Detour Overhead`): `0.0%` · **`+5.88%`** · `+9.95%`
- **Right (`46%` width) — Amber Callout Card (`Trained Khmer OCR & Bilingual Q&A`):**
  - 🪧 **Khmer OCR (`KhmerCRNN-CTC`, `KhmerST`, 40 ep):**
    - Val CER **`0.3110`** · Test CER **`0.3283`** · WER `0.8579` · EM `15.17%` (`.pt` + `.onnx`)
  - 💬 **Bilingual Q&A (`Qwen2.5-1.5B` LoRA `r=16`, 400 starter pairs):**
    - Char ROUGE-L **`0.9753`** · Exact Match **`90.0%`** · Lang Acc **`100.0%`**

---

### 7. CHALLENGES & NEXT STEPS *(Visual 4-Step Flow)*

`① Done: Real OSM + CRNN + LoRA Q&A` → `② Capture 200 Field Scenes / 600 Human Q&As` → `③ Fine-Tune OCR (80 ep) & Field Q&A` → `④ Supervised Phnom Penh Walks`

- **Key Risk Chips:** `GPS Drift (5–15 m)` · `Glare / Subscript Blur on Khmer Signs` · `On-Device Edge Latency`

---

### 8. KEY REFERENCES

1. P. E. Hart, N. J. Nilsson, and B. Raphael, "A formal basis for the heuristic determination of minimum cost paths," *IEEE Trans. Syst. Sci. Cybern.*, vol. 4, no. 2, pp. 100–107, 1968.
2. OpenStreetMap Contributors, "OpenStreetMap Cambodia Road and Pedestrian Network," 2026. [Online]. Available: https://www.openstreetmap.org
3. G. Varma et al., "IDD: A dataset for exploring problems of autonomous navigation in unconstrained environments," in *Proc. IEEE WACV*, 2019, pp. 1743–1751.
4. D. Arya et al., "RDD2022: A multi-national image dataset for automatic road damage detection," *Geoscience Data Journal*, 2024.
5. T.-Y. Lin et al., "Microsoft COCO: Common objects in context," in *Proc. ECCV*, 2014, pp. 740–755.
6. L. Yang et al., "Depth Anything V2," in *Proc. NeurIPS*, 2024.
7. A. Wang et al., "YOLOv10: Real-time end-to-end object detection," in *Proc. NeurIPS*, 2024.
8. V. Nom et al. (ViLa Lab, ITC), "KhmerST: A Low-Resource Khmer Scene Text Detection and Recognition Benchmark," in *Proc. ACCV*, 2024 (`arXiv:2410.18277`); Qwen Team, "Qwen2.5 Technical Report," `arXiv:2412.15115`, 2024.
9. D. Dakopoulos and N. G. Bourbakis, "Wearable obstacle avoidance electronic travel aids for blind: A survey," *IEEE Trans. Syst., Man, Cybern. C*, vol. 40, no. 1, pp. 25–35, 2010; W. Elmannai and K. Elleithy, "Sensor-based assistive devices for visually-impaired people: Current status, challenges, and future directions," *Sensors*, vol. 17, no. 3, p. 565, 2017.
10. Y. Yang and A. V. Diez-Roux, "Walking distance by trip purpose and population subgroups," *Am. J. Prev. Med.*, vol. 43, no. 1, pp. 11–19, 2012. (DOI: `10.1016/j.amepre.2012.03.015`)

---

## Bottom Footer (Full Width — Dark Green `#1B5E3A`)

*Research in progress — results reflect real Phnom Penh OSM routing (`3,505` nodes), KhmerST CRNN-CTC OCR, and 400-pair starter bilingual Q&A; supervised Phnom Penh field walks & 600 human-annotated Q&As are next.*
