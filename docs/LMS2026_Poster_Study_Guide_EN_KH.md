# LMS 2026 Poster Study & Presentation Guide (English + ភាសាខ្មែរ)

**Event:** International Symposium on Life Mechatronics (LMS 2026) | 24–25 December 2026 | ITC, Phnom Penh, Cambodia  
**Poster:** POSTER #10 · SUBMISSION ID 18  
**Title:** *Adaptive Safe Navigation and Bilingual Scene Q&A for Visually Impaired Pedestrians in Urban Cambodia*  
**ចំណងជើង (KH):** *ប្រព័ន្ធនាំផ្លូវសុវត្ថិភាពបត់បែន និងការសួរឆ្លើយទិដ្ឋភាពពីរភាសា សម្រាប់ជនពិការភ្នែកដើរថ្មើរជើងក្នុងទីក្រុងកម្ពុជា*

---

## Abstract / សេចក្តីសង្ខេប

- **English:** Standard GPS apps route visually impaired pedestrians onto high-traffic roads or blocked Cambodian sidewalks and cannot read nearby Khmer street text. We combine **two parts in one approach**:
  1. **Safe Navigation**: uses **OpenStreetMap (OSM) road risk** + **real-time camera hazards** to find safe short-distance routes (≤ 3 km).
  2. **Khmer Visual Q&A**: provides on-demand walkability checks and reads Khmer/English street text (e.g., Street 132) via OCR.
- **ភាសាខ្មែរ:** កម្មវិធី GPS ធម្មតាច្រើនតែនាំជនពិការភ្នែកទៅលើផ្លូវដែលមានចរាចរណ៍មមាញឹក ឬចិញ្ចើមផ្លូវដែលត្រូវបានបិទ ហើយមិនអាចអានអក្សរខ្មែរនៅតាមផ្លូវបានទេ។ យើងរួមបញ្ចូល **២ ផ្នែកក្នុងប្រព័ន្ធតែមួយ**៖
  1. **ប្រព័ន្ធនាំផ្លូវសុវត្ថិភាព (Safe Navigation)**៖ ប្រើ **កម្រិតហានិភ័យផ្លូវពី OpenStreetMap (OSM)** + **ឧបសគ្គពីកាមេរ៉ាផ្ទាល់** ដើម្បីរកផ្លូវដើរខ្លីដែលមានសុវត្ថិភាព (≤ 3 km)។
  2. **ប្រព័ន្ធសួរឆ្លើយទិដ្ឋភាពជាភាសាខ្មែរ (Khmer Visual Q&A)**៖ ពិនិត្យមើលថាផ្លូវអាចដើរបានឬទេ និងអានអក្សរខ្មែរ/អង់គ្លេសលើផ្លាកផ្លូវ (ឧ. ផ្លូវ ១៣២) តាមរយៈ OCR។

---

## Part 1: Motivation & Research Questions / ផ្នែកទី ១៖ មូលហេតុ និងសំណួរស្រាវជ្រាវ

### Flow / លំហូរ
`Problem (Unsafe GPS + No Khmer OCR)` → `Scope (One unified approach; NOT road-crossing authorization)` → `3 Research Questions (RQ1, RQ2, RQ3)`

### Key Points (EN & KH)
- **In Scope (ក្នុងវិសាលភាព):** One combined system for OSM + camera safe routing and Khmer/English Q&A. / ប្រព័ន្ធរួមតែមួយសម្រាប់រកផ្លូវសុវត្ថិភាព (OSM + កាមេរ៉ា) និងសួរឆ្លើយភាសាខ្មែរ។
- **Out of Scope (ក្រៅវិសាលភាព):** Does **not** detect/authorize road crossing. / **មិន**អនុញ្ញាត ឬសម្រេចចិត្តឱ្យឆ្លងផ្លូវថ្នល់ជំនួសមនុស្សទេ។
- **RQ1 — Road Risk `[2]`:** *Can OSM data give road risk and route blockage?* / តើទិន្នន័យ OSM អាចផ្តល់កម្រិតហានិភ័យផ្លូវ និងការបិទផ្លូវបានដែរឬទេ?
- **RQ2 — Short Routes `[1][2]`:** *Can combining OSM with the real-time camera produce safe short-distance routes?* / តើការរួមបញ្ចូល OSM ជាមួយកាមេរ៉ាផ្ទាល់ អាចបង្កើតផ្លូវខ្លីដែលមានសុវត្ថិភាពបានដែរឬទេ?
- **RQ3 — Khmer Q&A `[8]`:** *How accurately can trained Khmer OCR and VLM answer questions in real time?* / តើម៉ូដែល Khmer OCR និង VLM ដែលបានបង្រៀន អាចឆ្លើយសំណួរទាន់ពេលវេលាបានត្រឹមត្រូវកម្រិតណា?

---

## Part 2: Methodology / ផ្នែកទី ២៖ វិធីសាស្ត្រស្រាវជ្រាវ

### Main 4-Step Pipeline / លំហូរមេ ៤ ជំហាន
`1. Camera (Live video)` → `2. Segmentation (Obstacles + Depth [6][7])` → `3. Navigation + Q&A (Safe route & grounded answer)` → `4. Spoken Audio (Khmer / EN)`

---

### 2.1 Safe Navigation (≤ 3 km `[10]`) — Dynamic Camera–GPS Routing
**Flow / លំហូរ៖**
`Navigation` → `GPS pin on OSM street [2]` → `Risk score (static OSM + camera hazards)` → `Bounded A* search [1] (least-risk path, detour capped)` → `Safe route`

**Key Words & Formulas / ពាក្យគន្លឹះ និងរូបមន្ត៖**
- **Bounded A\* (`[1]`):**
  $$f(n) = g(n) + h(n)$$
  - $g(n)$ = accumulated route cost (distance + road risk + live camera hazard penalty) / តម្លៃផ្លូវសរុប (ចម្ងាយ + ហានិភ័យផ្លូវ + ឧបសគ្គកាមេរ៉ា)។
  - $h(n)$ = straight-line heuristic distance to goal / ចម្ងាយត្រង់ទៅកាន់គោលដៅ។
  - **Bounded (កំណត់ដែនកំណត់):** Caps maximum detour relative to the shortest path (**≤ +30%** for Safe Balanced, **≤ +60%** for Max Safe) so the route never gets unreasonably long. / កំណត់ព្រំដែនផ្លូវវាងមិនឱ្យឆ្ងាយលើស **+30%** ឬ **+60%** នៃផ្លូវខ្លីបំផុត។
- **Detour (ផ្លូវវាង / ការដើរវាង):** Alternate safer route around a busy or blocked street.
  $$\text{Detour} = \frac{L_{\text{Safe}} - L_{\text{Shortest}}}{L_{\text{Shortest}}} = +5.88\%$$
- **Risk Reduction (ការកាត់បន្ថយហានិភ័យ):**
  $$\text{Risk Reduction} = 1 - \frac{E_{\text{Safe}}}{E_{\text{Shortest}}} = 1 - \frac{313.7}{796.0} = 60.6\%$$
- **Solve Time (ពេលវេលាគណនាផ្លូវ):** **2.06 ms** per Bounded A\* query.
- **Dynamic Feedback:** When the camera detects a blocked sidewalk (e.g., parked motorbike at **2.5 m**), it pins a hazard on the OSM edge and triggers a fast detour onto a quieter residential sidewalk. / ពេលកាមេរ៉ាឃើញឧបសគ្គបិទផ្លូវ (ឧ. ម៉ូតូចតចម្ងាយ 2.5m) វាបន្ថែមហានិភ័យលើផែនទី OSM ហើយគណនាផ្លូវវាងថ្មីភ្លាមៗ។

---

### 2.2 Grounded Khmer Visual Q&A — Walkability & Text Reading
**Flow / លំហូរ៖**
`Camera View + Voice Question ("Walkable? / Read text")` → `1. KhmerCRNN-CTC [8] (Reads Khmer/EN street signs)` → `2. Context Grounding (Adds <5 m hazards + A* route [6][7])` → `3. Qwen2.5-1.5B LoRA (Answers safely in Khmer/EN)` → `Spoken Audio (Walkability / Text OCR / Detour Why)`

**Key Words & Safety Rule / ពាក្យគន្លឹះ និងច្បាប់សុវត្ថិភាព៖**
- **Grounded Q&A (ការឆ្លើយសំណួរផ្អែកលើទិន្នន័យពិត):** The LLM answers strictly using real detections, depth, OCR text, and A\* route facts—**no guessing / no hallucination**. / ឆ្លើយផ្អែកលើទិន្នន័យពិតពីកាមេរ៉ា OCR និងផ្លូវ A\* ដោយមិនស្មានផ្តេសផ្តាស។
- **Safety Rule `[9]` (ច្បាប់សុវត្ថិភាព):** Obstacle alerts **< 5 m** always interrupt Q&A speech; the system **never authorizes road crossing**. / ការព្រមានឧបសគ្គចម្ងាយ **< 5 ម៉ែត្រ** តែងតែកាត់ផ្តាច់សំឡេង Q&A ជាអាទិភាព ហើយមិនដែលអនុញ្ញាតឱ្យឆ្លងផ្លូវឡើយ។

---

## Part 3: Experimental Setup / ផ្នែកទី ៣៖ ការរៀបចំប្រព័ន្ធពិសោធន៍

### Flow / លំហូរ
`Panel A: Smartphone Sensors (Camera + Mic + GPS) & AR HUD (<50 ms)` → `Panel B: AI Models & Routing Engine`

| Component | English Description | ការពន្យល់ជាភាសាខ្មែរ |
| :--- | :--- | :--- |
| **A. Mobile App** | Smartphone AR HUD (`EDGE-NAV · <50 ms`), **Camera** (path view), **Microphone** (Khmer/EN voice Q&A), **GPS** (pins user on OSM street `[2]`). | កម្មវិធីទូរស័ព្ទ AR HUD (`<50 ms`), **កាមេរ៉ា** (ថតផ្លូវខាងមុខ), **មីក្រូហ្វូន** (សួរសំណួរខ្មែរ/អង់គ្លេស), **GPS** (កំណត់ទីតាំងលើផែនទី OSM)។ |
| **YOLOv10 `[7]`** | Real-time object detection for motorbikes, carts, pedestrians. | ចាប់សញ្ញាឧបសគ្គភ្លាមៗ (ម៉ូតូ រទេះ មនុស្ស)។ |
| **Depth Anything V2 `[6]`** | Single-camera depth estimation (distance to each obstacle in meters). | ប៉ាន់ស្មានចម្ងាយឧបសគ្គជាម៉ែត្រ ដោយប្រើតែកាមេរ៉ាទូរស័ព្ទធម្មតា។ |
| **Bounded A\* `[1][2]`** | Safe navigation on real Phnom Penh OSM graph (3,505 nodes). | ក្បួនដោះស្រាយរកផ្លូវសុវត្ថិភាពលើផែនទីភ្នំពេញ OSM (3,505 nodes)។ |
| **CRNN-CTC + Qwen2.5 LoRA `[8]`** | Trained on Colab T4 GPU; exported to ONNX + PEFT adapter. | បង្រៀនលើ Colab T4 GPU និងនាំចេញជា ONNX (OCR) + LoRA/PEFT (Q&A)។ |

---

## Part 4: Datasets / ផ្នែកទី ៤៖ សំណុំទិន្នន័យ

| Dataset | Key Numbers / Contents (EN) | ការពន្យល់ជាភាសាខ្មែរ |
| :--- | :--- | :--- |
| **Phnom Penh OSM `[2]`** | **3,505 nodes** (intersections), **8,288 edges** (road/sidewalk segments), **60 OD** (Origin–Destination test trips). | ផែនទីភ្នំពេញពិត៖ **3,505 ចំណុចប្រសព្វ**, **8,288 កំណាត់ផ្លូវ**, និង **ដំណើរសាកល្បង 60 គូ (OD)**។ |
| **COCO `[5]`** | General everyday street objects (people, cars, motorbikes, signs). | ទិន្នន័យវត្ថុទូទៅលើដងផ្លូវ (មនុស្ស ឡាន ម៉ូតូ ផ្លាកសញ្ញា)។ |
| **IDD `[3]`** | Unstructured Asian street scenes (mixed traffic, tuk-tuks, roadside clutter — close to Phnom Penh). | ទិន្នន័យផ្លូវចម្រុះបែបអាស៊ី (ចរាចរណ៍មិនរៀបរយ កង់បី តូបលក់ដូរ ស្រដៀងភ្នំពេញ)។ |
| **RDD2022 `[4]`** | Road surface damage (potholes, cracks, broken pavement). | ទិន្នន័យផ្លូវខូចខាត (ជង្ហុក ស្នាមប្រេះ ផ្លូវបែកបាក់)។ |
| **KhmerST `[8]`** | Low-resource Cambodian street-sign OCR benchmark (Khmer subscripts + English). | ទិន្នន័យអក្សរខ្មែរលើផ្លាកផ្លូវពិត (មានជើងអក្សរខ្មែរ និងអង់គ្លេស)។ |
| **Bilingual Q&A Starter** | 400 starter Khmer/EN grounded Q&A pairs (expanding to 600 field pairs). | គូសំណួរ-ចម្លើយដំបូង 400 គូ (ខ្មែរ/អង់គ្លេស) និងពង្រីកដល់ 600 គូជាក់ស្តែង។ |

---

## Part 5: Evaluation / ផ្នែកទី ៥៖ ការវាយតម្លៃ

### 4-Step Flow / លំហូរ ៤ ជំហាន
`E1 Held-out test (80/10/10 split & 60 OD)` → `E2 Run models (A* search; CRNN & LoRA)` → `E3 Verify (Auto metrics + field audit)` → `E4 Compare (Score with metrics below)`

- **E1 (80/10/10 split & 60 OD):** 80% Train / 10% Val / 10% unseen Test + 60 Phnom Penh OD routes. / បែងចែកទិន្នន័យ 80/10/10 និងគូផ្លូវតេស្ត 60 OD។
- **E2 (Run models):** Run Bounded A\*, CRNN-CTC, and Qwen2.5 LoRA on test sets. / ដំណើរការម៉ូដែលទាំង 3 លើទិន្នន័យតេស្ត។
- **E3 (Verify):** Automatic scripts (CER, ROUGE-L, detour %) + real street field audit. / ផ្ទៀងផ្ទាត់ដោយរង្វាស់ស្វ័យប្រវត្តិ + ការពិនិត្យផ្ទាល់លើផ្លូវ។
- **E4 (Compare):** Compare against baselines using the metrics below. / ប្រៀបធៀបពិន្ទុជាមួយវិធីសាស្ត្រមូលដ្ឋាន។

| Task / ភារកិច្ច | Key Metrics (↑ higher · ↓ lower) | What It Checks (EN / KH) |
| :--- | :--- | :--- |
| **Safe routing `[1][2]`** | Risk reduction (%) ↑ · Detour (%) ↓ · Solve (ms) ↓ | Safer short path & fast detour recovery / ផ្លូវសុវត្ថិភាពខ្លី និងរកផ្លូវវាងលឿន |
| **Khmer OCR `[8]`** | Char Error Rate (CER) ↓ · Exact Match (%) ↑ | Accurate Khmer/EN street text reading / ភាពត្រឹមត្រូវនៃការអានអក្សរខ្មែរ/អង់គ្លេស |
| **Bilingual Q&A `[8]`** | ROUGE-L ↑ · Exact Match (%) ↑ · Lang Acc (%) ↑ | Grounded Khmer/EN answers, no guessing / ចម្លើយផ្អែកលើការពិត ត្រឹមត្រូវតាមភាសា |
| **Live system `[6][7][9]`** | Latency (ms) ↓ · <5 m alert (%) ↑ · GPS drift (m) ↓ | Real-time warning before speech / ការព្រមានឧបសគ្គទាន់ពេលវេលាមុនសំឡេង Q&A |

---

## Part 6: Preliminary & Experimental Results / ផ្នែកទី ៦៖ លទ្ធផលពិសោធន៍ដំបូង

### 6.1 Safe Routing (60 OD · Real Phnom Penh OSM)
| Mode | High-Risk Exposure (m) | Risk Reduction (↑) | Detour Overhead (↓) | Solve Time (↓) |
| :--- | :---: | :---: | :---: | :---: |
| **Shortest** | 796.0 m | 0.0% | 0.00% | 1.32 ms |
| **Safe Balanced (≤ +30%) `[1]`** | **313.7 m** | **60.6%** | **+5.88%** | **2.06 ms** |
| **Max Safe (≤ +60%)** | 265.9 m | **66.6%** | +9.95% | 2.19 ms |

### 6.2 Trained Khmer OCR & Bilingual Q&A
- **Khmer OCR (CRNN-CTC, 40 epochs, KhmerST `[8]`):**
  - **Val CER:** `0.3110` ↓ | **Test CER:** `0.3283` ↓ | **Exact Match:** `15.17%` ↑ | **WER:** `0.8579` | Exported `.pt / .onnx`
- **Bilingual Q&A (Qwen2.5-1.5B LoRA r=16 `[8]`):**
  - **ROUGE-L:** `0.9753` ↑ | **Exact Match:** `90.0%` ↑ | **Language Accuracy:** `100%` ↑ (400 starter pairs)
- **Closed-Loop Reliability:**
  - **100%** transient pedestrian suppression (30 frames) / ទប់ស្កាត់ការរាប់មនុស្សដើរឆ្លងកាត់បណ្តោះអាសន្នជាឧបសគ្គអចិន្ត្រៃយ៍បាន 100%។
  - **95%** loop-free detour recovery (20 trials) / ការរកផ្លូវវាងដោយគ្មានការដើរវិលជុំវិញបាន 95%។

---

## Part 7: Challenges & Next Steps / ផ្នែកទី ៧៖ បញ្ហាប្រឈម និងជំហានបន្ទាប់

| Challenges (EN / KH) | Solution / Next Steps (EN / KH) |
| :--- | :--- |
| **GPS drift (5–15 m)** / ភាពលម្អៀង GPS (5–15 m) | Apply **≤ 30 m drift gate** / ប្រើតម្រងកំណត់ព្រំដែនលម្អៀង ≤ 30 m |
| **Khmer subscript blur (CER 0.33)** / ជើងអក្សរខ្មែរព្រិល | Fine-tune **80-epoch CRNN** `[8]` / បង្រៀន CRNN បន្ថែមដល់ 80 epochs |
| **Starter Q&A gap (400 pairs)** / ទិន្នន័យ Q&A នៅតិច | Expand to **200 real scenes / 600 field Q&As** + **supervised Phnom Penh walks** / ពង្រីកដល់ 200 ទិដ្ឋភាព / 600 Q&As និងសាកល្បងដើរផ្ទាល់នៅភ្នំពេញ |

---

## Part 8: Key References — Literature Review (`[1]`–`[10]`) / ផ្នែកទី ៨៖ ឯកសារយោង និងការពិនិត្យអក្សរសិល្ប៍

| Ref | Citation | What They Did & Method (EN) | Why You Added It (EN) | ហេតុផលដែលអ្នកដាក់បញ្ចូល (KH) |
| :--- | :--- | :--- | :--- | :--- |
| **`[1]`** | Hart, Nilsson & Raphael, *IEEE TSSC*, 1968 | Formalized **A\* heuristic graph search** (`f = g + h`) for optimal minimum-cost paths. | Foundation of your **Bounded Safe A\*** router (extends `g` with road risk + detour cap). | ជាមូលដ្ឋាននៃក្បួនដោះស្រាយ **Bounded A\*** សម្រាប់រកផ្លូវសុវត្ថិភាព និងកំណត់ផ្លូវវាង។ |
| **`[2]`** | OpenStreetMap Contributors, 2026 | Open crowd-mapped road & pedestrian network with road-class and sidewalk tags. | Provides your **real Phnom Penh graph (3,505 nodes, 8,288 edges)** & baseline road-risk priors. | ផ្តល់ផែនទីផ្លូវពិតប្រាកដនៅភ្នំពេញ (3,505 nodes, 8,288 edges) ដោយឥតគិតថ្លៃ និងប្រើ Offline បាន។ |
| **`[3]`** | Varma et al. (IDD), *IEEE WACV*, 2019 | Dataset of **unstructured developing-world streets** (mixed traffic, tuk-tuks, stalls). | Matches chaotic Phnom Penh streets far better than clean Western datasets. | ទិន្នន័យផ្លូវចម្រុះបែបអាស៊ីដែលស្រដៀងខ្លាំងនឹងស្ថានភាពផ្លូវនៅភ្នំពេញ។ |
| **`[4]`** | Arya et al. (RDD2022), *Geoscience Data J.*, 2024 | Multi-national smartphone dataset (47k+ images) for **potholes & road cracks**. | Teaches detector to find **potholes & broken pavement** (tripping hazards). | ជួយឱ្យប្រព័ន្ធស្គាល់ **ជង្ហុក និងផ្លូវខូច** ការពារជនពិការភ្នែកពីការដួល។ |
| **`[5]`** | Lin et al. (MS COCO), *ECCV*, 2014 | Standard 80-class everyday object detection benchmark (people, cars, motorbikes). | Gives YOLOv10 strong baseline recognition for everyday street obstacles. | ជាទិន្នន័យមូលដ្ឋានសម្រាប់ស្គាល់វត្ថុទូទៅលើដងផ្លូវ (មនុស្ស ម៉ូតូ រថយន្ត)។ |
| **`[6]`** | Yang et al. (Depth Anything V2), *NeurIPS*, 2024 | Monocular depth foundation model (DINOv2 + synthetic/pseudo-labeled data) from **one RGB camera**. | Estimates **obstacle distance in meters** from a regular phone camera (no LiDAR needed). | ប៉ាន់ស្មានចម្ងាយឧបសគ្គជាម៉ែត្រដោយប្រើតែកាមេរ៉ាទូរស័ព្ទធម្មតា (មិនបាច់ប្រើ LiDAR)។ |
| **`[7]`** | Wang et al. (YOLOv10), *NeurIPS*, 2024 | **NMS-free end-to-end real-time object detector** using dual label assignments. | Enables **`< 50 ms`** mobile/edge obstacle detection (motorbikes, carts, pedestrians). | ចាប់សញ្ញាឧបសគ្គបានលឿនទាន់ពេលវេលា (`< 50 ms`) លើទូរស័ព្ទ/Edge device។ |
| **`[8]`** | Nom et al. (KhmerST, ViLa Lab ITC, *ACCV* 2024) & Qwen Team (Qwen2.5, 2024) | **KhmerST**: low-resource Khmer street-text benchmark. **Qwen2.5**: strong multilingual LLM. | Used to train your **CRNN-CTC OCR** (`Val CER 0.3110`) and **Qwen2.5-1.5B LoRA Q&A** (`ROUGE-L 0.9753`). | ប្រើ **KhmerST** (ViLa Lab, ITC) បង្រៀន Khmer OCR និង **Qwen2.5 LoRA** សម្រាប់ Q&A ២ ភាសា។ |
| **`[9]`** | Dakopoulos & Bourbakis, *IEEE TSMC-C*, 2010 | Survey of 22 wearable **Electronic Travel Aids (ETAs)** for blind users & safety guidelines. | Justifies your **safety rule**: `< 5 m` alerts interrupt Q&A; never authorizes road crossing. | គាំទ្រ **ច្បាប់សុវត្ថិភាព**៖ ការព្រមាន `< 5 m` កាត់ផ្តាច់ Q&A និងមិនអនុញ្ញាតឱ្យឆ្លងផ្លូវ។ |
| **`[10]`** | Yang & Diez-Roux, *Am. J. Prev. Med.*, 2012 | Empirical study showing most daily pedestrian trips are **short-distance (under 2–3 km)**. | Justifies scoping Safe Navigation to **≤ 3 km** walking trips where small detours work well. | បញ្ជាក់ហេតុផលដែលប្រព័ន្ធផ្តោតលើការដើរចម្ងាយខ្លី (**≤ 3 km**) ព្រោះការដើរវាងតិចតួចមានប្រសិទ្ធភាព។ |

---

## Why `< 5 m` and `≤ 3 km`? / ហេតុអ្វីជ្រើសរើស `< 5 m` និង `≤ 3 km`?

Reviewers frequently ask *where these two thresholds come from* and *what happens if you make them smaller or bigger*. Both are grounded in **published references (`[9]`, `[10]`)** plus **human-factors & mobile engineering trade-offs**:

### 1. Why `< 5 m` for Obstacle Alerts? (ហេតុអ្វីព្រមានឧបសគ្គ `< 5 m`?)
- **Reference `[9]` (Dakopoulos & Bourbakis, 2010):** Wearable blind ETAs target a **~1–5 m** warning zone—beyond a white cane's ~1–1.2 m reach, without flooding the user with distant noise.
- **Human-factors + Depth `[6]`:** At normal walking speed (**1.0–1.4 m/s**), **5 m** gives **~3.5–5 seconds** to react while staying inside the most accurate range of single-camera depth (Depth Anything V2).

| Setting | What Happens (English) | ផលប៉ះពាល់ (ភាសាខ្មែរ) |
| :--- | :--- | :--- |
| **Too small (`< 1–2 m`)** | Only **~1–1.5 s** reaction time (nearly the same as a white cane) — **too late** to slow down or step around a parked motorbike/pothole. | ពេលប្រតិកម្មខ្លីពេក (**~1–1.5 វិនាទី**) ស្មើនឹងឈើច្រត់ស — **យឺតពេក** មិនទាន់បន្ថយល្បឿន ឬគេចឧបសគ្គ។ |
| **`< 5 m` (Our choice)** | **~3.5–5 s** reaction window; extends beyond the white cane (`[9]`); high monocular depth accuracy (`[6]`). | ផ្តល់ពេល **~3.5–5 វិនាទី** គ្រប់គ្រាន់ដើម្បីគេច; ឆ្ងាយជាងឈើច្រត់ស (`[9]`); ការវាស់ចម្ងាយកាមេរ៉ាត្រឹមត្រូវខ្ពស់ (`[6]`)។ |
| **Too big (`> 8–10 m`)** | **Audio overload & false alarms** from distant people/vehicles that move away before arrival; **higher depth error** at long range; constantly interrupts Q&A. | **រំខានសំឡេងច្រើនពេក និងព្រមានខុស** ពីមនុស្ស/យានយន្តនៅឆ្ងាយ; ភាពលម្អៀងចម្ងាយកាមេរ៉ាខ្ពស់; កាត់ផ្តាច់ Q&A ញឹកញាប់។ |

---

### 2. Why `≤ 3 km` for Safe Navigation? (ហេតុអ្វីកំណត់ផ្លូវដើរ `≤ 3 km`?)
- **Reference `[10]` (Yang & Diez-Roux, 2012):** Everyday walking trips are short (median ~0.8–1.1 km, **>90% under 2–3 km**); longer trips in Phnom Penh are taken by tuk-tuk or bus.
- **Practicality + Edge Speed:** Within `≤ 3 km`, a **+5.88%** detour is only **~60–175 m** (1–2 min extra), and Bounded A\* solves in **2.06 ms**.

| Setting | What Happens (English) | ផលប៉ះពាល់ (ភាសាខ្មែរ) |
| :--- | :--- | :--- |
| **Too small (`< 0.5–1 km`)** | Too short for many real daily trips (market, clinic, campus); fewer parallel streets for Bounded A\* to find a safer detour. | ខ្លីពេកសម្រាប់ការដើរប្រចាំថ្ងៃ (ផ្សារ គ្លីនិក សាលា); មានផ្លូវជម្រើសតិចពេកសម្រាប់រកផ្លូវវាងសុវត្ថិភាព។ |
| **`≤ 3 km` (Our choice)** | Covers **>90%** of real walking trips (`[10]`); **+5.88%** detour is only ~60–175 m; fast **2.06 ms** Bounded A\* on mobile. | គ្របដណ្តប់ **>90%** នៃការដើរប្រចាំថ្ងៃ (`[10]`); ផ្លូវវាង +5.88% បន្ថែមតែ ~60–175 m; គណនាលឿន **2.06 ms**។ |
| **Too big (`> 5–10 km`)** | Rarely walked on foot in Phnom Penh (tuk-tuk/bus instead, `[10]`); even a 6–10% detour adds **500 m–1 km** of tiring walking; larger OSM graph slows edge routing. | កម្រដើរថ្មើរជើងនៅភ្នំពេញ (គេជិះកង់បី/ឡានក្រុង); ផ្លូវវាង 6–10% បន្ថែមដល់ **500 m–1 km** នាំឱ្យហត់; ក្រាហ្វធំធ្វើឱ្យគណនាយឺតជាងមុន។ |

---

## Reviewer Q&A Preparation / ការឆ្លើយតបសំណួរគណៈកម្មការ (Reviewer Q&A)

**Reviewer Question:**
> *"The system would be useful for foreign tourists. However, how is accuracy verified? By the way, should traffic light be considered too in the navigation?"*

### 1. Useful for Foreign Tourists / មានប្រយោជន៍សម្រាប់ភ្ញៀវទេសចរបរទេស
- **English:** Thank you—yes! Although our primary target is **visually impaired pedestrians** (with strict `< 5 m` safety-first audio alerts), the same **Khmer-to-English street-sign OCR**, **bilingual Q&A**, and **safe walkable routing** directly help foreign tourists who cannot read Khmer script or judge which Phnom Penh streets have walkable sidewalks.
- **ភាសាខ្មែរ:** បាទ/ចាស ត្រឹមត្រូវណាស់! ទោះបីជាគោលដៅចម្បងរបស់យើងគឺ **ជនពិការភ្នែក** ក៏ដោយ ក៏មុខងារ **អានផ្លាកផ្លូវខ្មែរ-អង់គ្លេស (OCR)**, **Q&A ២ ភាសា**, និង **ការនាំផ្លូវដើរមានសុវត្ថិភាព** អាចជួយភ្ញៀវទេសចរបរទេសដែលមិនចេះអានអក្សរខ្មែរ ឬមិនស្គាល់ផ្លូវដើរនៅភ្នំពេញបានដូចគ្នា។

### 2. How Is Accuracy Verified? / តើផ្ទៀងផ្ទាត់ភាពត្រឹមត្រូវដោយរបៀបណា?
- **English:** We verify accuracy at **four levels** (`E1–E4` in Section 5 & results in Section 6):
  1. **Safe Routing (Real Phnom Penh OSM):** Tested on **60 Origin–Destination (OD) pairs** across **3,505 nodes / 8,288 edges**, comparing Shortest vs. Safe Balanced vs. Max Safe using **Risk Reduction (60.6% / 66.6%)**, **Detour (+5.88% / +9.95%)**, **Solve Time (2.06 ms)**, plus closed-loop tests (**100%** transient pedestrian suppression over 30 frames; **95%** loop-free detour recovery over 20 trials).
  2. **Khmer OCR (`KhmerST [8]`):** Evaluated on a strict **80/10/10 held-out split** using **CER** (`Val 0.3110`, `Test 0.3283`), **WER** (`0.8579`), and **Exact Match** (`15.17%`).
  3. **Bilingual Q&A (`Qwen2.5 LoRA`):** Evaluated on held-out pairs using **ROUGE-L (`0.9753`)**, **Exact Match (`90.0%`)**, and **Language Accuracy (`100%`)**.
  4. **Field Audit (Next Step):** Human verification on **200 real Phnom Penh scenes / 600 field Q&As** and **supervised walking trials** to verify real-world `< 5 m` obstacle alert recall and GPS drift (`≤ 30 m` gate).
- **ភាសាខ្មែរ:** យើងផ្ទៀងផ្ទាត់ភាពត្រឹមត្រូវតាម **៤ កម្រិត**៖
  1. **ការនាំផ្លូវសុវត្ថិភាព (OSM ភ្នំពេញពិត)**៖ តេស្តលើ **60 OD pairs** (3,505 nodes / 8,288 edges) ដោយវាស់ **Risk Reduction (60.6% / 66.6%)**, **Detour (+5.88% / +9.95%)**, **Solve Time (2.06 ms)**, និងការតេស្ត **100%** ទប់ស្កាត់មនុស្សដើរឆ្លងកាត់បណ្តោះអាសន្ន + **95%** ផ្លូវវាងមិនវិលជុំ។
  2. **Khmer OCR (`KhmerST`)**៖ តេស្តលើទិន្នន័យ **80/10/10 held-out** ដោយវាស់ **CER** (`Val 0.3110`, `Test 0.3283`), **WER**, និង **Exact Match**។
  3. **Bilingual Q&A (`Qwen2.5 LoRA`)**៖ វាស់ដោយ **ROUGE-L (`0.9753`)**, **Exact Match (`90.0%`)**, និង **Language Accuracy (`100%`)**។
  4. **ការផ្ទៀងផ្ទាត់ជាក់ស្តែង (Field Audit)**៖ បន្តពង្រីកដល់ **200 ទិដ្ឋភាពពិត / 600 Q&As** និង **ការសាកល្បងដើរក្រោមការត្រួតពិនិត្យនៅភ្នំពេញ** ដើម្បីពិនិត្យការព្រមាន `< 5 m` និង GPS drift។

### 3. Should Traffic Lights Be Considered in Navigation? / តើគួរពិចារណាភ្លើងស្តុបក្នុងការនាំផ្លូវដែរឬទេ?
- **English:** **Not in our current scope—it is under consideration for future work.** Right now, we focus on **safe sidewalk routing (OSM + camera obstacles)** and **Khmer Visual Q&A**, and we intentionally exclude road-crossing / traffic-light decisions for safety (`[9]`, since glare or red-light-running vehicles in Phnom Penh make automated crossing risky). In future work, we may consider **OSM traffic-signal locations** only as a route-planning preference (preferring signalized intersections), while still never authorizing road crossing.
- **ភាសាខ្មែរ:** **បច្ចុប្បន្នយើងមិនទាន់ផ្តោត ឬអនុវត្តលើភ្លើងស្តុបនៅឡើយទេ — វាស្ថិតក្នុងការពិចារណាសម្រាប់ការងារនាពេលអនាគត។** ពេលនេះប្រព័ន្ធផ្តោតលើ **ការនាំផ្លូវដើរតាមចិញ្ចើមផ្លូវប្រកបដោយសុវត្ថិភាព (OSM + កាមេរ៉ា)** និង **Khmer Visual Q&A** ហើយយើងមិនធ្វើការសម្រេចចិត្តឆ្លងផ្លូវ ឬភ្លើងស្តុបឡើយ ដើម្បីធានាសុវត្ថិភាព (`[9]`)។ នាពេលអនាគត យើងអាចពិចារណាបន្ថែមទីតាំងភ្លើងស្តុបពី OSM សម្រាប់ជ្រើសរើសផ្លូវបំបែកដែលមានសុវត្ថិភាពជាង ប៉ុន្តែនៅតែមិនអនុញ្ញាតឱ្យឆ្លងផ្លូវដោយស្វ័យប្រវត្តិឡើយ។

---

## Quick 60-Second Oral Pitch / ការបង្ហាញខ្លី ៦០ វិនាទី

### English
> *"Hello, this is Poster #10. Standard GPS apps only find the shortest path, which often sends visually impaired pedestrians in Phnom Penh onto high-traffic roads or blocked sidewalks, and they cannot read Khmer street signs. Our system combines two modules in one smartphone pipeline: first, **Bounded A\* Safe Navigation** fuses OpenStreetMap road risk (3,505 nodes, 8,288 edges) with real-time YOLOv10 + Depth Anything V2 hazards—cutting high-risk exposure by **60.6%** with only a **+5.88%** average detour in **2.06 ms**. Second, **Grounded Khmer Visual Q&A** uses our trained **CRNN-CTC Khmer OCR** (Val CER 0.3110) and **Qwen2.5-1.5B LoRA** (ROUGE-L 0.9753, 90% Exact Match) to answer walkability and street-sign questions in Khmer or English, while strictly enforcing that **< 5 m** obstacle alerts always interrupt speech and the app never authorizes road crossing."*

### ភាសាខ្មែរ
> *"សួស្តី! នេះគឺជា Poster លេខ ១០។ កម្មវិធី GPS ធម្មតារកតែផ្លូវខ្លីបំផុត ដែលជារឿយៗនាំជនពិការភ្នែកនៅភ្នំពេញទៅលើផ្លូវមានចរាចរណ៍គ្រោះថ្នាក់ ឬចិញ្ចើមផ្លូវបិទ ហើយមិនអាចអានផ្លាកអក្សរខ្មែរបានទេ។ ប្រព័ន្ធរបស់យើងរួមបញ្ចូល ២ ផ្នែកក្នុងទូរស័ព្ទតែមួយ៖ ទី១ **ប្រព័ន្ធនាំផ្លូវសុវត្ថិភាព Bounded A\*** បញ្ចូលទិន្នន័យហានិភ័យផ្លូវ OpenStreetMap (3,505 nodes, 8,288 edges) ជាមួយការចាប់សញ្ញាឧបសគ្គផ្ទាល់ពី YOLOv10 + Depth Anything V2 — ជួយកាត់បន្ថយហានិភ័យបាន **60.6%** ដោយដើរវាងបន្ថែមត្រឹមតែ **+5.88%** និងគណនាប្រើពេលត្រឹម **2.06 ms**។ ទី២ **ប្រព័ន្ធសួរឆ្លើយទិដ្ឋភាពជាភាសាខ្មែរ** ប្រើ **CRNN-CTC Khmer OCR** (Val CER 0.3110) និង **Qwen2.5-1.5B LoRA** (ROUGE-L 0.9753, EM 90%) ដើម្បីអានផ្លាកផ្លូវ និងឆ្លើយសំណួរជាភាសាខ្មែរ/អង់គ្លេស ដោយគោរពច្បាប់សុវត្ថិភាព៖ ការព្រមានឧបសគ្គ **< 5 m** តែងតែកាត់ផ្តាច់សំឡេង Q&A ហើយប្រព័ន្ធមិនដែលអនុញ្ញាតឱ្យឆ្លងផ្លូវឡើយ។"*
