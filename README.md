# Cambodia Edge-Nav (`cambodia-edge-nav`)

**Real-Time Edge-AI for Dynamic Assistive Navigation in Urban Cambodia**  
*On-device computer vision, `< 3 m` proximity filtering, sidewalk busyness assessment, and tactile/audio feedback for visually impaired pedestrians using Smart Glasses + Smartphone Edge AI.*

---

## Project Scope (2 Core Technical Segments)

1. **Segment 1 — Edge-AI Visual Walkability & `< 3 m` Proximity Perception (Sensor Layer)**
   - Detects Phnom Penh sidewalk hazards (`pedestrian`, `motorbike`, `vehicle`/tuk-tuk, `street_obstruction`/vendor cart, `pothole`, `open_drain`) + class-agnostic monocular depth pillars/walls (`Depth-Anything-V2-Small`).
   - Runs lightweight edge models (`YOLO11n`, `YOLOv10n`, `YOLOv8n`) at `< 50 ms` inference latency with 2-of-3 frame confirmation, Time-to-Collision (TTC) pedestrian spam filtering, and deterministic `< 3 m` corridor safety cues.
2. **Segment 2 — Camera–GPS Sensor Fusion for Multi-Criteria Safe Route Optimization (`<= 3 km`)**
   - Builds a safety-weighted OpenStreetMap pedestrian street graph (`src/safe_graph.py`) and solves a **Bounded-Detour Multi-Criteria Safe `A*` Route** (`src/safe_router.py`) comparing *Shortest Baseline* vs. *Safe Balanced (`<= +30%`)* vs. *Max Safe*.
   - **Closed-Loop Camera $\rightarrow$ GPS Dynamic Rerouting (`src/hazard_mapper.py`):** Projects confirmed camera sidewalk blockages and surface hazards (`open_drain`, `pothole`, parked motorbike walls) onto world GPS coordinates with class-specific temporal decay, automatically recomputing a loop-free safe detour on the live interactive Leaflet map.

3. **Segment 3 — Trainable Khmer Scene OCR & Grounded Bilingual Q&A**
   - **Khmer OCR (`src/khmer_ocr_model.py`, `scripts/train_khmer_ocr.py`):** PyTorch `KhmerCRNN-CTC` (48 px CNN + 2-layer BiLSTM + CTC) trained on `SoyVitou/KhmerST-Dataset-OCR-Cropped` and exported to `.pt` and `.onnx`.
   - **Grounded Bilingual Q&A (`src/qa_model.py`, `scripts/train_qa_model.py`):** Fine-tuned `Qwen/Qwen2.5-1.5B-Instruct` LoRA (`r=16`, with `google/mt5-small` alternative) consuming live detections, trained Khmer OCR text, and route context to answer Khmer/English questions without rule-based regex routing.

---

## Experimental Results & Model Card

### 1. Safe Pedestrian Routing & Closed-Loop Rerouting (Real Phnom Penh OSM Graph)
Evaluated via `scripts/evaluate_safe_routing.py --osm-json data/osm_cache/osm_walk_1e6e4485ae0a491e.json --pairs 60` on a real Phnom Penh OpenStreetMap pedestrian network (`11.5516–11.5846 N, 104.8532–104.9179 E`, **3,505** intersections, **8,288** directed street segments, saved to `runs/real_osm_safe_routing_benchmark.json`):

| Routing Strategy | Avg Walk Dist (m) | Detour Overhead (%) | High-Risk Road Exposure (m) | High-Risk Reduction (%) | Weighted Risk Reduction (%) | Avg Solve Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Shortest Baseline (`beta_s=0`)** | `1,926.4` | `+0.00%` | `796.0` | `0.0%` | `0.0%` | `1.32 ms` |
| **Proposed Safe Balanced (`alpha<=30%`)** | **`2,058.0`** | **`+5.88%`** | **`313.7`** | **`60.6%`** | **`31.3%`** | **`2.06 ms`** |
| **Max Safety Mode (`alpha<=60%`)** | `2,128.3` | `+9.95%` | `265.9` | `66.6%` | `34.4%` | `2.19 ms` |

- **Closed-Loop Camera → GPS Dynamic Rerouting:** **`100.0%`** transient pedestrian false-reroute suppression (`30` frames) and **`95.0%`** loop-free dynamic detour recovery (`20` blocked-street trials).

### 2. Trained Khmer OCR & Grounded Bilingual Q&A (Colab T4 GPU)

| Module & Model | Dataset & Training Setup | Held-Out Test Metrics | Exported Artifacts |
| :--- | :--- | :--- | :--- |
| **Khmer Scene OCR**<br/>`KhmerCRNN-CTC` | `SoyVitou/KhmerST-Dataset-OCR-Cropped`<br/>40 epochs, `lr=1e-3`, `batch=64` | **Val CER:** `0.3110` · **Test CER:** `0.3283`<br/>**Test WER:** `0.8579` · **Exact Match:** `15.17%` | `best_khmer_crnn.pt`<br/>`khmer_crnn.onnx` |
| **Grounded Bilingual Q&A**<br/>`Qwen2.5-1.5B-Instruct` (LoRA `r=16`) | 400 bilingual Cambodia Q&A starter pairs (`data/qa_bilingual_starter.jsonl`)<br/>5 epochs, `lr=2e-4`, `batch=1`, `grad_accum=16` | **Test Char ROUGE-L:** `0.9753`<br/>**Exact Match:** `90.0%` · **Language Acc:** `100.0%` | `best_qwen_qlora_qa/`<br/>`metrics.json` |

*Note: The Q&A metrics above are from the 400-pair bilingual starter split (`notebooks/train_khmer_ocr_and_qa_colab.ipynb`) validating end-to-end LoRA training; evaluation on the 200-scene / 600-pair human-annotated Phnom Penh field test set is planned next.*

---

## Prototype reliability and validation

The prototype now pauses uncertain GPS guidance, rejects invented fallback paths,
and marks unassessed route safety explicitly. Technical details include a download
of session latency measurements. See [the validation guide](docs/PROTOTYPE_VALIDATION.md)
for reproducible checks, phone evaluation, and the field evidence still required.
The default routing benchmark is synthetic; browser COCO detection does not establish
pothole or open-drain detection accuracy.

## Repository Structure

```text
cambodia-edge-nav/
├── configs/
│   ├── cambodia_hazards.yaml       # Unified 6-class YOLO dataset config
│   └── public_class_map.json       # Remaps COCO / IDD / RDD2022 / Roboflow labels -> 6 thesis classes
├── docs/
│   └── MODEL_AND_DATA_STRATEGY.md  # Model selection benchmark & public dataset curation guide
├── scripts/
│   ├── prepare_public_data.py      # Bootstrap from COCO or merge downloaded public YOLO datasets
│   ├── train_benchmark.py          # Train & compare YOLOv8n / YOLOv10n / YOLO11n (GTX 1650 safe)
│   ├── evaluate_safe_routing.py    # Quantitative thesis benchmark: Shortest vs Safe A* & Camera->GPS detours
│   ├── export_edge.py              # Export to ONNX / TFLite / CoreML & benchmark ms/frame
│   ├── run_web_app.py              # FastAPI Edge-AI + Safe-Route Web Server
│   └── run_glasses_demo.py         # Run Smart Glasses stream (USB/Wi-Fi URL) or street video file
├── src/
│   ├── distance.py                 # Smart-glasses ground-plane + bbox geometry distance estimator (<3m)
│   ├── depth_freespace.py          # Monocular Depth-Anything-V2 metric calibration & pillar/wall detector
│   ├── perception_edge.py          # Corridor filter, 2-of-3 tracker, TTC pedestrian filter & busyness scorer
│   ├── safe_graph.py               # OpenStreetMap pedestrian graph builder & static road-risk scorer
│   ├── hazard_mapper.py            # Camera-to-GPS spherical hazard projection & temporal-decay spatial memory
│   ├── safe_router.py              # Bounded-detour Multi-Criteria Safe A* pedestrian route optimizer
│   ├── maps_api.py                 # Khmer spoken place search (Google Places / OSM Nominatim)
│   ├── navigation.py               # Turn-by-turn Khmer navigator & stereo steering ear-taps
│   └── guidance.py                 # Stereo ear-tap cues, haptic vibration patterns & throttled speech
└── tests/
    ├── test_edge_pipeline.py       # Perception & TTC unit tests
    ├── test_navigation.py          # Polyline, Khmer query & turn-by-turn navigation tests
    ├── test_safe_routing.py        # Safe A*, road risk, hazard decay & camera->GPS dynamic detour tests
    └── test_web_api.py             # FastAPI backend integration tests
```

---

## Quickstart (Windows + NVIDIA GTX 1650 4 GB)

### 1. Create a Virtual Environment & Install Packages
```powershell
cd "d:\Master Project\cambodia-edge-nav"
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Install CUDA-enabled PyTorch first (for your NVIDIA GTX 1650 GPU), then requirements:
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

### 2. Run Unit Tests & Safe-Routing Thesis Benchmark (Works Immediately)
```powershell
python -m unittest discover -s tests -p "test_*.py" -v
python scripts/evaluate_safe_routing.py --pairs 60
```

### 3. Prepare Public Data & Run Your First Benchmark Training
```powershell
# A) Quick zero-key smoke dataset (remaps Ultralytics COCO128 into Cambodia hazard classes)
python scripts/prepare_public_data.py bootstrap-coco128 --out datasets/cambodia_hazards

# B) Merge downloaded public YOLO datasets (e.g., Roboflow Potholes + Open Drains + Vendor/Sidewalk)
python scripts/prepare_public_data.py merge --sources raw_datasets/potholes raw_datasets/drains raw_datasets/sidewalk --out datasets/cambodia_hazards

# C) Train & compare candidate edge models (auto-handles GTX 1650 4GB VRAM & FP16 NaN workaround)
python scripts/train_benchmark.py --models yolo11n.pt yolov8n.pt yolov10n.pt --data configs/cambodia_hazards.yaml --epochs 50 --imgsz 416
```

### 4. Launch the Browser Web Camera & Spoken Navigation App (Recommended First Test)
To use **Google Maps Platform** (`Places API (New)` + `Routes API`) for spoken place search and walking directions within **3 km**, copy `.env.example` to `.env` and add your key (without a key, it automatically falls back to free OpenStreetMap Nominatim + OSRM foot routing):
```powershell
Copy-Item .env.example .env
# Edit .env and set: GOOGLE_MAPS_API_KEY=your_key_here

python scripts/run_web_app.py --weights yolo11n.pt --port 8080
```
Then open **http://127.0.0.1:8080** in Chrome or Edge:
- **Spoken Destination Navigation (`<= 3 km`):** Click **🎤 និយាយឈ្មោះកន្លែង** (or press `M`) and speak a place name in Khmer or English (e.g., *"ផ្សារធំថ្មី"* / *"Central Market"*). Confirm with *"បាទ / ចាស / yes"* to start turn-by-turn Khmer walking guidance + steering ear-taps. (At a desk without GPS, click **📍 កំណត់ទីតាំង** to set a Phnom Penh coordinate and check **Simulate walk**!)
- **Live Obstacle & Pillar Avoidance:** Click **Start Webcam** (or **🔄 មុខ/ក្រោយ** on mobile; rear cameras stay unmirrored automatically so Left/Right match the street) — obstacle alerts (`សសរ គេចស្តាំ`, `ម៉ូតូ គេចឆ្វេង`, `ឈប់!`) always take priority over navigation instructions.

### 4B. Host & Test on Mobile for Free (`HTTPS` required for mobile Camera, GPS, Compass & Mic)
- **Option 1 — Instant Free HTTPS Link from Your PC (Fastest, uses your GTX 1650 GPU):**
  Double-click **`run_public_https.bat`** (uses your installed `cloudflared` Quick Tunnel, or `localhost.run` SSH fallback) and open the printed `https://xxxx.trycloudflare.com` URL on your Android or iPhone over 4G/Wi-Fi.
- **Option 2 — Free static cloud hosting (no PC needed):**
  Open **https://monopich-cambodia-edge-nav.static.hf.space**. The static version runs YOLOS-Tiny detection on your device and uses OpenStreetMap search and browser-based routing. It downloads the detector on first launch; speed depends on your phone. It does not run the Python YOLO11n or Depth-Anything pipeline. Cached Khmer audio is included, with browser speech as a fallback.
  To redeploy, set `HF_TOKEN` to a Hugging Face write token in your local `.env` file (never upload it), then run `deploy_cloud.bat` or `.venv\Scripts\python.exe scripts/deploy_hf_space.py --sdk static --no-gui`. Deployment payloads are saved under `runs/deploy-*/space` for inspection. Docker deployment remains available with `--sdk docker` for accounts eligible for compute hosting; Hugging Face may require a paid plan.

### 5. CLI Smart Glasses / Video Stream Runner
```powershell
# USB UVC Smart Glasses (camera index 0 or 1):
python scripts/run_glasses_demo.py --source 0 --weights runs/benchmark/yolo11n/weights/best.pt

# Wi-Fi / RTSP / HTTP MJPEG Smart Glasses stream:
python scripts/run_glasses_demo.py --source "http://192.168.4.1:81/stream" --weights yolo11n.pt

# Recorded street video -> saves annotated demo video + JSON metrics:
python scripts/run_glasses_demo.py --source sample_street.mp4 --out-video runs/demo_out.mp4
```
