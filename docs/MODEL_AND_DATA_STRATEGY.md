# Model Selection & Public Dataset Strategy for Urban Cambodia Edge-AI

This document guides your **Master's Thesis Experimental Methodology**:
1. **Which lightweight Edge-AI models to compare** (and why they fit smartphone + smart-glasses latency `< 100 ms` and your `NVIDIA GTX 1650 4 GB` laptop GPU).
2. **Which public datasets to combine first** (before collecting custom Phnom Penh street footage) to reflect Southeast/South Asian sidewalk clutter and surface hazards.
3. **How to structure your training & evaluation experiments** so every table supports your thesis defense.

---

## 1. Candidate Edge Models to Benchmark

Instead of picking one model arbitrarily, train all **3 nano architectures** under identical settings (`imgsz=416`, `epochs=50–100`, same train/val split) and pick the winner quantitatively:

| Candidate Model | Params | FLOPs (@640) | Why Include It in Your Thesis Benchmark? | License |
|---|---:|---:|---|---|
| **`YOLOv8n`** *(Baseline)* | 3.2 M | 8.7 G | **Literature Baseline** — directly matches your Slide 6 literature review (*Bharathkumar & Abirami, 2025*). Gives examiners a clear reference benchmark. | AGPL-3.0 |
| **`YOLO11n`** *(Primary)* | 2.6 M | 6.5 G | **25% fewer FLOPs than YOLOv8n** with `C3k2` + `C2PSA` spatial attention, improving recall on small/partially occluded hazards (potholes, poles, angled motorbikes). | AGPL-3.0 |
| **`YOLOv10n`** *(NMS-Free Edge)* | 2.3 M | 6.7 G | **End-to-end NMS-free dual-head architecture.** On crowded Phnom Penh sidewalks where parked motorbikes overlap pedestrians/carts, removing Non-Maximum Suppression reduces mobile post-processing latency spikes and simplifies TFLite/ONNX/CoreML mobile deployment. | AGPL-3.0 |

> **Optional Apache-2.0 / MIT Comparison Note:** If you also want a permissively licensed non-AGPL entry in your thesis table, include **`YOLOv9t`** (~2.0 M params, GPL/open research) or **`SSD-MobileNetV3-Large`** (`torchvision`, BSD-3).

### Hardware Note for Your `NVIDIA GeForce GTX 1650 (4 GB VRAM)`
- **Resolution (`--imgsz 416`):** Smart glasses stream wide-angle 480p/720p frames; `416×416` trains cleanly in ~2.2 GB VRAM with `batch=16` on your GTX 1650 and runs **~2.3× faster** on mobile phones than `640×640` while keeping `< 3 m` hazards large enough (`> 35 px`) to detect reliably.
- **GTX 1650 FP16 (`AMP`) Bug Protection:** Turing GTX 1650 GPUs lack Tensor Cores and frequently produce `NaN` bounding-box losses when PyTorch Automatic Mixed Precision (`amp=True`) is enabled. `scripts/train_benchmark.py` **automatically detects `GTX 16xx` and sets `amp=False`**.

---

## 2. Public Datasets to Combine First (Phase 1 Training)

Western street datasets (KITTI, Cityscapes) lack densely parked motorbikes, tuk-tuks, roadside stalls, potholes, and open drains. Combine **4 public data sources** into the unified 6-class schema (`configs/cambodia_hazards.yaml`):

| Target Class ID & Name | Recommended Public Datasets (Free / Academic) | What Labels Map Here (`public_class_map.json`) |
|---|---|---|
| `0: pedestrian` | **COCO 2017** (person subset) or **VisDrone / BDD100K** | `person`, `pedestrian` |
| `1: motorbike` | **IDD (Indian Driving Dataset)** + **COCO 2017** | `motorcycle`, `motorbike`, `scooter`, `bicycle` |
| `2: vehicle` | **IDD (Indian Driving Dataset)** + **COCO 2017** | `autorickshaw` *(matches Cambodian tuk-tuk!)*, `car`, `truck`, `bus` |
| `3: street_obstruction` | **Sidewalk Obstacle Dataset** (Roboflow Universe / Zenodo) + **COCO** | `vendor_cart`, `pushcart`, `stall`, `chair`, `bench`, `pole`, `bollard`, `trash_can`, `barrier` |
| `4: pothole` | **RDD2022 (Road Damage Dataset 2022)** *(class `D40` = Pothole)* or **Kaggle/Roboflow Annotated Potholes** | `pothole`, `D40` |
| `5: open_drain` | **Roboflow Universe Open Manhole / Open Drain Datasets** | `open_drain`, `open_manhole`, `uncovered_manhole` |

### Practical Download Workflow
1. **Immediate Smoke Test (0 minutes, no account needed):**
   Run `python scripts/prepare_public_data.py bootstrap-coco128` — downloads Ultralytics `coco128` automatically and remaps `person`, `motorcycle`, `bicycle`, `car`, `bus`, `truck`, `bench`, `chair`, `potted plant`, `fire hydrant` into classes `0..3` so you can verify training + export + smart-glasses streaming immediately.
2. **Full Public Multi-Dataset Training (~3,000–6,000 images, fits easily on GTX 1650 in ~45–90 mins):**
   - Download YOLO-format exports into `raw_datasets/`:
     - `raw_datasets/potholes` (e.g., RDD2022 `D40` or Roboflow Pothole Detection in YOLOv8 format)
     - `raw_datasets/open_drains` (Roboflow Open Manhole / Drain Detection in YOLOv8 format)
     - `raw_datasets/asian_street` (IDD subset or Roboflow Auto-Rickshaw / Street Vendor / Sidewalk Obstacle dataset in YOLOv8 format)
   - Run `python scripts/prepare_public_data.py merge --sources raw_datasets/potholes raw_datasets/open_drains raw_datasets/asian_street --out datasets/cambodia_hazards`
   - The script reads each source dataset's `data.yaml`, maps its class names via `configs/public_class_map.json`, drops irrelevant classes, balances splits (`train`/`val`/`test`), and outputs a clean dataset ready for `train_benchmark.py`.
3. **Phase 2 Fine-Tuning (Transfer Learning to Phnom Penh):**
   - Once you record 500–1,000 frames from your **Smart Glasses on Phnom Penh streets**, fine-tune your best public-pretrained checkpoint (`--weights runs/benchmark/yolo11n/weights/best.pt --lr0 0.002 --epochs 30`). In your thesis, comparing *Public-Only* vs *Phnom-Penh Fine-Tuned* proves domain adaptation quantitatively!

---

## 3. Recommended Training & Data Augmentation Method

Smart glasses worn by a walking pedestrian experience **head motion blur, tilted horizons, harsh tropical sunlight glare, and deep tree shadows**. `scripts/train_benchmark.py` applies assistive-wearable augmentations specifically tuned for urban Cambodia:

- **Brightness/Glare Resilience:** `hsv_v=0.45`, `hsv_s=0.6` (simulates bright tropical midday glare vs shaded shopfront walkways).
- **Head-Tilt Tolerance:** `degrees=8.0` (accounts for natural head/glasses roll while walking).
- **Dense Clutter Occlusion:** `mosaic=1.0` (first 85% of epochs, disabled via `close_mosaic=10` for final precision) + `mixup=0.05` so tightly packed parked motorbikes and vendor carts are detected even when 60% occluded.
- **Keep Left/Right Geometry Honest:** `fliplr=0.5`, `flipud=0.0` (never flip upside down: ground potholes/drains must stay in the lower image plane!).

---

## 4. Two-Stage Thesis Evaluation Metrics

| Evaluation Level | Metrics to Report in Thesis | Script That Computes It |
|---|---|---|
| **1. Model & Edge Runtime** | `mAP@50`, `mAP@50-95`, Per-class Recall (especially `pothole`, `open_drain`, `motorbike`), Model Size (MB), On-Device Latency (`ms/frame`, `FPS`) | `scripts/train_benchmark.py` & `scripts/export_edge.py` |
| **2. Assistive Guidance Quality** | Raw detections/min vs. Confirmed `< 3 m` Corridor Alerts/min (**False-Alarm / Cognitive-Load Reduction %**), Sidewalk Busyness Reroute Accuracy | `scripts/run_glasses_demo.py` (`--save-metrics`) |
