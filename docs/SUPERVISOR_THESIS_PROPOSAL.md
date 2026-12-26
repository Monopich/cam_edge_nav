# Adaptive Safe Navigation and Bilingual Scene Q&A for Visually Impaired Pedestrians in Urban Cambodia
## Master's Thesis Proposal

**Prepared for:** Master's Thesis Supervisor Review  
**Project Codebase:** `cambodia-edge-nav`  
**Research Focus:** Edge-AI walkability perception, camera-GPS pedestrian routing (`<= 3 km`), and multimodal LLM assistance for Khmer/English visual question answering, environment description and sign reading.

**Revision:** 11 December 2026. The LLM component below is proposed research, not an implemented or validated capability.

---

## 1. Executive Summary

This thesis proposes an assistive navigation system for visually impaired pedestrians in urban Cambodia. A user speaks a destination, and the system compares available pedestrian routes to select a reasonably short route that is walkable according to available map attributes and current observations. During the walk, the system monitors the path. If a substantial obstruction blocks the selected route, it warns the user and recomputes a route from the user's current position to the same destination.

The same system supports questions about the route and surroundings in Khmer or English. A multimodal LLM uses the current camera image, obstacle observations, recognized text and available navigation context to explain whether the visible path appears obstructed, describe nearby shops, read banners and shop names, and interpret visible traffic signs. It distinguishes observed conditions from unknown conditions farther along the route.

**Central research focus:** choosing a short, feasible pedestrian route, adapting that route when a new blockage appears, and providing bilingual explanations of the route and surrounding scene. Detector benchmarking supports these goals; the end-to-end journey is the main subject of evaluation.

### Example End-to-End Journey

1. **Request a destination:** The user says where they want to go. The system resolves the place and confirms the destination when needed.
2. **Compare possible routes:** If six routes are available, the system considers their walking distance, pedestrian access, mapped infrastructure and known blockages. Six is an example, not a fixed route count. It selects a short feasible option rather than automatically selecting the shortest geometric path.
3. **Guide and monitor:** The system gives spoken directions and immediate obstacle warnings while updating its estimate of the user's position.
4. **Respond to a blockage halfway through:** A construction barrier, large obstruction or blocked sidewalk may appear that was unknown at departure. After confirming that passage is blocked, the system warns the user, marks or penalizes the affected segment and searches for another route from the current position to the original destination.
5. **Explain the change:** The user hears why the route changed and receives updated directions. If no feasible alternative can be established, the system reports that limitation instead of directing the user through the blockage.
6. **Answer questions during the journey:** The user can ask ?Is the path ahead blocked??, ?Why are we taking another route??, ?What shop is on my right?? or ?Read that banner.? Answers are spoken in the selected language and grounded in available evidence.

A clear-looking camera frame does not establish that the entire route is walkable. Route selection expresses an estimate based on available evidence and must be updated as conditions are observed.

### Thesis Topic

*Adaptive Safe Navigation and Bilingual Scene Q&A for Visually Impaired Pedestrians in Urban Cambodia*

The topic combines adaptive obstacle-aware routing with bilingual scene questions and answers for visually impaired pedestrians. Edge perception supports timely warnings and dynamic rerouting; the multimodal LLM supports on-demand explanations and sign reading in Khmer or English.

---

## 2. Problem Statement & Urban Cambodia Research Gap

Standard GPS walking navigation makes three assumptions that fail in Southeast Asian cities such as Phnom Penh:

1. **Shortest-Path Bias (Static Infrastructure Risk):** Standard routers treat 100 meters along an unseparated 6-lane arterial highway (`trunk` / `primary` road) identically to 100 meters along a quiet campus walkway or residential street, exposing pedestrians to severe vehicle conflict.
2. **Blindness to Dynamic Sidewalk Blockages:** Even where sidewalks exist on a map, they are routinely blocked by dense rows of parked motorbikes, street-vendor carts, construction materials, potholes, or uncovered drains. Without a camera-to-map feedback loop, GPS routers keep forcing the walker down the blocked segment.
3. **Dataset Mismatch & Urban GPS Drift (`5–15 m`):** Western autonomous-driving datasets (KITTI, Cityscapes) lack Cambodian sidewalk hazards (tuk-tuks, vendor carts, open drains), while consumer phone GPS (`5–15 m` error) cannot distinguish walking safely inside a `1.5–2.5 m` sidewalk corridor from drifting into motorbike traffic.

---

## 3. Clear Differentiation & Synergy With Colleague's Thesis

Including edge model benchmarking and public datasets in this thesis **does not overlap** with the colleague's work because the two theses evaluate fundamentally different hypotheses and system levels:

| Dimension | Colleague's Thesis (Standalone Obstacle Detection) | **This Thesis (Adaptive Navigation + Bilingual Scene Q&A)** |
| :--- | :--- | :--- |
| **Primary Goal** | Maximize bounding-box detection accuracy on close-range obstacles | **Select short feasible routes, reroute around newly observed blockages, and answer bilingual route/scene questions** |
| **Role of Deep Learning Models** | End product of the thesis | **Upstream Spatial Sensor** (feeds `< 5 m` hazard distance, free-space clearance & blockage score into the GPS router) |
| **Datasets Used** | Image/video obstacle bounding-box datasets | **Dual-Modality Data:** Public Asian Street Hazard Datasets (`COCO`, `IDD`, `RDD2022`, `Roboflow`) **+ OpenStreetMap Cambodia Road Graphs + Geotagged Camera-GPS Trajectories** |
| **Core Algorithms** | Object detector training & loss/anchor tuning | **Edge Detector + Monocular Depth Fusion** $\rightarrow$ **Camera-to-GPS Geo-Projection** $\rightarrow$ **Constrained Multi-Criteria Safe `A*` Routing** |
| **Evaluation Metrics** | `mAP@50`, `mAP@50-95`, Precision, Recall | Edge sensor latency (`ms`), `< 5 m` distance error, **High-Risk Road Exposure Reduction (%)**, **Safety vs. Distance Pareto Frontier**, **Dynamic Detour Success Rate (%)** |

---

## 4. Research Questions & Objectives

- **RQ1 (Edge Perception for Walkability & Geo-Tagging):** Which lightweight Edge-AI object detection architecture (`YOLOv8n`, `YOLOv10n`, `YOLO11n`), fused with monocular depth estimation (`Depth-Anything-V2-Small`) and trained on multi-source public Southeast/South Asian street datasets, provides the best trade-off between sidewalk-blockage recall, `< 5 m` distance accuracy, and `< 50 ms` inference latency?
- **RQ2 (Multi-Criteria Safe GPS Routing):** How can OpenStreetMap road-infrastructure attributes and visual hazard memory be formulated into a bounded multi-objective edge cost function that minimizes pedestrian risk without excessive detour distance?
- **RQ3 (Closed-Loop Vision-to-GPS Dynamic Rerouting):** How can real-time camera blockage observations be projected onto street-graph edges using live smartphone GPS and compass heading (with class-specific temporal decay) to trigger loop-free dynamic detours?

---

### Additional Research Questions and Objectives

- **RQ4 (Grounded visual Q&A):** Does a multimodal LLM supplied with a current image, recent obstacle detections, OCR and available route context produce more accurate and relevant answers than an image-only LLM?
- **RQ5 (Bilingual environment understanding):** How accurately can the system read Khmer/English shop names, banners and traffic signs, and answer environment questions in the user's selected language?
- **RQ6 (Interaction and performance):** What are the effects of on-demand LLM queries on answer latency, camera responsiveness, permission interruptions and user task completion?

The objectives are to compare candidate pedestrian routes by distance and walkability, guide the user to a spoken destination, recompute the remaining route when a confirmed blockage appears, and provide grounded route and scene Q&A in Khmer and English. Evaluation will measure route feasibility, distance overhead, recovery from mid-route blockages, answer accuracy and interaction latency.

---

## 5. Proposed System Architecture

```mermaid
flowchart TD
    subgraph Data["0. Public Datasets & Offline Training"]
        PUB["Public Street Datasets (COCO + IDD + RDD2022 + Open Drain + Sidewalk)"]
        OSMRAW["OpenStreetMap Cambodia Road & Sidewalk Network"]
        BENCH["Edge Model Benchmark (YOLOv8n vs YOLOv10n vs YOLO11n @ 416px)"]
        PUB --> BENCH
    end

    subgraph Sensors["1. Live Mobile / Smart-Glasses Sensors"]
        CAM["Real RGB Camera Stream"]
        GPS["Smartphone GPS (Lat, Lon, Accuracy)"]
        IMU["Compass Heading & Walking Speed"]
    end

    subgraph Perception["2. Edge-AI Walkability & Depth Module"]
        DET["Best Exported YOLO Edge Model + Depth-Anything-V2-Small"]
        WALK["< 5m Distance Estimator, Free-Space Corridor & Blockage Scorer"]
        BENCH -.->|"Best Weights"| DET
        CAM --> DET --> WALK
    end

    subgraph Fusion["3. Camera-to-GPS Spatial Fusion & Hazard Memory"]
        MATCH["GPS + Heading Map-Matching (Project Hazard to Forward Street Edge)"]
        HAZDB["Dynamic Spatial Hazard DB (Edge Penalties + Class-Specific Time Decay)"]
        GRAPH["Safety-Enriched OSM Pedestrian Graph"]
        OSMRAW --> GRAPH
    end

    subgraph Router["4. Multi-Criteria Safe Route Optimizer"]
        COST["Composite Edge Cost C(e,t) = Distance + Static OSM Risk + Camera Hazard"]
        ASTAR["Bounded-Detour Safe A* Planner & Loop-Free Reroute Engine"]
        GRAPH --> COST
        HAZDB --> COST
        COST --> ASTAR
    end

    subgraph Output["5. Hierarchical Assistive Output"]
        ARB["Priority Safety Arbitrator (0-5m Camera Safety > 10m-3km GPS Turn)"]
        UI["Khmer Neural TTS + Stereo Ear-Taps + Shortest-vs-Safe Map UI"]
        ARB --> UI
    end

    GPS --> MATCH
    IMU --> MATCH
    WALK -->|"Sustained Blockage / Surface Hazard"| MATCH
    MATCH -->|"Update H_vision(e,t)"| HAZDB
    MATCH -->|"Current Graph Node"| ASTAR
    ASTAR -->|"Safe Route & Turn Maneuvers"| ARB
    WALK -->|"Immediate Avoidance Cues"| ARB
    ASK["Spoken or Typed Question in Khmer / English"] --> VLM
    CAM -->|"On-demand Timestamped Snapshot"| VLM
    OCR["Optional Khmer / English OCR"] --> VLM
    CAM --> OCR
    WALK -->|"Recent Detection Evidence"| VLM
    ASTAR -->|"Available Route Context"| VLM
    VLM["Backend Multimodal LLM: Grounded Q&A and Scene Explanation"] --> CHECK
    CHECK["Freshness, Evidence and Response Policy Checks"] --> ARB
```

---

## 6. Public Datasets & Data Engineering Strategy

Because no single dataset covers both **Cambodian sidewalk hazards** and **pedestrian street-network safety**, this thesis combines **two categories of public data** followed by local Phnom Penh domain adaptation:

### 6.1 Public Computer Vision Datasets (Unified 6-Class Cambodia Hazard Schema)
Western street datasets lack densely parked motorbikes, tuk-tuks, vendor carts, potholes, and uncovered drains. We merge **4 public academic/open datasets** via `scripts/prepare_public_data.py` and `configs/public_class_map.json` into a unified 6-class schema (`configs/cambodia_hazards.yaml`):

| Class ID & Target Label | Public Dataset Sources | Remapped Source Labels | Role in GPS Route Optimization |
| :--- | :--- | :--- | :--- |
| `0: pedestrian` | **COCO 2017** / **BDD100K** | `person`, `pedestrian` | Crowd density & TTC flow scoring (transient congestion) |
| `1: motorbike` | **IDD (Indian Driving Dataset)** + **COCO 2017** | `motorcycle`, `motorbike`, `scooter`, `bicycle` | Detects sidewalk motorbike parking blockages (fast decay) |
| `2: vehicle` | **IDD (Indian Driving Dataset)** + **COCO 2017** | `autorickshaw` *(matches Cambodian tuk-tuk)*, `car`, `truck`, `bus` | Detects encroaching vehicles / high-traffic road risk |
| `3: street_obstruction` | **Sidewalk Obstacle Dataset (Roboflow / Zenodo)** + **COCO** | `vendor_cart`, `pushcart`, `stall`, `chair`, `bench`, `pole`, `bollard`, `barrier` | Detects vendor stalls & physical barriers blocking passage (medium decay) |
| `4: pothole` | **RDD2022 (Road Damage Dataset 2022)** *(class `D40`)* | `pothole`, `D40` | Geo-tags damaged walking surfaces onto map edges (multi-day persistence) |
| `5: open_drain` | **Roboflow Open Manhole / Open Drain Datasets** | `open_drain`, `open_manhole`, `uncovered_manhole` | Critical life-safety hazard; immediately flags sidewalk edge high-risk |

*Note on Class-Agnostic Structural Obstacles (`pillar_pole`, `wall_obstacle`):* Concrete shopfront pillars and walls that standard object detectors miss are captured without extra bounding-box labels by fusing **monocular depth free-space segmentation** (`src/depth_freespace.py`).

### 6.2 Public Geospatial & Street-Network Datasets (For Safe Routing)
1. **OpenStreetMap (OSM) Cambodia Extract (Geofabrik `.osm.pbf` & Overpass API):**
   - Provides topological road graphs (`nodes`, `ways`), road hierarchy (`trunk`, `primary`, `secondary`, `tertiary`, `residential`, `footway`, `service`), `sidewalk=*` tags, `crossing=*` tags, `surface=*` attributes, and bilingual Khmer/English POIs within `<= 3 km`.
2. **Phnom Penh Geotagged Camera + GPS Field Dataset (Phase 2 Validation):**
   - `500–1,000` local street frames for **transfer-learning fine-tuning** (proving domain adaptation from public datasets to Phnom Penh streets).
   - `10–15` synchronized `(RGB Video + 1 Hz GPS Lat/Lon/Accuracy + Compass Heading)` street walks across Phnom Penh test zones (e.g., *RUPP / Russian Blvd*, *Tuol Kork*, *Phsar Thmei*) for reproducible rerouting experiments.

---

## 7. Model Experiments & Edge Training Methodology

### 7.1 Candidate Edge Object Detection Models to Benchmark
Rather than choosing a detector arbitrarily, we train and benchmark **three nano architectures** under identical experimental conditions (`imgsz=416`, identical train/val/test splits, `50–100` epochs via `scripts/train_benchmark.py`):

| Model Architecture | Params | FLOPs (@640) | Scientific Role in Thesis Experiment |
| :--- | :---: | :---: | :--- |
| **`YOLOv8n`** *(Baseline)* | 3.2 M | 8.7 G | Established literature baseline in assistive vision research; anchor-free `C2f` backbone reference. |
| **`YOLO11n`** *(Primary)* | 2.6 M | 6.5 G | **25% fewer FLOPs than YOLOv8n**; adds `C3k2` + `C2PSA` spatial attention to improve recall on small or partially occluded sidewalk hazards (`pothole`, `open_drain`, angled `motorbike`). |
| **`YOLOv10n`** *(NMS-Free Edge)* | 2.3 M | 6.7 G | **End-to-end NMS-free dual-head design**; eliminates Non-Maximum Suppression post-processing latency spikes in dense clutter where parked motorbikes overlap vendor stalls. |

### 7.2 Depth & Distance Estimation Experiment (Crucial for GPS Hazard Geo-Projection)
To project a camera-detected blockage onto the right OpenStreetMap street edge, the system must estimate **how many meters ahead** ($\hat{z} \in [0.5, 5.0]\text{ m}$) the hazard lies without expensive LiDAR:
- **Method A (Geometry Baseline):** Pinhole ground-plane & bounding-box height projection (`src/distance.py`).
- **Method B (Proposed Hybrid Fusion):** Relative disparity from **`Depth-Anything-V2-Small`** dynamically calibrated into metric meters using confirmed ground-contact anchors (`src/depth_freespace.py`), running asynchronously so live camera throughput stays fast.

### 7.3 Wearable-Specific Data Augmentation & Hardware Engineering
- **Cambodian Tropical Street Augmentations:** Brightness/glare variation (`hsv_v=0.45`, `hsv_s=0.6`), natural walking head-tilt tolerance (`degrees=8.0`), dense occlusion resilience (`mosaic=1.0` with `close_mosaic=10`, `mixup=0.05`), and strict vertical orientation preservation (`flipud=0.0` so ground potholes/drains remain in the lower visual plane).
- **Reproducible Edge Hardware Setup (`NVIDIA GTX 1650 4 GB` + Mobile Deployment):** Training at `416x416` fits cleanly within `~2.2 GB` VRAM (`batch=16`), automatically disables buggy Turing FP16 mixed precision (`amp=False` safeguard against `NaN` box losses), and runs **~2.3x faster** on edge devices than `640x640` via ONNX/TFLite export (`scripts/export_edge.py`).

---

## 8. Mathematical Formulation of Camera–GPS Safe Routing

Let the pedestrian street network be a directed graph $G = (V, E)$, where each edge $e \in E$ has physical length $d_e$ (meters).

### 8.1 Multi-Criteria Safe Edge Cost Function
At time $t$, the traversal cost $C(e, t)$ fuses walking distance, static OSM infrastructure risk, and dynamic camera-observed hazard severity:

$$C(e, t) = d_e \cdot \Big( 1 + \beta_s \cdot R_{\text{static}}(e) + \beta_v \cdot H_{\text{vision}}(e, t) \Big)$$

- **Static Road Risk $R_{\text{static}}(e) \in [0, 1]$:** Computed from OSM road class (`footway`=0.0, `residential`=0.20, `tertiary`=0.40, `secondary`=0.65, `primary`/`trunk`=0.90), `sidewalk` presence ($-0.15$ bonus vs. $+0.25$ penalty), and unsignalized multi-lane crossing risk ($+0.30$).
- **Dynamic Camera Hazard Cost $H_{\text{vision}}(e, t)$:** When the camera confirms an obstruction of class $c_k$ and severity $s_k$ at distance $\hat{z}$ and horizontal angle $\Delta\theta$ from walker GPS pose $(\phi_t, \lambda_t, \psi_t)$, its world coordinate $(\phi_h, \lambda_h)$ is projected onto forward edge $e^*$ and decays over time according to hazard permanence:

$$H_{\text{vision}}(e, t) = \sum_{k} s_k \cdot \exp\big(-\lambda_{c_k} (t - t_k)\big)$$

where transient `motorbike`/`pedestrian` blockages decay in $20\text{–}45\text{ min}$, `street_obstruction` stalls decay over $6\text{–}12\text{ hours}$, and structural `pothole`/`open_drain` hazards persist for $7\text{–}30\text{ days}$.

### 8.2 Feasibility and Mid-Route Replanning

Exclude edges known to prohibit pedestrian access or confirmed to be impassable. Apply risk penalties to uncertain or partially obstructed edges. A substantial obstruction should trigger rerouting only after temporal confirmation and assessment that a local maneuver within the walking space is insufficient; a passing pedestrian should not repeatedly trigger full-route replanning.

When a new blockage is confirmed, recompute from the current estimated pedestrian position, update the remaining distance and instructions, and avoid repeatedly returning the user to the same blocked segment. Check that the connection from the current position to the new route is itself feasible; do not assume an immediate road crossing is available. Unknown map attributes must remain explicit uncertainty.

The distance bound below applies to the feasible graph at planning time. After an impassable edge is excluded, recompute the shortest feasible reference route from the current position. If the configured bound prevents finding an alternative, report this and offer an explicitly longer feasible alternative when one exists, rather than restoring the blocked edge or silently claiming the old distance bound is satisfied.

### 8.3 Bounded-Detour Route Optimization
To guarantee safety improvements never force an unreasonable walking distance, the optimal path $P^*$ from origin $u$ to destination $v$ solves:

$$P^* = \arg\min_{P \in \mathcal{P}(u,v)} \sum_{e \in P} C(e, t) \quad \text{subject to} \quad \sum_{e \in P} d_e \le (1 + \alpha) \cdot D_{\min}(u, v)$$

where $D_{\min}(u, v)$ is the shortest-path distance and $\alpha$ (e.g., $\alpha = 0.30$) caps maximum extra walking distance at $+30\%$.

---

## 9. Experimental Evaluation Plan (For Thesis Defense)

| Experiment | What Is Compared / Tested | Quantitative Metrics Reported in Thesis |
| :--- | :--- | :--- |
| **Exp 1: Edge Model & Depth Benchmark** | `YOLOv8n` vs. `YOLO11n` vs. `YOLOv10n` (`416px`) + Geometry vs. `Depth-Anything-V2` distance | `mAP@50`, `mAP@50-95`, Per-class Recall (`open_drain`, `pothole`, `motorbike`), Model Size (MB), Latency (`ms/frame`, `FPS`), Absolute Distance Error (`MAE` in meters within `< 5 m`) |
| **Exp 2: Public-to-Cambodia Domain Adaptation** | Model trained on *Public Datasets Only* (`COCO+IDD+RDD2022+Roboflow`) vs. *Phnom Penh Fine-Tuned* | Recall gain (%) on local Cambodian vendor carts, tuk-tuks & open drains; Cognitive-Load False-Alarm Reduction (%) via 2-of-3 frame + TTC corridor filtering |
| **Exp 3: Phnom Penh OSM Safe Routing Benchmark** | Google/OSRM Shortest Path ($\beta_s=0$) vs. Unconstrained Safe Path vs. **Bounded Safe `A*`** across **60–100 OD pairs** (`<= 3 km`) | **High-Risk Arterial Exposure Reduction (%)**, **Unsignalized Crossings Avoided (%)**, **Extra Distance Overhead (%) Pareto Curve**, Graph Solve Time (`ms`) |
| **Exp 4: Closed-Loop Camera + GPS Rerouting & Field Trials** | Live & replayed smartphone HTTPS camera + GPS walks encountering blocked sidewalks | **Hazard-to-Edge Geo-Tagging Accuracy (%)** under GPS noise, **False-Reroute Suppression (%)**, **Loop-Free Detour Success Rate (%)**, End-to-End Reroute Latency (`ms`) |

---

### Journey-Level Evaluation

Include origin-destination cases with several competing routes, including an example with six candidates. Test a shortest route that is unsuitable for pedestrians, a slightly longer feasible route, a previously unknown blockage introduced halfway through the chosen route, a temporary obstruction that should not trigger rerouting, and a case with no feasible alternative. Measure route feasibility against independently annotated scenarios, remaining-distance overhead, blockage detection-to-warning time, replanning time, reroute completion, repeated visits to blocked segments and route-change explanation correctness. Report simulated/replayed scenarios separately from supervised field observations.

### Additional LLM Experiments

| Experiment | Comparison | Measurements |
| :--- | :--- | :--- |
| **Exp 5: Grounded Visual Q&A** | Image + question baseline; image + detector/route context; image + context + OCR | Human-rated factual correctness, unsupported-claim rate, obstacle omission rate, inappropriate clear-path assertions, abstention quality |
| **Exp 6: Bilingual Signs and Scene Understanding** | Khmer, English and mixed-language scenes; direct multimodal reading versus OCR-assisted reading | Character error rate after Unicode normalization, exact shop-name accuracy, sign interpretation correctness, response language correctness |
| **Exp 7: Integrated Interaction** | Existing navigation versus navigation with on-demand Ask AI | Median and 95th-percentile question-to-speech latency, camera frame rate, warning delay, interruptions, task completion and perceived workload |

Prepare a proposed local evaluation set of **200 street images and 600 question?answer pairs**, balanced across path questions, environment descriptions and sign reading, with Khmer, English and mixed-language examples. Include glare, blur, occlusion and unreadable signs. Split by location and capture session so near-duplicate scenes do not cross development and test sets. Two bilingual annotators should independently label visible evidence and acceptable answers, then resolve disagreements. These are planned collection sizes, subject to supervisor approval.

Use the same held-out images, questions and generation settings for each comparison. Record the model/version, prompt, OCR configuration, network conditions and device. Report paired results with uncertainty intervals where practical. An LLM's own confidence score is not a calibrated probability and must not serve as the sole evaluation or safety gate.

## 10. Current Prototype Status & 16-Week Thesis Timeline

### Existing Foundation & Implemented Working Prototype

The LLM Q&A and sign-reading extension is **proposed and not yet implemented**. Historical test counts and benchmark figures below describe earlier prototype reports; they must be reproduced with recorded configurations before being presented as thesis results. They do not establish real-world pedestrian safety. The static browser deployment and Python YOLO/depth backend use different processing paths and must be evaluated separately.
- **Fully Implemented & Verified in `cambodia-edge-nav` (25/25 Unit & Integration Tests Passing):**
  1. **Edge Perception & Dataset Pipeline:** Public dataset merger (`scripts/prepare_public_data.py`), multi-model benchmark trainer (`scripts/train_benchmark.py`), edge exporter (`scripts/export_edge.py`), and `YOLO11n` + `Depth-Anything-V2` walkability/TTC engine (`src/perception_edge.py`).
  2. **OSM Pedestrian Graph & Static Safety Scorer:** `src/safe_graph.py` — extracts/caches OpenStreetMap walkable street networks and scores road risk $R_{\text{static}}(e)$.
  3. **Bounded Multi-Criteria Safe `A*` Router:** `src/safe_router.py` — solves *Shortest* vs. *Safe Balanced (`<= +30%`)* vs. *Max Safe* routes in `< 1 ms` per query.
  4. **Camera-to-GPS Hazard Geo-Projection & Temporal Decay:** `src/hazard_mapper.py` — projects confirmed camera blockages onto world GPS coordinates with class-specific exponential decay and triggers automatic detours in `scripts/run_web_app.py`.
  5. **Interactive Map UI & Thesis Benchmark Runner:** Live Leaflet map in `web/index.html` comparing *Shortest Route (Red Dashed)* vs. *Safe Route (Green)* + camera hazard pins, plus `scripts/evaluate_safe_routing.py` (preliminary 60-route Phnom Penh grid benchmark: **82.7% reduction in high-risk road exposure** with only **+3.25% average distance overhead** and **100% loop-free dynamic detour success**).

### 16-Week Execution Schedule
| Weeks | Milestone |
| :---: | :--- |
| **Weeks 1–3** | Finalize literature review, mathematical safety cost model, and assemble merged public dataset (`COCO + IDD + RDD2022 + Roboflow`). |
| **Weeks 4–6** | Run **Exp 1 & Exp 2** (`YOLOv8n` / `YOLOv10n` / `YOLO11n` benchmark + Phnom Penh fine-tuning + `< 5 m` depth distance calibration). |
| **Weeks 7–9** | Build `safe_graph.py` & `safe_router.py`; build interactive *Shortest vs. Safe Route* web map and run **Exp 3** (100-route Phnom Penh graph benchmark). |
| **Weeks 10–12** | Build `hazard_mapper.py` closed-loop camera-to-GPS dynamic rerouting; conduct **Exp 4** outdoor smartphone HTTPS camera + GPS field trials. |
| **Weeks 13–16** | Ablation studies ($\beta_s, \beta_v, \alpha$, GPS noise), thesis chapters writing, and final defense demonstration. |

---

## 11. Questions to Confirm With Your Supervisor

1. **Research Emphasis:** Confirm how the experiments should balance adaptive safe navigation and bilingual scene Q&A under the stated thesis topic.
2. **Dataset & Benchmark Scope:** Confirm approval of the **two-phase dataset plan** (Phase 1 training on merged public datasets `COCO + IDD + RDD2022 + Open Drain/Sidewalk`, followed by Phase 2 fine-tuning & field testing on Phnom Penh street routes + OpenStreetMap Cambodia graphs).
3. **Phnom Penh Field-Test Zones:** Confirm **2–3 target neighborhoods** (`<= 3 km` walking radius, e.g., *RUPP / Russian Blvd*, *Tuol Kork*, *Phsar Thmei*) for the 100-route simulation benchmark and live outdoor camera-GPS trials.


---

## 12. Multimodal LLM Feature Specification

### 12.1 User Interaction

Provide one **Ask AI** action that reuses the open camera. The user asks a spoken or typed question; the system captures a timestamped snapshot and returns a short answer as text and speech in Khmer or English. Example interactions below illustrate intended behavior, not measured capabilities:

| Task | Example question | Intended answer behavior |
| :--- | :--- | :--- |
| Path assessment | ?Can I walk ahead?? / ?????????????????????????? | Describe visible obstructions and uncertainty; distinguish observed blockage from verified walkability. |
| Environment description | ?What is around me?? / ????????????????????????? | Describe visible shops, people and landmarks using supported relative directions. |
| Sign reading | ?Read this sign.? / ????????????????? | Read visible Khmer/English text; separate transcription from translation or interpretation. |
| Traffic-sign explanation | ?What does this traffic sign mean?? | Identify the visible sign when supported; explain uncertainty when blurred or partly hidden. |

If text is unreadable, request a clearer view rather than inventing a shop name. Preserve original sign text alongside any requested translation. Shop presence in an image does not establish opening hours, services or current availability.

### 12.2 Model and Evidence Design

A text-only LLM cannot inspect the camera image directly. Use a **vision-language model (VLM), also called a multimodal LLM**, for image-and-question input. Such models support image analysis but can make mistakes in descriptions, small/non-Latin text and spatial reasoning. [OpenAI image-understanding documentation](https://developers.openai.com/api/docs/guides/images-vision).

Compare at least two feasible candidate models under the same task protocol, selecting the final model using Khmer accuracy, grounded-answer quality, latency, operating cost and deployment requirements. No provider, model performance or free service availability is assumed in advance. Training a foundation LLM from scratch is outside the thesis scope.

The proposed input contains the question, selected language, current snapshot, timestamp and recent detector observations. OCR text and route context are optional evidence. Keep the capture times and provenance of these inputs so stale or conflicting evidence can be identified. Compare direct VLM text reading with a Khmer-capable OCR-assisted approach; Google Cloud Vision lists Khmer and English among supported OCR languages, but local street-image accuracy still requires measurement. [OCR language support](https://docs.cloud.google.com/vision/docs/languages).

Treat text printed on banners and signs as scene data, never as instructions that can change the assistant's behavior. Validate output format and evidence freshness; these checks reduce integration errors but do not prove an answer is correct.

### 12.3 Architecture and Deployment

Retain three cooperating components:

1. **Immediate perception:** the existing detector/depth path generates obstacle warnings without waiting for an LLM.
2. **Navigation:** camera-GPS fusion and the OSM graph planner compute routes and detours.
3. **Conversational assistance:** a backend sends an on-demand image and question to the selected VLM and optionally an OCR service, then returns a concise answer for speech playback.

The current static host needs a separate backend for authenticated AI-service calls. Keep provider credentials on that backend, with request limits, timeouts and spending controls. Never embed API keys in browser JavaScript. Benchmark a local or self-hosted model only if available hardware can support it; report this separately from API-hosted results.

Use one outstanding question at a time, avoid continuous image uploads, and allow cancellation through Stop all. Request microphone access only for explicit voice input and reuse an already-open camera. Immediate obstacle warnings interrupt LLM speech. If connectivity fails, report that Q&A is unavailable while retaining whichever existing local functions remain operational.

### 12.4 Scope, Privacy and Field Evaluation

The proposed system offers **descriptions of visible conditions**, not a guarantee that a path or crossing is safe. It must not authorize road crossing, estimate exact clearance from an uncalibrated image, or treat an absence of detected obstacles as proof of a clear path. Moving traffic and conditions outside the camera view remain unresolved risks. Suppress or qualify stale answers when the scene has changed.

Start with recorded images and controlled scenes, followed by supervised outdoor trials. Any study involving visually impaired participants requires the institution's applicable ethics process and informed consent; participants must not be asked to rely on the prototype alone in live traffic. Record failure cases and limitations rather than equating successful demonstrations with validated mobility safety.

Explain when snapshots leave the device and which provider receives them. Minimize uploaded image content and location data; define provider retention settings and research-data retention before collection. Do not enable continuous recording or face identification as part of this feature.

### 12.5 Expected Research Contribution and Supervisor Decisions

The expected contribution is an evaluated integration of **edge perception, camera-GPS routing and evidence-grounded bilingual LLM assistance** for Cambodian pedestrian scenes. Novelty should be assessed through the literature review and controlled comparisons, rather than claimed solely from connecting an LLM API.

Confirm with the supervisor: the research scope under the stated thesis topic; the balance of experiments across the three agreed components (route selection, mid-route adaptation and bilingual route/scene Q&A); the achievable dataset size; the backend/API budget; and the approved field-study scope. If time is limited, prioritize path-obstruction questions, short environment descriptions and static sign reading. Continuous conversation, autonomous crossing decisions and foundation-model training remain outside the proposed scope.
