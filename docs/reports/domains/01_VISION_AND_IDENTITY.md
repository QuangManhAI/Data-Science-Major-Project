# Domain Defense Report 01 — Computer Vision & Patient Identity

- **Motivation/Background**: The hospital helper robot relies solely on RGB cameras (plus depth-from-camera for RL) without an expensive 360° LiDAR, so safe navigation, clinical context awareness, and multi-patient escort tracking depend on a real-time 17-class object detector paired with view-invariant patient re-identification. This dossier compiles every architectural choice, benchmark, bug, and open risk for thesis supervision and defense.
- **Purpose**: Provide a complete, supervisor-ready technical record of the **Vision (`YOLO26n` 17-class)** and **Patient Identity (`YuNet + OSNet x0.25` + `PatientIdentity`, `SFace` eval-only)** subsystems from initial `YOLOv8n` prototyping through Sim-to-Real Digital Twin evaluation.
- **Overview Pipeline**: Synthesizes codebase ground truth ([`detector.py`](../../../sim_vision/python/detector.py), [`yolo_server.py`](../../../sim_vision/python/yolo_server.py), [`reid_service.py`](../../../sim_vision/python/identity/reid_service.py), [`patient_identity.gd`](../../../sim_vision/godot/scripts/patient_identity.gd)), synthetic evaluation logs ([`identity_eval.md`](../../../sim_vision/reports/identity_eval.md)), and Digital Twin Sim-to-Real benchmarks ([`ha_v2`](../../AI-Human-logs/hale/feat/render-3d/benchmark/ha_v2/HA_V2_SIM2REAL_BENCHMARK.md), [`thuan`](../../AI-Human-logs/huy/feat/render-3d/docs/EVALUATION.md)).
- **Detailed Plan**: §1 Executive Summary; §2 Chronological Evolution; §3 Model Selection Rationale (Chosen vs Rejected); §4 Data, Training & Runtime Inference Pipeline; §5 Quantitative Results & Sim-to-Real Benchmarks; §6 Key Bugs & Findings; §7 Supervisor Q&A; §8 Limitations & Improvement Roadmap; §9 Complete Source Index.
- **References**: [`README.md`](../README.md), [`../../models/yolo26n_hospital_robot_v6_best/README.md`](../../../models/yolo26n_hospital_robot_v6_best/README.md), [`../VISION_UPGRADE_PLAN.md`](../../VISION_UPGRADE_PLAN.md), [`../UPGRADE_HRI_PLAN.md`](../../UPGRADE_HRI_PLAN.md), [`../bugs/BUG_02_YOLO_CLASS_METADATA_DROPPING.md`](../../bugs/BUG_02_YOLO_CLASS_METADATA_DROPPING.md), [`../AI-Human-logs/Vuong.md`](../../AI-Human-logs/Vuong.md).
- **Created**: 2026-12-10T20:10:00+07:00
- **Last Updated**: 2026-12-23T11:30:00+07:00

---

[STATUS: ACTIVE]

## Table of Contents

- [1. Executive Summary & System Role](#1-executive-summary--system-role)
- [2. Chronological Evolution](#2-chronological-evolution)
- [3. Model Selection Rationale (Chosen vs. Rejected)](#3-model-selection-rationale-chosen-vs-rejected)
- [4. Data, Training & Runtime Inference Pipeline](#4-data-training--runtime-inference-pipeline)
- [5. Quantitative Results & Sim-to-Real Benchmarks](#5-quantitative-results--sim-to-real-benchmarks)
- [6. Key Bugs & Critical Findings](#6-key-bugs--critical-findings)
- [7. Supervisor Q&A (Defense Preparation)](#7-supervisor-qa-defense-preparation)
- [8. Limitations & Improvement Roadmap](#8-limitations--improvement-roadmap)
- [9. Complete Source Index](#9-complete-source-index)

---

## 1. Executive Summary & System Role

The Vision & Identity subsystem provides the semantic eyes of **Robo-helper-in-Hospital** over a single localhost WebSocket service (`ws://127.0.0.1:8765`, [`yolo_server.py`](../../../sim_vision/python/yolo_server.py)), shared concurrently by the front camera (`30 Hz` default in `config.gd`; `10 Hz` in RL mode) and rear escort camera (`10 Hz`):

1. **Semantic Hospital Perception (Historical `YOLO26n` v6 Golden; Default `T2b.pt` on HEAD):** `v6` detects **17 hospital-specific classes** (`patient`, `doctor`, `wheelchair`, `hospital_bed`, `iv_stand`, `elevator_doors`, etc.) at **`92.63% mAP@50`** (`95.13%` Precision, `87.57%` Recall) and **`5.38 ms` (~186 FPS)** on RTX 3050 Laptop GPU at **`imgsz=800`** (`91.03% mAP@50` / `3.50 ms` at runtime default `imgsz=640`; [`models/yolo26n_hospital_robot_v6_best/README.md`](../../../models/yolo26n_hospital_robot_v6_best/README.md)). On HEAD (`b5df13d`), [`detector.py`](../../../sim_vision/python/detector.py) prioritizes `T2b.pt` (2-class real) → `M2.pt` (hybrid) → `v6` → `yolov8n.pt`.
2. **Multi-View Patient Re-Identification (`YuNet + OSNet x0.25`):** Enrolls a patient on speech start only when **YuNet** confirms a frontal face (`score >= 0.6`), then tracks that exact patient across front/rear cameras and `1–6 m` / `0°–180°` back views using **OSNet x0.25** `512-D` body embeddings (**99% Rank-1** in 2-frame synthetic escort; **100% conditional Sim→Real Rank-1** on `ha_v2`, covering `2/58` frames detected by `v6`).
3. **Biometric Privacy by Design:** All `512-D` embeddings are held strictly in Godot session RAM (`MAX_TEMPLATES = 8`) inside [`patient_identity.gd`](../../../sim_vision/godot/scripts/patient_identity.gd) and cleared via `reset()` *(caveats: `_served_id` persists `30.0 s` on Floor > 1, `reset()` leaves `_last_any_seen_s`/`_last_any_h` uncleared, and `rl_policy_server.py` has an opt-in `RL_OBS_DUMP` JSON hook; aligned with Vietnamese Decree 13/2023 principles noted in [`../UPGRADE_HRI_PLAN.md`](../../UPGRADE_HRI_PLAN.md))*.

> [!WARNING]
> **Critical Sim-to-Real Finding ([`HA_V2_SIM2REAL_BENCHMARK.md`](../../AI-Human-logs/hale/feat/render-3d/benchmark/ha_v2/HA_V2_SIM2REAL_BENCHMARK.md)):** While `OSNet x0.25` transfers from Godot Sim to Real photos with `100%` **conditional** Rank-1 (`2/58` frames detected by `v6`; `e2e_body_all_pct = 3.4%`) and `0.33% FAR`, the hospital-fine-tuned `YOLO26n` detector dropped to **`3.3%` (2/60)** recall on real outdoor photos (`ha_3a`) vs **`100.0%`** for COCO-pretrained `YOLO26n` — proving background overfitting that must be addressed before physical deployment.

---

## 2. Chronological Evolution

| Date | Commit(s) | Milestone | Key Technical Shift |
| :--- | :--- | :--- | :--- |
| `2026-10-21` | `fdb4dd8`, `2fe797a` | **V0: `YOLOv8n` COCO Baseline** | Initial WebSocket vision server (`yolo_server.py`, `detector.py`, `protocol.py`) detecting generic COCO `person`. |
| `2026-10-23` | `85d6491`–`a15aa66` | **Synthetic Data Scaling** | Built Godot dataset capture pipeline scaling `600 → 1,200 → 10,800` frames across 36 clinical cases & multi-model benchmarks. |
| `2026-10-24`–`25` | `5e812cf`–`90389c1` | **Custom Hospital Taxonomy (13-Class `YOLO26n`)** | Unified gold CVAT dataset (`1,600` frames, `2,310` boxes, 13 props); switched default architecture to **`YOLO26n`**. |
| `2026-11-01` | `4f7bb45`, `eebc84b` | **v6 Golden (`YOLO26n` 17-Class)** | Upgraded to **`yolo26n_hospital_robot_best_map92.6.pt`** (4,901 golden frames, 17 classes, `92.63% mAP@50`) supporting Pure-Vision RL (zero LiDAR). |
| `2026-11-02` | `f2c4897`, `19d32d6` | **`BUG-02` Class Metadata Fix** | Fixed [`vision_client.gd`](../../../sim_vision/godot/scripts/vision_client.gd) dropping `class_id`/`class_name` and [`view_overlay.gd`](../../../sim_vision/godot/scripts/view_overlay.gd) color-coding; kept `normalize_boxes()` backward compatibility (D-058). |
| `2026-11-12` | `f22b271` | **Patient Identity (`YuNet + OSNet x0.25`)** | Integrated `ReidAugmenter`, rear camera (`10 Hz`), `PatientIdentity` 3-tier matcher, and face-enrollment gate ahead of RL Engage V3. |
| `2026-12-02`–`11` | `ce2e1c2`..`280ab8a` | **3D Digital Twins & Sim-to-Real Validation** | Reconstructed real humans (`thuan`, `tien_v2`, `nhat_sgod`, `ha_v2`, `lac`, `nhat_v2`); benchmarked `YOLO26n FT vs Pretrained`, `YuNet`, `SFace`, and `OSNet` Sim↔Real transfer. |
| `2026-12-14`–`16` | `feat/yolo26-sim-real-merged`, `feat/dataset-v4-gold-rebuild`, `antigravity` | **Sim-to-Real Remedy (`v3_clean_hf`, `bushle v4`, `v6` / `M2` / `T2b`)** | Audited clean `v3_clean_hf` (`E6`/`E7`/`WiSE-FT`; `E7` `Equip FP=0` on 42 `Test_V1_Frozen` imgs, `9` on 207 `hospital_person` CCTV imgs), built & dHash-audited `bushle v4` (`3,461` clean imgs), and published three domain-split detectors (`sim_v6.pt`, `M2.pt`, `T2b.pt`) to [`ManhQuangAI/Robot-tics`](https://huggingface.co/ManhQuangAI/Robot-tics/tree/main/models/vision_three_detectors). |
| `2026-12-17`–`18` | `57a9f99`, `b5df13d` | **EXP-02 Closed-Loop Benchmark & `T2b` Default Integration** | Ran `6 × 480 s` lockstep Godot RL×Vision shifts ([`EXP_02_RL_VISION_DETECTOR_BENCHMARK.md`](../../experiments/EXP_02_RL_VISION_DETECTOR_BENCHMARK.md)); both `M2` and `T2b` passed `PASS_NO_RETRAIN`. Switched [`detector.py`](../../../sim_vision/python/detector.py) default priority to `T2b.pt → M2.pt → v6`. |

---

## 3. Model Selection Rationale (Chosen vs. Rejected)

| Role | Chosen Model | Key Specs | Rejected / Alt Models & Exact Rationale |
| :--- | :--- | :--- | :--- |
| **Object Detector** | **`YOLO26n` (v6 Golden, 17-Class)** | `2.39M` params, `5.4 / 8.5 GFLOPs` (@640/@800), `5.45 MB` `.pt` (`9.96 MB` ONNX exported at `800×800`), **`5.38 ms`** (~186 FPS RTX 3050) | **`YOLOv8n` COCO (kept only as safety fallback):** Only detects generic `person`/`bed`/`chair` — cannot separate `doctor` (avoid) from `patient` (help) or `iv_stand` / `pccc_station` / `elevator_doors`. In fallback mode, [`detector.py`](../../../sim_vision/python/detector.py#L155-L162) remaps `person→0`, `bed→11`, `chair/bench/couch→16` and offsets all other COCO IDs by `+100` (`COCO_OFFSET`) to avoid misclassifying objects as clinical staff. |
| **Body Re-ID** | **`OSNet x0.25 MSMT17`** | `~0.20M` backbone params (`201,864` trainable; `208,472` w/ BN), `9.34 MB` `.pth` (retains unused `4101×512` MSMT17 `classifier`), `128×256` crop → `512-D` L2 embedding, **~9 ms** (1–3 people) MPS / 30–70 ms CPU | **`OSNet x1.0`:** **4× wider (`2.17M` trainable params w/o classifier, `10.75×` x0.25; `10.52×` w/ BN)** with no meaningful accuracy gain noted in code comments ([`identity/models.py`](../../../sim_vision/python/identity/models.py#L5); no standalone `x1.0` benchmark file in repo). **`Conf-max` bbox heuristic:** Wrong-person lock occurred in **1–49%** of frames when bystanders crossed paths (`UPGRADE_HRI_PLAN.md`). |
| **Face Detector** | **`YuNet` (`2023mar`)** | `0.23 MB` ONNX (`OpenCV Zoo`, MIT), `~4 ms`/frame, `score >= 0.6` | Kept lightweight strictly as a **speech-enrollment gate** (confirms face exists in upper 50% of patient bbox before locking identity). |
| **Face Recognizer** | *None at runtime* (**`SFace` = Eval-Only**) | `38.7 MB` ONNX, `128-D` cosine (`thr=0.363`) | **`SFace` (`face_recognition_sface_2021dec.onnx`):** Intentionally excluded from live runtime ([`identity/models.py`](../../../sim_vision/python/identity/models.py#L5-L23)): (1) Face recall collapses during escort when robot views patients from behind (**1% Rocketbox / 0% pasted face** in [`face_paste_eval.md`](../../../sim_vision/reports/face_paste_eval.md) vs **94–95%** for `OSNet`); (2) `SFace R→S` Rank-1 collapses beyond `3 m` (`0.0%` at `4–5 m` on `ha_v2`; `S→R` cosine drops to `0.124 / 0.024` < `0.363`); (3) No front-view accuracy advantage over full-body `OSNet`. Retained offline solely to audit Sim-to-Real facial likeness of 3D scanned NPCs. |

---

## 4. Data, Training & Runtime Inference Pipeline

### 4.1 Dataset & 17-Class Clinical Taxonomy

- **Golden Dataset ([`models/yolo26n_hospital_robot_v6_best/README.md`](../../../models/yolo26n_hospital_robot_v6_best/README.md)):**
  - Reported verbatim as **`4,901 frames chuẩn vàng (3,715 Train, 655 Val, 884 Test Benchmark)`** *(note: `3,715 + 655 + 884 = 5,254` split sum as recorded in model card, with `884 Test Benchmark` containing `3,082` CVAT ground-truth boxes)*.
  - **Leakage Control:** `100% Zero Data Leakage` across splits verified via SHA-256 checksums.
  - **Training Hyperparameters & Per-Class AP (`v6`):** Recorded on branch `feat/hospital-vision-dataset` (`scripts/train/train_golden_v6.py`: COCO init, `45` epochs, `64.5 min`, `imgsz=640`, `batch=16`, `AdamW`, `lr0=0.002`, `patience=15`, RTX 3050; `experiments/results/v6_final_benchmark_884_metrics.json`: at `640×640`, `mAP@50 = 91.03%`, `mAP@50–95 = 66.39%`, `P = 95.00%`, `R = 85.89%`, `3.50 ms`). Also note `10,642` raw train boxes (`ManhQuangAI/data-vision-robot-godot`) vs `10,641` after dropping 1 duplicate in [`dataset_audit_report.json`](../../../data/hf_release_clean/dataset_audit_report.json).
- **17 Hospital Classes ([`classes_17.json`](../../../sim_vision/python/classes_17.json)):**
  - `0: patient` · `1: doctor` · `2: wheelchair` · `3: queue_kiosk` · `4: reception_counter` · `5: sanitizer_stand` · `6: pccc_station` · `7: medical_waste_bin` · `8: water_dispenser` · `9: wc_station` · `10: elevator_doors` · `11: hospital_bed` · `12: stretcher_cart` · `13: iv_stand` · `14: medical_trolley` · `15: vital_monitor` · `16: hospital_chair`.

### 4.2 Runtime Inference & Multi-Camera Re-ID Architecture

[`yolo_server.py`](../../../sim_vision/python/yolo_server.py) serves both front and rear Godot cameras over WebSocket (`127.0.0.1:8765`, `YOLO_CONF = 0.4`, `max_size = 16 MB`) using a **latest-frame-only slot** (`latest: list[str | bytes] = []`, max 1 pending item) plus `asyncio.Lock` around `asyncio.to_thread()` inference so stale frames are dropped rather than queuing lag:

```mermaid
flowchart LR
    subgraph GD["Godot 4.7.2 Dual Cameras (640x480 JPEG, Q=0.8)"]
        FC["Front Camera (10/30 Hz)"]
        RC["Rear Camera (10 Hz, Escort Only)"]
    end

    subgraph PY["yolo_server.py (:8765, Latest-Frame Queue + Lock)"]
        DEC["YoloDetector (YOLO26n 17-Class)\nMPS / CUDA / CPU"]
        REID["ReidAugmenter (Stateless)\ntrack: OSNet x0.25 512-D\nenroll: + YuNet Face Check"]
    end

    subgraph TRACK["patient_identity.gd (Per-Session RAM Gallery, MAX=8)"]
        ENR["Enroll Gate: face=true & speaker DOA"]
        M1["Tier 1: Appearance\ncos >= 0.75 & margin >= 0.05"]
        M2["Tier 2: Spatial Continuity\nsame cam <= 0.6s, cos >= 0.65"]
        M3["Tier 3: Close Fallback (<1.3m)\nh >= 0.80, cos >= 0.50"]
        UPD["Online Gallery Update\n(solo frame, cos >= 0.86 / 0.72)"]
    end

    FC & RC -- "JSON + jpeg_b64" --> DEC --> REID
    REID -- "detections + emb_b64 + face" --> ENR & M1
    M1 -- miss --> M2 -- miss --> M3
    M1 & M2 --> UPD
    ENR -. "reset() wipes RAM" .-> UPD
```

---

## 5. Quantitative Results & Sim-to-Real Benchmarks

### 5.1 `YOLO26n` v6 Golden Benchmark (`884 Frames / 3,082 CVAT Boxes`)

| Metric | Value | Hardware / Config | Source |
| :--- | :---: | :--- | :--- |
| **mAP@50** | **92.63%** | RTX 3050 Laptop GPU (`imgsz=800, conf=0.25`) | [`models/yolo26n_hospital_robot_v6_best/README.md`](../../../models/yolo26n_hospital_robot_v6_best/README.md) |
| **Precision** | **95.13%** | 884 Golden Test Frames / 3,082 CVAT Boxes | [`models/yolo26n_hospital_robot_v6_best/README.md`](../../../models/yolo26n_hospital_robot_v6_best/README.md) |
| **Recall** | **87.57%** | Same | [`models/yolo26n_hospital_robot_v6_best/README.md`](../../../models/yolo26n_hospital_robot_v6_best/README.md) |
| **Latency / FPS** | **5.38 ms (~186 FPS)** | PyTorch RTX 3050 (Apple MPS: ~8 ms/frame) | [`README.md`](../../../README.md), [`detector.py`](../../../sim_vision/python/detector.py) |
| **Per-Class AP Breakdown (`640×640`)** | `doctor 96.8%`, `patient 92.4%`, `wheelchair 96.5%`, `queue_kiosk 97.6%`, `pccc_station 98.0%`, `wc_station 98.4%`; weakest: `stretcher_cart 69.2%`, `water_dispenser 70.9%`, `elevator_doors 84.1%` | Overall 17-class @ `640`: `mAP@50 = 91.03%`, `mAP@50–95 = 66.39%`, `3.50 ms` | Branch `feat/hospital-vision-dataset`: `v6_final_benchmark_884_metrics.json` |

### 5.2 Godot Synthetic Identity & Escort Tracking Evaluation

From [`sim_vision/reports/identity_eval.md`](../../../sim_vision/reports/identity_eval.md) (`eval_capture.py`, 10 Rocketbox NPCs, `1,120` frames across `1.0–6.0 m` and `8` angles, YOLO v6 `conf=0.25`) and [`sim_vision/reports/face_paste_eval.md`](../../../sim_vision/reports/face_paste_eval.md):

| Evaluation Scenario | Metric | 1-Frame Enroll (`0°`) | 2-Frame Enroll (`0° + 180°`) | Key Takeaway |
| :--- | :--- | :---: | :---: | :--- |
| **All Views (`1–6 m`, `1,076` / `1,067` probes)** | `OSNet x0.25` Rank-1 | ~98% (`88%` @1m, `97–100%` @1.5–6m) | **~99%** (`90%` @1m, `99–100%` @1.5–6m) | High accuracy across full range |
| **View Breakdown** | `front` / `side` / `back` Rank-1 | `100%` / `97%` / `96%` | **`100%`** / `96%` / **`98%`** | Clothing Re-ID stays robust from behind |
| **Escort (`back >= 135°`, `1–3 m`, walk, `n=112`)** | `OSNet x0.25` Rank-1 | `94%` | **`99%`** | +5 pp Rank-1 from 2-angle enroll |
| **Strict Security Gate (`FAR <= 1%`)** | Overall TAR / Escort TAR | `67%` / `62%` (`cos >= 0.78`) | **`81%`** / **`88%`** (`cos >= 0.79`) | **+26 pp** Escort TAR justifies online back-template capture |
| **Face (`YuNet+SFace`) vs Body (`OSNet`), Talk (1–3 m)** | Recall (`Rocketbox` / `Pasted Face`) | Face `94%` / `83%` | Body **`100%` / `100%`** | Both work when facing robot |
| **Face (`YuNet+SFace`) vs Body (`OSNet`), Escort (Back 1–3 m)** | Recall (`Rocketbox` / `Pasted Face`) | Face **`1%` / `0%`** | Body **`94%` / `95%`** | Decisive proof that SFace cannot replace OSNet during escort |

In **5 full live Godot escort simulations** on the legacy V2 + `EscortMonitor` stack ([`UPGRADE_HRI_PLAN.md`](../../UPGRADE_HRI_PLAN.md) D3–D5), enabling the `10 Hz` rear camera raised patient visibility during escort from **`31–60%` → `60–91%`** initially and **`51–94%`** after fixes, and `PatientIdentity` reduced wrong-person lock (among matched frames when the target was in frame) from **`1–49%`** (`conf-max`) down to **`0–9%`** (worst run `8/91`), with zero deadlocks *(final thresholds `ADD_SIM=0.86` / `ENROLL_MAX_CX=0.42` were adjusted after the last run and not re-simulated)*.

### 5.3 Sim-to-Real Digital Twin Benchmarks (`Real` Human Photos vs `Godot` 3D Scans)

Cross-domain benchmarks test `11-way` galleries built from real human photos (`ha_3a`, `thuan`, `manh`) vs Godot-rendered 3D twins at `1.0–5.0 m` and `6` views (`0°, ±45°, ±90°, 180°`). Standalone quantitative AI metrics for `tien_v2` and `patient_m02` (`Huy`) are `[Not recorded in repo]`; `nhat_sgod v48` and `vuong` are summarized below (`vuong` lacks `metrics.json` and real-photo `YOLO FT`). Note that `OSNet` Rank-1 scores on `ha_v2`, `lac`, and `nhat_v2` are **conditional on `YOLO26n v6` detecting the person first**.

| Benchmark Subject | `YOLO26n FT` Recall (Sim / Real) | `YOLO26n Pre` Recall (Sim / Real) | `YuNet` Recall (Sim / Real) | `SFace` Rank-1 (`S→R` / `R→S`) | `SFace` FAR | `OSNet` Paired Cos (vs `R↔R`) | `OSNet` Rank-1 (`S→R` / `R→S`) | `OSNet` FAR |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`ha_v2`** (60 real, 330 sim; [`HA_V2_SIM2REAL_BENCHMARK.md`](../../AI-Human-logs/hale/feat/render-3d/benchmark/ha_v2/HA_V2_SIM2REAL_BENCHMARK.md)) | **`100.0%`** / **`3.3%`** | **`100.0% / 100.0%`** | `100.0%` / `6.7%` | **`100.0%`** / `50.0%` (`87.5%` ≤3m) | **`0.0%`** | **`0.6932`** (`0.9792`) | **`100.0%` (cond. 2/58)** / **`82.8%`** | **`0.33%`** |
| **`thuan v7`** (60 real; [`v7_final_metrics.json`](../../AI-Human-logs/huy/feat/render-3d/thuan/v7/v7_final_metrics.json)) | `75.0%` / `81.7%` | — | `75.0%` / `51.6%` | **`100.0%`** / **`92.31%`** | `0.0%` R / `7.78%` S | `0.5506` (`0.743`) | — | — |
| **`manh` ref** ([`EVALUATION.md`](../../AI-Human-logs/huy/feat/render-3d/docs/EVALUATION.md)) | `96.7%` / — | — | `100.0%` / — | `57.1%` / `73.3%` | **`0.0%`** | `0.666` (`0.962`) | — | **`0.0%`** |

![Sim-to-Real Gap Curves by Distance for ha_v2](../../AI-Human-logs/hale/feat/render-3d/benchmark/ha_v2/artifacts/ha_v2_gap_curves_by_distance.png)

![YOLO26n Fine-Tuned vs Pretrained Domain Overfitting Diagnosis](../../AI-Human-logs/hale/feat/render-3d/benchmark/ha_v2/artifacts/ha_v2_yolo26_ft_vs_pre_diagnosis.png)

![Sim-to-Real Cosine Similarity Heatmaps (YOLO26n, SFace, OSNet)](../../AI-Human-logs/hale/feat/render-3d/benchmark/ha_v2/artifacts/ha_v2_sim2real_heatmaps.png)

![Real vs Godot Sim 2.0m Visual Grid Across 6 Angles](../../AI-Human-logs/hale/feat/render-3d/benchmark/ha_v2/artifacts/ha_v2_real_vs_sim_grid_2m.png)

Additional Sim-to-Real benchmarks (`1–5 m` standard grid):
- **`lac`** (`11-way`, [`LAC_SIM2REAL_BENCHMARK.md`](../../experiments/benchmarks/lac/LAC_SIM2REAL_BENCHMARK.md), 30 real std / 36 for `1–6 m`): `YOLO26n FT` `53.3%` Real (`44.4%` `1–6 m`) / `96.7%` Sim vs Pre `96.7% / 100.0%` (`97.2%` `1–6 m`); **conditional** `OSNet` Rank-1 `100.0%` S→R (`16/30` detected) / `100.0%` R→S (`FAR = 0.0%`).
- **`nhat_sgod v48`** (`human_m06`, **10-way** 300 sim frames, [`NHAT_SGOD_SIM2REAL_BENCHMARK.md`](../../experiments/benchmarks/nhat_sgod/NHAT_SGOD_SIM2REAL_BENCHMARK.md), 60 real; raw `v48_metrics.json` not in repo, no COCO Pre run): `YOLO26n FT` `76.7%` Real / `93.3%` Sim; `SFace` 1–3 m S→R `94.1%`; `OSNet` Rank-1 `82.6%` S→R / `22.2%` R→S (`FAR = 0.0%`).
- **`nhat_v2`** (nighttime outdoor, `11-way`, [`NHAT_V2_SIM2REAL_BENCHMARK.md`](../../experiments/benchmarks/nhat_v2/NHAT_V2_SIM2REAL_BENCHMARK.md), 46 real std / 57 total 1–6 m): `YOLO26n FT` `21.7%` Real (`19.3%` 1–6 m) / `93.3%` Sim vs Pre `100.0% / 100.0%` (`98.2%` 1–6 m); **conditional** `OSNet` Rank-1 `60.0%` S→R (`6/10` detected) / `0.0%` R→S (`FAR = 0.0%`). *Identity discrepancy note:* `NHAT_V2_SIM2REAL_BENCHMARK.md` excludes `human_m06` assuming same identity, whereas [`twin_identity_eval.py`](../../../scripts/vision/twin_identity_eval.py) and [`VISION_REAL_FIRST_PLAN.md`](../../VISION_REAL_FIRST_PLAN.md) treat `Nhật_Sgod` as a distinct person (cross-session `SFace cos = 0.37`, vs `nhat_v2` `0.27`).
- **`vuong`** (`m06 + ScanHead skinned`, 1,232 Godot frames, `11-way`, [`VUONG_SIM2REAL_BENCHMARK.md`](../../experiments/benchmarks/vuong/VUONG_SIM2REAL_BENCHMARK.md)): `OSNet x0.25` Rank-1 **`100%`** (1- and 2-frame enroll, 112 frames) vs `28–33%` bare `human_m06` (1-frame p99 `0.88` → `19%` overall / `8%` back 1–3 m; 2-frame p99 `0.92` → `13%` overall / `36%` back 1–3 m); `yolov8n` COCO fallback `100%` (`1–5 m`) / `98%` (`6 m`). *Caveat:* no production `v6`/`M2`/`T2b` run, no `metrics.json`, and no real-photo `YOLO FT` / `R→S`.
- *On `ha_v2`, conditional `OSNet` `100.0%` covers only `2/58` non-enroll frames detected by `v6` (`e2e_body_all_pct = 3.4%`).*

### 5.4 Sim-to-Real Remedy: Three-Detector Suite (`ManhQuangAI/Robot-tics`) & `EXP-02` Closed-Loop RL Validation

To fix `v6`'s real-world blindness without sacrificing Godot performance, two tracks were evaluated:
1. **Merged 17-class `v3_clean_hf`** ([`dataset_audit_report.json`](../../../data/hf_release_clean/dataset_audit_report.json), untracked locally, `0` SHA-256 duplicates, `209` noisy `.rf.` dropped): `E6` (`YOLO26n`, 640, `mosaic=0.0`, `equip_conf=0.45`) → `E7` (`YOLO26s`, 800, Stage-3 snapshot from `ep83_best.pt`, `equip_conf=0.25`, `68.73%` real 2-cls / `90.08%` sim 17-cls / `0` equip FP on 42 `Test_V1_Frozen` imgs, **but `9` equip FP on 207 `hospital_person` CCTV imgs**; `E6` has `10` on `hospital_person` and `2` on `giam_sat`) → **`E7 + WiSE-FT` (`α = 0.10`)**: `69.22%` real 2-cls, `82.16%` `person_unified`, `90.13%` sim 17-cls, `0` equip FP on `Test_V1_Frozen`, `93.28%` zero-shot `hospital_person`, `52.39%` `giam_sat` *(note: `giam_sat` eval dropped `243/369` GT doctors, distorting Precision to `23.9%/31.9%`)*, `op_f1` `77.05%` (`+0.82 pp`, `0 ms` overhead; `patient` raised `53.49% → 54.22%`); adding SigLIP/DINOv2 reranker lifted `op_f1` to `77.87%` at `+30.29 ms/img` while lowering `real_2class` to `68.34%` ([`phase1_e7_wise_ft_reranker.json`](../../../experiments/results/phase1_e7_wise_ft_reranker.json)).
2. **Domain-split three detectors** published to [`ManhQuangAI/Robot-tics/models/vision_three_detectors`](https://huggingface.co/ManhQuangAI/Robot-tics/tree/main/models/vision_three_detectors) (verified `0` diff against [`experiments/vision_real_first/eval/`](../../../experiments/vision_real_first/eval) and `summary.json`, `imgsz=640`):

| Metric (HF `vision_three_detectors`, 2-class person contract) | **`v6` (Sim, `YOLO26n` 17-cls)** | **`M2` (Hybrid, `YOLO26n` 17-cls)** | **`T2b` (Real, `YOLO26s` 2-cls)** |
| :--- | :---: | :---: | :---: |
| **Checkpoint size (SI) / fused params** | `5.45 MB` (`60a279f9…6fad`) / `2.39M` | `5.45 MB` / `2.39M` | `20.31 MB` / `9.50M` (COCO base) |
| **Training schedule (HF `results.csv` / `train.log`)** | 45 ep, AdamW `lr0=0.002` (RTX 3050, `64.5 min`) | `N1→M2` 30 ep (`freeze=0`, `1.938 h`, `708/708`), best ep `29` (`val 94.12%`) | 40 ep (`freeze=10`, `1.777 h`, `696/708`), best ep `19` (`val 87.18%`) |
| **Hale485 139: mAP@50 (CI95)** | `5.8` (`4.0–8.9`) | `88.7` (`85.0–92.4`) | **`93.4`** (`90.5–96.0`) |
| **Hale485: AP50 `patient`/`doctor` · `person_ap50`** | `8.4 / 3.1` · `10.0` | `90.1 / 87.4` · `90.7` | `92.0 / 94.9` · `94.2` |
| **Sim 884: mAP@50 (CI95) · mAP@50–95** | `93.9` (`91.8–95.6`) · `66.9` | **`94.3`** (`92.1–96.0`) · `64.8` | `52.0` (`47.6–57.4`) · `26.7` |
| **Sim 884: AP50 `patient`/`doctor` · `person_ap50`** | `91.1 / 96.6` · `92.7` | `91.4 / 97.3` · `93.2` | `69.5 / 34.5` · `86.6` |
| **`bushle v4` clean 663: mAP@50 (`P / D`)** | `19.8` (`11.9 / 27.6`) | `74.2` (`63.1 / 85.4`) | **`82.7`** (`75.3 / 90.0`) |
| **Team grid 683 (10 people / 11 sessions): overall / `6 m` / `Nhat_2` / `180°`** | `66.2% / 56.9% / 15.8% / 44.8%` | `91.8% / 69.2% / 43.9% / 84.5%` *(Lac `50.0%`)* | **`98.1% / 95.4% / 77.2% / 94.8%`** |
| **Godot char grid (`role_acc` 1,008 / det 1,252)** | **`97.5%`** / `99.6%` | `94.0%` / `100.0%` | `83.1%` / `100.0%` |
| **`ms_per_img` Apple M4 MPS (Real / Sim)** | `19.5 / 9.5 ms` | `15.7 / 10.0 ms` | `22.1 / 13.2 ms` |

> [!IMPORTANT]
> **License constraint:** `M2` and `T2b` include `bushle v4` (`3,461` clean images after dHash audit dropping `102` duplicates/overlapping `hf_hale` items via [`scripts/vision/bushle_v4_audit.py`](../../../scripts/vision/bushle_v4_audit.py)), which restricts `M2.pt` and `T2b.pt` strictly to **academic, non-commercial research**. Roboflow supplemental splits carry `CC BY 4.0`. Also note `ManhQuangAI/Robot-tics` API returned `private=false` on `2026-12-23`.

**Closed-loop RL×Vision (`EXP-02`, [`EXP_02_RL_VISION_DETECTOR_BENCHMARK.md`](../../experiments/EXP_02_RL_VISION_DETECTOR_BENCHMARK.md), `6 × 480 s` shifts, RTX 4060 Laptop):**

| Detector | Score (↑) | Helped/Shift (↑) | Wasted Asks (↓) | Collisions (↓) | Stagnation (↓) | Live YOLO `ms` | Rear ReID Matches | Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`v6`** | `-20.51 ± 23.55` | `0.33 ± 0.74` | **`0.17 ± 0.37`** | `11.50 ± 18.04` | `6.67 ± 2.75` | `62.85` | `97` | Baseline |
| **`M2`** | **`+15.12 ± 14.55`** | **`2.00 ± 1.16`** | `1.33 ± 2.98` | `3.67 ± 1.89` | `1.50 ± 1.71` | `56.16` | `257` | **`PASS_NO_RETRAIN`** |
| **`T2b`** | **`+25.17 ± 8.59`** | **`2.83 ± 0.69`** | `1.67 ± 1.60` | **`2.67 ± 0.94`** | **`0.83 ± 0.90`** | `31.54` | **`367`** | **`PASS_NO_RETRAIN`** |

*Note:* `EXP-02` ran prior to `b5df13d` removing `Patient_01..05` (on HEAD, `room.tscn` holds all 7 scanned patients `Patient_06..12`, including `Patient_06` with `twin_id="tien_v2"` in `npc_patient_f08.tscn` and `Patient_07` using `human_m06` directly in `npc_nhat_sgod.tscn`; the 8th scanned patient `Human`/`patient_m02` lives in `main.tscn`). All `±` values use population std **`ddof=0`** (`~8.7%` smaller than `ddof=1` for `n=6`). `M2` shift 1 ran `seed=100` while shifts 2–6 auto-resumed at `seed=101` (vs `v6`/`T2b` all `seed=100`). Laptop GPU power throttling caused `T2b`'s shifts 3–6 wall times to drop (`573–649 s` vs `1,864/1,557 s`), also explaining `T2b`'s lower mean `YOLO ms` (`31.54` vs `62.85 ms`). `T2b`'s `34.5%` Sim `doctor` AP50 explains its higher `ask_wasted` (`1.67/shift`), with `escort_given_up = 0.00` for all three. Runtime [`detector.py`](../../../sim_vision/python/detector.py) now resolves `T2b.pt → M2.pt → v6 → yolov8n.pt`.

---

## 6. Key Bugs & Critical Findings

1. **`BUG-02` — Silent YOLO Class Metadata Dropping (`2026-11-02`, Fixed in `f2c4897`):**
   - **Root Cause:** After upgrading `yolo_server.py` from 1-class `person` to 17-class `YOLO26n`, [`vision_client.gd`](../../../sim_vision/godot/scripts/vision_client.gd) `parse_message()` dropped `class_id`/`class_name`, causing the Godot HUD and RL policy to lose role labels.
   - **Fix & Guard:** Preserved `class_id`/`class_name` when present in `vision_client.gd:235-238`, colored roles in [`view_overlay.gd`](../../../sim_vision/godot/scripts/view_overlay.gd) (`Cyan` patient, `Green` tracked, `Orange` doctor, `Yellow` obstacle), and verified via `test_vision_client.gd` (`test_parse_preserves_class_id_and_class_name`) and `test_detector.py` *(note: [`BUG_02_YOLO_CLASS_METADATA_DROPPING.md`](../../bugs/BUG_02_YOLO_CLASS_METADATA_DROPPING.md) still cites stale function/test names and colors)*.
2. **Severe Background Overfitting in Fine-Tuned `YOLO26n` (`2026-12-10` Diagnosis):**
   - **Finding:** On identical `60` outdoor real photos (`ha_3a`), `YOLO26n Fine-tuned` recalled only **`3.3%`** (`0%` at 1m, 2m, 5m; `8.3%` at 3–4m) whereas **COCO-pretrained `YOLO26n`** on the exact same architecture achieved **`100.0%`** recall (`conf = 0.876–0.921`). Meanwhile on `thuan` indoor/varied photos, `YOLO26n FT` recalled `81.7%`.
   - **Cause:** Training solely on Godot/synthetic hospital interior scenes without real-world/COCO person replay or diverse background negative augmentation caused the detector head to correlate `patient` detections tightly with hospital indoor textures and lighting.
3. **`osnet_x0_25_msmt17.pth` Safe Unpickling (`2026-12-10` Security Fix):**
   - **Finding:** [`identity/models.py`](../../../sim_vision/python/identity/models.py#L110) and [`identity/osnet.py`](../../../sim_vision/python/identity/osnet.py#L485) loaded Re-ID weights without `weights_only=True`, fixed in audit commit `025b523` after verifying `osnet_x0_25_msmt17.pth` is a pure tensor `OrderedDict`.

---

## 7. Supervisor Q&A (Defense Preparation)

<details>
<summary><strong>Q1: Why does the project deploy YOLO26n instead of standard YOLOv8n?</strong></summary>

- `YOLOv8n` pretrained on COCO only detects generic `person`, `bed`, and `chair` — it cannot separate a `patient` needing assistance from a `doctor` (strict avoidance obstacle), nor recognize hospital navigation landmarks like `elevator_doors`, `reception_counter`, `queue_kiosk`, `wheelchair`, or `iv_stand`.
- Fine-tuned **`YOLO26n` v6 Golden** (`2.39M` params) classifies all **17 hospital categories** at **`92.63% mAP@50`** and **`5.38 ms`** (~186 FPS) at `imgsz=800` (`91.03%` / `3.50 ms` at `imgsz=640`), and includes a deterministic fallback guard (`COCO_TO_HOSPITAL` + `COCO_OFFSET = 100`) if a generic COCO weight is ever loaded.

</details>

<details>
<summary><strong>Q2: On ha_v2 outdoor photos, why did fine-tuned YOLO26n drop to 3.3% recall while pretrained YOLO26n hit 100%?</strong></summary>

- Both models share the exact `YOLO26n` architecture, isolating the cause strictly to **training data domain overfitting**: the `3,715`-frame `v6` training set (`4,901` old train+val+test total; `5,254` with `884` test) came predominantly from synthetic hospital interiors, so when `ha_3a` showed a subject in an outdoor bright alley (`white polo` against concrete/foliage), the fine-tuned classification confidence collapsed (`< 0.25`).
- In [`docs/VISION_UPGRADE_PLAN.md`](../../VISION_UPGRADE_PLAN.md), the planned remedy is mixing real-world human images (e.g., CrowdHuman/COCO person replay) with synthetic hospital renders during training and upgrading to `YOLO26s` (or keeping COCO `person` fallback outside hospital scenes).

</details>

<details>
<summary><strong>Q3: Why is SFace benchmarked in Sim-to-Real reports if it is NOT used when the robot runs?</strong></summary>

- During live hospital escorting, the robot walks ahead of the patient and mostly sees their **back (`180°`) or side (`±90°`) at `1.5–5 m`**. Synthetic evaluation ([`face_paste_eval.md`](../../../sim_vision/reports/face_paste_eval.md)) proved face recognition recall drops to **`0–1%`** during escort (vs **`94–95%`** for full-body **OSNet x0.25**), and `ha_v2` proved SFace collapses past `3 m` (`0.124` @4m, `0.024` @5m vs `0.363` threshold).
- Therefore, runtime uses **YuNet** *only* at enrollment to verify someone is facing the robot, then relies on **OSNet x0.25** (`1–5 m`, `360°`). Meanwhile, **SFace** is invaluable **offline** to scientifically verify that our 3D scanned Digital Twin faces still preserve real human facial identity (`100% Sim→Real Rank-1` on `ha_v2` and `thuan` within `≤ 3 m`).

</details>

<details>
<summary><strong>Q4: In a crowded lobby with multiple patients, what stops the robot from locking onto the wrong bystander?</strong></summary>

- [`patient_identity.gd`](../../../sim_vision/godot/scripts/patient_identity.gd) avoids fragile ID switching through four safeguards:
  1. **Margin Gating:** Appearance match requires both `cos >= 0.75` AND a **`>= 0.05` margin** over the second-best candidate in frame.
  2. **Solo-Frame Online Gallery (`_maybe_add`):** New side/back templates (`cos >= 0.86`) are *only* appended when `n_cands == 1` (never while another patient is in frame, preventing gallery poisoning).
  3. **Locked Anchors:** Original enrollment templates (`MAX_ENROLL = 3`) are pinned and never evicted when the `8`-template buffer rotates.
  4. **3-Tier Fallback:** Appearance → tight temporal/spatial continuity (`<= 0.6 s`, `cos >= 0.65`) → ultra-close cropped fallback (`< 1.3 m`, solo giant box `h >= 0.80`).
- Empirically, this cut wrong-person locks from **1–49%** (`conf-max`) down to **0–9%**.

</details>

<details>
<summary><strong>Q5: Why does 2-frame enrollment improve strict FAR<=1% escort TAR by +26 pp (62% → 88%)?</strong></summary>

- A single frontal enrollment at `2.0 m` captures only the chest/face side (`0°`), whereas during escort the robot mostly sees the patient's **back (`180°`)** via the rear camera. Adding a back-view template pushes `OSNet x0.25` escort Rank-1 from `94% → 99%` and raises strict `FAR <= 1%` acceptance (`cos >= 0.79`) from `62% → 88%` ([`identity_eval.md`](../../../sim_vision/reports/identity_eval.md)). This motivates `PatientIdentity`'s online multi-view template capture once the patient starts following.

</details>

<details>
<summary><strong>Q6: How does the system protect patient facial/body privacy under Decree 13/2023?</strong></summary>

- Embeddings (`512-D` floats) and transient YuNet face boxes are computed statelessly by Python [`reid_service.py`](../../../sim_vision/python/identity/reid_service.py) without touching disk or a database. Only Godot RAM holds the current shift's `templates` array, cleared by `PatientIdentity.reset()` when the escort finishes or a shift resets *(caveats: `_served_id` persists `30.0 s` on Floor > 1, `reset()` does not clear auxiliary fields `_last_any_seen_s`/`_last_any_h`/`_last_enrolled`/`last_reject`/`templates_changed`, and `rl_policy_server.py` has an opt-in `RL_OBS_DUMP` JSON debug hook)*.

</details>

---

## 8. Limitations & Improvement Roadmap

1. **Detector Domain Robustness (High Priority):** Re-train `YOLO26n` / `YOLO26s` with **real-world COCO/CrowdHuman `person` replay + diverse indoor/outdoor background augmentation** so real-world recall matches the `100%` COCO baseline without losing the `17` clinical classes.
2. **Temporally Consistent Tracking & Stronger Re-ID ([`VISION_UPGRADE_PLAN.md`](../../VISION_UPGRADE_PLAN.md)):**
   - Add **BoT-SORT** / **ByteTrack** before RL slot construction to eliminate frame-to-frame box jitter.
   - Upgrade `OSNet x0.25` → **OSNet-AIN x1.0** or **CLIP-ReID** with Horizontal-Flip TTA at enrollment to widen the Own-vs-Stranger margin beyond `0.698 vs 0.628` (`Real→Sim` `ha_v2`).
   - Add conditional **SCRFD + AdaFace/ArcFace** *only* at close range (`box_h > 25%`) when two patients wear identical gowns.
3. **Complete Remaining Benchmark Gaps:** `v6` per-class AP and hyperparameters are recorded on `feat/hospital-vision-dataset`, and `nhat_sgod v48` / `lac` / `nhat_v2` Sim-to-Real reports are now committed under `docs/experiments/benchmarks/`. Remaining gaps: standalone Sim-to-Real `metrics.json` for `tien_v2`; reconcile identity of `Nhật_Sgod/Nhật_3a` vs `thu-video-3d/Nhật/nhat_3a`; add role labels on the 683-photo team grid; note `data/faces_vn/` (`VISION_UPGRADE_PLAN.md`) does not yet exist locally.
4. **Tier 2 Capabilities:** `YOLO11-Pose` (waving/fall detection) and `Depth Anything V2` (monocular RGB depth without synthetic Godot raycasts).

---

## 9. Complete Source Index

- **Vision Server & Detector:** [`sim_vision/python/detector.py`](../../../sim_vision/python/detector.py), [`sim_vision/python/yolo_server.py`](../../../sim_vision/python/yolo_server.py), [`sim_vision/python/protocol.py`](../../../sim_vision/python/protocol.py), [`sim_vision/python/classes_17.json`](../../../sim_vision/python/classes_17.json)
- **Model Weights & Cards:** [`models/yolo26n_hospital_robot_v6_best/README.md`](../../../models/yolo26n_hospital_robot_v6_best/README.md), [`models/yolo26n_hospital_robot_v6_best/data.yaml`](../../../models/yolo26n_hospital_robot_v6_best/data.yaml), [`models/yolo26n_hospital_robot_v6_best/annotations_metadata.json`](../../../models/yolo26n_hospital_robot_v6_best/annotations_metadata.json)
- **Identity / Re-ID:** [`sim_vision/python/identity/models.py`](../../../sim_vision/python/identity/models.py), [`sim_vision/python/identity/reid_service.py`](../../../sim_vision/python/identity/reid_service.py), [`sim_vision/python/identity/osnet.py`](../../../sim_vision/python/identity/osnet.py), [`sim_vision/python/identity/eval_capture.py`](../../../sim_vision/python/identity/eval_capture.py), [`sim_vision/python/identity/eval_faces.py`](../../../sim_vision/python/identity/eval_faces.py)
- **Godot Client & Tracker:** [`sim_vision/godot/scripts/vision_client.gd`](../../../sim_vision/godot/scripts/vision_client.gd), [`sim_vision/godot/scripts/patient_identity.gd`](../../../sim_vision/godot/scripts/patient_identity.gd), [`sim_vision/godot/scripts/view_overlay.gd`](../../../sim_vision/godot/scripts/view_overlay.gd)
- **Synthetic & Sim-to-Real Reports:** [`sim_vision/reports/identity_eval.md`](../../../sim_vision/reports/identity_eval.md), [`sim_vision/reports/face_paste_eval.md`](../../../sim_vision/reports/face_paste_eval.md), [`HA_V2_SIM2REAL_BENCHMARK.md`](../../AI-Human-logs/hale/feat/render-3d/benchmark/ha_v2/HA_V2_SIM2REAL_BENCHMARK.md), [`thuan/EVALUATION.md`](../../AI-Human-logs/huy/feat/render-3d/docs/EVALUATION.md), [`thuan/v7_final_metrics.json`](../../AI-Human-logs/huy/feat/render-3d/thuan/v7/v7_final_metrics.json)
- **Planning, Bugs & Decisions:** [`../VISION_UPGRADE_PLAN.md`](../../VISION_UPGRADE_PLAN.md), [`../VISION_REAL_FIRST_PLAN.md`](../../VISION_REAL_FIRST_PLAN.md), [`../UPGRADE_HRI_PLAN.md`](../../UPGRADE_HRI_PLAN.md), [`../experiments/EXP_02_RL_VISION_DETECTOR_BENCHMARK.md`](../../experiments/EXP_02_RL_VISION_DETECTOR_BENCHMARK.md), [`../progress/VISION_DETECTOR_BENCHMARK_AND_INTEGRATION.md`](../../progress/VISION_DETECTOR_BENCHMARK_AND_INTEGRATION.md), [`../bugs/BUG_02_YOLO_CLASS_METADATA_DROPPING.md`](../../bugs/BUG_02_YOLO_CLASS_METADATA_DROPPING.md), [`../AI-Human-logs/Vuong.md`](../../AI-Human-logs/Vuong.md), [`../PROMPT/godot_robot_yolo_prompt.md`](../../PROMPT/godot_robot_yolo_prompt.md)
- **Hugging Face Model & Dataset Hubs:** [`ManhQuangAI/Robot-tics` (`models/vision_three_detectors/`)](https://huggingface.co/ManhQuangAI/Robot-tics/tree/main/models/vision_three_detectors), [`ManhQuangAI/data-vision-robot-godot`](https://huggingface.co/datasets/ManhQuangAI/data-vision-robot-godot)
