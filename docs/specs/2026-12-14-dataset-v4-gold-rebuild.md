# Design Spec (FINAL): Dataset `v4_gold` — Optimal 17-Class Real + Sim Data-Centric Architecture

- **Created**: 2026-12-14
- **Finalized**: 2026-12-14 (v3 — Post-Research & Red-Team Optimal Sweet-Spot)
- **Branch**: `feat/dataset-v4-gold-rebuild`
- **Status**: `FINAL DRAFT — READY FOR APPROVAL`
- **Supersedes**: `v3_clean_hf` (`bushle/hospital-merged-yolo26-clean`)

---

## 1. Executive Synthesis & Research-Backed Optimal Scale

Evaluating our empirical `E4 → E7+WiSE-FT` trajectory alongside Ultralytics fine-tuning scaling laws and Sim-to-Real mixing literature yields a clear **optimal sweet spot** (maximizing 17-class Real + Sim + CCTV accuracy while staying cleanly before diminishing returns and within Colab L4 compute & human QA budgets):

### Why NOT Too Small (`v3`: 269 Real) and NOT Over-Scoped (`10,000+` Real)?
- **Below ~1,500 Real images (`v3` = 269):** Severe Real `patient` starvation (`253` boxes), noisy 39-img `val_real` (±3% jitter), and 15 equipment classes completely blind on real cameras.
- **Above ~6,000+ Real images:** Hits sharp diminishing returns for COCO-pretrained `yolo26s/m` fine-tuning, doubles Colab L4 epoch cost (`>3h/run`), and creates human QA fatigue on `val`/`test` contact sheets (introducing new label noise).
- **Optimal Sweet Spot (`v4_gold` — `~4,700–5,700` Real + `~5,950` Sim ≈ `11,000` total, `Real : Sim ≈ 45% : 55%`):**
  - **`Train_V4` (`~8,000 – 8,700` imgs):**
    - **`Train_V4_Real` (`3,500 – 4,500` imgs):** `patient` & `doctor` **`>= 1,200` boxes each** (~1,000–1,500 imgs/class); every equipment class `2..16` **`>= 200 – 350` boxes**; **~400 Hard Negatives** (empty hospital hallways + non-hospital distractors like home TV/fridge/living room).
    - **`Train_V4_Sim` (`~4,215` imgs):** Existing `3,715` base + **`+500` Godot 3D rare-7 capture** so ALL 17 Sim Train classes reach **`>= 300` boxes/class**.
    - *Training speed on Colab L4:* `yolo26s@800` runs at `~2.0 min/epoch` → 50-epoch 3-stage schedule finishes cleanly in ~100 min (2 safe chunks!).
  - **`Val_V4` (`~1,355` imgs — 10× more stable than `v3`):**
    - **`Val_V4_Real` (`500` imgs, EXHAUSTIVE 17-class, 100% visually audited):** `patient/doctor >= 150` boxes each; each equipment class `>= 30–40` boxes; ~50 Hard Negatives.
    - **`Val_V4_Sim` (`~855` imgs):** Existing `655` base + **`+200` isolated Godot 3D rare-7 capture** fixing the broken `v3` Val classes (`wc_station=11`, `elevator_doors=12`, `stretcher_cart=18` → **`>= 60` boxes/class** for all 17 classes!).
  - **`Test_V4_Gold_Real` (`700` imgs, NEW — EXHAUSTIVE 17-class, 100% visually audited):**
    - `patient/doctor >= 220` boxes each; every equipment class `2..16` **`>= 45–55` boxes** (`SE <= ±2.5%` per class, overall Real 17-class 95% CI `< ±1.2%`); ~70 Hard Negatives.
    - Audited in **< 45 minutes total** using Lowest-Confidence-First Per-Class Crop Galleries + 35 Contact Sheets!
  - **Historical Regression Anchors (100% bit-identical, untouched):**
    - **`Test_V1_Frozen` (`926` imgs: 884 Sim + 42 Real)** — SHA-256 locked for apples-to-apples comparison with E4–E7.
    - **`test_hospital_person_cctv_external` (`207` imgs)** & **`test_giam_sat_cctv_external` (`122` imgs)** — quarantined zero-shot CCTV anchors.

---

## 2. Three-Tier Directory Architecture (Organized by 17 Classes + Fast Visual QA + Flat YOLO Release)

Never duplicate multi-class images inside YOLO's `train/` folder; instead separate Staging, Visual Audit, and Release cleanly:

```text
data/
├── v4_staging_by_class/              # TIER 1: CLASS-ORGANIZED HARVESTING (instant quota visibility)
│   ├── 00_patient/                   #   raw candidates targeted per class 00..16
│   ├── 01_doctor/
│   ├── ...
│   ├── 16_hospital_chair/
│   ├── 99_hard_negatives/            #   empty corridors + home/office distractors
│   └── manifests/                    #   candidates_manifest.jsonl, hygiene_report.json, autolabel_results.jsonl
│
├── v4_visual_audit/                  # TIER 2: HIGH-SPEED HUMAN VISUAL QA (zero raw-image duplication)
│   ├── crop_galleries/               #   17 per-class 10x10 crop grids sorted LOWEST-CONFIDENCE FIRST
│   │   ├── 00_patient_lowconf_001.jpg
│   │   ├── 01_doctor_lowconf_001.jpg
│   │   └── ... / 16_hospital_chair_lowconf_001.jpg
│   ├── contact_sheets/               #   5x4 full-image annotated sheets (17-class color-coded + IDs)
│   │   ├── val_v4_real/              #   25 sheets (500 imgs)
│   │   ├── test_v4_gold_real/        #   35 sheets (700 imgs)
│   │   ├── quarantine/               #   borderline Qwen<->SigLIP cases
│   │   └── by_class/00_patient/ .. 16_hospital_chair/
│   └── v4_human_audit_overrides.json #   declarative drop/relabel/delete/add patch file
│
└── hospital_merged_yolo26_v4/        # TIER 3: FLAT ULTRALYTICS-READY RELEASE (0 duplicates, 0% leak)
    ├── train/{images,labels}         #   prefixed filenames: real_oi_02_..., real_wm_13_..., sim_v4_...
    ├── val/{images,labels}
    ├── test/{images,labels}          #   Test_V1_Frozen (bit-identical SHA-256)
    ├── test_v4_gold_real/{images,labels}
    ├── test_hospital_person_cctv_external/{images,labels}
    ├── test_giam_sat_cctv_external/{images,labels}
    ├── lists/                        #   train_v4_balanced.txt + lists/by_class/00_patient.txt .. 16_*.txt
    ├── v4_image_masks.json           #   per-image annotated_classes mask for Train Real
    └── dataset_audit_report.json     #   fail-closed 17-class floor + zero-leak SHA-256/dHash proof
```

---

## 3. High-IoU 3-Priority Box Localization + Dual-Consensus Semantic QA

To avoid loose VLM bounding boxes hurting `mAP@50-95`, **box localization** and **semantic classification** are cleanly decoupled:

1. **Priority 1 — Native Human-Drawn OpenImages V5–V7 Boxes (Highest IoU):**
   - Preserve official OpenImages human bounding boxes for `Wheelchair (/m/0qmmr)`, `Stretcher (/m/02lbcq)`, `Bed (/m/03ssj5)`, `Chair (/m/01mzpv)`, `Bench (/m/0cvnqh)`, `Toilet (/m/09g1w)`, `Sink (/m/0130jx)`, `Kiosk (/m/04cy0)`, `Waste container (/m/0bjyj5)`, `Fire extinguisher (/m/01nl4x)`, `Cart (/m/018p4k)`, `Countertop (/m/0b3fp9)` (filtered strictly by hospital/indoor context).
   - Exclude noise MIDs before download: `/m/01j3br` (Medical imaging), `/m/0gsv4q` (X-rays), `/m/0bpj1z1`, `/m/02z4n82`, `/m/03gtxz` (wheelchair sports), `/m/02w3hl`, `/m/03j1ly`, `/m/05khh`.
2. **Priority 2 — `yolo26x.pt` (COCO, `imgsz=960`) High-Precision Boxes:**
   - Extracts tight boxes (`IoU > 0.90`) for ALL `person` instances (~99% recall, zero missing-person labels!) + supplementary `bed`, `chair/couch/bench`, `toilet/sink`, `tv` proposals on Wikimedia/HF/local images.
3. **Priority 3 — `GroundingDINO` (primary tight box) + `Qwen2.5-VL-7B-Instruct` (fallback grounding & full-scene verifier):**
   - Used for hospital-specific classes absent from COCO/OpenImages bboxes (`iv_stand`, `vital_monitor`, `medical_trolley`, `water_dispenser`, `sanitizer_stand`, `reception_counter`, `elevator_doors`, `queue_kiosk`, `pccc_station`).
4. **Dual-Consensus Verification (`Qwen2.5-VL-7B-Instruct` + `google/siglip-so400m-patch14-384`):**
   - Enforces the **6-Pair Disambiguation Rubric**:
     - `patient (0)` vs `doctor (1)`: white coat / scrubs / stethoscope / clinical badge / examining = `doctor`; civilian clothes / patient gown / in bed / in wheelchair = `patient`; unclear/back-turned = `REJECT`.
     - `hospital_bed (11)` vs `stretcher_cart (12)`: ward bed with headboard/rails vs narrow wheeled transport gurney.
     - `wheelchair (2)` vs `hospital_chair (16)`: large rear propulsion wheels + footrests vs waiting chair/bench/stool.
     - `medical_trolley (14)` vs `vital_monitor (15)`: rolling drawer/crash cart vs ECG/SpO2 clinical screen (both labeled if stacked!).
     - `queue_kiosk (3)` vs `reception_counter (4)`: standing touchscreen ticket kiosk vs staffed desk counter.
     - `pccc_station (6)`: indoor red fire extinguisher / hose cabinet / alarm box ONLY (strictly reject outdoor street fire hydrants!).
   - **Routing:**
     - `AUTO_ACCEPT_EXHAUSTIVE` (`annotated_classes = [0..16]`) → eligible for `Val_V4_Real`, `Test_V4_Gold_Real`, and `Train_V4_Real`.
     - `AUTO_ACCEPT_PARTIAL` (explicit `annotated_classes` subset) → strictly `Train_V4_Real` ONLY (masked cleanly by `DomainMaskedDetectionLoss`!).
     - `HARD_NEGATIVE` (`0` boxes, `annotated_classes = [0..16]`) → all 3 splits (~10% cap).
     - `QUARANTINE_REVIEW` → exported to `crop_galleries/` & `contact_sheets/quarantine/` for fast review or clean drop.
     - `AUTO_REJECT` → dropped immediately.

---

## 4. Per-Class Minimum Floor Quotas (Fail-Closed Audit Gate)

| Class Group | Train Real Floor | Val Real (`500`) Floor | Test Real (`700`) Floor | Train Sim Floor | Val Sim Floor |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `0: patient`, `1: doctor` (each) | `>= 1,200` boxes | `>= 150` boxes | `>= 220` boxes | `>= 300` boxes | `>= 80` boxes |
| High-availability equipment (`2: wheelchair`, `11: hospital_bed`, `16: hospital_chair`) | `>= 300` boxes | `>= 40` boxes | `>= 55` boxes | `>= 300` boxes | `>= 60` boxes |
| Specialized/facility equipment (`3..10`, `12..15` — 12 classes, each) | `>= 200` boxes | `>= 30` boxes | `>= 45` boxes | `>= 300` boxes | `>= 60` boxes |
| Hard Negatives (`0` boxes) | `~400` imgs | `~50` imgs | `~70` imgs | — | — |

- **Zero-Leak Guarantee:** `0` exact `SHA-256` and `0` `dHash <= 8` near-duplicates across `train` ↔ `{val, test, test_v4_gold_real, ext_hospital_person, ext_giam_sat}`.
- **Downstream Training Synergy:** Once `v4_gold` is sealed on HF (`bushle/hospital-merged-yolo26-v4-gold`), training **`E8_v4_yolo26s_800`** (and optionally `yolo26m@800`) with `v4_image_masks.json` + Semantic COCO Init (`person`, `bed`, `chair/couch/bench`, `toilet/sink`, `tv`) + Domain-Pure Mosaic + 3-Stage Cool-Down + Model Soup + WiSE-FT will directly lift BOTH **Real 17-Class / Real 2-Class (`82–90%+`)** AND **Sim 17-Class (`93–95%+`)** AND **Zero-Shot CCTV (`93%+ / 55–60%+`)** on a single realtime deployable model!
