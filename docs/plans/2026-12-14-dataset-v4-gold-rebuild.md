# Implementation Plan (FINAL): Dataset `v4_gold` Optimal 17-Class Real + Sim Rebuild

- **Spec**: [docs/specs/2026-12-14-dataset-v4-gold-rebuild.md](../specs/2026-12-14-dataset-v4-gold-rebuild.md)
- **Branch**: `feat/dataset-v4-gold-rebuild`
- **Target HF Dataset**: `bushle/hospital-merged-yolo26-v4-gold` (private)
- **Optimal Locked Scale (~11,000 total imgs, `Real:Sim ≈ 45:55`):**
  - **Real 17-Class:** `Train = 3,500–4,500`, `Val_V4_Real = 500` (exhaustive 17-cls), `Test_V4_Gold_Real = 700` (exhaustive 17-cls), all enforcing per-class floors across `0..16` + Hard Negatives.
  - **Sim 17-Class:** `Train = ~4,215` (`3,715` base + `500` Godot rare-7, `>= 300` boxes/class), `Val_V4_Sim = ~855` (`655` base + `200` isolated Godot rare-7, `>= 60` boxes/class).
  - **Historical Anchors (100% bit-identical):** `Test_V1_Frozen` (926), `test_hospital_person_cctv_external` (207), `test_giam_sat_cctv_external` (122).

---

## Batch 1: Class-Organized Multi-Source Harvester & Stage-1 Hygiene/Dedup Engine

- [x] **Task 1.1 — Create 17-Class Organized Harvester (`scripts/data_pipeline/fetch_v4_real_candidates.py`)**
  - Saves raw candidates directly into **Tier-1 class folders** `data/v4_staging_by_class/{00_patient..16_hospital_chair,99_hard_negatives}/` with resumable `manifests/candidates_manifest.jsonl` (`{"candidate_id", "source", "target_class_id", "openimages_prior_boxes", "source_tags", "path", "width", "height", "sha256", "dhash64"}`):
    - `fetch_openimages_v4(out_dir, per_class_cap=900, workers=16)`:
      - Streams OpenImages V5–V7 human-verified imagelabel + bbox CSVs (`train`, `validation`, `test`), applies **INCLUDE MIDs** across all 17 classes + **8 EXCLUDE Noise MIDs** (`/m/01j3br`, `/m/0gsv4q`, `/m/0bpj1z1`, `/m/02z4n82`, `/m/03gtxz`, `/m/02w3hl`, `/m/03j1ly`, `/m/05khh`).
      - Downloads clean JPGs via public HTTPS `https://s3.amazonaws.com/open-images-dataset/{split}/{image_id}.jpg` AND saves exact human-drawn OpenImages bboxes (`openimages_prior_boxes`) mapped to our 17-class IDs!
      - Collects Hard Negatives (`99_hard_negatives/`: empty `Hospital`/`Clinic`/`Waiting room` + non-hospital `Living room`/`Office` distractors).
    - `fetch_wikimedia_v4(out_dir, per_class_cap=350, min_delay_s=0.6)`:
      - Polite MediaWiki API harvester (`cmlimit=500`, `>= 0.6s` delay, exponential backoff on HTTP 429, custom `User-Agent`) filling facility & specialized equipment folders (`03_queue_kiosk`, `04_reception_counter`, `05_sanitizer_stand`, `06_pccc_station`, `07_medical_waste_bin`, `08_water_dispenser`, `10_elevator_doors`, `12_stretcher_cart`, `13_iv_stand`, `14_medical_trolley`, `15_vital_monitor`).
    - `fetch_hf_and_local_clean(out_dir, local_raw_dir, test_v1_dir)`:
      - Pulls `Falah/wheel-chair-images-annotation4object-detec`, `Simuletic/CCTV_Incident_Dataset_Fall_Lying_Down_Detection`, and clean non-`.rf.`, non-`Test_V1_Frozen` local stems (`hospital2` 178 + `patient_doctor` 76).

- [x] **Task 1.2 — Create Stage-1 Hygiene & Zero-Leak Deduplicator (`scripts/data_pipeline/filter_v4_hygiene_dedup.py`)**
  - Implements `compute_dhash64`, `hamming_distance`, `check_image_hygiene` (`min_side >= 320`, `laplacian_var >= 25.0`, `aspect <= 3.0`, `black_border <= 0.15`, rejects `.rf.`), and `deduplicate_against_anchors(candidates, anchor_dirs, dhash_threshold=8)`.
  - Verifies zero exact `SHA-256` and zero `dHash <= 8` overlap against `Test_V1_Frozen` (926), `hospital_person` (207), `giam_sat` (122), and intra-pool duplicates; writes `manifests/hygiene_passed_manifest.jsonl` + per-class inventory `manifests/hygiene_report.json`.

- [x] **Task 1.3 — Unit Tests for Batch 1 (`tests/test_v4_dataset_pipeline.py`)**
  - Verify Tier-1 class-folder routing (`00_patient`..`16_hospital_chair`, `99_hard_negatives`), OpenImages INCLUDE/EXCLUDE MID filtering & prior-box preservation, Wikimedia 429 backoff, `check_image_hygiene`, and zero-leak deduplication.
  - **Verification Command:**
    ```bash
    .venv/bin/pytest tests/test_v4_dataset_pipeline.py -q --tb=short && python3 -m compileall -q scripts/data_pipeline
    ```

---

## Batch 2: Stage-2 High-IoU 17-Class Auto-Labeler & Crop-Gallery Visual Audit Engine

- [x] **Task 2.1 — Build 3-Priority High-IoU + Dual-Consensus Auto-Labeler (`scripts/data_pipeline/autolabel_v4_dual_consensus.py`)**
  - Resumable Colab L4 GPU script (checkpoints every 100 images to `manifests/autolabel_results.jsonl`):
    1. **High-IoU Box Proposals (3-Priority Stack):**
       - Priority 1: Official human-drawn `openimages_prior_boxes` when present.
       - Priority 2: `yolo26x.pt` (COCO, `imgsz=960`) for ALL `person` boxes + `bed`, `chair/couch/bench`, `toilet/sink`, `tv`.
       - Priority 3: `IDEA-Research/grounding-dino-base` (tight box localization) + `Qwen/Qwen2.5-VL-7B-Instruct` (scene check + role classification + fallback grounding) for non-COCO equipment classes (`iv_stand`, `vital_monitor`, `medical_trolley`, `water_dispenser`, `sanitizer_stand`, `reception_counter`, `elevator_doors`, `queue_kiosk`, `pccc_station`, `medical_waste_bin`, `wheelchair`, `stretcher_cart`).
    2. **Dual-Consensus Semantic Verifier (`Qwen2.5-VL-7B-Instruct` + `google/siglip-so400m-patch14-384`):**
       - Enforces the 6-pair disambiguation rubric and records per-box `consensus_conf` (used to sort Crop Galleries lowest-confidence first!).
       - Routes deterministically (`classify_consensus_decision_17cls`): `AUTO_ACCEPT_EXHAUSTIVE`, `AUTO_ACCEPT_PARTIAL` (Train only, with explicit `annotated_classes`), `HARD_NEGATIVE` (`0` boxes, `[0..16]`), `QUARANTINE_REVIEW`, `AUTO_REJECT`.

- [x] **Task 2.2 — Build Tier-2 Visual Audit Engine: Lowest-Confidence-First Crop Galleries & Contact Sheets (`scripts/data_pipeline/export_v4_contact_sheets.py`)**
  - Exports into `data/v4_visual_audit/`:
    - `crop_galleries/{cid:02d}_{cname}_lowconf_{idx:03d}.jpg`: **10×10 = 100 crops/sheet** sorted **ascending by `consensus_conf`** so mislabeled outliers jump out in seconds!
    - `contact_sheets/{val_v4_real,test_v4_gold_real,quarantine,by_class/00..16}/`: **5×4** color-coded full-image sheets with IDs & badges.
  - Implements `apply_human_audit_overrides(records, overrides_json)` (`drop_ids`, `delete_boxes`, `relabel_boxes`, `add_boxes`) reading `data/v4_visual_audit/v4_human_audit_overrides.json`.

- [x] **Task 2.3 — Unit Tests for Batch 2 (`tests/test_v4_dataset_pipeline.py`)**
  - Test 3-priority box merging (IoU dedup preferring OpenImages human boxes > YOLO26x > GroundingDINO), `classify_consensus_decision_17cls`, lowest-confidence-first `crop_galleries` rendering, Contact Sheets, and override patching.
  - **Verification Command:**
    ```bash
    .venv/bin/pytest tests/test_v4_dataset_pipeline.py -q --tb=short && python3 -m compileall -q scripts/data_pipeline
    ```

---

## Batch 3: Godot 3D Targeted Capture for Rare-7 Sim Classes (`+500` Train + `+200` Isolated Val)

- [x] **Task 3.1 — Build Headless Godot Rare-7 Capture Tool (`sim_vision/godot/tools/capture_rare_sim_v4.gd` + `.tscn`)**
  - Captures `+500` Train frames and `+200` strictly isolated Val frames (disjoint rooms/camera poses/lighting seeds, zero overlap with `Test_V1_Frozen`) across the 7 under-represented Sim classes (`wc_station=9`, `elevator_doors=10`, `stretcher_cart=12`, `water_dispenser=8`, `vital_monitor=15`, `iv_stand=13`, `medical_trolley=14`).
  - Projects exact 3D-AABB corners via `Camera3D.unproject_position()` with multi-ray occlusion filtering (`>= 30%` visible rays) into clean YOLO `.txt` labels.

- [x] **Task 3.2 — Build Python Capture Runner & Visual Verifier (`scripts/data_pipeline/capture_v4_rare_sim.py`)**
  - Invokes `/home/bush/.local/bin/godot --headless --path sim_vision/godot ...`, validates coord bounds, class IDs `0..16`, `dHash > 8` vs `Test_V1_Frozen`, and renders 2 Contact Sheets + Crop Gallery into `data/v4_visual_audit/sim_rare_v4/`.
  - **Verification Command:**
    ```bash
    .venv/bin/pytest tests/test_v4_dataset_pipeline.py -q --tb=short && python3 -m compileall -q scripts/data_pipeline
    ```

---

## Batch 4: `v4_gold` Assembler, Fail-Closed 17-Class Auditor, Trainer Mask & Evaluator Upgrades

- [x] **Task 4.1 — Create `v4_gold` Flat Release Assembler & Fail-Closed Auditor (`scripts/data_pipeline/build_v4_gold_dataset.py`)**
  - Stratified split meeting EVERY per-class box floor across `Train_V4_Real` (`3,500–4,500`), `Val_V4_Real` (`500`, exhaustive 17-cls ONLY), `Test_V4_Gold_Real` (`700`, exhaustive 17-cls ONLY), `Train_V4_Sim` (`~4,215`, `>= 300` boxes/class), and `Val_V4_Sim` (`~855`, `>= 60` boxes/class).
  - Writes Tier-3 flat release `data/hospital_merged_yolo26_v4/` with source+class-prefixed filenames (`real_oi_02_...`, `real_wm_13_...`, `sim_v4_...`), `lists/by_class/00_patient.txt..16_hospital_chair.txt`, `v4_image_masks.json`, `configs/hospital_merged_v4_balanced_17class.yaml`, `configs/hospital_merged_v4_eval_sim.yaml`, `configs/hospital_merged_v4_eval_real17.yaml`, `dataset_audit_report.json` (fails closed on ANY floor violation, `SHA-256`/`dHash <= 8` leak, or `Test_V1_Frozen` checksum drift!), `hospital_merged_yolo26_v4_gold.tar.gz`, and `sha256sums.txt`.

- [x] **Task 4.2 — Upgrade Trainer Masking, Evaluator Real-17 Slicing & HF Publisher (`scripts/train/finetune_hospital_merged.py`, `scripts/eval/eval_hospital_merged.py`, `scripts/data_pipeline/upload_v4_gold_to_hf.py`)**
  - Update `build_domain_mask()` & `DomainMaskedDetectionLoss` to consume optional `--image-masks-json v4_image_masks.json` (and group `DomainPureMosaic` by exact mask signature, 100% backward-compatible with `v1/v2/v3`!).
  - Update `eval_hospital_merged.py` (`--eval-v4-gold-real`) to benchmark **Real 17-Class (`mAP50`, `mAP50-95`, per-class 17-row breakdown, `op_f1`)**, **Real 2-Class**, **Real Person Unified**, and **Hard-Negative FP rate** on `test_v4_gold_real` alongside `Test_V1_Frozen` + 2 CCTV anchors.
  - Create `upload_v4_gold_to_hf.py` uploading `hospital_merged_yolo26_v4_gold.tar.gz`, `sha256sums.txt`, and `dataset_audit_report.json` to private HF `bushle/hospital-merged-yolo26-v4-gold`.

- [x] **Task 4.3 — End-to-End Integration Unit Tests (`tests/test_v4_dataset_pipeline.py`, `tests/test_merged_pipeline.py`)**
  - Verify fail-closed floor/leak checks in `build_v4_gold_dataset.py`, per-image `v4_image_masks.json` in `DomainMaskedDetectionLoss` + `DomainPureMosaic`, and `--eval-v4-gold-real` 17-class evaluation slicing.
  - **Verification Command:**
    ```bash
    .venv/bin/pytest tests/test_v4_dataset_pipeline.py tests/test_merged_pipeline.py -q --tb=short && python3 -m compileall -q src sim_vision/python scripts
    ```

---

## Batch 5: Live Execution, Fast Crop-Gallery Visual Audit & HF Release Seal

- [ ] **Task 5.1 — Harvest 17-Class Real Candidates + Stage-1 Hygiene/Dedup + Godot Rare-7 Capture**
  - Run `fetch_v4_real_candidates.py` + `filter_v4_hygiene_dedup.py` (targeting ~8,000–10,000 clean unique candidates organized in `data/v4_staging_by_class/00..16,99/`).
  - Run `capture_v4_rare_sim.py` locally via `/home/bush/.local/bin/godot` (`+500` Train + `+200` isolated Val).

- [ ] **Task 5.2 — Run Stage-2 High-IoU + Dual-Consensus Auto-Labeling on Colab L4 (`yolo26-v4-label`) & Auto-Stop VM**
  - Run `autolabel_v4_dual_consensus.py` (`OpenImages GT + YOLO26x + GroundingDINO + Qwen2.5-VL-7B + SigLIP-SO400M`) in resumable chunks on Colab L4, download results, and immediately `colab stop -s yolo26-v4-label` (`0` active sessions).

- [ ] **Task 5.3 — Fast Visual Audit (<45 min via Crop Galleries + Contact Sheets), Seal & Publish `v4_gold` to HF**
  - Export 17 lowest-confidence-first `crop_galleries/` + `Val_V4_Real` (25 sheets) & `Test_V4_Gold_Real` (35 sheets) → apply `v4_human_audit_overrides.json` → run `build_v4_gold_dataset.py` (`audit_passed == True`) → upload to `bushle/hospital-merged-yolo26-v4-gold`.
  - **Verification Command:**
    ```bash
    python3 -c "import json; r=json.load(open('data/hospital_merged_yolo26_v4/dataset_audit_report.json')); assert r['audit_passed']; print('V4_GOLD SEALED:', r['splits'])"
    ```
