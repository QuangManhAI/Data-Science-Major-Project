# Tuan Decision Log — AI-Assisted Architecture Records

- **Motivation/Background**: Captures architectural, toolchain, and model selection choices made during AI-assisted development to ensure long-term auditability and prevent unrecorded drift.
- **Purpose**: Maintain an immutable, attributable provenance log of decisions for the hospital navigation robot project.
- **Overview Pipeline**: Follows the decision log convention defined in `agents/templates/DECISION_LOG_TEMPLATE.md` and metadata header rules in `agents/rules/MD_CONVENTION.md`.
- **Detailed Plan**: §1 Decision Index Table; §2 Decision Log Entries (D-016 to D-022).
- **References**: [agents/templates/DECISION_LOG_TEMPLATE.md](../../agents/templates/DECISION_LOG_TEMPLATE.md), [agents/rules/MD_CONVENTION.md](../../agents/rules/MD_CONVENTION.md), [docs/AI-Human-logs/Vuong.md](Vuong.md).
- **Created**: 2026-10-22T11:45:00+07:00
- **Last Updated**: 2026-10-22T13:48:00+07:00

---

## 1. Decision Index

| ID | Title | Decided by | Status |
| :--- | :--- | :--- | :---: |
| [D-016](#d-016--create-dedicated-fixcamera-views-branch-for-simulation-viewport-defects) | Create dedicated fix/camera-views branch for simulation viewport defects | human | accepted |
| [D-017](#d-017--dynamically-toggle-ceiling-mesh-visibility-on-top-down-camera) | Dynamically toggle ceiling mesh visibility on TOP_DOWN camera view | agent-proposed, human-approved | superseded by D-020 |
| [D-018](#d-018--recalibrate-lobby-camera-viewpoint-for-expanded-floor-1-hospital) | Recalibrate LOBBY camera viewpoint for expanded Floor-1 hospital layout | agent-proposed, human-approved | accepted |
| [D-019](#d-019--add-automated-camera-mode-and-ceiling-visibility-gut-unit-test) | Add automated camera mode and ceiling visibility GUT unit test | agent-proposed, human-approved | accepted |
| [D-020](#d-020--hide-ceiling-mesh-for-all-spectator-views-to-prevent-follow-mode-white-screen) | Hide ceiling mesh for all spectator views to prevent FOLLOW mode white screen | agent-proposed, human-approved | superseded by D-021 |
| [D-021](#d-021--restore-ceiling-for-followlobby-modes-lower-follow-camera-under-ceiling-and-reframe-top_down) | Restore ceiling for FOLLOW/LOBBY modes, lower FOLLOW camera under ceiling, and reframe TOP_DOWN | agent-proposed, human-approved | accepted |
| [D-022](#d-022--dynamic-see-through-transparency-for-occluding-interior-walls) | Dynamic see-through transparency for occluding interior walls (Option 2B) | human-chosen, agent-implemented | accepted |

---

## 2. Decision Log Entries

### D-016 — Create dedicated fix/camera-views branch for simulation viewport defects
- **Status:** accepted
- **When:** 2026-10-22T11:49:19+07:00
- **Decided by:** human
- **Trigger:** "tạo 1 bracnh mới và fix lỗi này đi"
- **Decision:** Branch off from `feat/hospital-env` into `fix/camera-views` to isolate viewport defect fixes rather than committing directly to `feat/hospital-env` or `main`.
- **Why:** Maintains clean branch hygiene and isolates viewport fixes for regression testing before merging back into `feat/hospital-env`.
- **Rejected:** Committing directly onto `feat/hospital-env` without branch isolation.
- **Touches:** `git branches`
- **Evidence:** `git checkout -b fix/camera-views` created and verified clean.

### D-017 — Dynamically toggle ceiling mesh visibility on TOP_DOWN camera
- **Status:** superseded by D-020
- **When:** 2026-10-22T11:51:32+07:00
- **Decided by:** agent-proposed, human-approved
- **Trigger:** "vậy fix đi"
- **Decision:** Dynamically toggle `ceiling_mesh.visible = (camera_mode != CameraMode.TOP_DOWN)` on camera mode update in `main.gd`, while keeping `CeilingCollision` active for physics.
- **Why:** At `TOP_DOWN` (Y=19.5m), the solid opaque ceiling at Y=3.3m obscured the entire 24m x 18m interior into a giant white polygon. Toggling visibility on the MeshInstance3D preserves all physics collision and lighting.
- **Rejected:** Moving top-down camera below ceiling (Y < 3.2m) — severely restricts top-down FOV and cannot view the full hospital layout simultaneously.
- **Touches:** `sim_vision/godot/scripts/main.gd`
- **Evidence:** Godot viewer verified; ceiling hides in TOP_DOWN and restores in FOLLOW/LOBBY.

### D-018 — Recalibrate LOBBY camera viewpoint for expanded Floor-1 hospital
- **Status:** accepted
- **When:** 2026-10-22T11:51:32+07:00
- **Decided by:** agent-proposed, human-approved
- **Trigger:** "vậy fix đi"
- **Decision:** Recalibrate `LOBBY` camera viewpoint from legacy `(-4.8, 2.85, 8.2)` looking at `(0.0, 1.0, 2.0)` to `Vector3(-4.0, 2.7, 7.8)` looking at `Vector3(0.0, 1.2, 5.0)`.
- **Why:** The legacy coordinate was clipped behind the new partition walls and wheelchair props in the expanded hospital environment. The new coordinates frame the reception counter, waiting benches, and central hallway clearly.
- **Rejected:** Leaving legacy single-room camera coordinates in the multi-room hospital environment.
- **Touches:** `sim_vision/godot/scripts/main.gd`
- **Evidence:** GUT unit test asserts viewer camera position and look target in LOBBY mode.

### D-019 — Add automated camera mode and ceiling visibility GUT unit test
- **Status:** accepted
- **When:** 2026-10-22T11:57:05+07:00
- **Decided by:** agent-proposed, human-approved
- **Trigger:** "kiểm tra và xem đã fix hoàn chỉnh chưa + check toàn bộ project để bổ sung .md cho tôi ở Tuan.md hoặc .md trong folder docs"
- **Decision:** Implement `test_camera_mode_cycles_and_toggles_ceiling` inside `sim_vision/godot/tests/test_main.gd` verifying all 3 camera modes and state transitions.
- **Why:** Eliminates regression risk by systematically testing ceiling visibility flags and camera position coordinates across all camera cycles.
- **Rejected:** Manual inspection only without automated CI assertion.
- **Touches:** `sim_vision/godot/tests/test_main.gd`
- **Evidence:** `godot --headless --path sim_vision/godot -s addons/gut/gut_cmdln.gd -gdir=res://tests` passes 142/142 tests (10,920 asserts).

### D-020 — Hide ceiling mesh for all spectator views to prevent FOLLOW mode white screen
- **Status:** superseded by D-021
- **When:** 2026-10-22T12:15:00+07:00
- **Decided by:** agent-proposed, human-approved
- **Trigger:** "góc này vẫn màu trắng là sao nhỉ"
- **Decision:** Unconditionally hide `ceiling_mesh.visible = false` in `_update_viewer_camera()` for all 3 spectator viewer modes (`FOLLOW`, `TOP_DOWN`, `LOBBY`), keeping collision and robot viewport intact.
- **Why:** The spectator `FOLLOW` camera is at height `Y = 4.2m`, while the hospital ceiling is at `Y = 3.3m`. Restoring the ceiling in `FOLLOW` caused the camera to sit outside above the roof looking down, creating an 83.2% solid white screen. Spectator cameras never need an opaque ceiling blocking the view into hospital rooms.
- **Rejected:** Lowering `FOLLOW` camera below 3.0m without ceiling hiding — still prone to clipping through 3.2m partition walls when robot maneuvers through doorways.
- **Touches:** `sim_vision/godot/scripts/main.gd`, `sim_vision/godot/tests/test_main.gd`
- **Evidence:** Frame captures verified across 5 random seeds (0 to 4) with white pixel percentage dropping from 83.2% down to 2.8%–15.0%; 142/142 GUT tests pass.

### D-021 — Restore ceiling for FOLLOW/LOBBY modes, lower FOLLOW camera under ceiling, and reframe TOP_DOWN
- **Status:** accepted
- **When:** 2026-10-22T13:25:00+07:00
- **Decided by:** agent-proposed, human-approved
- **Trigger:** "fix the camera again on view 1 it too light and dont have celling; and the full view is too far"
- **Decision:**
  1. Restore ceiling mesh visibility for indoor spectator modes (`FOLLOW` and `LOBBY`), only hiding ceiling in `TOP_DOWN` mode (`ceiling_mesh.visible = (camera_mode != CameraMode.TOP_DOWN)`).
  2. Lower `CameraMode.FOLLOW` camera viewpoint from `Y = 4.2m` down into the room at `Y = 2.0m` (safely below the 3.2m ceiling) with boundary clamping `X in [-11.5, 11.5]`, `Y in [0.8, 2.8]`, `Z in [-8.5, 8.5]`. With the ceiling physically present, the interior is naturally shielded from the outdoor sun (`light_energy = 1.8`) and sky ambient light, eliminating the washed-out overexposure ("too light") while keeping the ceiling visible above.
  3. Lower `CameraMode.TOP_DOWN` height from `19.5m` down to `13.0m` (`Vector3(0.0, 13.0, 1.2)` looking at `(0, 0, 0)`), providing optimal framing for the 24m × 18m hospital layout without excessive distant void space ("full view is too far").
- **Why:** Hiding the ceiling unconditionally in D-020 caused sunlight and ambient sky bounce (SDFGI) to flood the interior, bleaching the scene and removing the ceiling entirely from view. The previous white screen was caused by the camera floating above the roof looking down onto the ceiling surface. Placing the camera inside the room at Y = 2.0m under the ceiling solves both the ceiling presence and indoor lighting fidelity. Reframing TOP_DOWN to Y = 13.0m fills the screen with the floor plan instead of wasting space.
- **Rejected:** Keeping ceiling hidden or only lowering TOP_DOWN without fixing FOLLOW ceiling and height.
- **Touches:** `sim_vision/godot/scripts/main.gd`, `sim_vision/godot/tests/test_main.gd`
- **Evidence:** `godot --headless --path sim_vision/godot -s addons/gut/gut_cmdln.gd -gdir=res://tests` passes 142/142 tests (10,922 asserts).

### D-022 — Dynamic see-through transparency for occluding interior walls
- **Status:** accepted
- **When:** 2026-10-22T13:48:00+07:00
- **Decided by:** human-chosen, agent-implemented
- **Trigger:** "if camera is behind the wall cannot see a robot the camera can be able to see through the wall ?" / "option 2B"
- **Decision:** Implement dynamic wall transparency (Option 2B) in `sim_vision/godot/scripts/main.gd`. Whenever any interior partition wall lies between the spectator camera and the robot, dynamically set `material_override` on that wall's `MeshInstance3D` to a semi-transparent material (`transparency = TRANSPARENCY_ALPHA`, alpha = 0.22). When the line of sight clears or the camera switches to `TOP_DOWN`, reset `material_override = null` to restore full opacity.
- **Why:** When the robot maneuvers into a room or behind a divider wall, an opaque wall blocks the user's view of the robot. Option 2B lets the spectator continuously track the robot through walls like in isometric RPGs/Sims without altering physics collisions or moving the camera abruptly.
- **Rejected:** Option 1 (raycast spring arm pushing camera closer) — user explicitly selected Option 2B.
- **Touches:** `sim_vision/godot/scripts/main.gd`, `sim_vision/godot/tests/test_main.gd`
- **Evidence:** Unit test `test_wall_transparency_when_occluded` passes; 143/143 GUT tests pass (10,928 asserts).

## D-075: Leak-Free Atomic-Cluster Dataset Merge & Test_V1_Frozen Anchor
- **Date:** 2026-12-13 · **Status:** accepted · **Decided by:** Tuấn (via `/grill-me` #1 & #2)
- **Trigger:** `"1. chia train/val/test cho public rồi merge với train/val/test của data hospital env ... -> 1 bộ train/val/test cuối"`
- **Context:** Public datasets had Roboflow `.rf.*` duplicates and consecutive video/camera frames leaking across splits.
- **Decision:** Group public samples via `Union-Find(base_stem, video/minute prefix, sha256, dHash<=8)`, isolate `doctor_v2` from `test`, split `hospital_person` (`v2`) by VLC minute+dHash, and keep `Test_V1_Frozen` (926 imgs) bit-identical across Phase 1 & 2.
- **Alternatives considered:** Copying HF train/valid/test splits directly (rejected: severe cross-split visual leakage).
- **Evidence:** `scripts/data_pipeline/build_merged_hospital_dataset.py`; `v1` & `v2` `dataset_audit_report.json` (`0` SHA-256 & `0` dHash leaks).

## D-076: Baseline Suite & Val-Only Selection of v7-Boost Init Checkpoint
- **Date:** 2026-12-13 · **Status:** accepted · **Decided by:** Tuấn (via `/grill-me` #1) + agent-verified on `val`
- **Trigger:** `"3. dùng model finetuned yolov26 hospital hiện có, đánh giá trên test ... 4. finetune tiếp ... không tunning Hyperparamters bằng kết quả test"`
- **Context:** Both `v6` and `v7-Boost` hospital checkpoints existed; pretrained baseline architecture had to match `yolo26n` (2.39M params).
- **Decision:** Benchmark `yolo26n.pt`, `v6`, and `v7-Boost` at `imgsz=640`, and select Step 4 init checkpoint solely via `val` (`v7-Boost` `Composite=36.78` vs `v6=35.47`).
- **Evidence:** `experiments/results/val_select_{v6,v7_boost}_640.json`; `experiments/results/baseline_{pretrained_yolo26n,hospital_v6,hospital_v7_boost}_640.json`.

## D-077: Exclusion of `giam_sat_benh_vien` from Train/Val After Label Audit
- **Date:** 2026-12-13 · **Status:** accepted · **Decided by:** Agent audit + Tuấn approved (`"commit và chốt hết đi nhé"`)
- **Trigger:** `"tương tự phase 1 review đánh giá -> sửa đổi -> hoàn thiện r mới tổng kết report cho tôi"` / `"commit và chốt hết đi nhé"`
- **Context:** Visual spot-check of `new_patient_datasets_label_spotcheck.jpg` proved 60–70% of `0: patient` boxes in `giam_sat_benh_vien_filtered_patient` (119 imgs) were white-coat doctors behind clinic desks, plus 4/4 camera cross-split leakage.
- **Decision:** Exclude `giam_sat_benh_vien` from `train` & `val` completely to prevent corrupting `patient` vs `doctor` boundaries, isolating it solely into external 1-class `person` stress test (`test_cctv_person_external`).
- **Evidence:** `experiments/results/visualizations/new_patient_datasets_label_spotcheck.jpg`; `data/hospital_merged_yolo26_v2/dataset_audit_report.json`.

## D-078: 4-Tier Domain-Masked E2ELoss & Pickle-Safe Criterion Attachment
- **Date:** 2026-12-13 · **Status:** accepted · **Decided by:** Tuấn (`/grill-me` + `"commit và chốt hết đi nhé"`) + Agent (`on_train_start`)
- **Trigger:** `"chạy E1/E2 chống quên 15 thiết bị"` + `"nâng cấp 4-Tier Domain-Masked E2ELoss"` / `"commit và chốt hết đi nhé"`
- **Context:** Partial-label public images (`pub_h2`/`pub_pd` 0..1, `pub_dv2` 1, `pub_hp` 0) lack equipment or opposing-role labels; closure-patching `init_criterion` broke `torch.load` pickling on checkpoints.
- **Decision:** Attach `E2ELoss(loss_fn=DomainMaskedDetectionLoss)` cleanly in `on_train_start` with 4-tier prefix masks, `mosaic=0.0`, `pub2x` replay (`~318` batches), and `lr0=8e-4`.
- **Evidence:** `scripts/train/finetune_hospital_merged.py`; `tests/test_merged_pipeline.py` (`7/7 PASSED`).

## D-079: Selection of Phase 2 Champion (`E4`) Over Warm-Start (`E5`) & Phase 1 (`E3`)
- **Date:** 2026-12-13 · **Status:** accepted · **Decided by:** Agent (selected on `val_v2`) + Tuấn approved (`"commit và chốt hết đi nhé"`)
- **Trigger:** `"/goal ... hoàn thiện r mới tổng kết report cho tôi"` / `"commit và chốt hết đi nhé"`
- **Context:** Phase 1 `E3` collapsed on strict `test_patient_cctv` (`14.76%`) despite seeing humans (`79.86%`) due to `patient`/`doctor` real-box imbalance. Joint training (`E4`, from `v7-Boost` on `v2`) beat warm-start (`E5`, from `E3`) on `val_v2` (`58.127` vs `57.578`).
- **Decision:** Promote `E4_v2_pub2x_4tier_lr8e4` Epoch 16 as final Champion (`real_2cls=72.92%`, `test_patient_cctv=90.43%`, `sim_17cls=90.09% / 66.29%`, `128.7 FPS`), exported to `models/yolo26n_hospital_merged_v2/`.
- **Evidence:** `experiments/results/phase2_champion_test_640.json`; `docs/experiments/EXP_01_YOLO26_SIM_REAL_MERGED.md`.


---

### D-080 — Thống Nhất Bộ Dữ Liệu Sạch `v3` & Cách Ly Trap Dữ Liệu Công Khai
- **Date**: 2026-12-13T18:40:00+07:00
- **Context**: Kiểm toán hậu kiểm `E4` (`v2`) chỉ ra `hospital_person` đánh nhầm nhân viên y tế thành `patient`, `doctor_v2` bỏ trống điều dưỡng mặc scrubs xanh dương, `100/199` ảnh `patient_doctor` có bản `.rf.` muối-tiêu/viền đen, và `95` polygon ở `giam_sat` bị cắt cụt.
- **Decision**: Dựng `data/hospital_merged_yolo26_v3/` chỉ từ Sim (`5,254`) + `hospital2` + `patient_doctor` sạch; loại bỏ `doctor_v2`, `hospital_person`, `giam_sat` khỏi `train`/`val`; chuyển `hospital_person` (`226`) & `giam_sat` (`119`) sang benchmark CCTV ngoại vi; sửa 95 polygon, khử box trùng IoU ≥ 0.90, lọc 73 bản `.rf.` nhiễu ở train, khóa `Test_V1_Frozen` (`926`), cân bằng `train_v3_balanced.txt` (`4x`/`3x`/`1x`).
- **Evidence**: [`BUG-03`](../bugs/BUG_03_YOLO26_V2_DATA_TRAINING_EVAL_DEFECTS.md), `Audit passed: True` (`0` leak).

### D-081 — Huấn Luyện Sạch Từ COCO `yolo26n.pt` Gốc Với Semantic COCO Head Init
- **Date**: 2026-12-13T18:40:00+07:00
- **Context**: `v7-Boost` chỉ đạt `22.42%` mAP@50 trên `person_unified` thật so với `76.41%` của `yolo26n.pt` gốc, còn `cls_remap=True` của Ultralytics chuyển `0/17` hàng đầu ra do lệch tên lớp COCO vs Hospital.
- **Decision**: Train thẳng từ `models/yolo26n/yolo26n.pt` và chạy `apply_semantic_coco_head_init()` (`person → patient & doctor`, `bed → hospital_bed`, `0.70*chair + 0.15*couch + 0.15*bench → hospital_chair`) trên cả nhánh `cv3` và `one2one_cv3` (`[17, 80, 1, 1]`).
- **Evidence**: [`scripts/train/semantic_init.py`](../../scripts/train/semantic_init.py), [`EXP-02`](../experiments/EXP_02_YOLO26_V3_CLEAN_FROM_BASE.md).

### D-082 — Val-Driven Early Stop (100 Epochs), Unfiltered All-17 Tracking & Single-Shot Test Guard
- **Date**: 2026-12-13T18:40:00+07:00
- **Context**: `E4` dừng sớm ở 16 epoch với lặp `epoch: 17`, lưu checkpoint `26.13 MB` chưa strip, và hàm đánh giá 2-lớp lọc bỏ lớp thiết bị khiến ảo giác trên hành lang thật không bị phát hiện.
- **Decision**: Cài đặt `HospitalMergedTrainer` + `InstrumentedDomainMaskedE2ELoss`, chạy tối đa `100` epoch, đánh giá mỗi epoch (`eval_interval=1`) strictly trên `val` gồm cả `real_all17_unfiltered`, dừng sớm qua `trainer.stop = True` (`patience=15`, `warmup_min_epoch=15`), lưu `best_composite.pt` qua `strip_optimizer()`, tắt `erasing`/`randaugment`, hiệu chỉnh `equip_conf` trên `val`, và khóa `--split test` bằng `--require-train-finished`.
- **Evidence**: [`scripts/train/finetune_hospital_merged.py`](../../scripts/train/finetune_hospital_merged.py), [`scripts/eval/eval_hospital_merged.py`](../../scripts/eval/eval_hospital_merged.py).

### D-083 — Hỗ Trợ CUDA Colab, Dual-Audience Viz Suite & Đóng Gói `detector.py`
- **Date**: 2026-12-13T18:40:00+07:00
- **Context**: Phiên bản `v2` chỉ check `mps` nên rơi về CPU trên Colab CUDA, thiếu bộ tải public dataset tự động và thiếu biểu đồ giải thích cho người không có ngữ cảnh.
- **Decision**: Sửa `resolve_device()` & `workers` hỗ trợ CUDA `"0"`, viết `generate_v3_report_and_viz.py` (14 biểu đồ + gallery + offline HTML Dashboard), đóng gói metadata `models/yolo26n_hospital_merged_v3/`, cập nhật `sim_vision/python/detector.py` ưu tiên `v3` với fallback `v6_best` + `equip_conf`, và hoàn thiện notebook [`finetune_yolo26_v3_colab.ipynb`](../../notebooks/finetune_yolo26_v3_colab.ipynb) sẵn sàng chạy trên Google Colab.
- **Evidence**: `26/26` tests passed across `test_detector.py`, `test_merged_pipeline.py`, `test_camera_vision_model.py`.
