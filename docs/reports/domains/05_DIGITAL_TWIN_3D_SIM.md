# Domain Defense Report 05 — 3D Digital Twin Reconstruction & Godot 4.7.2 Simulation

- **Motivation/Background**: Stock synthetic NPC avatars (`Rocketbox`) differ substantially in clothing texture, facial structure, and body proportions from real Vietnamese team members and hospital visitors, creating a Sim-to-Real perception gap for OSNet Re-ID and YuNet/SFace. Simultaneously, RL and HRI agents require a deterministic, multi-floor 3D simulator (`Godot 4.7.2`) plus an unseen test hospital (`room_test.tscn`) to verify generalization beyond memorization.
- **Purpose**: Provide a complete, supervisor-ready technical record of the **4-tier NPC evolution**, **smartphone-to-Godot 3D Digital Twin reconstruction & rigging pipeline** (`patient_m02`, `human_m06`, `tien_v2`, `thuan`, `ha_v2`), **`Godot 4.7.2` deterministic lockstep simulation**, and **Training (`room.tscn`) vs. Unseen OOD Test (`room_test.tscn`) hospital environments**.
- **Overview Pipeline**: Synthesizes scan/carving/rigging scripts ([`sim_vision/python/identity/scan/`](../../../sim_vision/python/identity/scan/)), Godot simulation scripts ([`sim_clock.gd`](../../../sim_vision/godot/scripts/sim_clock.gd), [`train_env.gd`](../../../sim_vision/godot/scripts/train_env.gd), [`npc_face.gd`](../../../sim_vision/godot/scripts/npc_face.gd), [`hospital_npc.gd`](../../../sim_vision/godot/scripts/hospital_npc.gd)), Digital Twin evaluation docs ([`HA_V2_SIM2REAL_BENCHMARK.md`](../../AI-Human-logs/hale/feat/render-3d/benchmark/ha_v2/HA_V2_SIM2REAL_BENCHMARK.md), [`EVALUATION.md`](../../AI-Human-logs/huy/feat/render-3d/docs/EVALUATION.md), [`FLOW.md`](../../AI-Human-logs/huy/feat/render-3d/docs/FLOW.md)), and `EXP-01` OOD layout artifacts.
- **Detailed Plan**: §1 Executive Summary; §2 Chronological Evolution; §3 Reconstruction & Simulation Design Rationale; §4 End-to-End 3D Twin & Godot Pipeline (with Twin Roster & Scene Comparison Tables); §5 Quantitative Geometric & Sim-to-Real Results; §6 Key Engineering Bugs & Fixes; §7 Supervisor Q&A; §8 Limitations & Roadmap; §9 Complete Source Index.
- **References**: [`README.md`](../README.md), [`01_VISION_AND_IDENTITY.md`](01_VISION_AND_IDENTITY.md), [`02_RL_NAVIGATION_AND_ENGAGEMENT.md`](02_RL_NAVIGATION_AND_ENGAGEMENT.md), [`FLOW.md`](../../AI-Human-logs/huy/feat/render-3d/docs/FLOW.md), [`EVALUATION.md`](../../AI-Human-logs/huy/feat/render-3d/docs/EVALUATION.md), [`HA_V2_SIM2REAL_BENCHMARK.md`](../../AI-Human-logs/hale/feat/render-3d/benchmark/ha_v2/HA_V2_SIM2REAL_BENCHMARK.md).
- **Created**: 2026-12-11T07:35:00+07:00
- **Last Updated**: 2026-12-11T07:35:00+07:00

---

[STATUS: ACTIVE]

## Table of Contents

- [1. Executive Summary & System Role](#1-executive-summary--system-role)
- [2. Chronological Evolution](#2-chronological-evolution)
- [3. Reconstruction & Simulation Design Rationale](#3-reconstruction--simulation-design-rationale)
- [4. End-to-End 3D Twin & Godot Simulation Pipeline](#4-end-to-end-3d-twin--godot-simulation-pipeline)
- [5. Quantitative Geometric & Sim-to-Real Results](#5-quantitative-geometric--sim-to-real-results)
- [6. Key Engineering Bugs & Fixes](#6-key-engineering-bugs--fixes)
- [7. Supervisor Q&A (Defense Preparation)](#7-supervisor-qa-defense-preparation)
- [8. Limitations & Roadmap](#8-limitations--roadmap)
- [9. Complete Source Index](#9-complete-source-index)

---

## 1. Executive Summary & System Role

This subsystem supplies the 3D physical testbed and photorealistic human subjects used across Vision, Identity, Voice, and RL benchmarks:

1. **Smartphone-to-Godot 3D Digital Twin Pipeline (`Tier 4`):** Reconstructs real people from two 360° smartphone videos (`<name>_1.mp4` face + `<name>_2.mp4` full body) via Apple Object Capture photogrammetry, FaceScape TU head topology fitting, **`4.5 mm` SDF ∩ Visual Hull gap carving** ([`reconstruct_gaps.py`](../../../sim_vision/python/identity/scan/reconstruct_gaps.py)), ICP head–neck fusion (**`0.402 mm`** `thuan` / **`2.14 mm`** `ha_v2`), and **20-bone Rocketbox anatomical FK skinning** (`0` zero-weight vertices). Five digital twins (`patient_m02` / Huy, `human_m06` / Nhat, `tien_v2` / Tien, `thuan` / Thuan, `ha_v2` / Ha) are live inside the hospital lobby.
2. **Deterministic Lockstep 3D Simulator (`Godot 4.7.2` Forward+):** [`SimClock`](../../../sim_vision/godot/scripts/sim_clock.gd) (`process_priority = -100000`) decouples simulation microseconds from wall-clock FPS and pauses frame progression (`hold/release`, `30 s` timeout) until external YOLO (`:8765`), STT (`:8766`), TTS (`:8767`), and RL (`:8768` / `:8770`) servers reply — keeping 5 Hz control and audio durations deterministic even at accelerated non-vsync speeds.
3. **Seen vs. Unseen OOD 3-Floor Hospitals:** Beyond the `24 m × 18 m` straight-corridor training hospital ([`room.tscn`](../../../sim_vision/godot/scenes/room.tscn)), [`build_test_hospital.gd`](../../../sim_vision/godot/tools/build_test_hospital.gd) procedurally builds an unseen **`26 m × 22 m` L-shaped/T-junction 3-floor hospital** ([`room_test.tscn`](../../../sim_vision/godot/scenes/room_test.tscn)) preserving all `33` room keys while relocating elevators, rotating doorways, and adding `6` dynamic walking staff/patients for zero-shot/few-shot RL generalization testing.

---

## 2. Chronological Evolution

| Date | Commit(s) | Milestone | Key Advancement |
| :--- | :--- | :--- | :--- |
| `2026-12-02` | `ce2e1c2`–`b27ae07` | **Tiers 1–4 Foundations** | Built 2D face (`make_npc_faces`), FaceScape 3D face (`make_npc_faces_3d`), TU full head (`make_npc_heads_tu`), plus Apple `photogrammetry.swift`, `usdz_to_obj.py`, `scan_to_tu.py`, `scan_body.py`. |
| `2026-12-02` | `604c6ad`–`a8deb46` | **Masking, Visual Hull & SDF Gap Carving** | Added Apple Vision `person_masks.swift`, Visual Hull `carve_body.py`, `7 mm` `remesh_body.py`, and **`4.5 mm` `reconstruct_gaps.py`** (armpit/thigh carving, neck seam weights, sleeve continuity, `--no-twin` flag). |
| `2026-12-08` | `7550cff` | **Lobby Twin: `Nhat_sgod`** | Wired `Nhat_sgod` (`human_m06`, `Patient_07`, `SỐ 1031`, [`npc_nhat_sgod.tscn`](../../../sim_vision/godot/scenes/props/npc_nhat_sgod.tscn)). |
| `2026-12-08` | `93703c0` | **`thuan v7` & Zero-Subjectivity Gates** | Published `thuan` v1→v7 fixes, `v7_final_metrics.json`, 1–5 m grids, `FLOW.md`, and `EVALUATION.md` Layer 1/2 gate framework. |
| `2026-12-08–09` | `0d74572`, `09ff331` | **`tien_v2` & Unified `twin_id`** | Added `tien_v2` (`Patient_06`) and `@export var twin_id` across `hospital_npc.gd` & `main.gd` (`patient_m02`, `tien_v2`, `thuan`). |
| `2026-12-10` | `7a60074`, `0e15b1f`, `9e44f5e` | **`ha_v2` Twin & Sim-to-Real Benchmark** | Added `ha_v2` (white polo) + [`HA_V2_SIM2REAL_BENCHMARK.md`](../../AI-Human-logs/hale/feat/render-3d/benchmark/ha_v2/HA_V2_SIM2REAL_BENCHMARK.md) (`YOLOv26n FT vs Pretrained`, `SFace`, `OSNet`). |
| `2026-12-10` | `73abe02`, `f001a1b` | **Unseen `room_test.tscn` & `Patient_09 Ha`** | Published 3-floor OOD test hospital for `EXP-01` and wired `ha_v2` ([`npc_ha.tscn`](../../../sim_vision/godot/scenes/props/npc_ha.tscn)) as `Patient_09` (`SỐ 1033`). |

---

## 3. Reconstruction & Simulation Design Rationale

1. **Why 4-Tier Evolution Culminated in Smartphone SDF∩Visual-Hull Digital Twins:**
   - **Tiers 1–3 (`2D Box` → `3D FaceScape` → `TU Head`):** Progressively eliminated flat cube artifacts and neck gaps, fitting 68 landmarks onto FaceScape TU neutral heads (`make_npc_heads_tu.py`), but left stock Rocketbox bodies/clothing unrealistic compared to real Vietnamese visitors (hurting full-body `OSNet` Sim-to-Real transfer).
   - **Why `4.5 mm` `reconstruct_gaps.py` Replaced `7 mm` `remesh_body.py`:** Pure Apple Object Capture photogrammetry leaves solid "webbing" meshes in recessed armpits, inner thighs, and between hands/hips. Earlier full-body voxel remeshing (`remesh_body.py`, `VOXEL_M = 7 mm`, 12-iter Taubin smoothing) closed gaps but erased high-resolution UV cloth texture details (like shirt logos/stripes). **CSG/SDF intersection (`SDF(M_OC) ∩ Visual Hull` at `VOXEL_M = 4.5 mm` in [`reconstruct_gaps.py`](../../../sim_vision/python/identity/scan/reconstruct_gaps.py))** preserves **~95%** of original vertices and 4K UVs while carving clean gap walls via Apple Vision person masks (`carve_body.py` Nelder-Mead intrinsics optimization).
2. **Why `20`-Bone Anatomical FK Alignment Is Mandatory:**
   - Raw video subjects rarely stand in exact Rocketbox T-pose. [`scan_body.py`](../../../sim_vision/python/identity/scan/scan_body.py) (`anatomical_rig_and_weights`) segments 5 body regions (`torso`, `armL/R`, `legL/R`), rotates Rocketbox `Bip01` FK rest bones to match actual scan limb axes, and isolates thigh bone weights from lower shirt vertices (`y >= 0.805 m` in `ha_v2`) so walking animations don't deform or tear the hem of a white polo shirt.
3. **Why Godot `SimClock` Uses Microsecond Hold/Release Lockstep:**
   - Real-time `OS.get_ticks_msec()` or `Engine.time_scale` breaks asynchronous Python AI calls when `YOLO26n` + `OSNet` + `PhoASR` latencies fluctuate (`10–1,200 ms`). [`sim_clock.gd`](../../../sim_vision/godot/scripts/sim_clock.gd) advances simulation time strictly per rendered step and holds execution until active WebSocket clients release their locks (`HOLD_TIMEOUT_MS = 30 s`), allowing `--fixed-fps` multi-env RL training without audio/escort timer skew.
4. **Why `room_test.tscn` Changes Geometry & Walkers While Keeping Exact API Keys:**
   - Keeping the identical `33` room/alias keys (`101..315`, `thang_may`, etc.) tests whether **RL navigation & NLU/YOLO generalization** fail due to **visual appearance + corridor geometry + moving crowds**, cleanly isolating spatial generalization from vocabulary drift.

---

## 4. End-to-End 3D Twin & Godot Simulation Pipeline

### 4.1 Smartphone-to-Godot 3D Reconstruction Flow (`FLOW.md`)

```mermaid
flowchart TB
    subgraph A["Stage A: 3D Head (<name>_1.mp4)"]
        A1["extract_frames.py (--win 5, >=150f)"] --> A2["photogrammetry.swift\nApple Object Capture (full)"]
        A2 --> A3["usdz_to_obj.py (4K UV)\n-> scan_to_tu.py (TU fit <=0.20mm)"]
        A3 --> A4["fix_eyes.py + project_frames.py\n(EAR blink filter, UV >=75%)"]
        A4 --> A5["make_npc_heads_tu.py --scan\nnpc_heads_scan/<id>.{json,png}"]
    end

    subgraph B["Stage B: 3D Body & Rig (<name>_2.mp4)"]
        B1["extract_frames.py (--win 7, >=150f)\n+ person_masks.swift (Apple Vision 100%)"] --> B2["photogrammetry.swift\n+ export_rb_pose.gd (human_m06 81 bones)"]
        B2 --> B3["carve_body.py\n(Nelder-Mead intrinsics, <=5.0 px err)"]
        B3 --> B4["reconstruct_gaps.py (4.5mm SDF cap VH)\n+ clean_zone_texture() + trim_floor_rim()"]
        B4 --> B5["scan_body.py: Head-Body ICP (<=5.0mm)\n+ 20-bone FK Skinning -> npc_bodies_scan/"]
    end

    subgraph C["Stage C: Godot 4.7.2 Runtime & Validation"]
        C1["npc_face.gd: attach_body_scan()\n+ _attach_head_on_body_scan() + Skirt Blend"]
        C2["SimClock Lockstep + Robot 15-Ray Depth\n+ TrainEnv (:8770) + Preview/Bench (SS=2)"]
        A5 & B5 --> C1 --> C2
    end
```

### 4.2 Wired Lobby Digital Twin Roster (5 / 5 Active in Repo)

All 5 twins reside in `sim_vision/godot/assets/textures/npc_{bodies,heads}_scan/` and instantiate at runtime via `twin_id` ([`hospital_npc.gd`](../../../sim_vision/godot/scripts/hospital_npc.gd)):

| Twin ID | Subject | Godot Node / Scene | Body Verts / Tris / Bones | Head Verts / Tris | Eyes / Glasses | `neck_color_ratio` |
| :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| **`patient_m02`** | Huy | `Main/Human` (legacy look) | `115,746` / `138,173` / `51` | `27,349` / `53,954` | `0` / No | `None` (legacy) |
| **`human_m06`** | Nhat (`nhat_sgod`) | `Patient_07` ([`npc_nhat_sgod.tscn`](../../../sim_vision/godot/scenes/props/npc_nhat_sgod.tscn), `#1031`) | `60,297` / `96,391` / `20` | `8,947` / `16,370` | `2` / No | `[1.0095, 0.9924, 0.9912]` |
| **`tien_v2`** | Tien | `Patient_06` (`twin_id="tien_v2"`, `#1030`) | `77,868` / `129,978` / `20` | `27,349` / `53,954` | `0` / No | `[1.0247, 1.1555, 1.0901]` |
| **`thuan`** (`v7`) | Thuan | `Patient_08` ([`npc_thuan.tscn`](../../../sim_vision/godot/scenes/props/npc_thuan.tscn), `#1032`) | `55,723` / `99,318` / `20` | `27,813` / `55,077` | `2` / Yes (`962v`) | `[1.0, 1.0, 1.0]` |
| **`ha_v2`** | Ha | `Patient_09` ([`npc_ha.tscn`](../../../sim_vision/godot/scenes/props/npc_ha.tscn), `#1033`) | `59,036` / `98,756` / `20` | `27,349` / `53,954` | `0` / No | `[0.8000, 0.8933, 0.9430]` |

### 4.3 Training Hospital ([`room.tscn`](../../../sim_vision/godot/scenes/room.tscn)) vs. Unseen OOD Test Hospital ([`room_test.tscn`](../../../sim_vision/godot/scenes/room_test.tscn))

| Feature | Training Hospital (`room.tscn` / [`hospital_layout.json`](../../../src/training/hospital_layout.json)) | Unseen OOD Test (`room_test.tscn` / [`hospital_layout_test.json`](../../../src/training/hospital_layout_test.json)) |
| :--- | :--- | :--- |
| **3-Floor Layout** | F1 `X=0`, F2 `X=+50 m`, F3 `X=+100 m` (`24 × 18 m` each, ceiling `3.2 m`) | F1 `X=0` **`26 × 22 m`**, F2/F3 **`26 × 20 m`** |
| **Corridor Geometry** | Straight E–W central corridor (`24 × 4 m`), symmetric wings | **L-shaped / T-junction** (`19.8 × 3.2 m`) + **lobby island loop** |
| **Room & Elevator Locations** | `33` keys; Elevators SE `(12.8, 4.6)` / `(62.8, 4.6)` / `(112.8, 4.6)` | Same `33` keys relocated; Elevators **`(5.4,-7.2)`** (N) / **`(44.6,-6.2)`** (NW) / **`(94.6,6.2)`** (SW) |
| **Robot Dock & Obstacles** | Dock `(-10.6, 0.0)`, `yaw=-π/2`; `164` F1 obstacle rects | Dock **`(-8.0, 9.4)`**, `yaw=0.0`; `112` F1 obstacle rects |
| **Visual Theme & NPCs** | White/blue tile; `11` `Furniture` NPCs in scene (`8` in layout JSON: 2 staff + 6 seated; `1` walker) | Sandstone terrazzo + pale sage walls + teal dado; **`12` NPCs** across all 3 floors (**`6` active walkers**) |

---

## 5. Quantitative Geometric & Sim-to-Real Results

### 5.1 `ha_v2` & `thuan v7` Reconstruction Quality Gates (`EVALUATION.md`, `HA_V2_SIM2REAL_BENCHMARK.md`, `v7_final_metrics.json`)

| Twin | Geometric & Rigging Gates (All Verified `PASS`) | Sim-to-Real AI Highlights (`11-way gallery`, `1–5 m`) |
| :--- | :--- | :--- |
| **`ha_v2`** (height `1.79 m`, 4K UV) | `B-04` missing depth `0/68`; `B-07` VH silhouette err **`1.70 px`** (`≤5.0`); `B-08` ICP head **`2.14 mm`** (`≤5.0`); `B-09` video **`450/450`** (`15s@30fps`); `G-09` arm sym **`0.8641`**; `G-11` floor offset `0.003–0.011 m`; zero leg-on-shirt weight (`0.500→0.0000`, 6,013 verts) | `OSNet`: paired cos **`0.6932`** (oracle `0.7307`), **`100.0%` `S→R`** / `82.8%` `R→S` Rank-1, `0.33%` FAR; `SFace`: **`100.0%` `S→R`** (`≤3m`), `0.0%` FAR; `YOLO26n FT`: `100%` Sim / `3.3%` outdoor Real vs Pretrained `100% / 100%` |
| **`thuan v7`** (`5` watertight shells, `0` stray components) | `G-01` neck gap p95 **`0.402 mm`** (med `0.005`); `G-03` neck $\Delta E$ **`0.88`**; `G-04` hair glare `0.35%`; `G-07` neck tilt `1.23°`; `G-09` arm sym **`0.8539`**; `G-10` leg sym **`0.9716`**; `G-11` floor bind `0.0 m`; `G-16a` symmetric feet `26.33/26.34 cm`; `G-20` glasses standoff **`12.0 mm`** (`0.0 mm` err); `B-09` `450/450` | `YOLO26n FT`: `75.0%` Sim / `81.7%` Real; `SFace`: **`100.0%` `S→R`** / **`92.31%` `R→S`** Rank-1, `0.0%` Real FAR (`7.78%` Sim); `OSNet` paired cos **`0.5506`** (`v180: 0.6172`) |
| **`manh` ref** | Detailed build metrics `[Not recorded in repo]` | `YOLO26n`: `96.7%` Sim; `YuNet`: `100%`; `SFace` cos `0.473` (`R↔R 0.851`); `OSNet` cos **`0.666`** (`R↔R 0.962`); `0.0%` FAR |

*(Standalone Sim-to-Real AI benchmark JSONs for `tien_v2` and `nhat_sgod` / `human_m06` are `[Not recorded in repo]`; `human_m06` scored `100%` OSNet Rank-1 in [`identity_eval.md`](../../../sim_vision/reports/identity_eval.md).)*

![Ha v2 10-Panel Digital Twin Preview in Godot](../../AI-Human-logs/hale/feat/render-3d/ha_v2/ha_v2_preview.png)

![Thuan v6 vs v7 Rigging and Arm Continuity Fix](../../AI-Human-logs/huy/feat/render-3d/thuan/v7/compare_v6_vs_v7_preview.png)

![Thuan v7 6-Phase Walk Cycle in Godot](../../AI-Human-logs/huy/feat/render-3d/thuan/v7/diag/v7_walk_6phases_godot.png)

![Training Hospital room.tscn 3D View](../../../experiments/generalization_test/figures/view_3d_godot_sim.png)

![Unseen OOD Test Hospital room_test.tscn 3D View](../../../experiments/generalization_test/figures/view_3d_godot_test_env.png)

![Unseen OOD Test Hospital Top-Down Architectural Layout](../../../experiments/generalization_test/figures/view_3d_godot_test_topdown.png)

---

## 6. Key Engineering Bugs & Fixes

1. **`thuan` v1 → v7 Structural & Skinning Defects ([`EVALUATION.md`](../../AI-Human-logs/huy/feat/render-3d/docs/EVALUATION.md)):** `v1` tripped **10 Hard Gate FAILs**: stray `168`-vert floating noise, `2.68 cm` floor hover, truncated left foot (`16.0 cm` vs `25.3 cm`), collapsed right arm (`4.5 cm`), glasses sticking inside face (`0 mm` standoff, `7.88 mm` protrusion), and incomplete `143/450` video. Fixed across v2–v7 via connected-component pruning (`5` clean shells), 2-segment Rocketbox FK alignment, symmetric sleeves (`92% UpperArm`), rigid chamfered glasses (`12.0 mm` standoff), and `450/450` full render verification.
2. **`ha_v2` Clothing Texture Bleed & Leg Deformation ([`HA_V2_SIM2REAL_BENCHMARK.md`](../../AI-Human-logs/hale/feat/render-3d/benchmark/ha_v2/HA_V2_SIM2REAL_BENCHMARK.md)):** Dark background/floor texels stained the white polo hem (`206` verts) and arm skin spilled onto torso sides (`3.46%`), while walking pulled shirt hems toward thighs (`max_leg_weight = 0.500`). Fixed via `clean_zone_texture` (`39,599 + 60,502` texels inpainted → `0` dark hem / `0.04%` side bleed) and reassigning `6,013` shirt vertices (`y >= 0.805 m`) to `Pelvis` (`0.0000` leg weight).
3. **Cross-Platform Godot `.import` CRLF Drift (`2026-12-10`, Commit `025b523`):** Godot re-imports on Windows vs macOS triggered 15 spurious `.import` / `project.godot` CRLF diffs until `.gitattributes` enforced LF (`text eol=lf`) for `*.import`, `*.godot`, `*.tscn`, `*.tres`, `*.gd`.
4. **Scene vs. Layout JSON Drift Note (`Patient_07..09`):** [`room.tscn`](../../../sim_vision/godot/scenes/room.tscn) now holds `Patient_07` (`Nhat_sgod`), `Patient_08` (`Thuan`), and `Patient_09` (`Ha`), whereas [`hospital_layout.json`](../../../src/training/hospital_layout.json) still reflects `Patient_01..Patient_06` until `export_nav_layout.gd` is re-run.

---

## 7. Supervisor Q&A (Defense Preparation)

<details>
<summary><strong>Q1: Why invest in smartphone 3D Digital Twins instead of just using stock Rocketbox NPCs?</strong></summary>

- Stock Rocketbox characters wear generic Western outfits and lack realistic Vietnamese facial features, creating an unmeasured Sim-to-Real gap for **OSNet x0.25** clothing Re-ID and **YuNet/SFace** face matching. Building 5 digital twins of real teammates directly from 360° smartphone clips let us quantify Sim-to-Real Rank-1 (`100%` on `ha_v2`) against **real physical photos (`1–5 m × 6 angles`)** before real hardware deployment.

</details>

<details>
<summary><strong>Q2: Why did 4.5 mm SDF∩Visual-Hull carving (`reconstruct_gaps.py`) replace 7 mm full-body voxel remeshing?</strong></summary>

- Full-body Marching Cubes (`remesh_body.py`, `7 mm`) smoothed over the shirt collar, pockets, stripes, and UV texture seams needed by Re-ID models. Intersecting `SDF(M_OC) ∩ Visual Hull` at **`4.5 mm` (`reconstruct_gaps.py`)** keeps **~95%** of original high-res photogrammetry faces/UVs untouched while cleanly opening armpit, hip, and inner-thigh gaps.

</details>

<details>
<summary><strong>Q3: How does Godot `SimClock` prevent race conditions when external Python AI servers vary in latency?</strong></summary>

- [`sim_clock.gd`](../../../sim_vision/godot/scripts/sim_clock.gd) enforces a deterministic microsecond clock (`_t_us`) decoupled from real wall time and exposes `hold(key) / release(key)`. Whenever a camera frame (`yolo_server`), speech clip (`stt_server`/`tts_server`), or RL policy query (`rl_policy_server` / `train_godot_v3`) is in flight, simulation progression pauses cleanly (up to a `30 s` safety timeout), guaranteeing identical 5 Hz steps across fast GPUs and slower laptops.

</details>

<details>
<summary><strong>Q4: Why build a second 3-floor hospital (`room_test.tscn`) with the exact same 33 room IDs?</strong></summary>

- If `room_test.tscn` invented brand-new room numbers or Korean/English signage, NLU/TTS evaluation would mix with navigation errors. Preserving the same `33` hospital room IDs while changing floor footprints (`24×18 → 26×22 m`), corridor topology (straight → L-shape + lobby island), elevator positions, materials, and adding `6` dynamic walkers cleanly isolates **RL spatial and social generalization**.

</details>

<details>
<summary><strong>Q5: The scan pipeline relies on Apple Object Capture (`photogrammetry.swift`) and Apple Vision (`person_masks.swift`) on macOS — what if a collaborator only has Windows/Linux?</strong></summary>

- Object Capture and Apple Vision require macOS M-series hardware (`Nhus-Mac-mini` in our workflow), which is an accepted offline asset-creation constraint (`sim_vision/python/identity/scan/`). All resulting `npc_{bodies,heads}_scan/*.{json,png}` assets and **Godot 4.7.2** simulation run cross-platform on Windows/Linux/macOS (`CUDA`/`MPS`/`CPU`); cross-platform open alternatives like **COLMAP / NERFStudio** + **SAM2** can drop into Stages A2/B2 without changing Godot's `.json/.png` runtime contract.

</details>

<details>
<summary><strong>Q6: Why does `hospital_layout.json` still list `Patient_01..06` while `room.tscn` now has `Patient_07..09`?</strong></summary>

- `Patient_07..09` (`Nhat_sgod`, `Thuan`, `Ha`) were added directly into the Godot lobby scene (`room.tscn`) after `Round 12` RL pre-training (`hospital_layout.json`). Re-running `export_nav_layout.gd` will sync `hospital_layout.json` whenever 2D Python RL re-training includes those extra seated lobby twins.

</details>

---

## 8. Limitations & Roadmap

1. **Sync `hospital_layout.json` & Standalone Twin Benchmarks:** Re-run [`export_nav_layout.gd`](../../../sim_vision/godot/tools/export_nav_layout.gd) so `hospital_layout.json` reflects `Patient_07..09`, and generate standalone `metrics.json` Sim-to-Real suites for `tien_v2` and `nhat_sgod` (`human_m06`) matching `ha_v2` and `thuan v7`.
2. **Automate Dynamic Scene Permutation (`EXP-01` Pass 2):** Extend [`build_test_hospital.gd`](../../../sim_vision/godot/tools/build_test_hospital.gd) with parameterized furniture/corridor seeds for multi-layout RL fine-tuning.
3. **Non-macOS Offline Scanning Portability:** Wrap Stages A2/B2 (`photogrammetry.swift`, `person_masks.swift`) behind an optional **COLMAP / OpenMVS + SAM2** backend so Windows/Linux NVIDIA workstations can scan new twins without a Mac mini.

---

## 9. Complete Source Index

- **3D Scan, Carving & Rigging Pipeline:** [`extract_frames.py`](../../../sim_vision/python/identity/scan/extract_frames.py), [`photogrammetry.swift`](../../../sim_vision/python/identity/scan/photogrammetry.swift), [`usdz_to_obj.py`](../../../sim_vision/python/identity/scan/usdz_to_obj.py), [`scan_to_tu.py`](../../../sim_vision/python/identity/scan/scan_to_tu.py), [`fix_eyes.py`](../../../sim_vision/python/identity/scan/fix_eyes.py), [`project_frames.py`](../../../sim_vision/python/identity/scan/project_frames.py), [`person_masks.swift`](../../../sim_vision/python/identity/scan/person_masks.swift), [`carve_body.py`](../../../sim_vision/python/identity/scan/carve_body.py), [`reconstruct_gaps.py`](../../../sim_vision/python/identity/scan/reconstruct_gaps.py), [`remesh_body.py`](../../../sim_vision/python/identity/scan/remesh_body.py), [`scan_body.py`](../../../sim_vision/python/identity/scan/scan_body.py)
- **4-Tier NPC Generators:** [`make_npc_faces.py`](../../../sim_vision/python/identity/make_npc_faces.py), [`make_npc_faces_3d.py`](../../../sim_vision/python/identity/make_npc_faces_3d.py), [`make_npc_heads_tu.py`](../../../sim_vision/python/identity/make_npc_heads_tu.py)
- **Godot Runtime, Tools & Scenes:** [`project.godot`](../../../sim_vision/godot/project.godot), [`sim_clock.gd`](../../../sim_vision/godot/scripts/sim_clock.gd), [`train_env.gd`](../../../sim_vision/godot/scripts/train_env.gd), [`hospital_npc.gd`](../../../sim_vision/godot/scripts/hospital_npc.gd), [`npc_face.gd`](../../../sim_vision/godot/scripts/npc_face.gd), [`export_rb_pose.gd`](../../../sim_vision/godot/tools/export_rb_pose.gd), [`preview_body.gd`](../../../sim_vision/godot/tools/preview_body.gd), [`capture_identity.gd`](../../../sim_vision/godot/tools/capture_identity.gd), [`build_test_hospital.gd`](../../../sim_vision/godot/tools/build_test_hospital.gd), [`export_nav_layout.gd`](../../../sim_vision/godot/tools/export_nav_layout.gd), [`room.tscn`](../../../sim_vision/godot/scenes/room.tscn), [`room_test.tscn`](../../../sim_vision/godot/scenes/room_test.tscn), [`npc_nhat_sgod.tscn`](../../../sim_vision/godot/scenes/props/npc_nhat_sgod.tscn), [`npc_thuan.tscn`](../../../sim_vision/godot/scenes/props/npc_thuan.tscn), [`npc_ha.tscn`](../../../sim_vision/godot/scenes/props/npc_ha.tscn), [`hospital_layout.json`](../../../src/training/hospital_layout.json), [`hospital_layout_test.json`](../../../src/training/hospital_layout_test.json)
- **Twin Benchmarks & Guides:** [`FLOW.md`](../../AI-Human-logs/huy/feat/render-3d/docs/FLOW.md), [`EVALUATION.md`](../../AI-Human-logs/huy/feat/render-3d/docs/EVALUATION.md), [`v7_final_metrics.json`](../../AI-Human-logs/huy/feat/render-3d/thuan/v7/v7_final_metrics.json), [`HA_V2_SIM2REAL_BENCHMARK.md`](../../AI-Human-logs/hale/feat/render-3d/benchmark/ha_v2/HA_V2_SIM2REAL_BENCHMARK.md), [`metrics.json`](../../AI-Human-logs/hale/feat/render-3d/benchmark/ha_v2/metrics.json)
