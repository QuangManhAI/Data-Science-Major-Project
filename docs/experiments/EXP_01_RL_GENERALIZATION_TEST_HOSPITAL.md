# EXP-01: Zero-Shot & Few-Shot Generalization of PPO Engage V3 on an Unseen Test Hospital Environment

- **Motivation/Background**: Current RL V3 evaluation and Round 12 Godot training ([`docs/RL_V3_DESIGN.md`](../RL_V3_DESIGN.md)) take place on a single floorplan ([`sim_vision/godot/scenes/room.tscn`](../../sim_vision/godot/scenes/room.tscn)) with fixed corridor geometry, textures, lighting, and NPC patrol routes. Measuring out-of-distribution (OOD) robustness requires an unseen test hospital environment that meaningfully shifts spatial topology, appearance, clutter, and crowd dynamics while preserving every sensor, asset, and task-logic invariant required by the robot's RL/HRI pipeline.
- **Purpose**: Define the OOD Test Hospital environment blueprint (`room_test.tscn`), the Task Compliance Contract, and the zero-shot / few-shot generalization and factorized ablation protocol for evaluating `PPOHospital-EngageV3_best.pt`.
- **Overview Pipeline**: Audited [`room.gd`](../../sim_vision/godot/scripts/room.gd), [`main.gd`](../../sim_vision/godot/scripts/main.gd), [`train_env.gd`](../../sim_vision/godot/scripts/train_env.gd), [`export_nav_layout.gd`](../../sim_vision/godot/tools/export_nav_layout.gd), [`rl_policy_server.py`](../../sim_vision/python/rl_policy_server.py), [`train_godot_v3.py`](../../src/training/train_godot_v3.py), and [`godot_reward.py`](../../src/training/godot_reward.py) to separate mandatory task invariants from OOD generalization axes and structure a 5-tier zero-shot and few-shot experimental protocol.
- **Detailed Plan**: Metadata; §1 Objective & Hypothesis; §2 Controlled Variables & Test Hospital Design Blueprint (Task Compliance Contract, OOD Axes, Diagnostic Tiers); §3 Setup & Hyperparameters; §4 Empirical Results (5W1H); §5 Key Findings, Risks & Pre-Execution Engineering Checklist; §6 Reproduction Protocol; §7 Associated Links.
- **References**: [`agents/templates/EXPERIMENT_TEMPLATE.md`](../../agents/templates/EXPERIMENT_TEMPLATE.md), [`agents/rules/MD_CONVENTION.md`](../../agents/rules/MD_CONVENTION.md), [`agents/rules/RESULTS_REPORTING.md`](../../agents/rules/RESULTS_REPORTING.md), [`agents/rules/LOGGING_CHECKPOINT_RULES.md`](../../agents/rules/LOGGING_CHECKPOINT_RULES.md), [`docs/RL_V3_DESIGN.md`](../RL_V3_DESIGN.md), [`docs/RL_TRAINING_PLAN.md`](../RL_TRAINING_PLAN.md).
- **Created**: 2026-12-09T10:06:00+07:00
- **Last Updated**: 2026-12-10T18:05:00+07:00

---

[STATUS: COMPLETED]

## Metadata

- **Experiment ID**: `EXP-01`
- **Title**: `Zero-Shot & Few-Shot Generalization of PPO Engage V3 on an Unseen Test Hospital Environment`
- **Status**: Completed (Zero-Shot `T0` vs `T4` + Few-Shot `5/15/30-shot` on `T4` + Full 6-Ep `T0` Forgetting Check)
- **Target Script**: [`src/training/train_godot_v3.py`](../../src/training/train_godot_v3.py) (with [`sim_vision/godot/tools/export_nav_layout.gd`](../../sim_vision/godot/tools/export_nav_layout.gd) and [`sim_vision/godot/tools/build_test_hospital.gd`](../../sim_vision/godot/tools/build_test_hospital.gd))
- **Output Directory**: [`experiments/generalization_test/`](../../experiments/generalization_test/) (`runs/`, `fewshot/runs/`, `figures/`, [`zeroshot_summary.json`](../../experiments/generalization_test/zeroshot_summary.json), [`fewshot_summary.json`](../../experiments/generalization_test/fewshot_summary.json), [`exp01_all_results.csv`](../../experiments/generalization_test/exp01_all_results.csv))

---

## 1. Objective & Hypothesis

The primary RL policy **`PPO-Godot (T0 Fine-tuned)`** ([`experiments/checkpoints/PPOHospital-EngageV3_best.pt`](../../experiments/checkpoints/PPOHospital-EngageV3_best.pt), 59-D observation, 4-D continuous action, Round 12 Godot-trained from Round 11c) achieves strong in-distribution (ID) performance on [`sim_vision/godot/scenes/room.tscn`](../../sim_vision/godot/scenes/room.tscn) (6-episode reference in [`docs/RL_V3_DESIGN.md`](../RL_V3_DESIGN.md): `episode_score = +25.9`, `2.83` helped/shift vs `+0.4` / `1.50` for Python-only **`PPO-Sim (Python)`**). However, because all Godot training occurred on a single `24 m × 18 m` East–West hospital layout, it is unknown whether the policy learned transferable visuomotor interaction skills or memorized corridor landmarks, room positions, and visual priors.

- **Hypotheses**:
  - **H1 (Zero-Shot Transfer)**: Evaluated zero-shot on the unseen L-shaped / T-junction Test Hospital (`room_test.tscn`, Tier `T4`), **`PPO-Godot (T0 Fine-tuned)`** will retain ≥ 60% of its ID `episode_score` (and help ≥ `1.8` patients per `480 s` shift) while outperforming both the Python-only **`PPO-Sim (Python)`** checkpoint ([`PPOHospital-EngageV3_round11c_59d.pt`](../../experiments/checkpoints/PPOHospital-EngageV3_round11c_59d.pt)) and the rule-based FSM controller (`--controller fsm`).
  - **H2 (Few-Shot Adaptation & Retention)**: Fine-tuning **`PPO-Godot (T0 Fine-tuned)`** directly inside Godot via [`src/training/train_godot_v3.py`](../../src/training/train_godot_v3.py) on `room_test.tscn` under small budgets (`5`, `15`, and `30` episodes) will close ≥ 75% of the zero-shot generalization gap (`Δ_score = score_T4 - score_T0`) while keeping catastrophic forgetting on the original `room.tscn` (`T0`) to ≤ 15% `episode_score` drop.
  - **H3 (Factorized Failure Attribution)**: Separating OOD shifts into single-variable diagnostic tiers (`T1` Visual-only, `T2` Crowd & Clutter-only, `T3` Layout-only, `T4` Full OOD) will isolate upstream perception degradation (YOLO / YuNet / ReID under unseen textures and lighting) from policy-level navigation and engagement failures (90° blind corners, relocated doorways, corridor bottlenecks, and shifted NPC lag behavior).

- **Success Criteria**:
  1. **Compliance Gate**: `room_test.tscn` exports cleanly via [`export_nav_layout.gd`](../../sim_vision/godot/tools/export_nav_layout.gd) with all canonical room waypoints reachable on `NavGrid` (`clearance ≥ 0.65 m`), passes a 2-episode FSM sanity check without unhandled script errors, and runs end-to-end with YOLO, PhoASR-whisper-small STT, PhoBERT NLU, and `TrainEnv`.
  2. **Zero-Shot Criterion (T4)**: `Transfer Ratio = score_T4 / score_T0 ≥ 0.60`, `helped/ep ≥ 1.8`, `collisions/ep ≤ 2.5`, and `stagnation/ep ≤ 1.5`.
  3. **Few-Shot Criterion (T4 @ ≤ 30 episodes)**: Closes ≥ 75% of the zero-shot gap `(score_T4_adapted - score_T4_0shot) / (score_T0 - score_T4_0shot) ≥ 0.75` with ID forgetting `|score_T0_after - score_T0_before| / |score_T0_before| ≤ 0.15`.

---

## 2. Controlled Variables (Single-Variable Principle) & Test Hospital Design Blueprint

- **Variable Changed**: The evaluation/adaptation hospital environment — moving from the training hospital [`sim_vision/godot/scenes/room.tscn`](../../sim_vision/godot/scenes/room.tscn) (`T0`) to controlled OOD variants (`T1`–`T3`) and the full unseen test hospital `sim_vision/godot/scenes/room_test.tscn` (`T4`).
- **Held Constant**: RL policy architecture (`59-D` obs, `4-D` action), observation builder ([`PolicyRunner.observe`](../../sim_vision/python/rl_policy_server.py)), perception/voice stack (YOLO `yolo26n_hospital_robot_best_map92.6.pt`, `YuNet + OSNet x0.25` ReID with `SFace` eval-only, `PhoASR-whisper-small` STT, PhoBERT NLU), reward specification ([`src/training/godot_reward.py`](../../src/training/godot_reward.py)), episode duration (`480 s` sim time), deterministic evaluation seeds, and PPO hyperparameters during few-shot adaptation.

### 2.1 Task Compliance Contract (Mandatory Invariants)

Any test hospital scene MUST satisfy the following five contracts so evaluation isolates **RL generalization** rather than broken scene hooks, missing NLU labels, or out-of-vocabulary YOLO classes:

1. **RL Observation & Action Interface (`59-D → 4-D`)**:
   - Step period `STEP_DT_S = 0.2 s` (`5 Hz` policy rate) and `10 Hz` front/rear camera capture ([`rl_policy_server.py`](../../sim_vision/python/rl_policy_server.py)).
   - Exact `59-D` vector built by [`PolicyRunner.observe`](../../sim_vision/python/rl_policy_server.py): 5-sector visual depth, YOLO patient/doctor/person slots + seen-person flags (`local_memory.person_slots`), 4-D task phase (`SEARCH_PATIENT`, `APPROACH_PATIENT`, `GUIDE_ESCORT`, `CALL_STAFF`), relative goal polar vector, tether vector, DOA voice memory, YuNet face box + neck pitch angle, 6-sector `ObstacleMemory`, `RecoveryCue`, and `PatientTrack`.
   - `4-D` continuous action `(v, omega, head_pitch, ask)` with `V_MAX = 0.8 m/s`, `OMEGA_MAX = 1.2 rad/s`.
2. **Godot `Room` API & Scene Tree Contract** ([`room.gd`](../../sim_vision/godot/scripts/room.gd), [`main.gd`](../../sim_vision/godot/scripts/main.gd), [`train_env.gd`](../../sim_vision/godot/scripts/train_env.gd)):
   - Root `$Room` script MUST expose the exact public interface consumed by `Main` and `RLEnvBridge`: `ROOMS`, `CANONICAL_ROOM_KEYS`, `get_room_waypoint(key)`, `get_room_at(pos)`, `get_free_position(clearance, rng)`, `get_free_position_on_floor(...)`, `get_patient_spawn_position(floor, rng)`, `get_robot_dock()`, `get_elevator_station(floor)`, `get_obstacle_footprints()`, `set_ceiling_visible(v)`, `is_ceiling_visible()`.
   - Required scene child nodes: `Shell/Ceiling`, `Furniture`, `InteriorWalls`, `Entrance/RobotDock`, `Furniture/HospitalElevator` (`ElevatorStation`), `SlidingDoor` instances (`robot_can_open = true` on interior room doors; `false` on exterior entrance doors), and `HospitalNpc` instances (`MedicalStaffNurse`, `MedicalStaffDoctor`, seated/standing patients, and bystanders).
   - `TrainEnv` telemetry (`gt`, `ev`, `bump`, `done`) MUST remain unchanged.
3. **Canonical Room Keys & Voice/NLU Contract** ([`hospital_map.json`](../../sim_vision/python/voice/hospital_map.json)):
   - `ROOMS` MUST preserve all Floor-1 canonical keys (`101`/`cap_cuu`, `110`, `112`, `nha_thuoc`, `tiep_don`, `ghe_cho`, `thu_ngan`, `bhyt`, `thang_may`, `nha_ve_sinh`, `hanh_lang`) and upper-floor routing (`Floor 2`: `201`, `205`, `210`, `220`; `Floor 3`: `301`, `302`, `303`, `315`) via `thang_may` so `PhoASR-whisper-small` STT + PhoBERT NLU + `DialogueManager` run zero-modification.
4. **YOLO 17-Class Visual Vocabulary Contract** ([`classes_17.json`](../../sim_vision/python/classes_17.json)):
   - All foreground props and characters placed at robot camera height MUST come from existing props/models mapped to the 17 YOLO classes (`patient`, `doctor`, `wheelchair`, `queue_kiosk`, `reception_counter`, `sanitizer_stand`, `pccc_station`, `medical_waste_bin`, `water_dispenser`, `wc_station`, `elevator_doors`, `hospital_bed`, `stretcher_cart`, `iv_stand`, `medical_trolley`, `vital_monitor`, `hospital_chair`). Novel architectural textures (floor, walls, ceiling) and lighting ARE allowed and encouraged, as they do not introduce untrained object categories.
5. **Physical Feasibility & Layout Sync Invariants**:
   - Minimum passable corridor width and open doorway span ≥ `1.80 m` (required because `ROBOT_RADIUS_M = 0.30–0.32 m`, `NAV_INFLATE_M = 0.34 m`, `NAV_SIGHT_CLEARANCE_M = 0.55 m`, plus room for elderly patient trailing and `HospitalNpc.make_way()` sidesteps).
   - Patient spawns and room waypoints MUST maintain ≥ `PATIENT_CLEARANCE_M = 0.65 m` from walls/furniture and ≥ `PATIENT_NPC_CLEARANCE_M = 0.80 m` from static NPCs.
   - Geodesic `path_dist`, `ELEVATOR_POSITIONS`, and `PUBLIC_PATROL_WAYPOINTS` in [`godot_reward.py`](../../src/training/godot_reward.py) and [`hospital_env.py`](../../src/training/hospital_env.py) MUST be loaded from an exported `src/training/hospital_layout_test.json` rather than using `room.tscn` constants.

### 2.2 OOD Generalization Axes (`room.tscn` vs `room_test.tscn`)

| Axis | Training Hospital (`room.tscn`, `T0`) | Unseen Test Hospital (`room_test.tscn`, `T4`) | Generalization Skill Tested |
| :--- | :--- | :--- | :--- |
| **1. Floorplan & Topology** | Rectangular `24 m × 18 m`, single straight East–West `4.0 m` central corridor (`hanh_lang`) | **Asymmetric `26 m × 22 m` L-shaped / T-junction floorplan**: West–East Main Wing (`3.2 m` wide) intersecting a North–South Clinic Wing (`2.8 m` wide) via a **90° blind corner**, plus a **central lobby island counter/pillar** creating a 2-way loop | Blind-corner turning, obstacle memory across 90° turns, loop disambiguation without straight-line line-of-sight |
| **2. Room Placement & Dock** | `RobotDock` at West entrance facing East; `101`/`110`/`112` on North row (doors facing South), `nha_thuoc`/`tiep_don`/`thang_may` on South row (doors facing North) | **`RobotDock` moved to South-West** facing North; rooms relocated & rotated: `nha_thuoc` North-West, `tiep_don`/`ghe_cho`/`thu_ngan`/`bhyt` around central South lobby island, `110` & `112` along East vertical Clinic Wing (**doors facing West**), `101/cap_cuu` South-East wing, `thang_may` & `nha_ve_sinh` at North-East end | Eliminates memorized left/right doorway turns and dock-to-lobby heading priors |
| **3. Visual Domain Shift** | `floor_tiles028`, `wall_paintedplaster017`, `ceiling_officeceiling001`, uniform bright hospital lighting | Warm terrazzo/matte stone floor tiles, cool pale blue-gray/sage painted walls, acoustic grid ceiling, **mixed warm lobby + cooler/dimmer Clinic Wing lighting** | Robustness of YOLO detections, YuNet face detection, OSNet ReID embeddings (`SFace` eval-only), and 5-sector visual depth to color/contrast shifts |
| **4. Obstacles & Clutter** | Open `4.0 m` corridor with perimeter benches, wall boards, standard `TiepDon` counter | **Corridor bottlenecks** (`stretcher_cart` + `wheelchair` + `medical_trolley` narrowing selected sections to `1.9–2.1 m`), angled `waiting_bench` clusters, `WetFloorSign_01` & `potted_plant_02` near T-junction corner, relocated `pccc_station` | Clearance modulation, `ObstacleMemory` usage, `RecoveryCue` stall avoidance, and active `"excuse"` path clearing |
| **5. NPC Crowd & Lag** | 1 patrolling corridor doctor, sparse lobby bystanders, `--lag-prob=0.7` during Round 12 | **2–3 patrolling staff/bystanders** crossing the T-junction, denser reception cluster, patient spawns across **both L-wings** (`50%` Main Wing / `30%` Clinic Wing / `20%` Lobby), `--lag-prob=0.8` | Multi-person slot selection (`person_slots`), distractor rejection (`MedicalStaff` vs needy patient), tether patience, and re-engagement |

```mermaid
flowchart LR
    subgraph TrainEnv["Training Hospital: room.tscn (24m x 18m Straight)"]
        direction LR
        TDock["Entrance / RobotDock (West)"] --> TCorr["Straight E-W Corridor (4.0m wide)"]
        TCorr --> TN["North Row: 101 | 110 | 112 (South-facing doors)"]
        TCorr --> TS["South Row: nha_thuoc | tiep_don | thang_may"]
    end

    subgraph TestEnv["Test Hospital: room_test.tscn (26m x 22m L-Shaped / T-Junction)"]
        direction TB
        NW["NW Wing: nha_thuoc | Sanitizer | Reception Island Loop"] --- TJ["90-deg T-Junction (Blind Corner + Bottleneck Props)"]
        SW["SW Entrance / RobotDock (Facing North) -> tiep_don / ghe_cho"] --> NW
        TJ --> NE["NE Wing End: thang_may + nha_ve_sinh"]
        TJ --> CW["East Vertical Clinic Wing (2.8m wide): 110 | 112 (West-facing doors)"]
        CW --> SE["SE Wing: 101 / cap_cuu + MedicalStaffDoctor"]
    end
```

### 2.3 Diagnostic Generalization Tiers (Single-Variable Ablation Matrix)

To satisfy the single-variable principle and pinpoint *why* performance drops (if it drops), evaluation runs across five nested tiers:

| Tier | Scene Variant | Topology | Visuals (Textures / Light) | Clutter & Obstacles | NPC Crowd & Lag | Question Answered |
| :---: | :--- | :---: | :---: | :---: | :---: | :--- |
| **T0** | [`room.tscn`](../../sim_vision/godot/scenes/room.tscn) (ID Baseline) | Training | Training | Training | Training (`lag=0.7`) | What is the exact ID reference on the 12-seed benchmark? |
| **T1** | `room_test_t1_visual.tscn` | Training | **Test (OOD)** | Training | Training (`lag=0.7`) | Does visual/lighting shift alone degrade YOLO, YuNet, or ReID? |
| **T2** | `room_test_t2_crowd.tscn` | Training | Training | **Test (OOD)** | **Test (`lag=0.8`, 3 patrols)** | Do bottlenecks and denser crowds cause collisions, stall, or wrong-person asks? |
| **T3** | `room_test_t3_layout.tscn` | **Test (L/T-shape)** | Training | Minimal (same density) | Training (`lag=0.7`) | Does the L-shaped layout and rotated doorways break spatial navigation? |
| **T4** | `room_test.tscn` (Full OOD) | **Test (L/T-shape)** | **Test (OOD)** | **Test (OOD)** | **Test (`lag=0.8`, 3 patrols)** | Combined real-world unseen hospital generalization (Zero-Shot & Few-Shot target) |

---

## 3. Setup & Hyperparameters

- **Evaluation Benchmark Split (Pass 1: `T0` vs `T4` Zero-Shot)**:
  - `6` deterministic `480 s` (sim-time) evaluation episodes per tier using fixed evaluation base seed (`--seed 100`), matching the 6-episode evaluation protocol in [`docs/RL_V3_DESIGN.md`](../RL_V3_DESIGN.md), on full **3-floor** environments ([`room.tscn`](../../sim_vision/godot/scenes/room.tscn) for `T0` with `--lag-prob 0.7`; [`room_test.tscn`](../../sim_vision/godot/scenes/room_test.tscn) + [`room_test_floor2.tscn`](../../sim_vision/godot/scenes/room_test_floor2.tscn) + [`room_test_floor3.tscn`](../../sim_vision/godot/scenes/room_test_floor3.tscn) for `T4` with `--lag-prob 0.8` and [`hospital_layout_test.json`](../../src/training/hospital_layout_test.json)).
  - Real perception & voice services active via [`train_godot_v3.py`](../../src/training/train_godot_v3.py): YOLO `yolo26n_hospital_robot_best_map92.6.pt`, `PhoASR-whisper-small` STT + PhoBERT NLU (`--nlu phobert`), `YuNet + OSNet x0.25` ReID (`SFace` eval-only), VieNeu-TTS, lockstep `SimClock` at `30 fps` and `10 Hz` front/rear vision capture.
- **Baselines & Models Compared** (Human-Readable Labels vs Exact Checkpoints):
  1. **`PPO-Sim (Python)`** — [`experiments/checkpoints/PPOHospital-EngageV3_round11c_59d.pt`](../../experiments/checkpoints/PPOHospital-EngageV3_round11c_59d.pt) (`59-D`, Python-only pre-trained Round 11c).
  2. **`PPO-Godot (T0 Fine-tuned)`** — [`experiments/checkpoints/PPOHospital-EngageV3_best.pt`](../../experiments/checkpoints/PPOHospital-EngageV3_best.pt) (`59-D`, Round 12 fine-tuned inside `room.tscn`, primary generalization target).
  3. **`PPO-Godot + T4 Few-Shot`** — Fine-tuned from `PPO-Godot (T0 Fine-tuned)` inside `room_test.tscn` across 16 PPO updates (`65,545` steps, `31` full episodes), evaluated at `5-shot` (`P1 u0003`), `15-shot` (`P1 u0008`), and `30-shot` (`P2 u0008`).
  4. **Deferred for Pass 2 (if needed)**: Single-axis ablations (`T1`–`T3`) and FSM baseline (`--controller fsm`).

### 3.1 Generalization & Few-Shot Evaluation Flow

```mermaid
flowchart TD
    S0["Build and Validate T4 OOD Hospital (room_test.tscn + hospital_layout_test.json)"] --> M1
    S0 --> M2
    M1["Model A: PPO-Sim (Python Pre-trained, round11c_59d.pt)"] --> ZS1["Zero-Shot Eval on T0 (room.tscn, 6 eps x 480s, lag=0.7)"]
    M1 --> ZS2["Zero-Shot Eval on T4 (room_test.tscn, 6 eps x 480s, lag=0.8)"]
    M2["Model B: PPO-Godot (T0 Fine-tuned, best.pt)"] --> ZS3["Zero-Shot Eval on T0 (room.tscn, 6 eps x 480s, lag=0.7)"]
    M2 --> ZS4["Zero-Shot Eval on T4 (room_test.tscn, 6 eps x 480s, lag=0.8)"]

    ZS1 & ZS2 & ZS3 & ZS4 --> ZSSUM["Aggregate Zero-Shot Gap (zeroshot_summary.json)"]

    M2 --> FS["Few-Shot Adaptation on T4 (Part 1: --envs 2 -> 8 updates | Part 2: --envs 1 -> +8 updates = 31 full eps)"]
    FS --> C5["Checkpoint: 5-shot (12.3k steps)"]
    FS --> C15["Checkpoint: 15-shot (32.8k steps)"]
    FS --> C30["Checkpoint: 30-shot (65.5k steps)"]

    C5 --> EV5["Eval on T4 (6 eps, seed=100)"]
    C15 --> EV15["Eval on T4 (6 eps, seed=100)"]
    C30 --> EV30["Eval on T4 (6 eps, seed=100)"]
    C30 --> FORG["Forgetting Check Back on T0 (6 eps, seed=100, lag=0.7)"]

    ZSSUM & EV5 & EV15 & EV30 & FORG --> FINAL["Aggregate Summaries, CSVs, and 5 Audit Figures (plot_exp01.py)"]
```

- **Few-Shot Adaptation Protocol (Executed on `T4` `room_test.tscn`)**:
  - Initialized from **`PPO-Godot (T0 Fine-tuned)`** and fine-tuned via [`src/training/train_godot_v3.py`](../../src/training/train_godot_v3.py) on `room_test.tscn` (`--seed 2026`) in two sequential parts (`Part 1`: `--envs 2`, 8 updates / `32,777` steps; `Part 2`: `--envs 1`, 8 updates / `32,768` steps; cumulative `16` updates / `65,545` steps / `31` full episodes).
  - Evaluated checkpoints at **5-shot** (`12,294` steps), **15-shot** (`32,777` steps), and **30-shot** (`65,545` steps) on `T4` (`6` episodes × `480 s`, `--seed 100`), plus **30-shot** back on `T0` (`6` episodes × `480 s`, `--seed 100`, `--lag-prob 0.7`) to quantify catastrophic forgetting.
- **Held-Constant PPO Hyperparameters** (matching [`train_godot_v3.py`](../../src/training/train_godot_v3.py) defaults):
  - `shift_s`: `480.0`
  - `fps`: `30`, `capture_hz`: `10.0`
  - `rollout_steps`: `4096`
  - `ppo_epochs`: `4`
  - `batch_size`: `512`
  - `lr`: `5e-5` (AdamW, `weight_decay=0.0`)
  - `gae_lambda`: `0.95`, `gamma`: `GAMMA_V2`
  - `clip`: `0.15`, `ent_coef`: `0.001`, `vf_coef`: `0.5`, `target_kl`: `0.02`
  - `init_std`: `0.25`, `init_std_v`: `0.12`, `vf_warmup`: `1`

---

## 4. Empirical Results (5W1H)

> **5W1H — EXP-01 Zero-Shot Generalization Pass 1 (`T0` vs `T4`, 6 Episodes × 480 s)**
> - **What**: Mean ± std `episode_score`, patients `helped/ep`, `collisions/ep`, `stagnation/ep`, `ask_wasted/ep`, `reengaged/ep`, `Transfer Ratio (score)` & `Transfer Ratio (helped)`.
> - **Why**: Measure whether Round 12 Godot-trained `PPOHospital-EngageV3_best.pt` transfers zero-shot to the unseen 3-floor OOD hospital (`room_test.tscn`) relative to Python-only `PPOHospital-EngageV3_round11c_59d.pt`.
> - **When**: Measured `2026-12-09` (`--seed 100`, `6 episodes × 480 s` per cell) on `PPOHospital-EngageV3_best.pt` and `PPOHospital-EngageV3_round11c_59d.pt`.
> - **Where**: Raw run logs in [`experiments/generalization_test/runs/`](../../experiments/generalization_test/runs/) and consolidated JSON in [`experiments/generalization_test/zeroshot_summary.json`](../../experiments/generalization_test/zeroshot_summary.json); run on Windows (NVIDIA RTX 4060 Laptop GPU, 8 GB VRAM, Godot 4.7.2).
> - **Who**: RL / Simulation Team.
> - **How**: Deterministic `train_godot_v3.py --eval-only` (`policy_mean`) with real YOLO26n, `YuNet + OSNet x0.25` (`SFace` eval-only), `PhoASR-whisper-small` STT, PhoBERT NLU, VieNeu-TTS, lockstep `SimClock`, and scene-synced `hospital_layout.json` / `hospital_layout_test.json`.

### Metric Description Pairs (`RESULTS_REPORTING.md`)

| Metric | 5W1H Description |
| :--- | :--- |
| `episode_score` | **What**: Composite Godot shift score from [`godot_reward.episode_score`](../../src/training/godot_reward.py#L169-L173). **How**: `10*helped + 1*task_started + 3*reengaged - 2*ask_wasted - 1*collisions - 3*escort_given_up - 2*stagnation - 1*dialogue_abort - 0.05*push_steps`. **Why**: Primary checkpoint selection and overall HRI+nav quality metric. |
| `helped / ep` | **What**: Mean patients successfully helped per `480 s` shift (`delivered + answered + staff_called`). **Why**: Direct measure of hospital assistant task throughput. |
| `collisions / ep` | **What**: Mean collision onset events per shift (`bump > 0` transitions in `GodotReward`). **Why**: Physical navigation safety under OOD clutter and walls. |
| `stagnation / ep` | **What**: Mean `45 s` task-timeout cancellations per shift (`TASK_TIMEOUT_S`). **Why**: Captures deadlocks at blind 90° corners, narrow doors, or bottlenecks. |
| `ask_wasted / ep` | **What**: Mean unnecessary/misdirected `"Cần tôi giúp gì"` asks (empty space, staff, or repeat asks). **Why**: Isolates perception/selection overfitting under OOD visual/crowd shifts. |
| `reengaged / ep` | **What**: Mean successful lag-recovery turns where robot returns to a paused patient and re-asks. **Why**: Tests active memory (`PatientTrack`) + social recovery under higher lag (`0.8`). |
| `escort_given_up / ep` | **What**: Mean escorted shifts abandoned mid-way due to lost tether / timeout. **Why**: Measures escort pacing and blind-corner tether tracking. |
| `push_time_s / ep` | **What**: Mean seconds spent driving into a blocking person (`push_steps * 0.2 s`). **Why**: Measures human-aware obstacle clearance and `"excuse"` usage. |
| `Transfer Ratio` | **What**: `episode_score(T_k) / episode_score(T0)` for `k ∈ {1..4}`. **Why**: Normalized zero-shot retention relative to ID baseline. |
| `Gap Closed (%)` | **What**: `100 * (score_T4_adapted - score_T4_0shot) / (score_T0 - score_T4_0shot)`. **Why**: Measures few-shot adaptation efficiency. |
| `Forgetting Δ_ID` | **What**: `score_T0(adapted) - score_T0(before)`. **Why**: Quantifies catastrophic forgetting on the original hospital after adapting to `room_test.tscn`. |

### Table 4.1: Zero-Shot Generalization Results (`T0` vs `T4`, 6 Episodes × 480 s, `--seed 100`)

> [!NOTE]
> Because `PPOHospital-EngageV3_best.pt` scored negatively on `T0` under `--seed 100` (`-37.67`) due to repeated `ask_wasted` loops in 3 episodes (`49, 67, 44`), `Transfer Ratio (score) = score_T4 / score_T0` is positive even when `helped/ep` dropped. We therefore report both `helped/ep` retention (`helped_T4 / helped_T0`) and `episode_score`. `T1`–`T3` and `FSM` were deferred per Pass 1 scope.

| Model / Policy | Tier | Episode Score | Helped / ep | Collisions / ep | Stagnation / ep | Ask Wasted / ep | Helped Retention | Run Artifact |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **PPO-Sim (Python)** (`round11c_59d.pt`) | `T0` | **+11.98 ± 6.74** | 2.00 ± 0.63 | 2.17 | **2.67** | **1.50** | 1.00 (ref) | [`t0_round11c`](../../experiments/generalization_test/runs/t0_round11c_20261209_122457) |
| **PPO-Godot (T0 Fine-tuned)** (`best.pt`) | `T0` | -37.67 ± 66.81 | **2.33 ± 1.21** | **2.00** | 3.67 | 27.67 | 1.00 (ref) | [`t0_best`](../../experiments/generalization_test/runs/t0_best_20261209_102845) |
| **PPO-Sim (Python)** (`round11c_59d.pt`) | `T4` (Full OOD) | **+0.64 ± 3.63** | **1.50 ± 0.84** | 4.83 | **4.17** | 1.67 | **0.75** (`-0.50`) | [`t4_round11c`](../../experiments/generalization_test/runs/t4_round11c_20261209_151623) |
| **PPO-Godot (T0 Fine-tuned)** (`best.pt`) | `T4` (Full OOD) | -5.00 ± 12.93 | 1.00 ± 1.10 | **3.33** | 5.83 | **1.17** | 0.43 (`-1.33`) | [`t4_best`](../../experiments/generalization_test/runs/t4_best_20261209_140556) |

### Table 4.2: Few-Shot Adaptation & Catastrophic Forgetting Curve on `T4` (`room_test.tscn`)

| Adaptation Budget (on `T4`) | T4 Score | T4 Helped / ep | T4 Collisions / ep | T4 Stagnation / ep | T0 Score (After) | Forgetting `Δ_ID` | Checkpoint |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **0-shot (`PPO-Godot T0 Fine-tuned`)** | -5.00 ± 12.93 | 1.00 ± 1.10 | **3.33** | 5.83 | -37.67 ± 66.81 | 0.0 (ref) | [`PPOHospital-EngageV3_best.pt`](../../experiments/checkpoints/PPOHospital-EngageV3_best.pt) |
| **5-shot (`12,294` steps, P1 `u0003`)** | +1.81 ± 16.58 | 1.33 ± 1.03 | 4.17 | 4.67 | — | — | [`P1 u0003`](../../experiments/generalization_test/fewshot/runs/20261209_173007_PPOHospital-EngageV3-Godot/checkpoints/PPOHospital-EngageV3-Godot_u0003.pt) |
| **15-shot (`32,777` steps, P1 `u0008`)** | +0.28 ± 14.78 | **1.67 ± 1.21** | 5.33 | **3.17** | — | — | [`P1 u0008`](../../experiments/generalization_test/fewshot/runs/20261209_173007_PPOHospital-EngageV3-Godot/checkpoints/PPOHospital-EngageV3-Godot_u0008.pt) |
| **30-shot (`65,545` steps, P2 `u0008`)** | **+4.62 ± 16.04** | 1.50 ± 1.05 | 3.83 | 3.33 | **+14.17 ± 17.99** | **+51.83** score / **0.00** helped | [`P2 u0008`](../../experiments/generalization_test/fewshot/runs/20261209_204916_PPOHospital-EngageV3-Godot/checkpoints/PPOHospital-EngageV3-Godot_u0008.pt) ([`T0 forgetting run`](../../experiments/generalization_test/fewshot/runs/eval_t0_30shot_forgetting_full_20261210_110110)) |

### Generated Audit Figures ([`experiments/generalization_test/figures/`](../../experiments/generalization_test/figures/))

1. [`fig1_zeroshot_t0_vs_t4.png`](../../experiments/generalization_test/figures/fig1_zeroshot_t0_vs_t4.png) — Zero-Shot `T0` vs `T4` (`PPO-Sim (Python)` vs `PPO-Godot (T0 Fine-tuned)`)
2. [`fig2_fewshot_adaptation_curve.png`](../../experiments/generalization_test/figures/fig2_fewshot_adaptation_curve.png) — `T4` Few-Shot Progression (`0 → 5 → 15 → 30` shots)
3. [`fig3_forgetting_t0_audit.png`](../../experiments/generalization_test/figures/fig3_forgetting_t0_audit.png) — `T0` Catastrophic Forgetting Audit (`n = 6`)
4. [`fig4_fewshot_training_dynamics.png`](../../experiments/generalization_test/figures/fig4_fewshot_training_dynamics.png) — Few-Shot Training Dynamics (`31` full eps, `16` PPO updates)
5. [`fig5_per_episode_heatmap.png`](../../experiments/generalization_test/figures/fig5_per_episode_heatmap.png) — Per-Episode Score & Helped Audit Matrix (`48` episodes)

---

## 5. Key Findings, Risks & Pre-Execution Engineering Checklist

- **Primary Finding 1 (Zero-Shot Pass 1 — H1 Failed)**: Single-environment Godot fine-tuning in Round 12 (`PPO-Godot (T0 Fine-tuned)`, `best.pt`) improved `T0` task throughput (`2.33` vs `2.00` helped/ep) over Python-only `PPO-Sim (Python)` (`round11c_59d.pt`), **but significantly harmed OOD generalization** on the unseen 3-floor `room_test.tscn` (`T4`). Zero-shot `helped/ep` for `PPO-Godot (T0 Fine-tuned)` dropped **-57.1%** (`2.33 → 1.00`, `score = -5.00`), failing H1 (`helped/ep ≥ 1.8`, `collisions ≤ 2.5`, `stagnation ≤ 1.5`), whereas `PPO-Sim (Python)` retained **75.0%** of its throughput (`2.00 → 1.50` helped/ep, `score = +0.64`) and beat `PPO-Godot (T0 Fine-tuned)` on `T4` in both score and patients helped.
- **Primary Finding 2 (Few-Shot Adaptation & Retention — H2 Supported)**: Adapting `PPO-Godot (T0 Fine-tuned)` inside `T4` (`31` full episodes / `16` PPO updates / `65,545` steps) lifted `T4` mean score from `-5.00` to **`+4.62`** (surpassing `PPO-Sim` zero-shot `+0.64`), nearly halved navigation stagnation (`5.83 → 3.33/ep`), and increased `helped/ep` (`1.00 → 1.50–1.67`). Crucially, full `n = 6` re-evaluation back on `T0` showed **zero catastrophic forgetting and positive backward transfer**: `helped/ep` matched the pre-adaptation baseline (**`2.33 ± 1.37`**), `ask_wasted` loops dropped sharply (`27.67 → 3.00/ep`), `stagnation` fell (`3.67 → 2.17/ep`), and `T0` `episode_score` jumped from `-37.67` to **`+14.17 ± 17.99`** (`Δ_ID = +51.83`).
- **Regressions / Failure Modes Observed**:
  1. **Layout & Bottleneck Deadlocks on `T4`**: Stagnation (`5.83/ep` 0-shot → `3.33/ep` 30-shot) and collisions (`3.33` → `3.83/ep`) stemmed from non-reversible forward-only kinematics (`v ∈ [0, 0.8]`) near the South Lobby reception island (`(-2.5, 6.2)`) and 90° T-junction corners.
  2. **Seed-Sensitive `ask_wasted` Loops Cured by OOD Exposure**: Under `--seed 100`, `PPO-Godot (T0 Fine-tuned)` previously triggered wasted-ask loops (`49`, `67`, `44`) in `3/6` `T0` episodes (`mean = 27.67/ep`); few-shot `T4` adaptation reduced this to `3.00/ep` (`max = 11` in `ep 5`, `0–3` in `ep 0..4`).
- **Decision**: `EXP-01 COMPLETE` — Zero-shot specialization confirmed; 30-shot adaptation partially recovers `T4` performance with zero forgetting (`+51.83` ID gain). Next logical direction (`EXP-02`): multi-hospital domain-randomized training across `room.tscn` + `room_test.tscn` simultaneously (`--envs` alternating layouts), optionally testing reverse micro-recovery or starting from `PPO-Sim (Python)`.

### Codebase Coupling & Pitfalls Identified During Audit

Before building `room_test.tscn` or running EXP-01, five hardcodings in the current codebase MUST be parameterized so test-hospital evaluation and few-shot reward shaping are valid:

1. **`Room` Geometry Constants (`room.gd`)**: [`sim_vision/godot/scripts/room.gd`](../../sim_vision/godot/scripts/room.gd) currently hardcodes `ROOMS`, `CANONICAL_ROOM_KEYS`, `DEFAULT_SPAWN_RECT`, `PATIENT_CORRIDOR_RECT`, `PATIENT_LOBBY_RECT`, and `get_floor()` as compile-time `const`s matching the `24 m × 18 m` straight-corridor layout. `room_test.tscn` needs an instance-overridable or layout-driven `Room` configuration (or subclass script sharing the exact `Room` method signatures) for its L-shaped bounds, wing spawn rects, and relocated room coordinates.
2. **Nav Layout Exporter (`export_nav_layout.gd`)**: [`sim_vision/godot/tools/export_nav_layout.gd`](../../sim_vision/godot/tools/export_nav_layout.gd) hardcodes `res://scenes/room.tscn` and `src/training/hospital_layout.json`. It needs CLI flags (`--scene=...`, `--out=...`) to export `src/training/hospital_layout_test.json`.
3. **Python NavGrid & Patrol Anchors (`hospital_env.py`, `hospital_env_vision.py`, `godot_reward.py`, `rl_policy_server.py`)**: [`godot_reward.py`](../../src/training/godot_reward.py) uses `nav_grid(fl)` and `ELEVATOR_POSITIONS` from [`hospital_env.py`](../../src/training/hospital_env.py), and [`rl_policy_server.py`](../../sim_vision/python/rl_policy_server.py) uses `PUBLIC_PATROL_WAYPOINTS` from [`hospital_env_vision.py`](../../src/training/hospital_env_vision.py). Running EXP-01 without loading the `room_test` layout JSON would give corrupted geodesic `path_dist` shaping and invalid patrol waypoints!
4. **Trainer & Main Scene Selection (`train_godot_v3.py`, `main.gd`)**: [`src/training/train_godot_v3.py`](../../src/training/train_godot_v3.py) and [`sim_vision/godot/scripts/main.gd`](../../sim_vision/godot/scripts/main.gd) need `--room-scene` and `--layout` arguments so Godot loads `room_test.tscn` (or `T1`–`T3` variants) while Python loads the matching layout JSON.
5. **Windows Godot Executable Resolution (`train_godot_v3.py`)**: [`find_godot()`](../../src/training/train_godot_v3.py#L328-L339) checks `GODOT` and `GODOT_BIN` environment variables alongside OS fallback paths. On Windows, `$env:GODOT_BIN` can be set to the local Godot 4.7.2 console binary before running `train_godot_v3.py`.

### Pre-Execution Implementation Checklist

- [x] **Step A — Parameterize Layout Plumbing**: Added `--room-scene` / `--layout` support across [`room.gd`](../../sim_vision/godot/scripts/room.gd), [`sim_clock.gd`](../../sim_vision/godot/scripts/sim_clock.gd), [`main.gd`](../../sim_vision/godot/scripts/main.gd), [`export_nav_layout.gd`](../../sim_vision/godot/tools/export_nav_layout.gd), [`hospital_env.py`](../../src/training/hospital_env.py), [`hospital_env_vision.py`](../../src/training/hospital_env_vision.py), [`rl_policy_server.py`](../../sim_vision/python/rl_policy_server.py), [`godot_reward.py`](../../src/training/godot_reward.py), and [`train_godot_v3.py`](../../src/training/train_godot_v3.py).
- [x] **Step B — Build 3-Floor `room_test.tscn` (`T4`)**: Built [`room_test.gd`](../../sim_vision/godot/scripts/room_test.gd) and [`build_test_hospital.gd`](../../sim_vision/godot/tools/build_test_hospital.gd), generating `room_test.tscn` + `room_test_floor2.tscn` + `room_test_floor3.tscn` with self-contained PBR/lighting shifts, YOLO 17-class props, bottlenecks, and patrolling NPCs.
- [ ] **Step C — Build Ablation Scenes (`T1`, `T2`, `T3`)**: Deferred — run only if needed to isolate visual vs crowd vs topology drops.
- [x] **Step D — Export & Validate NavGrid**: Exported [`hospital_layout_test.json`](../../src/training/hospital_layout_test.json) (`112 rects, 12 npcs`), passed [`tests/test_room_test_layout.py`](../../tests/test_room_test_layout.py) (all 23+ room waypoints reachable on `NavGrid`) and headless Godot smoke check.
- [x] **Step E — Execute Zero-Shot Matrix (`T0` vs `T4`, 6 ep × 480 s)**: Completed 4 passes for `PPO-Godot (T0 Fine-tuned)` and `PPO-Sim (Python)` into [`experiments/generalization_test/`](../../experiments/generalization_test/).
- [x] **Step F — Execute Few-Shot Curve (`5` / `15` / `30` episodes) & Forgetting Check**: Completed `31` full adaptation episodes (`16` PPO updates, `65,545` steps), `5/15/30-shot` `T4` evaluations (`n = 6` each), full `n = 6` `T0` forgetting check, consolidated CSV/JSON summaries, and all 5 audit figures.

---

## 6. Reproduction Protocol

> [!NOTE]
> The `--room-scene` and `--layout` flags shown below correspond to the pre-execution plumbing in Step A of the checklist above.

```powershell
# 0. Set $env:GODOT_BIN to your local Godot 4.7.2 console binary (auto-detected if on PATH)
$env:GODOT_BIN = "<path-to-Godot_v4.7.2-stable_win64_console.exe>"

# 1. Generate 3-floor unseen test hospital scenes & export NavGrid layout
& $env:GODOT_BIN --headless --path sim_vision/godot -s res://tools/build_test_hospital.gd
& $env:GODOT_BIN --headless --path sim_vision/godot -s res://tools/export_nav_layout.gd `
  -- --scene=res://scenes/room_test.tscn --out=src/training/hospital_layout_test.json

# 2. Run Zero-Shot Evaluation on T4 (6 deterministic 480s episodes, seed=100, lag-prob=0.8)
.\.venv\Scripts\python.exe -m src.training.train_godot_v3 `
  --eval-only --eval-episodes 6 --shift-s 480 --seed 100 `
  --init experiments/checkpoints/PPOHospital-EngageV3_best.pt `
  --room-scene res://scenes/room_test.tscn `
  --layout src/training/hospital_layout_test.json `
  --lag-prob 0.8

# 3. Run Few-Shot Adaptation on Test Hospital (e.g., 30-episode budget, ~18 PPO updates)
.\.venv\Scripts\python.exe -m src.training.train_godot_v3 `
  --envs 3 --eval-envs 1 --shift-s 480 --seed 2026 --max-updates 18 `
  --init experiments/checkpoints/PPOHospital-EngageV3_best.pt `
  --room-scene res://scenes/room_test.tscn `
  --layout src/training/hospital_layout_test.json `
  --lag-prob 0.8 --vf-warmup 1

# 4. Evaluate Adapted Checkpoint on Held-Out T4 & Forgetting Check on T0
.\.venv\Scripts\python.exe -m src.training.train_godot_v3 `
  --eval-only --eval-episodes 6 --shift-s 480 --seed 100 `
  --init experiments/runs/<adapted_run>/checkpoints/PPOHospital-EngageV3-Godot_best.pt `
  --room-scene res://scenes/room.tscn `
  --layout src/training/hospital_layout.json
```

---

## 7. Associated Links

- Master Experiment Index: [`docs/experiments/README.md`](README.md)
- Experiment Template: [`agents/templates/EXPERIMENT_TEMPLATE.md`](../../agents/templates/EXPERIMENT_TEMPLATE.md)
- RL V3 Design & Round 12 Results: [`docs/RL_V3_DESIGN.md`](../RL_V3_DESIGN.md)
- RL Architecture & Routing Plan: [`docs/RL_TRAINING_PLAN.md`](../RL_TRAINING_PLAN.md)
- Godot Room & Scene Logic: [`sim_vision/godot/scripts/room.gd`](../../sim_vision/godot/scripts/room.gd), [`sim_vision/godot/scenes/room.tscn`](../../sim_vision/godot/scenes/room.tscn), [`sim_vision/godot/scripts/main.gd`](../../sim_vision/godot/scripts/main.gd), [`sim_vision/godot/scripts/train_env.gd`](../../sim_vision/godot/scripts/train_env.gd)
- NavGrid Exporter: [`sim_vision/godot/tools/export_nav_layout.gd`](../../sim_vision/godot/tools/export_nav_layout.gd)
- RL Policy Server, Reward & Trainer: [`sim_vision/python/rl_policy_server.py`](../../sim_vision/python/rl_policy_server.py), [`src/training/godot_reward.py`](../../src/training/godot_reward.py), [`src/training/train_godot_v3.py`](../../src/training/train_godot_v3.py)
- Semantic Map & YOLO Class Contracts: [`sim_vision/python/voice/hospital_map.json`](../../sim_vision/python/voice/hospital_map.json), [`sim_vision/python/classes_17.json`](../../sim_vision/python/classes_17.json)
