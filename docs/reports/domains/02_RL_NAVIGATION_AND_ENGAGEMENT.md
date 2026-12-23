# Domain Defense Report 02 — Reinforcement Learning Navigation & Patient Engagement

- **Motivation/Background**: Navigating a busy multi-floor hospital, approaching seated patients without false triggers, avoiding doctors and furniture without 360° LiDAR, and autonomously guiding/re-engaging lagging patients requires a tight perception-action loop. Across 4 major architectural generations and 12 Engage V3 rounds plus OOD generalization testing (`EXP-01`), every design assumption was pressure-tested.
- **Purpose**: Provide a complete, supervisor-ready defense dossier covering the **RL Navigation & Engagement (`59-D` Engage V3 PPO)** subsystem from Phase-1 31-D LiDAR through Pure-Vision V2, Engage V3 (`round11c_59d`), Round-12 Godot direct training (`PPOHospital-EngageV3_best.pt`), and unseen-hospital `EXP-01` generalization/few-shot experiments.
- **Overview Pipeline**: Synthesizes codebase ground truth ([`ppo_agent.py`](../../../src/models/ppo_agent.py), [`hospital_env_engage_v3.py`](../../../src/training/hospital_env_engage_v3.py), [`local_memory.py`](../../../src/training/local_memory.py), [`train_godot_v3.py`](../../../src/training/train_godot_v3.py), [`godot_reward.py`](../../../src/training/godot_reward.py), [`rl_policy_server.py`](../../../sim_vision/python/rl_policy_server.py)), design logs ([`RL_V3_DESIGN.md`](../../RL_V3_DESIGN.md)), bug reports, and benchmark artifacts ([`experiments/results/`](../../../experiments/results/README.md), [`experiments/generalization_test/`](../../../experiments/generalization_test/)).
- **Detailed Plan**: §1 Executive Summary; §2 Chronological Evolution; §3 Architecture & Design Rationale; §4 Formal MDP Specification & Training Setup; §5 Quantitative Results Across All Eras & EXP-01; §6 Key Bugs & Lessons Learned; §7 Supervisor Q&A; §8 Limitations & Improvement Roadmap; §9 Complete Source Index.
- **References**: [`README.md`](../README.md), [`../RL_V3_DESIGN.md`](../../RL_V3_DESIGN.md), [`../RL_TRAINING_PLAN.md`](../../RL_TRAINING_PLAN.md), [`../experiments/EXP_01_RL_GENERALIZATION_TEST_HOSPITAL.md`](../../experiments/EXP_01_RL_GENERALIZATION_TEST_HOSPITAL.md), [`../bugs/BUG_01_PATIENT_ENGAGEMENT_AND_5M_FALSE_ARRIVAL.md`](../../bugs/BUG_01_PATIENT_ENGAGEMENT_AND_5M_FALSE_ARRIVAL.md), [`../bugs/20261103_pure_vision_multi_patient_reward_and_standup_bugs.md`](../../bugs/20261103_pure_vision_multi_patient_reward_and_standup_bugs.md).
- **Created**: 2026-12-10T20:10:00+07:00
- **Last Updated**: 2026-12-10T20:10:00+07:00

---

[STATUS: ACTIVE]

## Table of Contents

- [1. Executive Summary & System Role](#1-executive-summary--system-role)
- [2. Chronological Evolution](#2-chronological-evolution)
- [3. Architecture & Design Rationale](#3-architecture--design-rationale)
- [4. Formal MDP Specification & Training Setup](#4-formal-mdp-specification--training-setup)
- [5. Quantitative Results Across All Eras & EXP-01](#5-quantitative-results-across-all-eras--exp-01)
- [6. Key Bugs & Lessons Learned](#6-key-bugs--lessons-learned)
- [7. Supervisor Q&A (Defense Preparation)](#7-supervisor-qa-defense-preparation)
- [8. Limitations & Improvement Roadmap](#8-limitations--improvement-roadmap)
- [9. Complete Source Index](#9-complete-source-index)

---

## 1. Executive Summary & System Role

The RL policy ([`rl_policy_server.py`](../../../sim_vision/python/rl_policy_server.py), `ws://127.0.0.1:8768`, `5 Hz` control rate) acts as the continuous locomotion, active-vision (camera neck pitch), and social engagement brain of **Robo-helper-in-Hospital**:

1. **Zero-LiDAR Hardware-Realistic Perception:** Dropped the original `17-ray / 200° / 6.0 m` 2D LiDAR in favor of **5-sector front-camera depth** (`15` rays spanning `86.4°` HFOV, `4.0 m` range) paired with `YOLO26n` boxes, `YuNet` face detections, `OSNet x0.25` tether tracking, and short-horizon `local_memory.py` (`ObstacleMemory` + `RecoveryCue` + `PatientTrack`).
2. **End-to-End Learned HRI & Navigation (`59-D → 4-D`):** Controls forward velocity $v \in [0, 0.8]\,\text{m/s}$, angular velocity $\omega \in [-1.2, 1.2]\,\text{rad/s}$, head tilt (`-15°..+30°`), and context-dependent speech initiation (`ask > 0.5`: approach / `"excuse me"` / re-engage lagging patient).
3. **Two-Stage Sim → Godot 3D Pipeline & OOD Resilience:**
   - **Round 12 Direct Godot Lockstep Fine-Tuning** lifted Godot shift score from **`+0.4`** (`round11c_59d.pt`, Python-only) to **`+25.9`** (`PPOHospital-EngageV3_best.pt`, `2.83` helped/shift, `1.00` stagnation, `1.33` collisions).
   - **EXP-01 Unseen Hospital Generalization ([`EXP_01_RL_GENERALIZATION_TEST_HOSPITAL.md`](../../experiments/EXP_01_RL_GENERALIZATION_TEST_HOSPITAL.md)):** Revealed single-layout specialization (`PPO-Godot` lost `-57.1%` throughput zero-shot on unseen 3-floor `room_test.tscn` vs `75%` retention for `PPO-Sim`), and proved **`30-shot` (`65.5k` steps)** on `T4` recovers score (`-5.00 → +4.62`) while **eliminating `T0` wasted-ask loops (`27.67 → 3.00/ep`, `+51.83` positive backward transfer)** with zero catastrophic forgetting.

---

## 2. Chronological Evolution

| Generation / Era | Date / Commits | Obs / Act | Sensor & Core Architectural Leap | Status |
| :--- | :--- | :---: | :--- | :--- |
| **Phase 1: Legacy LiDAR** | `2026-10-23` ([`RL_TRAINING_PLAN.md`](../../RL_TRAINING_PLAN.md)) | `31-D` / `2-D` | `17-ray 200°` LiDAR (`6.0 m`), single floor (`24 m × 18 m`), `180 s` shift, hardcoded HRI rules. | Superseded |
| **Hybrid 37-D & 3-Floor** | `2026-10-27–30` (`0955ad2`, `5fa7c89`, `46ff242`) | `37-D` / `2-D` | Extended hospital to 3 floors (`Floor 1`, `Floor 2 +50m`, `Floor 3 +100m`) + `4-D` door features. | Superseded |
| **Pure-Vision V1** | `2026-11-01–06` (`4f7bb45`..`643eeba`) | `29-D` / `2-D` | Eliminated LiDAR; introduced 5-sector camera depth + pinhole YOLO `patient`/`doctor` channels. | Superseded |
| **Pure-Vision V2** | `2026-11-09–11` (`c01249f`, `4765614`, `fe221fc`) | `21-D` / `2-D` | Pruned redundant dims (`29-D → 21-D`), unclipped sparse rewards, `GAMMA_V2 = 0.995`, `9/9` live Godot escort. | Baseline (`--policy v2`) |
| **Engage V3 (Rounds 1–3)** | `2026-11-12` (`f22b271`..`1a523fc`) | `31-D` / `4-D` | Warm-started from V2; added `head_pitch` + `ask` actions, VAD/DOA, YuNet face box, `in_dialogue`. | Historical |
| **Engage V3 (Rounds 4–8)** | `2026-11-12` (`e164ac6`) | `32-D → 35-D` / `4-D` | Added `face_already_met` + odometry-rotated `remembered_voice_dir`; speaker-turn shaping (`R_TURN_TO_SPEAKER = 0.3`). | Historical |
| **Engage V3 (Round 9)** | `2026-11-13` (`e7c71e6`, `a9a386f`) | `45-D` / `4-D` | Shared `local_memory.py` (`ObstacleMemory` + `RecoveryCue` + largest person box), `"excuse me"` crowd ask, DAgger/BC drills. | Historical |
| **Engage V3 (Round 10)** | `2026-11-13–14` (`64db17b`, `2b50a0e`) | `45-D` / `4-D` | Autonomous lag-wait (`setup_lag_drill`, noisy ReID tether); removed Godot `EscortMonitor` hard-stop. | Historical |
| **Engage V3 (Round 11c)** | `2026-11-14` (`64db17b`) | **`59-D`** / `4-D` | Added `3` person slots (`known` flags) + `PatientTrack` (`[54..58]`) for autonomous return & re-engage (`+3.0`). | Python-Sim Best |
| **Round 12 Godot Direct** | `2026-11-14–16` (`cad02b8`, `e109591`) | **`59-D`** / `4-D` | Lockstep PPO directly in Godot 4.7.2 (`83` updates, `340k` steps, `6 h`) with real YOLO26n + STT + NLU + TTS. Update 52 → `best.pt`. | **Active (`--policy v3`)** |
| **EXP-01 Generalization** | `2026-12-09–10` (`73abe02`) | `59-D` / `4-D` | OOD 3-floor `room_test.tscn` (`26 m × 22 m`) Zero-shot (`T0` vs `T4`) + Few-shot (`5/15/30-shot`) + `T0` forgetting check. | Completed |

---

## 3. Architecture & Design Rationale

1. **Why Compact Structured State + 2-Layer MLP (`obs_dim → 128 → 128`, `Tanh`) Instead of End-to-End CNN:**
   - **Sample & Sim-to-Real Efficiency:** Raw RGB RL struggles with rendering textures, lighting, and `480×640` throughput inside lockstep Godot (`~300–400 steps/s` across 3 env instances vs millions of Atari frames). Extracting semantic `YOLO26n` detections, `YuNet` face geometry, `OSNet` tether status, and `5`-sector depth creates a **compact `59-D` bottleneck** that trains in hours (`8,192` or `4,096` steps/update) and bridges 2D Python pre-training to 3D Godot physics with identical semantics.
   - **Orthogonal Init & Bounded Continuous Actions:** [`PPOHospitalAgent`](../../../src/models/ppo_agent.py) uses two separate `128→128` Tanh MLPs (`gain=sqrt(2)` hidden, `gain=0.01` actor head with `tanh` squashing, state-independent `actor_logstd` clamped `[-2.5, 0.0]`). Warm-starting `ask` bias to `-2.0` (`tanh(-2) = -0.96`) prevents random vocal spam early in fine-tuning.
2. **Why 5-Sector Camera Depth (`86.4°`, `4.0 m`) Instead of `200°` LiDAR:**
   - Eliminates an expensive planar LiDAR sensor dependency in favor of an RGB-D / monocular depth footprint (`15` rays grouped into `5` sectors). Side/rear awareness (`86.4°..180°`) is recovered via odometry-updated short-term `ObstacleMemory` (`MEM_KEEP_S = 8.0 s`) in [`local_memory.py`](../../../src/training/local_memory.py) instead of omnidirectional rays. (Redundant Godot LiDAR raycasting in `robot.gd` was gated off in audit commit `025b523`.)
3. **Why Dual-Stage Training (2D Python Pre-Train + DAgger Drills → Godot 3D Lockstep PPO):**
   - Pure 2D Python sim runs `~10–50×` faster for mastering long-horizon multi-floor tasks (`700 s` shifts) and rare skills via `train_engage_v3_skills.py` (walk-up speakers, narrow doorway crowd passes, `5–18 s` patient stalls, return-to-patient drills).
   - Pure Python still misses 3D camera parallax, mesh collision friction, JPEG compression lag, and real `YOLO26n` / `YuNet` / `OSNet` dropouts — hence **Stage 2 (`train_godot_v3.py`, `:8770`)** freezes Godot's clock at `SimClock` (`5 Hz` policy, `10 Hz` vision) and runs real on-policy PPO against the full live AI stack.

```mermaid
flowchart TB
    subgraph S1["Stage 1: Fast 2D Python Pre-Training & Drills"]
        PYENV["hospital_env_engage_v3.py (700s shift)\n+ local_memory.py + pinhole/ray depth"]
        TEACH["Teacher + Skill Drills (train_engage_v3_skills.py)\nWalk-up | Exit Crowd | Patient Lag Recovery"]
        PYCKPT["PPOHospital-EngageV3_round11c_59d.pt\n(59-D -> 4-D)"]
        PYENV & TEACH --> PYCKPT
    end

    subgraph S2["Stage 2: Godot 4.7.2 Lockstep Direct PPO (:8770)"]
        GD["Godot 3-Floor Env (room.tscn / room_test.tscn)\nReal YOLO26n (:8781+) + YuNet/OSNet + Voice Stack"]
        REW["godot_reward.py + local_memory.py\n(Exact shared 59-D Obs Builder)"]
        TR["train_godot_v3.py\nAdamW lr=5e-5, rollout=4096, clip=0.15, KL<=0.02"]
        BEST["PPOHospital-EngageV3_best.pt (u52)"]
        PYCKPT -- "Warm-start weights" --> TR
        GD <--> REW <--> TR --> BEST
    end

    subgraph S3["Stage 3: Live Deployment & EXP-01 Eval"]
        POL["rl_policy_server.py (:8768)\nDisambiguates 21-D V2 / 31-D Legacy / 59-D V3"]
        BEST --> POL <--> GD
    end
```

---

## 4. Formal MDP Specification & Training Setup

### 4.1 Complete `59-D` Observation Vector (`hospital_env_engage_v3.py` / `rl_policy_server.py`)

| Indices | Dim | Feature Group | Definition & Normalization |
| :--- | :---: | :--- | :--- |
| `0..4` | `5` | **5-Sector Visual Depth** | `15` rays across `DEPTH_HFOV_RAD ≈ 86.4°` (`4.0 m`, 3 rays/sector) → `clip(1 - (min_d - R_robot) / (4.0 - R_robot), 0, 1)`. |
| `5..8` | `4` | **Target Patient Box** | `[seen, cx, h, conf]` from YOLO front camera. |
| `9..12` | `4` | **Task Phase One-Hot** | `[SEARCH_PATIENT, APPROACH_PATIENT, GUIDE_ESCORT, CALL_STAFF]`. |
| `13..15` | `3` | **Nav Goal Polar Vector** | `[path_dist / 25.0, sin(θ), cos(θ)]`; overridden with voice bearing during dialogue so turning to speaker reuses navigation turning. |
| `16..17` | `2` | **Kinematics** | `[v / V_MAX, omega / OMEGA_MAX]`. |
| `18..20` | `3` | **Escort Tether** | `[clip(last_seen_d / 5.0, 0, 1), patient_visible, clip(unseen_s / 5.0, 0, 1)]` (fused with rear camera via ReID). |
| `21..23` | `3` | **VAD + DOA** | `[voice_active, sin(bearing), cos(bearing)]` (`0,0` when silent). |
| `24..27` | `4` | **YuNet Face Box** | `[face_seen, cx ∈ [-0.5, 0.5], cy ∈ [-0.5, 0.5], face_h / img_h]`. |
| `28..31` | `4` | **Engagement State** | `[head_pitch ∈ [-1, 1], time_since_ask / 5.0, in_dialogue, face_already_met]`. |
| `32..34` | `3` | **Remembered Voice Dir** | Odometry-rotated `[sin, cos, age / 10.0]` (`VOICE_MEMORY_S = 10.0 s`). |
| `35..40` | `6` | **`ObstacleMemory`** | 6 out-of-FOV side/rear sectors (`[hfov/2, 90°, 135°, 180°]`), depth `<= 2.0 m` held `8.0 s` (reset on elevator jump `>= 3.0 m`). |
| `41` | `1` | **`RecoveryCue`** | Stall cue when `cmd_v > 0.15 m/s` & `|real_v| < 0.05 m/s` for `0.4 s` (`RECOVERY_S = 2.2 s`, sign = fixed turn direction). |
| `42..44` | `3` | **Person Slot 0** | Largest person detection `[seen, cx, h]`. |
| `45..53` | `9` | **Person Slots Extra** | `known0` + Slots 1–2 `[seen, cx, h, known]` (`N_PERSON_SLOTS = 3`). |
| `54..58` | `5` | **`PatientTrack`** | Escorted patient last-seen track `[valid, sin(b), cos(b), dist / 5.0, still_s / 20.0]` (`TRACK_KEEP_S = 120 s`, `STILL_NORM_S = 20 s`). |

### 4.2 Continuous Action Decoding (`act_dim = 4`) & Reward Design

- **Locomotion & Neck Pitch:** $v = \text{clip}((a_0 + 1) \cdot 0.5 \cdot 0.8,\ 0,\ 0.8)\,\text{m/s}$ (forward-only; `ESCORT_WALK_SPEED = 0.52 m/s`); $\omega = \text{clip}(a_1 \cdot 1.2,\ -1.2,\ 1.2)\,\text{rad/s}$; neck pitch `-15°..+30°` (`60°/s` slew).
- **Context-Aware `ask` (`a[3] > 0.5`, `3.0 s` cooldown):** (1) Idle/Approach: *"Cần tôi giúp gì không ạ?"* (`<= 2.5 m`); (2) Crowd ahead (`<= 1.5 m, ±40°`): *"Xin lỗi, anh chị cho tôi đi nhờ một chút ạ"*; (3) Paused patient (`<= 2.5 m`): *"Anh/chị đi tiếp được không ạ?"*.
- **Reward (`godot_reward.py`, clipped `[-20, +20]`):** `R_DELIVERED = +10.0`, `R_STAFF_CALLED = +10.0`, `R_REENGAGE = +3.0`, `R_TASK_STARTED = +2.0`, `R_ANSWERED = +2.0`, `R_SPOTTED = +0.5`, `R_LOBBY_RETURN = +0.5`, path shaping `K_PATH = 0.20/m` (`K_PATH_SEEK = 0.08/m`), penalized by `R_GIVEN_UP = -3.0`, `R_STAGNATION = -2.0`, `R_ASK_WASTED = -1.5`, `R_COLLISION = -1.0`, `R_DIALOGUE_ABORT = -1.0`, `R_PERSON_PUSH = -0.2/step`, `R_LEAVE_BEHIND = -0.15/step`, `R_STEP = -0.005`.
- **Composite Selection Metric:** `episode_score = 10*helped + 1*task_started + 3*reengaged - 2*ask_wasted - 1*collisions - 3*escort_given_up - 2*stagnation - 1*dialogue_abort - 0.05*push_steps`.

### 4.3 PPO Hyperparameters

| Hyperparameter | Python Pre-Train ([`train_engage_v3.py`](../../../src/training/train_engage_v3.py)) | Godot Direct Fine-Tuning ([`train_godot_v3.py`](../../../src/training/train_godot_v3.py)) |
| :--- | :---: | :---: |
| Optimizer & LR | `AdamW` (`eps=1e-5`), `3e-4` + `CosineAnnealingLR` | `AdamW` (`eps=1e-5`), constant `5e-5` |
| Discount / GAE | `γ = 0.995`, `λ = 0.95` | `γ = 0.995`, `λ = 0.95` |
| Rollout / Epochs / Minibatch | `8,192` steps / `5` epochs / `512` | `4,096` steps / `4` epochs (`12` in `vf_warmup`) / `512` |
| Clip / Entropy / Grad Clip | `0.20` / `0.002` / `0.5` | `0.15` / `0.001` / `0.5` |
| Auxiliary Controls | `bc_coef = 1.0` (`0.5→0` over 300 eps) | Target `KL = 0.02` early stop; `vf_warmup = 2` (`1` few-shot) |
| Shift Length & Envs | `700 s` (`2,000` eps) | `480 s` (`3` train + `1` eval envs; `1–2` in EXP-01) |

---

## 5. Quantitative Results Across All Eras & EXP-01

### 5.1 Historical Progression (`Phase 1` → `Pure-Vision V2` → `Engage V3`)

- **Phase 1 (31-D LiDAR, 10 shifts × 180 s, [`evaluation_report.md`](../../../experiments/results/rl_hospital/evaluation_report.md)):** Stage 1 (Lobby): `1.50 ± 1.69` helped, `426.90` collisions/shift, `78.7%` tether; Stage 2 (6-Room): `2.50 ± 1.36` helped, `174.20` collisions/shift, `78.4%` tether (`R_team = 64.40 ± 36.83`).
- **Pure-Vision V2 Live Godot ([`godot_eval_20261111_052638/summary.json`](../../../experiments/results/godot_eval_20261111_052638/summary.json), `24.9` sim-min):** **`9/9` (`100.0%`) escort success** (`301✓, 110✓, 302✓, 112✓, 301✓, 112✓, 315✓×3`), median duration `77.8 s` (6 elevator trips / 12 transits), `tether_mean = 0.96 m` (`0.0%` > 2 m, 0 stuck snaps), `min_clearance = 0.25 m`, `0.0%` WER and `100.0%` intent (`18/18`).
- **Engage V3 Early vs Rules (30 shifts × 700 s, [`engage_v3_eval.md`](../../../experiments/results/engage_v3_eval.md)):** Learned V3 achieved **`5.20` helped/shift, `83%` all-served, `0.00` collisions, `0.00` callers gave up, `100.57` return** vs Rule-based `3.17` helped, `30%` all-served, `12.53` collisions, `35.42` return.

| Simulator Benchmark Progression | Helped / Shift | All-Served | Collisions / Shift | Push Time | Skill-Specific Metric |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Round 8 (`35-D`) → Round 9 (`45-D`)** (40 × 700 s + 200 drills) | `1.94 →` **`4.95`** | `12% →` **`85%`** | `30.9 →` **`0.82`** | `53.5 s →` **`1.6 s`** | Room exit `35% → 100%`; Walk-up enroll `87% → 99%` |
| **Round 9 → Round 10 (`45-D` lag-wait)** (70% shifts have 5–18 s stops) | `4.85 → 4.08` | — | `2.5 →` **`1.1`** | `3.2 s →` **`0.9 s`** | Lag-drill wait **`22% → 88%`** (`max_tether 5.1 → 3.0 m`) |
| **Round 10 → Round 11c (`59-D` re-engage)** (`round11c_59d.pt`) | `2.48 →` **`4.55`** | — | `0.55` | `0.7 s` | Return & re-ask waiting patient **`0% → 64%`** (`82%` stops ok) |

![Phase 1 PPO RL Training Curves](../../../experiments/plots/rl_training_curves.png)

### 5.2 Round 12 Direct Godot Lockstep Fine-Tuning (`6 × 480 s` deterministic shifts, [`RL_V3_DESIGN.md`](../../RL_V3_DESIGN.md))

| Checkpoint | Godot Score (Range) | Helped / Shift | Ask Wasted | Stagnation (`45 s`) | Collisions | Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Round 11c (`round11c_59d.pt`, Python-only)** | `+0.4` (`-9.2 .. +6.9`) | `1.50` | `3.67` | `4.00` | `3.50` | `PPO-Sim` baseline |
| **Round 12 Update 52 (`PPOHospital-EngageV3_best.pt`)** | **`+25.9`** (`+12.9 .. +32.8`) | **`2.83`** | **`2.00`** | **`1.00`** | **`1.33`** | **Active default (`u52`)** |
| **Round 12 Update 83 (`round12_godot_u83.pt`)** | `+20.0` | `2.50` | `2.00` | `1.67` | `1.67` | Final checkpoint (`6 h`, `340k` steps) |

### 5.3 EXP-01 Unseen 3-Floor Hospital Generalization & Few-Shot Adaptation (`--seed 100`, `6 × 480 s`, RTX 4060 8 GB)

Evaluated in [`EXP_01_RL_GENERALIZATION_TEST_HOSPITAL.md`](../../experiments/EXP_01_RL_GENERALIZATION_TEST_HOSPITAL.md) across the seen training layout (`T0`: [`room.tscn`](../../../sim_vision/godot/scenes/room.tscn), lag=0.7) vs the unseen L-shaped/T-junction 3-floor test hospital (`T4`: [`room_test.tscn`](../../../sim_vision/godot/scenes/room_test.tscn), `26 m × 22 m`, `lag=0.8`, 3 dynamic corridor walkers):

| Model / Checkpoint | Eval Tier | Score (Mean ± Std) | Helped / ep | Collisions / ep | Stagnation / ep | Ask Wasted / ep | Reengaged / ep |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`PPO-Sim (Python)`** (`round11c_59d.pt`) | `T0` (Seen) | **+11.98 ± 6.74** | 2.00 ± 0.63 | 2.17 ± 0.98 | **2.67 ± 1.03** | **1.50 ± 1.64** | 0.00 |
| **`PPO-Godot (T0 Fine-tuned)`** (`best.pt`) | `T0` (Seen) | -37.67 ± 66.81* | **2.33 ± 1.21** | **2.00 ± 1.26** | 3.67 ± 2.88 | 27.67 ± 29.16* | 0.33 ± 0.52 |
| **`PPO-Sim (Python)`** (`round11c_59d.pt`) | `T4` (Unseen OOD) | **+0.64 ± 3.63** | **1.50 ± 0.84** | 4.83 ± 2.48 | **4.17 ± 0.98** | 1.67 ± 2.66 | 0.00 |
| **`PPO-Godot (T0 Fine-tuned)`** (`best.pt`) | `T4` (Unseen OOD) | -5.00 ± 12.93 | 1.00 ± 1.10 | **3.33 ± 2.07** | 5.83 ± 2.14 | **1.17 ± 1.60** | 0.17 ± 0.41 |
| **5-shot on `T4`** (`12.3k` steps, P1 `u0003`) | `T4` (Unseen OOD) | +1.81 ± 16.58 | 1.33 ± 1.03 | 4.17 ± 3.82 | 4.67 ± 3.01 | **0.17 ± 0.41** | 0.17 ± 0.41 |
| **15-shot on `T4`** (`32.8k` steps, P1 `u0008`) | `T4` (Unseen OOD) | +0.28 ± 14.78 | **1.67 ± 1.21** | 5.33 ± 3.08 | **3.17 ± 1.72** | 3.83 ± 5.56 | 0.17 ± 0.41 |
| **30-shot on `T4`** (`65.5k` steps, P2 `u0008`) | `T4` (Unseen OOD) | **+4.62 ± 16.04** | 1.50 ± 1.05 | 3.83 ± 2.93 | 3.33 ± 2.94 | 1.50 ± 3.67 | **0.33 ± 0.52** |
| **30-shot Forgetting Audit** (P2 `u0008`) | **`T0` (Seen)** | **+14.17 ± 17.99** | **2.33 ± 1.37** | 2.83 ± 2.32 | **2.17 ± 3.54** | **3.00 ± 4.05** | 0.33 ± 0.52 |

*\*`H1` failed zero-shot: `PPO-Godot` specialized to `T0`, losing `-57.1%` throughput (`2.33 → 1.00`) on `T4` (43% retention vs 75% for `PPO-Sim`), and suffered ask-spam loops (`49, 67, 44` wasted asks) in 3/6 `T0` shifts under `--seed 100`. Few-shot adaptation (`30-shot`) lifted `T4` score `-5.00 → +4.62` (above `PPO-Sim` `+0.64`), halved stagnation (`5.83 → 3.33`), and produced **`+51.83` positive backward transfer** on `T0` (`-37.67 → +14.17`, clearing the ask-spam instability).*

![EXP-01 Zero-Shot Generalization T0 vs T4](../../../experiments/generalization_test/figures/fig1_presentation_zeroshot.png)

![EXP-01 Few-Shot Adaptation Progression on Unseen T4](../../../experiments/generalization_test/figures/fig2_presentation_fewshot.png)

![EXP-01 Catastrophic Forgetting Audit on Seen T0](../../../experiments/generalization_test/figures/fig3_forgetting_t0_audit.png)

![EXP-01 Few-Shot PPO Training Dynamics](../../../experiments/generalization_test/figures/fig4_fewshot_training_dynamics.png)

---

## 6. Key Bugs & Lessons Learned

1. **`BUG-01` — 5m False Arrival & Teleportation (`2026-11-02`, [`BUG_01`](../../bugs/BUG_01_PATIENT_ENGAGEMENT_AND_5M_FALSE_ARRIVAL.md)):** Seated NPCs returned hallway `waypoints[1]` from `get_interaction_position()`, triggering premature dialogue `3.5–5 m` away, warping on standup, and multi-NPC `ARRIVED` broadcast crosstalk. Fixed to `global_position` (`PATIENT_ENGAGE_DIST_M = 1.85 m`), `0.6 m` standup step, and single-target signal scoping (`164/164` GUT + `7/7` pytest).
2. **Phantom `+3,485` Reward Leak & Furniture Trap (`2026-11-03`, [`20261103_bugs.md`](../../bugs/20261103_pure_vision_multi_patient_reward_and_standup_bugs.md)):** Sentinel `patient_x = -999.0` leaked `+3,485` superclass shaping (`0/6` helped with `+1900` reward), seated NPCs clipped inside bench collision boxes (`is_blocked == True`) freezing them forever, and Floor-1 `thang_may` waypoints triggered premature room delivery. Fixed via superclass guards, legal NavGrid snap on standup, and `resolve_final_target()`.
3. **Engage V3 Alignment & Training Stability Bugs ([`RL_V3_DESIGN.md`](../../RL_V3_DESIGN.md)):**
   - *Round 2–3:* Robot spun left indefinitely because turning toward callers lacked potential shaping (`R_TURN_TO_SPEAKER = 0.3` + `ω` std reset to `0.3` fixed it).
   - *Round 9–10:* `robot.depth_ignore` masked delivered patients in Godot; `cx` scaling differed (`-0.5..0.5` vs `-1..1`); off-policy DAgger/teacher steps inside PPO updates caused ratio explosions (`median KL 0.16`, `max 36`, `5.9 col/ep`) until excluded from policy gradients + `KL <= 0.03` early stop.
   - *Round 12:* `"start guiding"` TTS interruptions left `dialogue_manager.gd` hung in `RESPOND` until cleared properly.
4. **Codebase Audit Fixes (`2026-12-10`, Commit `025b523`):** Fixed drifted Floor 2 & 3 `DOORS` in [`rl_controller.gd`](../../../sim_vision/godot/scripts/rl_controller.gd) (`±0.35 m` to `+0.925 m`), resolved `obs_dim=31` routing collision in [`rl_policy_server.py`](../../../sim_vision/python/rl_policy_server.py), and gated unused 17-ray LiDAR raycasting off by default (`robot.gd`).

---

## 7. Supervisor Q&A (Defense Preparation)

<details>
<summary><strong>Q1: Why replace 17-ray 200° LiDAR with only 5 sectors (86.4° HFOV) of front-camera depth?</strong></summary>

- Real budget hospital service robots commonly carry an RGB-D / depth camera (`~86°` HFOV, `4 m` range) rather than a costly 360° industrial LiDAR. Removing `200°` LiDAR forces the policy to scan corridors via active yaw/head control and remember recently passed obstacles in `local_memory.py` (`ObstacleMemory` `8 s` decay), making our sim-to-real assumptions dramatically more realistic.

</details>

<details>
<summary><strong>Q2: Why did PPO-Godot (fine-tuned in 3D) retain only 43% throughput zero-shot on unseen T4, whereas Python-only PPO-Sim retained 75%?</strong></summary>

- `PPO-Sim` (`round11c_59d.pt`) was trained purely on abstract `59-D` geometry with wider domain variation and Cosine LR across `2,000` `700 s` episodes, learning layout-agnostic corridor rules.
- `PPO-Godot` (`best.pt`) was fine-tuned for `340k` steps **exclusively on one static 3D building (`T0`, `room.tscn`)**, memorizing building-specific wall/bench spacings and door timings — yielding high in-distribution score (`+25.9` on original seed) at the cost of **over-specialization** when placed in `T4`'s L-shaped corridors and 3 moving hallway walkers.

</details>

<details>
<summary><strong>Q3: Why did PPO-Godot hit 27.67 wasted asks/ep on seen T0 under seed 100, and why did T4 few-shot fix it (+51.83 backward transfer)?</strong></summary>

- Under `--seed 100`, 3 of 6 `T0` shifts landed in a corner-case geometry where `a[3] > 0.5` fired repeatedly inside `ASK_COOLDOWN` boundaries near non-needy NPCs (`49, 67, 44` wasted asks), dragging mean `T0` score to `-37.67`.
- Fine-tuning `PPO-Godot` for 30 shots (`65.5k` steps) on `T4` exposed the policy to diverse corridor encounters and moving walkers under `R_ASK_WASTED = -1.5`, pruning the brittle ask-loop attractor. Re-auditing that `T4`-adapted policy back on `T0` dropped wasted asks **`27.67 → 3.00/ep`** and raised `T0` score to **`+14.17`** while keeping `2.33` helped/shift intact.

</details>

<details>
<summary><strong>Q4: Why did few-shot adaptation plateau at ~1.50–1.67 helped/ep (below the 1.80 H1 target) and dip at 15-shot?</strong></summary>

- `15-shot` (`32.8k` steps) captures the transient **exploration spike** during `vf_warmup`/policy adaptation — collisions peaked (`5.33/ep`) and wasted asks rose (`3.83/ep`) while stagnation dropped (`5.83 → 3.17`) as the robot pushed more aggressively out of corners. By `30-shot` (`65.5k` steps), collisions (`3.83`) and wasted asks (`1.50`) converged back down and score reached `+4.62`, though `65.5k` steps is still too short to fully adapt `T4`'s unseen walkers without resetting LR or training multi-layout randomization.

</details>

<details>
<summary><strong>Q5: Why use a feedforward 2-layer MLP instead of an LSTM/GRU for partial observability?</strong></summary>

- Partial-FOV memory requirements are compact and domain-structured (`8 s` side obstacles, `0.4 s` stall turn direction, `10 s` voice bearing, `120 s` last patient position). Encoding those explicitly in `local_memory.py` (`[32..58]`) keeps the policy **Markovian & stateless**, making Python↔Godot step synchronization trivial (`4,096` rollout steps without truncated BPTT windows) and keeping inference `< 1 ms`. However, multi-corridor spatial deadlocks (`T4` T-junctions) highlight where recurrent/attention memory is a logical next step.

</details>

<details>
<summary><strong>Q6: Why is linear velocity restricted to forward-only [0, 0.8] m/s?</strong></summary>

- Because the navigation depth sensor (`86.4°`) faces **forward** (`robot.gd`), unconstrained high-speed reversing would drive blindly into patients trailing behind the robot (`0.96 m` mean tether) or unperceived obstacles. Forward-only `V_MAX = 0.8 m/s` paired with `ω ∈ [-1.2, +1.2] rad/s` and `RecoveryCue` (`2.2 s` turn-out) guarantees every move stays inside visible sensor geometry.

</details>

---

## 8. Limitations & Improvement Roadmap

1. **Multi-Layout Domain Randomization During Stage 2 Training:** Fine-tuning `train_godot_v3.py` simultaneously across `room.tscn`, `room_test.tscn`, and procedural obstacle/furniture permutations will prevent `T0` single-map overfitting (`-57.1%` OOD drop).
2. **Complete `EXP-01` Pass 2 (`EXP_01_RL_GENERALIZATION_TEST_HOSPITAL.md`):** Run isolated single-axis tiers `T1`–`T3` and an updated 59-D FSM baseline (`n=6` each) to statistically separate layout shift vs dynamic crowd walkers vs patient lag.
3. **Recurrent / Map-Memory Architecture:** Replace pure MLP with a compact **GRU** or topological corridor graph memory to avoid `3.33` stagnations/shift in unseen L-junctions (`T4`).
4. **Sim-to-Real Depth Replacement:** Swap synthetic Godot `15`-ray depth queries for **Depth Anything V2** / RealSense RGB-D sector pooling matching `obs[0..4]` for physical chassis deployment.

---

## 9. Complete Source Index

- **Models, Env & Training Code:** [`src/models/ppo_agent.py`](../../../src/models/ppo_agent.py), [`src/training/hospital_env.py`](../../../src/training/hospital_env.py), [`src/training/hospital_env_pure_vision_v2.py`](../../../src/training/hospital_env_pure_vision_v2.py), [`src/training/hospital_env_engage_v3.py`](../../../src/training/hospital_env_engage_v3.py), [`src/training/local_memory.py`](../../../src/training/local_memory.py), [`src/training/train_engage_v3.py`](../../../src/training/train_engage_v3.py), [`src/training/train_engage_v3_skills.py`](../../../src/training/train_engage_v3_skills.py), [`src/training/train_godot_v3.py`](../../../src/training/train_godot_v3.py), [`src/training/godot_reward.py`](../../../src/training/godot_reward.py)
- **Inference & Godot Control:** [`sim_vision/python/rl_policy_server.py`](../../../sim_vision/python/rl_policy_server.py), [`sim_vision/godot/scripts/rl_controller.gd`](../../../sim_vision/godot/scripts/rl_controller.gd), [`sim_vision/godot/scripts/robot.gd`](../../../sim_vision/godot/scripts/robot.gd), [`sim_vision/godot/scripts/main.gd`](../../../sim_vision/godot/scripts/main.gd)
- **Checkpoints (`experiments/checkpoints/`):** [`PPOHospital-EngageV3_best.pt`](../../../experiments/checkpoints/PPOHospital-EngageV3_best.pt), [`PPOHospital-EngageV3_round11c_59d.pt`](../../../experiments/checkpoints/PPOHospital-EngageV3_round11c_59d.pt), [`PPOHospital-EngageV3_round12_godot_u83.pt`](../../../experiments/checkpoints/PPOHospital-EngageV3_round12_godot_u83.pt), [`PPOHospital-PureVisionV2_best.pt`](../../../experiments/checkpoints/PPOHospital-PureVisionV2_best.pt)
- **Results, CSVs & JSONs:** [`experiments/results/rl_hospital/evaluation_report.md`](../../../experiments/results/rl_hospital/evaluation_report.md), [`experiments/results/godot_eval_20261111_052638/summary.json`](../../../experiments/results/godot_eval_20261111_052638/summary.json), [`experiments/results/engage_v3_eval.md`](../../../experiments/results/engage_v3_eval.md), [`zeroshot_summary.json`](../../../experiments/generalization_test/zeroshot_summary.json), [`fewshot_summary.json`](../../../experiments/generalization_test/fewshot_summary.json), [`exp01_all_results.csv`](../../../experiments/generalization_test/exp01_all_results.csv), [`fewshot_train_curve.csv`](../../../experiments/generalization_test/fewshot_train_curve.csv)
- **Design Docs & Bug Post-Mortems:** [`../RL_V3_DESIGN.md`](../../RL_V3_DESIGN.md), [`../RL_TRAINING_PLAN.md`](../../RL_TRAINING_PLAN.md), [`../experiments/EXP_01_RL_GENERALIZATION_TEST_HOSPITAL.md`](../../experiments/EXP_01_RL_GENERALIZATION_TEST_HOSPITAL.md), [`../bugs/BUG_01_PATIENT_ENGAGEMENT_AND_5M_FALSE_ARRIVAL.md`](../../bugs/BUG_01_PATIENT_ENGAGEMENT_AND_5M_FALSE_ARRIVAL.md), [`../bugs/20261103_pure_vision_multi_patient_reward_and_standup_bugs.md`](../../bugs/20261103_pure_vision_multi_patient_reward_and_standup_bugs.md)
